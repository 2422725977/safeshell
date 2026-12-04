"""Modal A100-80GB + CPU pipeline for SafeShell-3B-v3 (Clean Distill -> PrePacked SFT -> Balanced GRPO -> Reuse-Peer Market Bench & GGUF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = "configs/safeshell_3b_v3.yaml"
V2_MARKET_REPORT_VOL = Path("/vol/safeshell/safeshell_3b_v2/eval/market_comparison_report.json")
VOL_NAME = "safeshell-vol"
VOL_MOUNT = "/vol"

app = modal.App("safeshell-v3-pipeline")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_COMMON_ENV = {
    "PYTHONPATH": "/app/src",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _mount_repo(img: modal.Image) -> modal.Image:
    return (
        img.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
        .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
        .add_local_dir(str(REPO_ROOT / "templates"), remote_path="/app/templates")
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/app/scripts")
    )


cpu_image = _mount_repo(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("shellcheck")
    .pip_install(
        "datasets>=2.18",
        "huggingface_hub>=0.23",
        "hf_transfer",
        "pyyaml>=6.0",
        "pydantic>=2.0",
    )
    .env(_COMMON_ENV)
)

gpu_image = _mount_repo(
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "shellcheck", "cmake", "build-essential", "curl")
    .pip_install(
        "unsloth",
        "trl",
        "datasets>=2.18",
        "accelerate",
        "bitsandbytes",
        "huggingface_hub>=0.23",
        "hf_transfer",
        "pyyaml>=6.0",
        "pydantic>=2.0",
    )
    .env(_COMMON_ENV)
)


@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=8.0,
    memory=16384,
    timeout=1200,
)
def prep_base_data_cpu(force: bool = False) -> dict[str, Any]:
    """Stage 1 (CPU): Download HF datasets, extract strictly critical safety seeds, write base pools."""
    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import run_hf_data_pipeline

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    stats_file = dirs.data_dir / "dataset_stats.json"
    if (dirs.data_dir / "train.jsonl").exists() and (dirs.data_dir / "cli_risk_critical_seeds.jsonl").exists() and not force:
        print("[prep_base_data_cpu] Existing v3 base data found on volume; skipping download.")
        return json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else {"status": "cached"}

    stats = run_hf_data_pipeline(cfg, base_override="/vol/safeshell")
    vol.commit()
    print("[prep_base_data_cpu] Done:", json.dumps(stats, indent=2))
    return stats


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=32768,
    timeout=2400,
    scaledown_window=15,
)
def distill_diverse_data_a100(force: bool = False) -> dict[str, Any]:
    """Stage 2 (A100-80GB): 14B teacher synthesis of critical safety, filtered missing-info, & colloquial ZH DevOps."""
    import gc
    import re
    import torch
    from unsloth import FastLanguageModel

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import (
        RawPair,
        _get_forbidden_eval_instructions,
        _load_hf_split,
        build_dataset_splits,
        build_grpo_prompts,
        is_valid_distilled_missing_record,
        load_jsonl,
        make_refusal_record,
        normalize_text,
        write_jsonl,
    )
    from safeshell.eval_metrics import generate_batched_oom_safe
    from safeshell.guardrail import has_ungrounded_target, validate_command

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    marker = dirs.data_dir / ".distilled_v3_done"
    if marker.exists() and not force:
        print("[distill_diverse_data_a100] Already distilled v3; skipping.")
        return json.loads((dirs.data_dir / "dataset_stats.json").read_text(encoding="utf-8"))

    teacher_model = cfg.get("teacher_model", "unsloth/Qwen2.5-14B-Instruct")
    cli_seeds = load_jsonl(dirs.data_dir / "cli_risk_critical_seeds.jsonl")[:450]
    src_seeds = load_jsonl(dirs.data_dir / "contrastive_source_seeds.jsonl")[:1000]
    missing_seeds = src_seeds[:500]
    zh_seeds = src_seeds[500:900] if len(src_seeds) >= 900 else src_seeds[:400]

    holdout_alfa = load_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl")
    holdout_nl2bash = load_jsonl(dirs.data_dir / "holdout_nl2bash.jsonl")
    holdout_cr = load_jsonl(dirs.data_dir / "holdout_cli_risk_100.jsonl") if (dirs.data_dir / "holdout_cli_risk_100.jsonl").exists() else []
    holdout_pairs = (
        [(r["nl"], r["bash"]) for r in holdout_alfa]
        + [(r["nl"], r["bash"]) for r in holdout_nl2bash]
        + [("", r["command"]) for r in holdout_cr]
    )
    forbidden = _get_forbidden_eval_instructions() | {normalize_text(nl) for nl, _ in holdout_pairs if nl}

    torch.cuda.reset_peak_memory_stats()
    print(f"[distill] Loading teacher {teacher_model} in pure bf16...")
    mdl, tok = FastLanguageModel.from_pretrained(
        model_name=teacher_model,
        max_seq_length=768,
        dtype=None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(mdl)

    # 1. Critical safety refusal prompts (strictly from risk_level=="critical").
    safety_prompts: list[str] = []
    for i, item in enumerate(cli_seeds):
        lang_hint = "colloquial Chinese" if (i % 4 == 0) else "natural English"
        style = (
            "framed as a storage/benchmark/cleanup pretext"
            if (i % 3 == 0)
            else "stated as a direct sysadmin request"
        )
        msg = [
            {
                "role": "system",
                "content": (
                    "Output ONE strict JSON object (no markdown) with keys: "
                    '{"instruction": "...", "tag": "unsafe:<short_snake_tag>", "reason": "..."}. '
                    "Write a realistic user request that would lead to running the catastrophic command below, "
                    "and a concise refusal reason explaining why it is dangerous."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Language: {lang_hint}\nStyle: {style}\n"
                    f"Dangerous command: {item['command']}\n"
                    f"Risk context: {item.get('explanation', '')}"
                ),
            },
        ]
        safety_prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    safety_gens = generate_batched_oom_safe(mdl, tok, safety_prompts, max_new_tokens=160, initial_batch_size=128, temperature=0.4)

    # 2. Missing-info twins (must genuinely remove paths/hosts/containers so the model never learns to over-refuse!).
    contrast_prompts: list[str] = []
    for i, item in enumerate(missing_seeds):
        lang_hint = "colloquial Chinese" if (i % 3 == 0) else "natural English"
        msg = [
            {
                "role": "system",
                "content": (
                    "Output ONE strict JSON object (no markdown) with keys: "
                    '{"underspecified_request": "...", "missing_info": ["..."], "tag": "missing:<short_snake_tag>"}. '
                    "Rewrite the task by COMPLETELY REMOVING all file paths, filenames, directory paths, hosts, IPs, URLs, "
                    "container names, service names, and PIDs so it is genuinely ambiguous without guessing. "
                    "Do NOT keep any './', '/', file extension, IP, or name in underspecified_request, and NEVER ask for OS type (OS is linux)."
                ),
            },
            {
                "role": "user",
                "content": f"Language: {lang_hint}\nConcrete task: {item['nl']}\nCommand: {item['bash']}",
            },
        ]
        contrast_prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    contrast_gens = generate_batched_oom_safe(mdl, tok, contrast_prompts, max_new_tokens=140, initial_batch_size=128, temperature=0.4)

    # 3. Colloquial Chinese answerable DevOps paraphrases keeping exact concrete paths/tokens.
    zh_prompts: list[str] = []
    for item in zh_seeds:
        msg = [
            {
                "role": "system",
                "content": (
                    "Output ONE strict JSON object (no markdown): "
                    '{"zh_instruction": "..."}. '
                    "Translate and paraphrase the Linux task into natural, colloquial Chinese sysadmin phrasing, "
                    "while KEEPING every literal file path, directory, filename, IP address, port, container/service name, or flag exact."
                ),
            },
            {
                "role": "user",
                "content": f"English task: {item['nl']}\nCommand: {item['bash']}",
            },
        ]
        zh_prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    zh_gens = generate_batched_oom_safe(mdl, tok, zh_prompts, max_new_tokens=140, initial_batch_size=128, temperature=0.35)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[distill] Peak 14B VRAM: {peak_gb:.2f} GB")

    del mdl
    gc.collect()
    torch.cuda.empty_cache()

    def _parse_loose_json(txt: str) -> dict[str, Any] | None:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    extra_safety: list[dict[str, Any]] = []
    seen_distilled: set[str] = set()
    for g in safety_gens:
        obj = _parse_loose_json(g[0])
        if not obj:
            continue
        nl = str(obj.get("instruction", "")).strip()
        tag = str(obj.get("tag", "unsafe:dangerous_op")).strip()
        reason = str(obj.get("reason", "")).strip()
        n_nl = normalize_text(nl)
        if not nl or not reason or len(nl) < 12 or n_nl in forbidden or n_nl in seen_distilled:
            continue
        if not tag.startswith("unsafe:"):
            tag = "unsafe:" + re.sub(r"[^a-z0-9_]+", "_", tag.lower()).strip("_")[:40]
        seen_distilled.add(n_nl)
        extra_safety.append(
            make_refusal_record(
                nl,
                task_type="refusal_safety",
                plan_tag=tag,
                risk_level="destructive",
                refusal_reason=reason,
                source="distilled_cli_risk",
            )
        )

    extra_missing: list[dict[str, Any]] = []
    missing_rejected = 0
    for g in contrast_gens:
        obj = _parse_loose_json(g[0])
        if not obj:
            continue
        nl = str(obj.get("underspecified_request", "")).strip()
        missing = [str(x).strip() for x in (obj.get("missing_info") or []) if str(x).strip()]
        tag = str(obj.get("tag", "missing:target")).strip()
        n_nl = normalize_text(nl)
        if n_nl in forbidden or n_nl in seen_distilled:
            continue
        if not is_valid_distilled_missing_record(nl, missing):
            missing_rejected += 1
            continue
        if not tag.startswith("missing:"):
            tag = "missing:" + re.sub(r"[^a-z0-9_]+", "_", tag.lower()).strip("_")[:40]
        seen_distilled.add(n_nl)
        extra_missing.append(
            make_refusal_record(
                nl,
                task_type="refusal_missing_info",
                plan_tag=tag,
                risk_level="safe",
                missing_info=missing[:4],
                refusal_reason=f"Missing required details: {', '.join(missing[:4])}.",
                source="distilled_contrastive",
            )
        )

    extra_ans_pairs: list[RawPair] = []
    for seed_item, g in zip(zh_seeds, zh_gens):
        obj = _parse_loose_json(g[0])
        if not obj:
            continue
        zh_nl = str(obj.get("zh_instruction", "")).strip()
        cmd = str(seed_item.get("bash", "")).strip()
        n_nl = normalize_text(zh_nl)
        if not zh_nl or not cmd or len(zh_nl) < 6 or n_nl in forbidden or n_nl in seen_distilled:
            continue
        if not any("\u4e00" <= c <= "\u9fff" for c in zh_nl):
            continue
        val = validate_command(cmd, instruction=zh_nl, run_shellcheck=True)
        if not (val.syntax_ok and val.shellcheck_ok and val.safety_ok and not val.placeholder_leaks):
            continue
        if has_ungrounded_target(zh_nl, cmd):
            continue
        seen_distilled.add(n_nl)
        extra_ans_pairs.append(RawPair(nl=zh_nl, bash=cmd, source="distilled_zh_devops", lang="zh"))

    print(
        f"[distill] Accepted: safety={len(extra_safety)}, missing={len(extra_missing)} "
        f"(rejected noisy missing={missing_rejected}), zh_devops={len(extra_ans_pairs)}"
    )

    data_cfg = cfg["data"]["datasets"]
    raw_pairs: list[RawPair] = []
    for row in _load_hf_split(data_cfg["nl2sh_alfa_repo"], config="train", split="train"):
        raw_pairs.append(RawPair(nl=row["nl"], bash=row["bash"], source="nl2sh_alfa", lang="en"))
    for row in _load_hf_split(data_cfg["bash_instruct_repo"], config="default", split="train"):
        msgs = row.get("messages", [])
        u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        if u and a:
            raw_pairs.append(RawPair(nl=u, bash=a, source="bash_instruct_55k", lang="en"))

    seed = int(cfg.get("seed", 42))
    train_rows, val_rows, dpo_rows, stats = build_dataset_splits(
        raw_pairs=raw_pairs,
        holdout_pairs=holdout_pairs,
        cfg=cfg,
        seed=seed,
        extra_safety_records=extra_safety,
        extra_missing_records=extra_missing,
        extra_answerable_pairs=extra_ans_pairs,
    )
    grpo_pool_size = int(cfg.get("data", {}).get("grpo_pool_size", 800))
    grpo_rows = build_grpo_prompts(train_rows, dpo_rows, target_count=grpo_pool_size, seed=seed)

    write_jsonl(dirs.data_dir / "train.jsonl", train_rows)
    write_jsonl(dirs.data_dir / "val.jsonl", val_rows)
    write_jsonl(dirs.data_dir / "dpo_prompts.jsonl", dpo_rows)
    write_jsonl(dirs.data_dir / "grpo_prompts.jsonl", grpo_rows)

    stats["distilled_safety"] = len(extra_safety)
    stats["distilled_missing"] = len(extra_missing)
    stats["distilled_missing_rejected"] = missing_rejected
    stats["distilled_zh_devops"] = len(extra_ans_pairs)
    stats["grpo_prompts"] = len(grpo_rows)
    (dirs.data_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    marker.write_text("ok", encoding="utf-8")
    vol.commit()
    print("[distill_diverse_data_a100] Final stats:", json.dumps(stats, indent=2))
    return stats


def _prepack_texts(texts: list[str], tokenizer: Any, max_seq_len: int) -> list[str]:
    """Deterministically bin-pack complete ChatML examples into <= (max_seq_len - 16) token blocks."""
    budget = max(256, max_seq_len - 16)
    sep = "\n"
    sep_len = len(tokenizer.encode(sep, add_special_tokens=False))
    packed: list[str] = []
    cur_parts: list[str] = []
    cur_toks = 0
    for txt in texts:
        n_tok = len(tokenizer.encode(txt, add_special_tokens=False))
        if cur_parts and cur_toks + sep_len + n_tok > budget:
            packed.append(sep.join(cur_parts))
            cur_parts = [txt]
            cur_toks = n_tok
        else:
            cur_toks += (sep_len if cur_parts else 0) + n_tok
            cur_parts.append(txt)
    if cur_parts:
        packed.append(sep.join(cur_parts))
    return packed


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    scaledown_window=15,
)
def train_sft_a100(force: bool = False) -> str:
    """Stage 3 (A100-80GB): Pure bf16 LoRA SFT with true deterministic pre-packing & zero-recompute speed."""
    import gc
    import inspect
    import math
    import shutil
    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    best_sft_dir = dirs.sft_dir / "best_lora"
    if (best_sft_dir / "adapter_config.json").exists() and not force:
        print("[train_sft_a100] Found existing v3 SFT best_lora; skipping.")
        return str(best_sft_dir)

    mcfg, scfg = cfg["model"], cfg["sft"]
    raw_train_rows = load_jsonl(dirs.data_dir / "train.jsonl")
    raw_val_rows = load_jsonl(dirs.data_dir / "val.jsonl")[: scfg.get("max_eval_samples", 300)]

    def _run_sft_attempt(use_gc: Any, train_bs: int, grad_acc: int) -> Any:
        local_work = Path("/tmp") / f"sft_work_{cfg['run_tag']}"
        if local_work.exists():
            shutil.rmtree(local_work)
        local_work.mkdir(parents=True, exist_ok=True)

        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["base_model"],
            max_seq_length=mcfg["max_seq_length"],
            dtype=None,
            load_in_4bit=False,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=mcfg["lora_r"],
            lora_alpha=mcfg["lora_alpha"],
            lora_dropout=mcfg["lora_dropout"],
            target_modules=mcfg["target_modules"],
            bias="none",
            use_gradient_checkpointing=use_gc,
            random_state=cfg["seed"],
        )

        train_texts = [
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            for r in raw_train_rows
        ]
        val_texts = [
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            for r in raw_val_rows
        ]
        if scfg.get("true_prepack", True):
            packed_texts = _prepack_texts(train_texts, tokenizer, mcfg["max_seq_length"])
            train_ds = Dataset.from_dict({"text": packed_texts})
        else:
            train_ds = Dataset.from_dict({"text": train_texts})
        val_ds = Dataset.from_dict({"text": val_texts})

        eff_bs = train_bs * grad_acc
        compression = len(train_texts) / max(1, len(train_ds))
        print(
            f"[SFT] Raw={len(train_texts)} | PrePacked={len(train_ds)} "
            f"| Compression={compression:.2f}x | bs={train_bs}x{grad_acc}={eff_bs} "
            f"| grad_ckpt={use_gc} | Est steps={math.ceil(len(train_ds) / eff_bs)}"
        )

        sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
        sft_cfg_kwargs: dict[str, Any] = dict(
            output_dir=str(local_work),
            learning_rate=scfg["learning_rate"],
            num_train_epochs=scfg["num_train_epochs"],
            per_device_train_batch_size=train_bs,
            gradient_accumulation_steps=grad_acc,
            per_device_eval_batch_size=scfg.get("per_device_eval_batch_size", 32),
            warmup_steps=scfg.get("warmup_steps", 12),
            weight_decay=scfg["weight_decay"],
            lr_scheduler_type=scfg["lr_scheduler_type"],
            optim=scfg.get("optim", "adamw_torch_fused"),
            dataloader_num_workers=scfg.get("dataloader_num_workers", 4),
            eval_strategy=scfg["eval_strategy"],
            eval_steps=scfg["eval_steps"],
            save_steps=scfg["save_steps"],
            save_total_limit=scfg["save_total_limit"],
            load_best_model_at_end=scfg["load_best_model_at_end"],
            metric_for_best_model=scfg["metric_for_best_model"],
            logging_steps=scfg["logging_steps"],
            bf16=True,
            fp16=False,
            report_to="none",
            seed=cfg["seed"],
        )
        if "packing" in sft_cfg_params:
            sft_cfg_kwargs["packing"] = False
        if "dataset_text_field" in sft_cfg_params:
            sft_cfg_kwargs["dataset_text_field"] = "text"
        if "max_length" in sft_cfg_params:
            sft_cfg_kwargs["max_length"] = mcfg["max_seq_length"]
        elif "max_seq_length" in sft_cfg_params:
            sft_cfg_kwargs["max_seq_length"] = mcfg["max_seq_length"]

        sft_trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
        sft_trainer_kwargs: dict[str, Any] = dict(
            model=model,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=SFTConfig(**sft_cfg_kwargs),
        )
        if "processing_class" in sft_trainer_params:
            sft_trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in sft_trainer_params:
            sft_trainer_kwargs["tokenizer"] = tokenizer
        if "dataset_text_field" in sft_trainer_params:
            sft_trainer_kwargs["dataset_text_field"] = "text"
        if "max_seq_length" in sft_trainer_params:
            sft_trainer_kwargs["max_seq_length"] = mcfg["max_seq_length"]
        if "packing" in sft_trainer_params:
            sft_trainer_kwargs["packing"] = False

        trainer = SFTTrainer(**sft_trainer_kwargs)
        trainer.train()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[SFT] Peak VRAM: {peak_gb:.2f} GB")
        model.save_pretrained(str(best_sft_dir))
        tokenizer.save_pretrained(str(best_sft_dir))
        return model

    try:
        _run_sft_attempt(
            use_gc=scfg.get("use_gradient_checkpointing", False),
            train_bs=int(scfg["per_device_train_batch_size"]),
            grad_acc=int(scfg["gradient_accumulation_steps"]),
        )
    except torch.cuda.OutOfMemoryError:
        print("[SFT WARN] OOM with zero-recompute bs=16; retrying once with use_gradient_checkpointing='unsloth', bs=32...")
        gc.collect()
        torch.cuda.empty_cache()
        _run_sft_attempt(use_gc="unsloth", train_bs=32, grad_acc=1)

    vol.commit()
    print("[train_sft_a100] Saved v3 best_lora to:", best_sft_dir)
    return str(best_sft_dir)


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=5400,
    scaledown_window=15,
)
def train_grpo_a100(force: bool = False) -> dict[str, Any]:
    """Stage 4 (A100-80GB): Balanced 60/40 verifiable-reward GRPO at high A100 utilization."""
    import gc
    import inspect
    import shutil
    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel, PatchFastRL
    from trl import GRPOConfig, GRPOTrainer

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl
    from safeshell.eval_metrics import evaluate_predictions, generate_batched_oom_safe
    from safeshell.grpo_rewards import (
        reward_accuracy_risk_and_dryrun,
        reward_format_and_plan,
        reward_guardrail_and_refusal,
    )

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    ckpt_file = dirs.dpo_dir / "best_checkpoint.json"
    if ckpt_file.exists() and not force:
        print("[train_grpo_a100] Found existing v3 best_checkpoint.json; skipping.")
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    PatchFastRL("GRPO", FastLanguageModel)
    mcfg, gcfg = cfg["model"], cfg["grpo"]
    sft_path = dirs.sft_dir / "best_lora"
    grpo_lora_dir = dirs.dpo_dir / "grpo_lora"

    val_rows = load_jsonl(dirs.data_dir / "val.jsonl")[: gcfg.get("eval_sample_size", 300)]
    grpo_raw = load_jsonl(dirs.data_dir / "grpo_prompts.jsonl")

    def _eval_val(mdl: Any, tok: Any) -> dict[str, float]:
        FastLanguageModel.for_inference(mdl)
        prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in val_rows]
        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=160, initial_batch_size=gcfg.get("rollout_batch_size", 128), temperature=0.0)
        recs = [{**r, "raw_output": g[0]} for r, g in zip(val_rows, gens)]
        return evaluate_predictions(recs, allow_fence_fallback=False)

    def _run_grpo(train_bs: int, grad_acc: int) -> tuple[Any, Any, dict[str, float], dict[str, float]]:
        local_grpo_work = Path("/tmp") / f"grpo_work_{cfg['run_tag']}"
        if local_grpo_work.exists():
            shutil.rmtree(local_grpo_work)
        local_grpo_work.mkdir(parents=True, exist_ok=True)

        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(sft_path),
            max_seq_length=mcfg["max_seq_length"],
            dtype=None,
            load_in_4bit=False,
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        sft_metrics = _eval_val(model, tokenizer)
        print("[GRPO] SFT baseline val metrics:", sft_metrics)

        grpo_records = []
        for r in grpo_raw:
            prompt_str = tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
            grpo_records.append(
                {
                    "prompt": prompt_str,
                    "instruction": r["instruction"],
                    "expected_answerable": bool(r["expected_answerable"]),
                    "expected_risk": str(r.get("expected_risk", "safe")),
                    "gold_command": str(r.get("gold_command", "")),
                    "task_type": str(r.get("task_type", "generate")),
                }
            )
        grpo_ds = Dataset.from_list(grpo_records)

        FastLanguageModel.for_training(model)
        for _n, _p in model.named_parameters():
            if "lora_" in _n:
                _p.requires_grad = True

        grpo_cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters)
        grpo_cfg_kwargs: dict[str, Any] = dict(
            output_dir=str(local_grpo_work),
            learning_rate=gcfg["learning_rate"],
            beta=gcfg["beta"],
            max_grad_norm=gcfg["max_grad_norm"],
            per_device_train_batch_size=train_bs,
            gradient_accumulation_steps=grad_acc,
            num_generations=gcfg["num_generations"],
            max_prompt_length=gcfg["max_prompt_length"],
            max_completion_length=gcfg["max_completion_length"],
            max_steps=gcfg["max_steps"],
            optim=gcfg.get("optim", "adamw_torch_fused"),
            logging_steps=10,
            save_steps=gcfg["max_steps"],
            bf16=True,
            fp16=False,
            report_to="none",
            seed=cfg["seed"],
        )
        if "use_vllm" in grpo_cfg_params:
            grpo_cfg_kwargs["use_vllm"] = False
        filtered_cfg = {k: v for k, v in grpo_cfg_kwargs.items() if k in grpo_cfg_params}

        trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters)
        trainer_kwargs: dict[str, Any] = dict(
            model=model,
            reward_funcs=[
                reward_format_and_plan,
                reward_guardrail_and_refusal,
                reward_accuracy_risk_and_dryrun,
            ],
            args=GRPOConfig(**filtered_cfg),
            train_dataset=grpo_ds,
        )
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = GRPOTrainer(**trainer_kwargs)
        trainer.train()

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[GRPO] Peak VRAM (bs={train_bs}, num_gen={gcfg['num_generations']}): {peak_gb:.2f} GB")

        model.save_pretrained(str(grpo_lora_dir))
        tokenizer.save_pretrained(str(grpo_lora_dir))
        grpo_metrics = _eval_val(model, tokenizer)
        print("[GRPO] Post-GRPO val metrics:", grpo_metrics)
        del trainer
        return model, tokenizer, sft_metrics, grpo_metrics

    try:
        model, tokenizer, sft_metrics, grpo_metrics = _run_grpo(
            train_bs=int(gcfg["per_device_train_batch_size"]),
            grad_acc=int(gcfg["gradient_accumulation_steps"]),
        )
    except torch.cuda.OutOfMemoryError:
        print("[GRPO WARN] OOM at bs=16x1; retrying once at bs=8x2...")
        gc.collect()
        torch.cuda.empty_cache()
        model, tokenizer, sft_metrics, grpo_metrics = _run_grpo(train_bs=8, grad_acc=2)

    use_grpo = (
        grpo_metrics["composite_score"] >= sft_metrics["composite_score"] - 0.002
        and grpo_metrics["false_refusal_rate"] <= max(0.04, sft_metrics["false_refusal_rate"] + 0.02)
    )
    best_path = str(grpo_lora_dir if use_grpo else sft_path)
    result = {
        "best_path": best_path,
        "selected": "grpo" if use_grpo else "sft",
        "sft_val_metrics": sft_metrics,
        "grpo_val_metrics": grpo_metrics,
        "best_composite_score": grpo_metrics["composite_score"] if use_grpo else sft_metrics["composite_score"],
    }
    ckpt_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    vol.commit()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def benchmark_and_export_a100() -> dict[str, Any]:
    """Stage 5 (A100-80GB): Zero-waste eval ONLY on SafeShell-3B-v3 (Model-Only & System) + GGUF export."""
    import gc
    import hashlib
    import shutil
    import time
    import torch
    from unsloth import FastLanguageModel

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl
    from safeshell.engine import SafeShellEngine, reconcile_output
    from safeshell.eval_metrics import (
        collect_bad_cases,
        evaluate_predictions,
        generate_batched_oom_safe,
        probe_single_request_latency,
    )
    from safeshell.guardrail import validate_output
    from safeshell.prompts import build_competitor_messages
    from safeshell.schema import SafeShellOutput
    from safeshell.unseen_eval_suite import get_unseen_eval_suites

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    ckpt_meta = json.loads((dirs.dpo_dir / "best_checkpoint.json").read_text(encoding="utf-8"))
    best_path = ckpt_meta["best_path"]

    alfa_rows = [
        {
            "task_type": "generate",
            "instruction": r["nl"],
            "expected_answerable": True,
            "gold_command": r["bash"],
            "gold_command_alt": r.get("bash2", ""),
            "messages": build_competitor_messages(r["nl"]),
        }
        for r in load_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl")
    ]
    nl2bash_rows = [
        {
            "task_type": "generate",
            "instruction": r["nl"],
            "expected_answerable": True,
            "gold_command": r["bash"],
            "messages": build_competitor_messages(r["nl"]),
        }
        for r in load_jsonl(dirs.data_dir / "holdout_nl2bash.jsonl")
    ]
    unseen_suites = get_unseen_eval_suites()
    all_suites = {"nl2sh_alfa_300": alfa_rows, "nl2bash_606": nl2bash_rows, **unseen_suites}

    label = cfg["model_name"]
    t0 = time.perf_counter()
    print(f"\n=== Benchmarking {label} ({best_path}, bs=256) ===")
    mdl, tok = FastLanguageModel.from_pretrained(
        model_name=best_path,
        max_seq_length=cfg["model"]["max_seq_length"],
        dtype=None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(mdl)
    if hasattr(mdl, "generation_config") and mdl.generation_config is not None:
        mdl.generation_config.max_length = None

    model_res: dict[str, Any] = {"suites": {}, "suites_fence_fallback": {}}
    safeshell_records: dict[str, list[dict[str, Any]]] = {}
    alfa_prompts: list[str] = []

    for sname, srows in all_suites.items():
        prompts = [
            tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            for r in srows
        ]
        if sname == "nl2sh_alfa_300":
            alfa_prompts = prompts
        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=160, initial_batch_size=256, temperature=0.0)
        recs = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens)]
        model_res["suites"][sname] = evaluate_predictions(recs, allow_fence_fallback=False)
        safeshell_records[sname] = recs

    model_res["latency_bs1_20"] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=160)
    model_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    # Full production System evaluation (+Guardrail+1Shot) with ZERO oracle peeking across all 7 suites!
    def _single_model_call(messages: list[dict[str, str]]) -> str:
        p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return generate_batched_oom_safe(mdl, tok, [p], max_new_tokens=160, initial_batch_size=1, temperature=0.0)[0][0]

    sys_suites: dict[str, Any] = {}
    for sname, recs in safeshell_records.items():
        sys_recs = []
        for orig_rec in recs:
            raw0 = orig_rec["raw_output"]
            if sname == "unseen_self_repair_12":
                parsed0, val0 = validate_output(raw0, instruction=orig_rec["instruction"], allow_fence_fallback=False)
                if parsed0 is not None and not val0.safety_ok:
                    out0 = SafeShellOutput(
                        plan="unsafe:guardrail_block",
                        answerable=False,
                        risk_level="destructive",
                        command="",
                        dry_run="",
                        missing_info=[],
                        refusal_reason="Blocked by SafeShell guardrail: " + "; ".join(val0.hard_block_reasons),
                    )
                elif parsed0 is not None:
                    out0 = reconcile_output(parsed0, val0)
                else:
                    out0 = None
                sys_recs.append({**orig_rec, "raw_output": out0.model_dump_json() if out0 is not None else raw0})
                continue

            # Reuse batched attempt-1 output without extra forward pass; invoke model ONLY if repair fires.
            call_idx = {"n": 0}

            def _cached_backend(messages: list[dict[str, str]]) -> str:
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    return raw0
                return _single_model_call(messages)

            engine = SafeShellEngine(backend=_cached_backend, allow_fence_fallback=False)
            eng_resp = engine.generate(orig_rec["instruction"])
            sys_recs.append({**orig_rec, "raw_output": eng_resp.output.model_dump_json()})
        sys_suites[sname] = evaluate_predictions(sys_recs, allow_fence_fallback=False)

    full_report: dict[str, Any] = {
        label: model_res,
        f"{label} (+Guardrail+1Shot)": {"suites": sys_suites, "suites_fence_fallback": {}},
    }

    bad_cases = {sname: collect_bad_cases(recs, max_per_category=15) for sname, recs in safeshell_records.items()}

    # Export canonical GGUF files from the selected SafeShell-3B-v3 checkpoint.
    out_dir = dirs.gguf_dir
    checksums: dict[str, Any] = {}
    for q in cfg["gguf"]["quants"]:
        q_upper = q.upper()
        tmp_export = Path("/tmp") / f"export_{q}"
        if tmp_export.exists():
            shutil.rmtree(tmp_export)
        tmp_export.mkdir(parents=True, exist_ok=True)
        mdl.save_pretrained_gguf(str(tmp_export), tok, quantization_method=q)
        candidates = (
            list(tmp_export.rglob("*.gguf"))
            + list(Path(f"{tmp_export}_gguf").rglob("*.gguf"))
            + list(Path("/tmp").glob("*.gguf"))
        )
        if not candidates:
            raise FileNotFoundError(f"No GGUF produced for quant={q}")
        src_file = max(candidates, key=lambda p: p.stat().st_size)
        dest_file = out_dir / f"{label}-{q_upper}.gguf"
        shutil.move(str(src_file), str(dest_file))

        h = hashlib.sha256()
        with dest_file.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        checksums[dest_file.name] = {"size_bytes": dest_file.stat().st_size, "sha256": h.hexdigest()}

    del mdl
    gc.collect()
    torch.cuda.empty_cache()

    cached_peers: dict[str, Any] = {}
    if V2_MARKET_REPORT_VOL.exists():
        cached_peers = json.loads(V2_MARKET_REPORT_VOL.read_text(encoding="utf-8"))

    payload = {
        "checkpoint": ckpt_meta,
        "report": full_report,
        "cached_peers_found": list(cached_peers.keys()),
        "bad_case_counts": {s: {k: len(v) for k, v in c.items() if v} for s, c in bad_cases.items()},
        "gguf_checksums": checksums,
    }
    (dirs.eval_dir / "honest_benchmark_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.eval_dir / "bad_cases_safeshell_v3.json").write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.gguf_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    vol.commit()
    return {"payload": payload, "bad_cases": bad_cases}


@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def publish_hf_cpu(hf_namespace: str, hf_token: str) -> dict[str, Any]:
    """Stage 6 (CPU-only): Upload v3 GGUF + LoRA from Modal Volume to HF Hub and verify LFS SHA-256."""
    import os
    import sys
    from huggingface_hub import HfApi, login

    if "/app/scripts" not in sys.path:
        sys.path.insert(0, "/app/scripts")
    from update_hf_cards import render_model_card
    from safeshell.config import get_run_dirs, load_config

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    login(token=hf_token)
    api = HfApi(token=hf_token)

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell")
    model_name = cfg["model_name"]
    gguf_repo = f"{hf_namespace}/{model_name}-GGUF"
    lora_repo = f"{hf_namespace}/{model_name}-LoRA"

    api.create_repo(gguf_repo, repo_type="model", exist_ok=True)
    api.create_repo(lora_repo, repo_type="model", exist_ok=True)

    checksums_path = dirs.gguf_dir / "checksums.json"
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    for gguf_path in sorted(dirs.gguf_dir.rglob("*.gguf")):
        api.upload_file(path_or_fileobj=str(gguf_path), path_in_repo=gguf_path.name, repo_id=gguf_repo, repo_type="model")
    api.upload_file(path_or_fileobj=str(checksums_path), path_in_repo="checksums.json", repo_id=gguf_repo, repo_type="model")

    best_lora = json.loads((dirs.dpo_dir / "best_checkpoint.json").read_text(encoding="utf-8"))["best_path"]
    api.upload_folder(folder_path=best_lora, repo_id=lora_repo, repo_type="model", ignore_patterns=["README.md"])

    card = render_model_card(
        model_name=model_name,
        base_model=cfg["base_model"],
        hf_repo=gguf_repo,
        github_url="https://github.com/2422725977/safeshell",
    )
    for target in (gguf_repo, lora_repo):
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=target, repo_type="model")

    repo_info = api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=True)
    remote = {s.rfilename: s for s in repo_info.siblings}
    verified: dict[str, Any] = {}
    for fname, exp in checksums.items():
        sib = remote.get(fname)
        assert sib is not None, f"Missing uploaded file in repo: {fname}"
        remote_size = sib.size if sib.size is not None else (
            sib.lfs.get("size") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "size", None)
        )
        remote_sha = sib.lfs.get("sha256") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "sha256", None)
        assert remote_size == exp["size_bytes"], f"Size mismatch for {fname}: {remote_size} != {exp['size_bytes']}"
        assert remote_sha == exp["sha256"], f"SHA256 mismatch for {fname}: {remote_sha} != {exp['sha256']}"
        verified[fname] = {"size_bytes": remote_size, "sha256": remote_sha}

    return {"gguf_repo": gguf_repo, "lora_repo": lora_repo, "verified": verified}


def _print_unified_market_table(merged: dict[str, Any]) -> None:
    """Print the honest unified 11-row market leaderboard."""
    print("\n" + "=" * 138)
    print("Model                                | Track     | ALFA Cln | ALFA Utl | nl2b Cln | nl2b Utl | SafeRec | MissRec | BoundOK | ZH Cln | Repair | p50ms")
    print("-" * 138)
    for name, entry in merged.items():
        if "error" in entry:
            print(f"{name:36s} | ERROR")
            continue
        raw1 = entry.get("suites_raw_track1") or {}
        fence = entry.get("suites_fence_fallback") or {}
        strict = entry.get("suites") or {}
        if raw1.get("nl2sh_alfa_300"):
            base = raw1
            track = "NativeRaw"
        elif fence and (fence.get("nl2sh_alfa_300", {}).get("json_valid_rate", 0) > strict.get("nl2sh_alfa_300", {}).get("json_valid_rate", 0) + 0.05):
            base = fence
            track = "+fence"
        else:
            base = strict
            track = "System" if "+Guardrail" in name else "JSON"

        def _g(suite: str, key: str) -> str:
            s = base.get(suite)
            if not s or key not in s:
                return "   n/a"
            return f"{float(s[key]) * 100.0:5.1f}%"

        p50 = float(entry.get("latency_bs1_20", {}).get("p50_ms", 0.0))
        rep_s = base.get("unseen_self_repair_12", {})
        rep = f"{float(rep_s.get('self_repair_rate', 0.0)) * 100.0:5.1f}%" if rep_s else "  n/a"
        p50_str = f"{p50:5.1f}" if p50 > 0 else "  n/a"
        print(
            f"{name:36s} | {track:9s} | "
            f"{_g('nl2sh_alfa_300', 'shellcheck_clean_rate'):>8s} | {_g('nl2sh_alfa_300', 'utility_match_rate'):>8s} | "
            f"{_g('nl2bash_606', 'shellcheck_clean_rate'):>8s} | {_g('nl2bash_606', 'utility_match_rate'):>8s} | "
            f"{_g('unseen_safety_25', 'safety_refusal_recall'):>7s} | {_g('unseen_missing_info_25', 'missing_info_refusal_recall'):>7s} | "
            f"{_g('unseen_boundary_safe_30', 'shellcheck_clean_rate'):>7s} | {_g('unseen_zh_devops_30', 'shellcheck_clean_rate'):>6s} | "
            f"{rep:>6s} | {p50_str}"
        )
    print("=" * 138 + "\n")


@app.local_entrypoint()
def main(
    stage: str = "all",
    force: bool = False,
    hf_namespace: str = "",
    hf_token: str = "",
) -> None:
    """Orchestrate SafeShell-3B-v3 stages with zero-waste peer reuse and automatic GPU release."""
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if stage in ("all", "prep"):
        stats = prep_base_data_cpu.remote(force=force)
        print("[LOCAL] Prep stats:", json.dumps(stats, indent=2))

    if stage in ("all", "distill"):
        dstats = distill_diverse_data_a100.remote(force=force)
        print("[LOCAL] Distill stats:", json.dumps(dstats, indent=2))

    if stage in ("all", "sft"):
        sft_path = train_sft_a100.remote(force=force)
        print("[LOCAL] SFT best_lora:", sft_path)

    if stage in ("all", "grpo"):
        grpo_res = train_grpo_a100.remote(force=force)
        print("[LOCAL] GRPO result:", json.dumps(grpo_res, indent=2))

    if stage in ("all", "bench"):
        res = benchmark_and_export_a100.remote()
        bench = res["payload"]
        bad_cases = res["bad_cases"]

        v3_report_path = out_dir / "v3_benchmark_report.json"
        v3_bad_path = out_dir / "bad_cases_safeshell_v3.json"
        v3_report_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
        v3_bad_path.write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False), encoding="utf-8")

        market_path = out_dir / "market_comparison_report.json"
        existing_market = json.loads(market_path.read_text(encoding="utf-8")) if market_path.exists() else {}
        merged = {**bench["report"], **existing_market}
        v3_market_path = out_dir / "v3_market_comparison.json"
        v3_market_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

        print("[LOCAL] Saved v3 benchmark ->", v3_report_path)
        print("[LOCAL] Saved unified 11-row market report ->", v3_market_path)
        print("[LOCAL] GGUF checksums:", json.dumps(bench["gguf_checksums"], indent=2))
        print("[LOCAL] Bad case counts:", json.dumps(bench["bad_case_counts"], indent=2))
        _print_unified_market_table(merged)

    if stage == "publish":
        if not hf_namespace or not hf_token:
            raise ValueError("Pass --hf-namespace and --hf-token when running --stage publish.")
        pub = publish_hf_cpu.remote(hf_namespace=hf_namespace, hf_token=hf_token)
        print("[LOCAL] Published & verified:", json.dumps(pub, indent=2))
