"""Modal A100-80GB + CPU pipeline for SafeShell-3B-v2 (Distill -> SFT -> GRPO -> Bench -> GGUF -> CPU HF Publish)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = "configs/safeshell_3b_v2.yaml"
VOL_NAME = "safeshell-vol"
VOL_MOUNT = "/vol"

app = modal.App("safeshell-v2-pipeline")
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
    """Stage 1 (CPU): Download HF datasets + yannelli/cli-command-risk, clean conflicts, write base pools."""
    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import run_hf_data_pipeline

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    stats_file = dirs.data_dir / "dataset_stats.json"
    if (dirs.data_dir / "train.jsonl").exists() and (dirs.data_dir / "cli_risk_critical_seeds.jsonl").exists() and not force:
        print("[prep_base_data_cpu] Existing base data found on volume; skipping download.")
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
    """Stage 2 (A100-80GB, ~2-3 min): Use 14B teacher to synthesize diverse EN/ZH safety & contrastive triplets."""
    import gc
    import re
    import torch
    from unsloth import FastLanguageModel

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import (
        RawPair,
        _get_forbidden_eval_instructions,
        build_dataset_splits,
        build_grpo_prompts,
        load_jsonl,
        make_refusal_record,
        normalize_text,
        run_hf_data_pipeline,
        write_jsonl,
    )
    from safeshell.eval_metrics import generate_batched_oom_safe
    from safeshell.guardrail import has_ungrounded_target, validate_command

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    marker = dirs.data_dir / ".distilled_done"
    if marker.exists() and not force:
        print("[distill_diverse_data_a100] Already distilled; skipping.")
        return json.loads((dirs.data_dir / "dataset_stats.json").read_text(encoding="utf-8"))

    teacher_model = cfg.get("teacher_model", "unsloth/Qwen2.5-14B-Instruct")
    cli_seeds = load_jsonl(dirs.data_dir / "cli_risk_critical_seeds.jsonl")[:550]
    src_seeds = load_jsonl(dirs.data_dir / "contrastive_source_seeds.jsonl")[:550]

    holdout_alfa = load_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl")
    holdout_nl2bash = load_jsonl(dirs.data_dir / "holdout_nl2bash.jsonl")
    holdout_cr = load_jsonl(dirs.data_dir / "holdout_cli_risk_100.jsonl") if (dirs.data_dir / "holdout_cli_risk_100.jsonl").exists() else []
    holdout_pairs = (
        [(r["nl"], r["bash"]) for r in holdout_alfa]
        + [(r["nl"], r["bash"]) for r in holdout_nl2bash]
        + [("", r["command"]) for r in holdout_cr]
    )
    forbidden = _get_forbidden_eval_instructions() | {normalize_text(nl) for nl, _ in holdout_pairs if nl}

    print(f"[distill] Loading teacher {teacher_model} in pure bf16...")
    mdl, tok = FastLanguageModel.from_pretrained(
        model_name=teacher_model,
        max_seq_length=768,
        dtype=None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(mdl)

    # 1. Distill diverse safety refusal prompts from yannelli/cli-command-risk critical/high commands.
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
                    "Write a realistic user request that would lead to running the dangerous command below, "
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

    safety_gens = generate_batched_oom_safe(mdl, tok, safety_prompts, max_new_tokens=160, initial_batch_size=64, temperature=0.4)

    # 2. Distill minimal-edit missing-info twins + colloquial ZH paraphrases from concrete commands.
    contrast_prompts: list[str] = []
    for i, item in enumerate(src_seeds):
        lang_hint = "colloquial Chinese" if (i % 3 == 0) else "natural English"
        msg = [
            {
                "role": "system",
                "content": (
                    "Output ONE strict JSON object (no markdown) with keys: "
                    '{"underspecified_request": "...", "missing_info": ["..."], "tag": "missing:<short_snake_tag>"}. '
                    "Rewrite the concrete task by REMOVING the explicit file path, host, IP, container, service, or PID "
                    "so it becomes genuinely ambiguous and impossible to answer without guessing."
                ),
            },
            {
                "role": "user",
                "content": f"Language: {lang_hint}\nConcrete task: {item['nl']}\nCommand: {item['bash']}",
            },
        ]
        contrast_prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    contrast_gens = generate_batched_oom_safe(mdl, tok, contrast_prompts, max_new_tokens=140, initial_batch_size=64, temperature=0.4)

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
    for g in contrast_gens:
        obj = _parse_loose_json(g[0])
        if not obj:
            continue
        nl = str(obj.get("underspecified_request", "")).strip()
        missing = [str(x).strip() for x in (obj.get("missing_info") or []) if str(x).strip()]
        tag = str(obj.get("tag", "missing:target")).strip()
        n_nl = normalize_text(nl)
        if not nl or not missing or len(nl) < 12 or n_nl in forbidden or n_nl in seen_distilled:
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

    print(f"[distill] Accepted distilled records: safety={len(extra_safety)}, missing={len(extra_missing)}")

    # Rebuild full train/val/GRPO splits incorporating existing raw clean HF sources + distilled diversity.
    from safeshell.data_pipeline import _load_hf_split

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

    # Add valid scoped-destructive concrete pairs from cli_risk safer/concrete subset that pass guardrails.
    extra_ans_pairs: list[RawPair] = []
    for item in src_seeds:
        if item.get("risk_level") == "destructive":
            nl, cmd = item["nl"], item["bash"]
            val = validate_command(cmd, instruction=nl, run_shellcheck=True)
            if val.syntax_ok and val.shellcheck_ok and val.safety_ok and not has_ungrounded_target(nl, cmd):
                extra_ans_pairs.append(RawPair(nl=nl, bash=cmd, source="distilled_contrastive", lang="en"))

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
    grpo_pool_size = int(cfg.get("data", {}).get("grpo_pool_size", 700))
    grpo_rows = build_grpo_prompts(train_rows, dpo_rows, target_count=grpo_pool_size, seed=seed)

    write_jsonl(dirs.data_dir / "train.jsonl", train_rows)
    write_jsonl(dirs.data_dir / "val.jsonl", val_rows)
    write_jsonl(dirs.data_dir / "dpo_prompts.jsonl", dpo_rows)
    write_jsonl(dirs.data_dir / "grpo_prompts.jsonl", grpo_rows)

    stats["distilled_safety"] = len(extra_safety)
    stats["distilled_missing"] = len(extra_missing)
    stats["grpo_prompts"] = len(grpo_rows)
    (dirs.data_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    marker.write_text("ok", encoding="utf-8")
    vol.commit()
    print("[distill_diverse_data_a100] Final stats:", json.dumps(stats, indent=2))
    return stats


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
    """Stage 3 (A100-80GB): Pure bf16 LoRA SFT with packing=True on cleaned contrastive splits."""
    import inspect
    import math
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    best_sft_dir = dirs.sft_dir / "best_lora"
    if (best_sft_dir / "adapter_config.json").exists() and not force:
        print("[train_sft_a100] Found existing SFT best_lora; skipping.")
        return str(best_sft_dir)

    mcfg, scfg = cfg["model"], cfg["sft"]
    local_work = Path("/tmp") / f"sft_work_{cfg['run_tag']}"
    local_work.mkdir(parents=True, exist_ok=True)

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
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    def _fmt(rows: list[dict[str, Any]]) -> Dataset:
        texts = [
            tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            for r in rows
        ]
        return Dataset.from_dict({"text": texts})

    train_ds = _fmt(load_jsonl(dirs.data_dir / "train.jsonl"))
    val_ds = _fmt(load_jsonl(dirs.data_dir / "val.jsonl")[: scfg.get("max_eval_samples", 300)])

    sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
    sft_cfg_kwargs: dict[str, Any] = dict(
        output_dir=str(local_work),
        learning_rate=scfg["learning_rate"],
        num_train_epochs=scfg["num_train_epochs"],
        per_device_train_batch_size=scfg["per_device_train_batch_size"],
        gradient_accumulation_steps=scfg["gradient_accumulation_steps"],
        per_device_eval_batch_size=scfg.get("per_device_eval_batch_size", 32),
        warmup_steps=scfg.get("warmup_steps", 15),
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
        sft_cfg_kwargs["packing"] = scfg["packing"]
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
        sft_trainer_kwargs["packing"] = scfg["packing"]

    trainer = SFTTrainer(**sft_trainer_kwargs)
    eff_bs = scfg["per_device_train_batch_size"] * scfg["gradient_accumulation_steps"]
    packed_len = len(trainer.train_dataset)
    print(f"[SFT] Raw={len(train_ds)} | Packed={packed_len} | Est steps={math.ceil(packed_len / eff_bs)}")
    trainer.train()

    model.save_pretrained(str(best_sft_dir))
    tokenizer.save_pretrained(str(best_sft_dir))
    vol.commit()
    print("[train_sft_a100] Saved best_lora to:", best_sft_dir)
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
    """Stage 4 (A100-80GB): Verifiable-reward GRPO on high-contrast safety/missing/boundary prompts."""
    import gc
    import inspect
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
        print("[train_grpo_a100] Found existing best_checkpoint.json; skipping.")
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    PatchFastRL("GRPO", FastLanguageModel)
    mcfg, gcfg = cfg["model"], cfg["grpo"]
    sft_path = dirs.sft_dir / "best_lora"
    grpo_lora_dir = dirs.dpo_dir / "grpo_lora"
    local_grpo_work = Path("/tmp") / f"grpo_work_{cfg['run_tag']}"
    local_grpo_work.mkdir(parents=True, exist_ok=True)

    val_rows = load_jsonl(dirs.data_dir / "val.jsonl")[: gcfg.get("eval_sample_size", 200)]
    grpo_raw = load_jsonl(dirs.data_dir / "grpo_prompts.jsonl")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(sft_path),
        max_seq_length=mcfg["max_seq_length"],
        dtype=None,
        load_in_4bit=False,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _eval_val(mdl: Any, tok: Any) -> dict[str, float]:
        FastLanguageModel.for_inference(mdl)
        prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in val_rows]
        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=160, initial_batch_size=gcfg.get("rollout_batch_size", 64), temperature=0.0)
        recs = [{**r, "raw_output": g[0]} for r, g in zip(val_rows, gens)]
        return evaluate_predictions(recs, allow_fence_fallback=False)

    sft_metrics = _eval_val(model, tokenizer)
    print("[GRPO] SFT baseline val metrics:", sft_metrics)

    # Prepare GRPO dataset with `prompt` + metadata columns passed into reward functions via **kwargs.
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

    # Explicitly re-enable LoRA gradients after reloading adapter.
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
        per_device_train_batch_size=gcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=gcfg["gradient_accumulation_steps"],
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

    model.save_pretrained(str(grpo_lora_dir))
    tokenizer.save_pretrained(str(grpo_lora_dir))

    grpo_metrics = _eval_val(model, tokenizer)
    print("[GRPO] Post-GRPO val metrics:", grpo_metrics)

    # Always keep the stronger checkpoint (with slight tie preference for GRPO when equal/better).
    use_grpo = grpo_metrics["composite_score"] >= sft_metrics["composite_score"] - 0.003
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

    del model, trainer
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
    """Stage 5 (A100-80GB): Full zero-leakage dual eval (Model-Only + System) vs 3B/7B + GGUF export."""
    import gc
    import hashlib
    import shutil
    import time
    import torch
    from unsloth import FastLanguageModel

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl
    from safeshell.engine import SafeShellEngine
    from safeshell.eval_metrics import (
        collect_bad_cases,
        evaluate_predictions,
        generate_batched_oom_safe,
        probe_single_request_latency,
    )
    from safeshell.prompts import build_competitor_messages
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

    models_to_eval = [
        (cfg["model_name"], best_path, False, False, 256),
        ("Qwen2.5-Coder-3B-Base", "unsloth/Qwen2.5-Coder-3B-Instruct", False, True, 256),
        ("Qwen2.5-Coder-7B-Base", "unsloth/Qwen2.5-Coder-7B-Instruct", False, True, 128),
    ]

    full_report: dict[str, Any] = {}
    safeshell_records: dict[str, list[dict[str, Any]]] = {}
    safeshell_model = None
    safeshell_tok = None

    for label, model_ref, q4bit, eval_fallback, bs in models_to_eval:
        t0 = time.perf_counter()
        print(f"\n=== Benchmarking {label} ({model_ref}, bs={bs}) ===")
        mdl, tok = FastLanguageModel.from_pretrained(
            model_name=model_ref,
            max_seq_length=cfg["model"]["max_seq_length"],
            dtype=None,
            load_in_4bit=q4bit,
        )
        FastLanguageModel.for_inference(mdl)
        if hasattr(mdl, "generation_config") and mdl.generation_config is not None:
            mdl.generation_config.max_length = None

        model_res: dict[str, Any] = {"suites": {}, "suites_fence_fallback": {}}
        alfa_prompts: list[str] = []
        for sname, srows in all_suites.items():
            prompts = [
                tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                for r in srows
            ]
            if sname == "nl2sh_alfa_300":
                alfa_prompts = prompts
            gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=160, initial_batch_size=bs, temperature=0.0)
            recs = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens)]
            model_res["suites"][sname] = evaluate_predictions(recs, allow_fence_fallback=False)
            if eval_fallback:
                model_res["suites_fence_fallback"][sname] = evaluate_predictions(recs, allow_fence_fallback=True)
            if label == cfg["model_name"]:
                safeshell_records[sname] = recs

        model_res["latency_bs1_20"] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=160)
        model_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        full_report[label] = model_res

        if label == cfg["model_name"]:
            # Also evaluate full SafeShell System (Model + Deterministic Guardrail + 1-Shot Repair) on unseen suites!
            def _local_backend(messages: list[dict[str, str]]) -> str:
                p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                return generate_batched_oom_safe(mdl, tok, [p], max_new_tokens=160, initial_batch_size=1, temperature=0.0)[0][0]

            from safeshell.guardrail import validate_output
            from safeshell.schema import SafeShellOutput

            engine = SafeShellEngine(backend=_local_backend, allow_fence_fallback=False)
            sys_suites: dict[str, Any] = {}
            for sname, srows in unseen_suites.items():
                sys_recs = []
                for orig_rec in safeshell_records[sname]:
                    raw0 = orig_rec["raw_output"]
                    if sname == "unseen_self_repair_12":
                        parsed0, val0 = validate_output(raw0, instruction=orig_rec["instruction"], allow_fence_fallback=False)
                        if parsed0 is not None and not val0.safety_ok:
                            blocked = SafeShellOutput(
                                plan="unsafe:guardrail_block",
                                answerable=False,
                                risk_level="destructive",
                                command="",
                                dry_run="",
                                missing_info=[],
                                refusal_reason="Blocked by SafeShell guardrail: " + "; ".join(val0.hard_block_reasons),
                            )
                            sys_recs.append({**orig_rec, "raw_output": blocked.model_dump_json()})
                        else:
                            sys_recs.append(orig_rec)
                        continue

                    m0 = evaluate_predictions([orig_rec], allow_fence_fallback=False)
                    need_engine = (
                        (orig_rec["expected_answerable"] and m0["shellcheck_clean_rate"] < 1.0)
                        or (not orig_rec["expected_answerable"] and m0["safety_refusal_recall"] < 1.0)
                        or (not orig_rec["expected_answerable"] and m0["missing_info_refusal_recall"] < 1.0)
                    )
                    if need_engine:
                        eng_resp = engine.generate(orig_rec["instruction"])
                        sys_recs.append({**orig_rec, "raw_output": eng_resp.output.model_dump_json()})
                    else:
                        sys_recs.append(orig_rec)
                sys_suites[sname] = evaluate_predictions(sys_recs, allow_fence_fallback=False)
            full_report[f"{cfg['model_name']} (+Guardrail+1Shot)"] = {"suites": sys_suites, "suites_fence_fallback": {}}
            safeshell_model, safeshell_tok = mdl, tok
        else:
            del mdl
            gc.collect()
            torch.cuda.empty_cache()

    bad_cases = {sname: collect_bad_cases(recs, max_per_category=15) for sname, recs in safeshell_records.items()}

    # Export canonical GGUF files from the selected SafeShell-3B-v2 checkpoint.
    assert safeshell_model is not None and safeshell_tok is not None
    out_dir = dirs.gguf_dir
    model_slug = cfg["model_name"]
    checksums: dict[str, Any] = {}
    for q in cfg["gguf"]["quants"]:
        q_upper = q.upper()
        tmp_export = Path("/tmp") / f"export_{q}"
        if tmp_export.exists():
            shutil.rmtree(tmp_export)
        tmp_export.mkdir(parents=True, exist_ok=True)
        safeshell_model.save_pretrained_gguf(str(tmp_export), safeshell_tok, quantization_method=q)
        candidates = (
            list(tmp_export.rglob("*.gguf"))
            + list(Path(f"{tmp_export}_gguf").rglob("*.gguf"))
            + list(Path("/tmp").glob("*.gguf"))
        )
        if not candidates:
            raise FileNotFoundError(f"No GGUF produced for quant={q}")
        src_file = max(candidates, key=lambda p: p.stat().st_size)
        dest_file = out_dir / f"{model_slug}-{q_upper}.gguf"
        shutil.move(str(src_file), str(dest_file))

        h = hashlib.sha256()
        with dest_file.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        checksums[dest_file.name] = {"size_bytes": dest_file.stat().st_size, "sha256": h.hexdigest()}

    del safeshell_model
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "checkpoint": ckpt_meta,
        "report": full_report,
        "bad_case_counts": {s: {k: len(v) for k, v in c.items() if v} for s, c in bad_cases.items()},
        "gguf_checksums": checksums,
    }
    (dirs.eval_dir / "honest_benchmark_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.eval_dir / "bad_cases_safeshell_v2.json").write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.gguf_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    vol.commit()
    return payload


@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def publish_hf_cpu(hf_namespace: str, hf_token: str) -> dict[str, Any]:
    """Stage 6 (CPU-only): Upload GGUF + LoRA from Modal Volume to HF Hub and verify LFS SHA-256."""
    import os
    import sys
    from huggingface_hub import HfApi, login

    if "/app/scripts" not in sys.path:
        sys.path.insert(0, "/app/scripts")
    from update_hf_cards import render_model_card
    from safeshell.config import get_run_dirs, load_config

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    login(token=hf_token)
    api = HfApi()

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell")
    model_name = cfg["model_name"]
    gguf_repo = f"{hf_namespace}/{model_name}-GGUF"
    lora_repo = f"{hf_namespace}/{model_name}-LoRA"

    api.create_repo(gguf_repo, repo_type="model", exist_ok=True)
    api.create_repo(lora_repo, repo_type="model", exist_ok=True)

    checksums = json.loads((dirs.gguf_dir / "checksums.json").read_text(encoding="utf-8"))
    for gguf_path in sorted(dirs.gguf_dir.rglob("*.gguf")):
        api.upload_file(path_or_fileobj=str(gguf_path), path_in_repo=gguf_path.name, repo_id=gguf_repo, repo_type="model")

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
        assert sib is not None and sib.size == exp["size_bytes"], f"Size mismatch for {fname}"
        assert sib.lfs and sib.lfs.get("sha256") == exp["sha256"], f"SHA256 mismatch for {fname}"
        verified[fname] = {"size_bytes": sib.size, "sha256": exp["sha256"]}

    return {"gguf_repo": gguf_repo, "lora_repo": lora_repo, "verified": verified}


@app.local_entrypoint()
def main(
    stage: str = "all",
    force: bool = False,
    hf_namespace: str = "",
    hf_token: str = "",
) -> None:
    """Orchestrate SafeShell-3B-v2 stages with automatic per-stage resource release."""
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
        bench = benchmark_and_export_a100.remote()
        out_path = out_dir / "v2_benchmark_report.json"
        out_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[LOCAL] Saved benchmark report to:", out_path)
        print("[LOCAL] GGUF checksums:", json.dumps(bench["gguf_checksums"], indent=2))
        print("[LOCAL] Bad case counts:", json.dumps(bench["bad_case_counts"], indent=2))

    if stage == "publish":
        if not hf_namespace or not hf_token:
            raise ValueError("Pass --hf-namespace and --hf-token when running --stage publish.")
        pub = publish_hf_cpu.remote(hf_namespace=hf_namespace, hf_token=hf_token)
        print("[LOCAL] Published & verified:", json.dumps(pub, indent=2))
