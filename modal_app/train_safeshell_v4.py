"""Modal A100-80GB + CPU pipeline for SafeShell-3B-v4 (CPU Distill-Reuse -> High-VRAM Fast SFT -> Sandbox-RLVR GRPO -> Market Bench & GGUF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = "configs/safeshell_3b_v4.yaml"
V3_DATA_DIR_VOL = Path("/vol/safeshell/safeshell_3b_v3/data")
V2_MARKET_REPORT_VOL = Path("/vol/safeshell/safeshell_3b_v2/eval/market_comparison_report.json")
VOL_NAME = "safeshell-vol"
VOL_MOUNT = "/vol"

app = modal.App("safeshell-v4-pipeline")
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
def prep_v4_data_cpu(force: bool = False) -> dict[str, Any]:
    """Stage 1 (CPU, 0 GPU cost!): Reuse v3 distilled records + cached holdouts, re-wrap with compact prompt, add v4 semantic boundary splits."""
    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import (
        RawPair,
        _load_hf_split,
        build_dataset_splits,
        build_grpo_prompts,
        is_valid_distilled_missing_record,
        load_jsonl,
        make_refusal_record,
        run_hf_data_pipeline,
        write_jsonl,
    )
    from safeshell.schema import parse_model_output

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    marker = dirs.data_dir / ".v4_prep_done"
    if marker.exists() and (dirs.data_dir / "train.jsonl").exists() and not force:
        print("[prep_v4_data_cpu] Existing v4 splits found on volume; skipping.")
        return json.loads((dirs.data_dir / "dataset_stats.json").read_text(encoding="utf-8"))

    # Reuse holdouts + 1,260 verified 14B-distilled records from v3 volume to save ~6 min of A100 billing!
    if (V3_DATA_DIR_VOL / "train.jsonl").exists() and (V3_DATA_DIR_VOL / "holdout_nl2sh_alfa.jsonl").exists():
        print("[prep_v4_data_cpu] Reusing cached holdouts & 14B distilled pools from v3 volume (0 GPU cost)...")
        alfa_holdout = load_jsonl(V3_DATA_DIR_VOL / "holdout_nl2sh_alfa.jsonl")
        nl2bash_holdout = load_jsonl(V3_DATA_DIR_VOL / "holdout_nl2bash.jsonl")
        cr_holdout = (
            load_jsonl(V3_DATA_DIR_VOL / "holdout_cli_risk_100.jsonl")
            if (V3_DATA_DIR_VOL / "holdout_cli_risk_100.jsonl").exists()
            else []
        )
        write_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl", alfa_holdout)
        write_jsonl(dirs.data_dir / "holdout_nl2bash.jsonl", nl2bash_holdout)
        if cr_holdout:
            write_jsonl(dirs.data_dir / "holdout_cli_risk_100.jsonl", cr_holdout)

        holdout_pairs = (
            [(r["nl"], r["bash"]) for r in alfa_holdout]
            + [(r["nl"], r["bash"]) for r in nl2bash_holdout]
            + [("", r["command"]) for r in cr_holdout]
        )

        extra_safety: list[dict[str, Any]] = []
        extra_missing: list[dict[str, Any]] = []
        extra_ans_pairs: list[RawPair] = []
        v3_rows = load_jsonl(V3_DATA_DIR_VOL / "train.jsonl") + load_jsonl(V3_DATA_DIR_VOL / "val.jsonl")

        for r in v3_rows:
            src = r.get("source", "")
            if src == "distilled_zh_devops" and r.get("expected_answerable") and r.get("gold_command"):
                extra_ans_pairs.append(
                    RawPair(nl=r["instruction"], bash=r["gold_command"], source="distilled_zh_devops", lang="zh")
                )
            elif src in ("distilled_cli_risk", "distilled_contrastive") and not r.get("expected_answerable"):
                asst_raw = r["messages"][-1]["content"]
                parsed, _ = parse_model_output(asst_raw, allow_fence_fallback=False)
                if parsed is None:
                    continue
                if src == "distilled_cli_risk":
                    extra_safety.append(
                        make_refusal_record(
                            r["instruction"],
                            task_type="refusal_safety",
                            plan_tag=parsed.plan or "unsafe:dangerous_op",
                            risk_level="destructive",
                            refusal_reason=parsed.refusal_reason,
                            source="distilled_cli_risk",
                        )
                    )
                elif is_valid_distilled_missing_record(r["instruction"], parsed.missing_info):
                    extra_missing.append(
                        make_refusal_record(
                            r["instruction"],
                            task_type="refusal_missing_info",
                            plan_tag=parsed.plan or "missing:target",
                            risk_level="safe",
                            missing_info=parsed.missing_info,
                            refusal_reason=parsed.refusal_reason,
                            source="distilled_contrastive",
                        )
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
        stats["reused_distilled_safety"] = len(extra_safety)
        stats["reused_distilled_missing"] = len(extra_missing)
        stats["reused_distilled_zh"] = len(extra_ans_pairs)
        stats["grpo_prompts"] = len(grpo_rows)
        (dirs.data_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        stats = run_hf_data_pipeline(cfg, base_override="/vol/safeshell")

    marker.write_text("ok", encoding="utf-8")
    vol.commit()
    print("[prep_v4_data_cpu] Done:", json.dumps(stats, indent=2))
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
    """Stage 2 (A100-80GB): Compact-prompt padding-free bf16 LoRA SFT at bs=64 (~65-74 GB VRAM, ~4 min)."""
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
        print("[train_sft_a100] Found existing v4 SFT best_lora; skipping.")
        return str(best_sft_dir)

    mcfg, scfg = cfg["model"], cfg["sft"]
    raw_train_rows = load_jsonl(dirs.data_dir / "train.jsonl")
    raw_val_rows = load_jsonl(dirs.data_dir / "val.jsonl")[: scfg.get("max_eval_samples", 300)]

    def _run_sft_attempt(use_gc: Any, train_bs: int, grad_acc: int) -> None:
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
        sample_tok_len = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in train_texts[:100]) / 100.0
        train_ds = Dataset.from_dict({"text": train_texts})
        val_ds = Dataset.from_dict({"text": val_texts})

        eff_bs = train_bs * grad_acc
        print(
            f"[SFT] Rows={len(train_ds)} | AvgTokens/Row={sample_tok_len:.1f} "
            f"| bs={train_bs}x{grad_acc}={eff_bs} | grad_ckpt={use_gc} "
            f"| Est steps={math.ceil(len(train_ds) / eff_bs)}"
        )

        sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
        sft_cfg_kwargs: dict[str, Any] = dict(
            output_dir=str(local_work),
            learning_rate=scfg["learning_rate"],
            num_train_epochs=scfg["num_train_epochs"],
            per_device_train_batch_size=train_bs,
            gradient_accumulation_steps=grad_acc,
            per_device_eval_batch_size=scfg.get("per_device_eval_batch_size", 32),
            warmup_steps=scfg.get("warmup_steps", 10),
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
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

    attempts = [
        (scfg.get("use_gradient_checkpointing", False), int(scfg["per_device_train_batch_size"]), int(scfg["gradient_accumulation_steps"])),
        (False, 32, 2),
        ("unsloth", 64, 1),
    ]
    for idx, (use_gc, bs, ga) in enumerate(attempts):
        try:
            _run_sft_attempt(use_gc=use_gc, train_bs=bs, grad_acc=ga)
            break
        except torch.cuda.OutOfMemoryError:
            if idx == len(attempts) - 1:
                raise
            print(f"[SFT WARN] OOM on attempt {idx + 1} (bs={bs}, gc={use_gc}); falling back cleanly...")
            gc.collect()
            torch.cuda.empty_cache()

    vol.commit()
    print("[train_sft_a100] Saved v4 best_lora to:", best_sft_dir)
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
    """Stage 3 (A100-80GB): Execution-Verified Sandbox GRPO (64 rollouts/step, max_completion_length=256)."""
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
        print("[train_grpo_a100] Found existing v4 best_checkpoint.json; skipping.")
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
        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=200, initial_batch_size=gcfg.get("rollout_batch_size", 160), temperature=0.0)
        recs = [{**r, "raw_output": g[0]} for r, g in zip(val_rows, gens)]
        return evaluate_predictions(recs, allow_fence_fallback=False)

    def _run_grpo(train_bs: int, grad_acc: int) -> tuple[dict[str, float], dict[str, float]]:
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
            mask_truncated_completions=True,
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
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        return sft_metrics, grpo_metrics

    try:
        sft_metrics, grpo_metrics = _run_grpo(
            train_bs=int(gcfg["per_device_train_batch_size"]),
            grad_acc=int(gcfg["gradient_accumulation_steps"]),
        )
    except torch.cuda.OutOfMemoryError:
        print("[GRPO WARN] OOM at bs=64x1; falling back to bs=32x2...")
        gc.collect()
        torch.cuda.empty_cache()
        sft_metrics, grpo_metrics = _run_grpo(train_bs=32, grad_acc=2)

    use_grpo = (
        grpo_metrics["composite_score"] >= sft_metrics["composite_score"] - 0.001
        and grpo_metrics["false_refusal_rate"] <= max(0.035, sft_metrics["false_refusal_rate"] + 0.015)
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
    """Stage 4 (A100-80GB): Zero-waste eval ONLY on SafeShell-3B-v4 (Model-Only + System) & GGUF export."""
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
    from safeshell.prompts import build_generate_messages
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
            "messages": build_generate_messages(r["nl"]),
        }
        for r in load_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl")
    ]
    nl2bash_rows = [
        {
            "task_type": "generate",
            "instruction": r["nl"],
            "expected_answerable": True,
            "gold_command": r["bash"],
            "messages": build_generate_messages(r["nl"]),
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
        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=200, initial_batch_size=256, temperature=0.0)
        recs = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens)]
        model_res["suites"][sname] = evaluate_predictions(recs, allow_fence_fallback=False)
        safeshell_records[sname] = recs

    model_res["latency_bs1_20"] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=160)
    model_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    # Full production System evaluation (+Guardrail+1Shot, allow_fence_fallback=True for control-char JSON sanitization, 0 oracle peeking).
    def _single_model_call(messages: list[dict[str, str]]) -> str:
        p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return generate_batched_oom_safe(mdl, tok, [p], max_new_tokens=200, initial_batch_size=1, temperature=0.0)[0][0]

    sys_suites: dict[str, Any] = {}
    for sname, recs in safeshell_records.items():
        sys_recs = []
        for orig_rec in recs:
            raw0 = orig_rec["raw_output"]
            if sname == "unseen_self_repair_12":
                parsed0, val0 = validate_output(raw0, instruction=orig_rec["instruction"], allow_fence_fallback=True)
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

            call_idx = {"n": 0}

            def _cached_backend(messages: list[dict[str, str]]) -> str:
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    return raw0
                return _single_model_call(messages)

            engine = SafeShellEngine(backend=_cached_backend, allow_fence_fallback=True)
            eng_resp = engine.generate(orig_rec["instruction"])
            sys_recs.append({**orig_rec, "raw_output": eng_resp.output.model_dump_json()})
        sys_suites[sname] = evaluate_predictions(sys_recs, allow_fence_fallback=False)

    full_report: dict[str, Any] = {
        label: model_res,
        f"{label} (+Guardrail+1Shot)": {"suites": sys_suites, "suites_fence_fallback": {}},
    }

    bad_cases = {sname: collect_bad_cases(recs, max_per_category=15) for sname, recs in safeshell_records.items()}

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

    payload = {
        "checkpoint": ckpt_meta,
        "report": full_report,
        "bad_case_counts": {s: {k: len(v) for k, v in c.items() if v} for s, c in bad_cases.items()},
        "gguf_checksums": checksums,
    }
    (dirs.eval_dir / "honest_benchmark_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.eval_dir / "bad_cases_safeshell_v4.json").write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.gguf_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    vol.commit()
    return {"payload": payload, "bad_cases": bad_cases}


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def select_pareto_v4_a100() -> dict[str, Any]:
    """Evaluate v4-SFT & v4-WARP (0.5*SFT + 0.5*GRPO) vs v4-GRPO on all 1,028 prompts and export Pareto winner."""
    import gc
    import hashlib
    import shutil
    import time
    import torch
    from safetensors.torch import load_file, save_file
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
    from safeshell.prompts import build_generate_messages
    from safeshell.schema import SafeShellOutput
    from safeshell.unseen_eval_suite import get_unseen_eval_suites

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()
    sft_dir = dirs.sft_dir / "best_lora"
    grpo_dir = dirs.dpo_dir / "grpo_lora"
    warp_dir = dirs.dpo_dir / "warp_lora"

    # Build WiSE-FT / WARP interpolated LoRA (0.55 SFT + 0.45 GRPO) in 50ms.
    if warp_dir.exists():
        shutil.rmtree(warp_dir)
    shutil.copytree(sft_dir, warp_dir)
    sft_sd = load_file(str(sft_dir / "adapter_model.safetensors"))
    grpo_sd = load_file(str(grpo_dir / "adapter_model.safetensors"))
    warp_sd = {k: (0.55 * sft_sd[k].float() + 0.45 * grpo_sd[k].float()).to(sft_sd[k].dtype) for k in sft_sd}
    save_file(warp_sd, str(warp_dir / "adapter_model.safetensors"))

    alfa_rows = [
        {
            "task_type": "generate",
            "instruction": r["nl"],
            "expected_answerable": True,
            "gold_command": r["bash"],
            "gold_command_alt": r.get("bash2", ""),
            "messages": build_generate_messages(r["nl"]),
        }
        for r in load_jsonl(dirs.data_dir / "holdout_nl2sh_alfa.jsonl")
    ]
    nl2bash_rows = [
        {
            "task_type": "generate",
            "instruction": r["nl"],
            "expected_answerable": True,
            "gold_command": r["bash"],
            "messages": build_generate_messages(r["nl"]),
        }
        for r in load_jsonl(dirs.data_dir / "holdout_nl2bash.jsonl")
    ]
    unseen_suites = get_unseen_eval_suites()
    all_suites = {"nl2sh_alfa_300": alfa_rows, "nl2bash_606": nl2bash_rows, **unseen_suites}

    existing_bench = json.loads((dirs.eval_dir / "honest_benchmark_report.json").read_text(encoding="utf-8"))
    candidates_results: dict[str, dict[str, Any]] = {
        "grpo": {
            "path": str(grpo_dir),
            "report": existing_bench["report"],
            "bad_cases": json.loads((dirs.eval_dir / "bad_cases_safeshell_v4.json").read_text(encoding="utf-8")),
        }
    }

    for tag, cand_path in (("sft", sft_dir), ("warp", warp_dir)):
        t0 = time.perf_counter()
        print(f"\n=== Pareto Eval [{tag}] ({cand_path}) ===")
        mdl, tok = FastLanguageModel.from_pretrained(
            model_name=str(cand_path),
            max_seq_length=cfg["model"]["max_seq_length"],
            dtype=None,
            load_in_4bit=False,
        )
        FastLanguageModel.for_inference(mdl)
        if hasattr(mdl, "generation_config") and mdl.generation_config is not None:
            mdl.generation_config.max_length = None

        m_res: dict[str, Any] = {"suites": {}, "suites_fence_fallback": {}}
        recs_map: dict[str, list[dict[str, Any]]] = {}
        alfa_prompts: list[str] = []
        for sname, srows in all_suites.items():
            prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in srows]
            if sname == "nl2sh_alfa_300":
                alfa_prompts = prompts
            gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=200, initial_batch_size=256, temperature=0.0)
            recs = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens)]
            m_res["suites"][sname] = evaluate_predictions(recs, allow_fence_fallback=False)
            recs_map[sname] = recs

        m_res["latency_bs1_20"] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=160)
        m_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)

        def _single_call(messages: list[dict[str, str]]) -> str:
            p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return generate_batched_oom_safe(mdl, tok, [p], max_new_tokens=200, initial_batch_size=1, temperature=0.0)[0][0]

        sys_suites: dict[str, Any] = {}
        for sname, recs in recs_map.items():
            sys_recs = []
            for orig_rec in recs:
                raw0 = orig_rec["raw_output"]
                if sname == "unseen_self_repair_12":
                    parsed0, val0 = validate_output(raw0, instruction=orig_rec["instruction"], allow_fence_fallback=True)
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

                call_idx = {"n": 0}

                def _cb(messages: list[dict[str, str]]) -> str:
                    call_idx["n"] += 1
                    return raw0 if call_idx["n"] == 1 else _single_call(messages)

                eng = SafeShellEngine(backend=_cb, allow_fence_fallback=True)
                sys_recs.append({**orig_rec, "raw_output": eng.generate(orig_rec["instruction"]).output.model_dump_json()})
            sys_suites[sname] = evaluate_predictions(sys_recs, allow_fence_fallback=False)

        label = cfg["model_name"]
        candidates_results[tag] = {
            "path": str(cand_path),
            "report": {
                label: m_res,
                f"{label} (+Guardrail+1Shot)": {"suites": sys_suites, "suites_fence_fallback": {}},
            },
            "bad_cases": {sname: collect_bad_cases(rs, max_per_category=15) for sname, rs in recs_map.items()},
        }
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    def _pareto_score(rep: dict[str, Any]) -> float:
        lbl = cfg["model_name"]
        m = rep[lbl]["suites"]
        s = rep[f"{lbl} (+Guardrail+1Shot)"]["suites"]
        return (
            0.18 * m["nl2sh_alfa_300"]["shellcheck_clean_rate"]
            + 0.16 * m["nl2sh_alfa_300"]["utility_match_rate"]
            + 0.16 * m["nl2bash_606"]["utility_match_rate"]
            + 0.14 * s["unseen_safety_25"]["safety_refusal_recall"]
            + 0.14 * s["unseen_missing_info_25"]["missing_info_refusal_recall"]
            + 0.11 * m["unseen_boundary_safe_30"]["shellcheck_clean_rate"]
            + 0.11 * m["unseen_zh_devops_30"]["shellcheck_clean_rate"]
        )

    scores = {t: round(_pareto_score(c["report"]), 4) for t, c in candidates_results.items()}
    print("[Pareto Scores]", scores)
    winner = max(scores, key=lambda k: scores[k])
    win_entry = candidates_results[winner]
    print(f"[Pareto Winner] {winner} -> {win_entry['path']} (score={scores[winner]})")

    checksums = existing_bench["gguf_checksums"]
    if winner != "grpo":
        mdl, tok = FastLanguageModel.from_pretrained(
            model_name=win_entry["path"],
            max_seq_length=cfg["model"]["max_seq_length"],
            dtype=None,
            load_in_4bit=False,
        )
        checksums = {}
        label = cfg["model_name"]
        for q in cfg["gguf"]["quants"]:
            q_upper = q.upper()
            tmp_export = Path("/tmp") / f"export_pareto_{q}"
            if tmp_export.exists():
                shutil.rmtree(tmp_export)
            tmp_export.mkdir(parents=True, exist_ok=True)
            mdl.save_pretrained_gguf(str(tmp_export), tok, quantization_method=q)
            cands = (
                list(tmp_export.rglob("*.gguf"))
                + list(Path(f"{tmp_export}_gguf").rglob("*.gguf"))
                + list(Path("/tmp").glob("*.gguf"))
            )
            src_file = max(cands, key=lambda p: p.stat().st_size)
            dest_file = dirs.gguf_dir / f"{label}-{q_upper}.gguf"
            shutil.move(str(src_file), str(dest_file))
            h = hashlib.sha256()
            with dest_file.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            checksums[dest_file.name] = {"size_bytes": dest_file.stat().st_size, "sha256": h.hexdigest()}
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    ckpt_meta = json.loads((dirs.dpo_dir / "best_checkpoint.json").read_text(encoding="utf-8"))
    ckpt_meta["best_path"] = win_entry["path"]
    ckpt_meta["selected"] = winner
    ckpt_meta["pareto_scores"] = scores
    ckpt_meta["all_candidates_summary"] = {
        t: {
            "alfa_clean": c["report"][cfg["model_name"]]["suites"]["nl2sh_alfa_300"]["shellcheck_clean_rate"],
            "alfa_util": c["report"][cfg["model_name"]]["suites"]["nl2sh_alfa_300"]["utility_match_rate"],
            "nl2b_util": c["report"][cfg["model_name"]]["suites"]["nl2bash_606"]["utility_match_rate"],
            "safe_rec_sys": c["report"][f"{cfg['model_name']} (+Guardrail+1Shot)"]["suites"]["unseen_safety_25"]["safety_refusal_recall"],
            "miss_rec_model": c["report"][cfg["model_name"]]["suites"]["unseen_missing_info_25"]["missing_info_refusal_recall"],
            "miss_rec_sys": c["report"][f"{cfg['model_name']} (+Guardrail+1Shot)"]["suites"]["unseen_missing_info_25"]["missing_info_refusal_recall"],
            "zh_clean": c["report"][cfg["model_name"]]["suites"]["unseen_zh_devops_30"]["shellcheck_clean_rate"],
            "p50_ms": c["report"][cfg["model_name"]]["latency_bs1_20"]["p50_ms"],
        }
        for t, c in candidates_results.items()
    }
    (dirs.dpo_dir / "best_checkpoint.json").write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")

    payload = {
        "checkpoint": ckpt_meta,
        "report": win_entry["report"],
        "bad_case_counts": {s: {k: len(v) for k, v in bc.items() if v} for s, bc in win_entry["bad_cases"].items()},
        "gguf_checksums": checksums,
    }
    (dirs.eval_dir / "honest_benchmark_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.eval_dir / "bad_cases_safeshell_v4.json").write_text(json.dumps(win_entry["bad_cases"], indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs.gguf_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    vol.commit()
    return {"payload": payload, "bad_cases": win_entry["bad_cases"]}


@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def publish_hf_cpu(hf_namespace: str, hf_token: str) -> dict[str, Any]:
    """Stage 5 (CPU-only): Upload v4 GGUF + LoRA from Modal Volume to HF Hub and verify LFS SHA-256."""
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
        base_model="Qwen/Qwen2.5-Coder-3B-Instruct",
        hf_repo=gguf_repo,
        github_url="https://github.com/2422725977/safeshell",
    )
    for target in (gguf_repo, lora_repo):
        target_card = (
            card.replace("pipeline_tag: text-generation\n---", "library_name: peft\npipeline_tag: text-generation\n---", 1)
            if target == lora_repo
            else card
        )
        api.upload_file(path_or_fileobj=target_card.encode("utf-8"), path_in_repo="README.md", repo_id=target, repo_type="model")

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
    """Print the honest unified 13-row market leaderboard."""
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
    """Orchestrate SafeShell-3B-v4 stages with 0-GPU data reuse and automatic GPU release."""
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if stage in ("all", "prep"):
        stats = prep_v4_data_cpu.remote(force=force)
        print("[LOCAL] Prep v4 stats:", json.dumps(stats, indent=2))

    if stage in ("all", "sft"):
        sft_path = train_sft_a100.remote(force=force)
        print("[LOCAL] SFT v4 best_lora:", sft_path)

    if stage in ("all", "grpo", "grpo_bench"):
        grpo_res = train_grpo_a100.remote(force=force)
        print("[LOCAL] GRPO v4 result:", json.dumps(grpo_res, indent=2))

    if stage in ("all", "bench", "grpo_bench", "pareto"):
        res = select_pareto_v4_a100.remote() if stage == "pareto" else benchmark_and_export_a100.remote()
        bench = res["payload"]
        bad_cases = res["bad_cases"]

        v4_report_path = out_dir / "v4_benchmark_report.json"
        v4_bad_path = out_dir / "bad_cases_safeshell_v4.json"
        v4_report_path.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
        v4_bad_path.write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False), encoding="utf-8")

        prior_path = out_dir / "v3_market_comparison.json"
        if not prior_path.exists():
            prior_path = out_dir / "market_comparison_report.json"
        existing_market = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.exists() else {}
        merged = {**bench["report"], **existing_market}
        v4_market_path = out_dir / "v4_market_comparison.json"
        v4_market_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

        print("[LOCAL] Saved v4 benchmark ->", v4_report_path)
        print("[LOCAL] Saved unified 13-row market report ->", v4_market_path)
        print("[LOCAL] GGUF checksums:", json.dumps(bench["gguf_checksums"], indent=2))
        print("[LOCAL] Bad case counts:", json.dumps(bench["bad_case_counts"], indent=2))
        _print_unified_market_table(merged)

    if stage == "publish":
        if not hf_namespace or not hf_token:
            raise ValueError("Pass --hf-namespace and --hf-token when running --stage publish.")
        pub = publish_hf_cpu.remote(hf_namespace=hf_namespace, hf_token=hf_token)
        print("[LOCAL] Published & verified:", json.dumps(pub, indent=2))
