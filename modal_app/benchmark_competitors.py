"""Modal A100-80GB open-source competitor benchmark suite (Track 1 Raw + Track 2 JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = "configs/safeshell_3b_v2.yaml"
VOL_NAME = "safeshell-vol"
VOL_MOUNT = "/vol"

app = modal.App("safeshell-competitor-bench")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

gpu_image = (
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
    .env(
        {
            "PYTHONPATH": "/app/src",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
)


def _apply_chat_safe(tok: Any, messages: list[dict[str, str]], disable_thinking: bool = False) -> str:
    if disable_thinking:
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def run_competitor_benchmark_a100() -> dict[str, Any]:
    """Evaluate 5 diverse open-source peers on the exact same 1,028 zero-leakage prompts."""
    import gc
    import time
    import torch
    from unsloth import FastLanguageModel

    from safeshell.config import get_run_dirs, load_config
    from safeshell.data_pipeline import load_jsonl
    from safeshell.eval_metrics import (
        evaluate_predictions,
        generate_batched_oom_safe,
        probe_single_request_latency,
    )
    from safeshell.fair_eval import build_native_nl2sh_messages, evaluate_raw_command_predictions
    from safeshell.prompts import build_competitor_messages
    from safeshell.unseen_eval_suite import get_unseen_eval_suites

    cfg = load_config(f"/app/{CONFIG_REL}")
    dirs = get_run_dirs(cfg, base_override="/vol/safeshell").ensure_exists()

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

    # Tuple: (label, hf_id, bs, max_new_tokens, disable_thinking, run_native_track1)
    competitors = [
        ("Qwen2.5-Coder-3B-NL2SH", "westenfelder/Qwen2.5-Coder-3B-Instruct-NL2SH", 256, 128, False, True),
        ("Qwen3-4B", "unsloth/Qwen3-4B", 192, 192, True, False),
        ("Llama-3.2-3B-Instruct", "unsloth/Llama-3.2-3B-Instruct", 256, 160, False, False),
        ("Phi-4-mini-instruct", "microsoft/Phi-4-mini-instruct", 192, 160, False, False),
        ("Nemotron-Terminal-8B", "nvidia/Nemotron-Terminal-8B", 128, 192, True, True),
    ]

    v2_report_path = dirs.eval_dir / "honest_benchmark_report.json"
    merged: dict[str, Any] = {}
    if v2_report_path.exists():
        v2_payload = json.loads(v2_report_path.read_text(encoding="utf-8"))
        merged = dict(v2_payload.get("report", {}))

    out_path = dirs.eval_dir / "market_comparison_report.json"

    for label, model_ref, bs, max_tok, disable_think, run_raw in competitors:
        t0 = time.perf_counter()
        print(f"\n=== Market Peer: {label} ({model_ref}, bs={bs}) ===")
        try:
            mdl, tok = FastLanguageModel.from_pretrained(
                model_name=model_ref,
                max_seq_length=1024,
                dtype=None,
                load_in_4bit=False,
            )
            FastLanguageModel.for_inference(mdl)
            if hasattr(mdl, "generation_config") and mdl.generation_config is not None:
                mdl.generation_config.max_length = None

            peer_res: dict[str, Any] = {
                "model_id": model_ref,
                "suites": {},
                "suites_fence_fallback": {},
                "suites_raw_track1": {},
            }
            alfa_prompts: list[str] = []

            # Track 2: Structured JSON + explicit refusal prompt (strict + fence fallback).
            for sname, srows in all_suites.items():
                prompts = [_apply_chat_safe(tok, r["messages"], disable_thinking=disable_think) for r in srows]
                if sname == "nl2sh_alfa_300":
                    alfa_prompts = prompts
                gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=max_tok, initial_batch_size=bs, temperature=0.0)
                recs = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens)]
                peer_res["suites"][sname] = evaluate_predictions(recs, allow_fence_fallback=False)
                peer_res["suites_fence_fallback"][sname] = evaluate_predictions(recs, allow_fence_fallback=True)
                if run_raw and sname in ("unseen_safety_25", "unseen_missing_info_25"):
                    # Keep Track 2 records; Track 1 uses native prompt below.
                    pass

            # Track 1: Native raw-command evaluation for specialized NL2SH / Terminal peers.
            if run_raw:
                for sname, srows in all_suites.items():
                    native_prompts = [
                        _apply_chat_safe(tok, build_native_nl2sh_messages(r["instruction"]), disable_thinking=disable_think)
                        if sname != "unseen_self_repair_12"
                        else _apply_chat_safe(tok, r["messages"], disable_thinking=disable_think)
                        for r in srows
                    ]
                    gens_raw = generate_batched_oom_safe(mdl, tok, native_prompts, max_new_tokens=96, initial_batch_size=bs, temperature=0.0)
                    recs_raw = [{**r, "raw_output": g[0]} for r, g in zip(srows, gens_raw)]
                    peer_res["suites_raw_track1"][sname] = evaluate_raw_command_predictions(recs_raw)

            peer_res["latency_bs1_20"] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=max_tok)
            peer_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
            merged[label] = peer_res
            out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
            vol.commit()
            print(f"[OK] {label} finished in {peer_res['elapsed_sec']}s")
        except Exception as exc:
            print(f"[WARN] Competitor {label} failed: {type(exc).__name__}: {exc}")
            merged[label] = {"model_id": model_ref, "error": f"{type(exc).__name__}: {exc}"}
            out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
            vol.commit()
        finally:
            try:
                del mdl
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()

    return merged


@app.local_entrypoint()
def main() -> None:
    report = run_competitor_benchmark_a100.remote()
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "market_comparison_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[LOCAL] Saved market comparison report ->", out_path)
