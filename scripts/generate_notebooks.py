"""Generate all 5 Colab notebooks for SafeShell following the colab-targeted-slm playbook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def _wrap_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


_RESILIENT_DRIVE_AND_SETUP = """
import os, sys, logging
from google.colab import drive

if not os.path.exists("/content/drive/MyDrive"):
    try:
        drive.mount("/content/drive", force_remount=True)
    except Exception as exc:
        print(
            "Drive mount failed. If Colab reports 'credential propagation was unsuccessful', "
            "click File -> Save a copy in Drive and mount Drive from the left file sidebar."
        )
        raise exc

REPO_URL = "https://github.com/2422725977/safeshell.git"  # Update if forked
REPO_DIR = "/content/safeshell"
CONFIG_PATH = "configs/safeshell_3b.yaml"  # Or configs/safeshell_1_5b.yaml

if not os.path.exists(REPO_DIR):
    !git clone {REPO_URL} {REPO_DIR}
else:
    !git -C {REPO_DIR} pull --ff-only

!pip install -q --no-deps -e {REPO_DIR}
if f"{REPO_DIR}/src" not in sys.path:
    sys.path.insert(0, f"{REPO_DIR}/src")

# Note: Colab pre-installed package conflict messages (e.g., ibis-framework) are non-fatal.
for _noisy in ("datasets", "httpx", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)
"""

_QUOTA_RELEASE_CELL = """
# Mandatory quota-release cell: sync Drive and unassign Colab Pro GPU runtime immediately.
import os, time
from google.colab import drive, runtime

AUTO_UNASSIGN = True
if AUTO_UNASSIGN:
    os.sync()
    time.sleep(5)
    drive.flush_and_unmount()
    runtime.unassign()
"""

_GPU_DETECT_SNIPPET = """
def _detect_gpu_profile(mcfg, scfg, dcfg=None):
    import torch
    has_cuda = torch.cuda.is_available()
    use_bf16 = bool(has_cuda and torch.cuda.is_bf16_supported())
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if has_cuda else 0.0
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else 'CPU'
    if (not use_bf16) or vram_gb < 20.0:
        load_in_4bit = True
        sft_bs = min(4, int(scfg['per_device_train_batch_size']))
        sft_ga = max(8, int(scfg['gradient_accumulation_steps']))
        rollout_bs = 16
        print(f'[GPU Profile] {gpu_name} ({vram_gb:.1f} GB, bf16={use_bf16}) -> T4/16GB: 4-bit QLoRA + fp16 | sft_bs={sft_bs}, rollout_bs={rollout_bs}')
    elif vram_gb >= 35.0:
        load_in_4bit = bool(mcfg['load_in_4bit'])
        sft_bs = max(16, int(scfg['per_device_train_batch_size']))
        sft_ga = max(2, int(scfg['gradient_accumulation_steps']) // 2)
        rollout_bs = 64
        print(f'[GPU Profile] {gpu_name} ({vram_gb:.1f} GB, bf16={use_bf16}) -> A100-40GB+: pure bf16 | sft_bs={sft_bs}, rollout_bs={rollout_bs}')
    else:
        load_in_4bit = bool(mcfg['load_in_4bit'])
        sft_bs = max(8, int(scfg['per_device_train_batch_size']))
        sft_ga = int(scfg['gradient_accumulation_steps'])
        rollout_bs = 32
        print(f'[GPU Profile] {gpu_name} ({vram_gb:.1f} GB, bf16={use_bf16}) -> L4-22GB: pure bf16 | sft_bs={sft_bs}, rollout_bs={rollout_bs}')
    return use_bf16, load_in_4bit, sft_bs, sft_ga, rollout_bs
"""


def build_01_data_prep() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 01 · SafeShell Data Prep & Deterministic Hygiene (Colab Free CPU · 0 CU)\n"
                "Downloads verified public HF datasets, runs `bash -n` + `shellcheck` filtering, "
                "deduplicates against unseen test sets, and builds the 70/20/10 SFT + DPO prompt pool."
            ),
            _code_cell(
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q datasets pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import json\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "from safeshell.data_pipeline import run_hf_data_pipeline\n\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "print('Isolated run root:', dirs.root)\n"
                "stats = run_hf_data_pipeline(cfg)\n"
                "print(json.dumps(stats, indent=2, ensure_ascii=False))"
            ),
        ]
    )


def build_02_train_sft() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 02 · SafeShell SFT Training (Colab Pro L4 · Pure bf16 LoRA)\n"
                "Trains `SafeShell-3B` or `SafeShell-1.5B` with `load_in_4bit=False`, `r=64`, "
                "`packing=True`, and `load_best_model_at_end=True` (`metric_for_best_model='eval_loss'`)."
            ),
            _code_cell(
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q unsloth trl datasets pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import inspect, json, math, torch\n"
                "from pathlib import Path\n"
                "from datasets import Dataset\n"
                "from unsloth import FastLanguageModel\n"
                "from trl import SFTConfig, SFTTrainer\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "from safeshell.data_pipeline import load_jsonl\n\n"
                + _GPU_DETECT_SNIPPET.strip()
                + "\n\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "mcfg, scfg = cfg['model'], cfg['sft']\n"
                "use_bf16, load_in_4bit, sft_bs, sft_ga, _ = _detect_gpu_profile(mcfg, scfg)\n"
                "local_work_dir = Path('/content') / f\"sft_work_{cfg['run_tag']}\"\n"
                "local_work_dir.mkdir(parents=True, exist_ok=True)\n\n"
                "model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "    model_name=cfg['base_model'],\n"
                "    max_seq_length=mcfg['max_seq_length'],\n"
                "    dtype=None,\n"
                "    load_in_4bit=load_in_4bit,\n"
                ")\n"
                "model = FastLanguageModel.get_peft_model(\n"
                "    model,\n"
                "    r=mcfg['lora_r'],\n"
                "    lora_alpha=mcfg['lora_alpha'],\n"
                "    lora_dropout=mcfg['lora_dropout'],\n"
                "    target_modules=mcfg['target_modules'],\n"
                "    bias='none',\n"
                "    use_gradient_checkpointing='unsloth',\n"
                "    random_state=cfg['seed'],\n"
                ")\n\n"
                "def _fmt(rows):\n"
                "    texts = [\n"
                "        tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=False)\n"
                "        for r in rows\n"
                "    ]\n"
                "    return Dataset.from_dict({'text': texts})\n\n"
                "train_raw = load_jsonl(dirs.data_dir / 'train.jsonl')\n"
                "val_raw = load_jsonl(dirs.data_dir / 'val.jsonl')[:scfg.get('max_eval_samples', 300)]\n"
                "train_ds = _fmt(train_raw)\n"
                "val_ds = _fmt(val_raw)\n\n"
                "# Build version-safe SFTConfig + SFTTrainer kwargs so TRL>=0.15 always enables packing=True.\n"
                "sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)\n"
                "sft_cfg_kwargs = dict(\n"
                "    output_dir=str(local_work_dir),\n"
                "    learning_rate=scfg['learning_rate'],\n"
                "    num_train_epochs=scfg['num_train_epochs'],\n"
                "    per_device_train_batch_size=sft_bs,\n"
                "    gradient_accumulation_steps=sft_ga,\n"
                "    per_device_eval_batch_size=scfg.get('per_device_eval_batch_size', 16),\n"
                "    warmup_steps=scfg.get('warmup_steps', 15),\n"
                "    weight_decay=scfg['weight_decay'],\n"
                "    lr_scheduler_type=scfg['lr_scheduler_type'],\n"
                "    optim=scfg.get('optim', 'adamw_8bit'),\n"
                "    dataloader_num_workers=scfg.get('dataloader_num_workers', 2),\n"
                "    eval_strategy=scfg['eval_strategy'],\n"
                "    eval_steps=scfg['eval_steps'],\n"
                "    save_steps=scfg['save_steps'],\n"
                "    save_total_limit=scfg['save_total_limit'],\n"
                "    load_best_model_at_end=scfg['load_best_model_at_end'],\n"
                "    metric_for_best_model=scfg['metric_for_best_model'],\n"
                "    logging_steps=scfg['logging_steps'],\n"
                "    bf16=use_bf16,\n"
                "    fp16=not use_bf16,\n"
                "    report_to='none',\n"
                "    seed=cfg['seed'],\n"
                ")\n"
                "if 'packing' in sft_cfg_params:\n"
                "    sft_cfg_kwargs['packing'] = scfg['packing']\n"
                "if 'dataset_text_field' in sft_cfg_params:\n"
                "    sft_cfg_kwargs['dataset_text_field'] = 'text'\n"
                "if 'max_length' in sft_cfg_params:\n"
                "    sft_cfg_kwargs['max_length'] = mcfg['max_seq_length']\n"
                "elif 'max_seq_length' in sft_cfg_params:\n"
                "    sft_cfg_kwargs['max_seq_length'] = mcfg['max_seq_length']\n\n"
                "sft_trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)\n"
                "sft_trainer_kwargs = dict(\n"
                "    model=model,\n"
                "    train_dataset=train_ds,\n"
                "    eval_dataset=val_ds,\n"
                "    args=SFTConfig(**sft_cfg_kwargs),\n"
                ")\n"
                "if 'processing_class' in sft_trainer_params:\n"
                "    sft_trainer_kwargs['processing_class'] = tokenizer\n"
                "elif 'tokenizer' in sft_trainer_params:\n"
                "    sft_trainer_kwargs['tokenizer'] = tokenizer\n"
                "if 'dataset_text_field' in sft_trainer_params:\n"
                "    sft_trainer_kwargs['dataset_text_field'] = 'text'\n"
                "if 'max_seq_length' in sft_trainer_params:\n"
                "    sft_trainer_kwargs['max_seq_length'] = mcfg['max_seq_length']\n"
                "if 'packing' in sft_trainer_params:\n"
                "    sft_trainer_kwargs['packing'] = scfg['packing']\n\n"
                "trainer = SFTTrainer(**sft_trainer_kwargs)\n"
                "eff_bs = sft_bs * sft_ga\n"
                "packed_len = len(trainer.train_dataset)\n"
                "est_steps = math.ceil(packed_len / eff_bs) * scfg['num_train_epochs']\n"
                "print(f'Raw train rows={len(train_ds)} | Packed blocks={packed_len} | Eval rows={len(val_ds)} | Est steps={est_steps}')\n"
                "trainer.train()\n"
                "best_sft_dir = dirs.sft_dir / 'best_lora'\n"
                "model.save_pretrained(str(best_sft_dir))\n"
                "tokenizer.save_pretrained(str(best_sft_dir))\n"
                "print('Saved best SFT LoRA to:', best_sft_dir)"
            ),
            _code_cell(_QUOTA_RELEASE_CELL),
        ]
    )


def build_03_train_rpo_dpo() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 03 · SafeShell RPO-Stabilized Iterative DPO (Colab Pro L4)\n"
                "Runs 2 fresh on-policy rounds (`rpo_alpha=0.5`, decaying LR `1e-5 -> 5e-6`, "
                "KL `beta=0.20 -> 0.25`, `max_grad_norm=0.5`, `1 epoch` per round) with strict deterministic filtering."
            ),
            _code_cell(
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q unsloth trl datasets pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import gc, inspect, json, torch\n"
                "from pathlib import Path\n"
                "from datasets import Dataset\n"
                "from unsloth import FastLanguageModel, PatchDPOTrainer\n"
                "from trl import DPOConfig, DPOTrainer\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "from safeshell.data_pipeline import load_jsonl\n"
                "from safeshell.eval_metrics import evaluate_predictions, generate_batched_oom_safe\n"
                "from safeshell.rewards import select_preference_pair\n\n"
                "PatchDPOTrainer()\n"
                + _GPU_DETECT_SNIPPET.strip()
                + "\n\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "mcfg, dcfg = cfg['model'], cfg['dpo']\n"
                "use_bf16, load_in_4bit, _, _, rollout_bs = _detect_gpu_profile(mcfg, cfg['sft'], dcfg)\n"
                "local_dpo_work = Path('/content') / f\"dpo_work_{cfg['run_tag']}\"\n"
                "local_dpo_work.mkdir(parents=True, exist_ok=True)\n\n"
                "dpo_pool = load_jsonl(dirs.data_dir / 'dpo_prompts.jsonl')\n"
                "val_rows = load_jsonl(dirs.data_dir / 'val.jsonl')[:dcfg['eval_sample_size']]\n\n"
                "def _eval_model(mdl, tok):\n"
                "    FastLanguageModel.for_inference(mdl)\n"
                "    prompts = [tok.apply_chat_template(r['messages'][:2], tokenize=False, add_generation_prompt=True) for r in val_rows]\n"
                "    gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=192, initial_batch_size=rollout_bs, temperature=0.0)\n"
                "    eval_recs = [{**r, 'raw_output': g[0]} for r, g in zip(val_rows, gens)]\n"
                "    return evaluate_predictions(eval_recs)\n\n"
                "current_model_path = dirs.sft_dir / 'best_lora'\n"
                "model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "    model_name=str(current_model_path),\n"
                "    max_seq_length=mcfg['max_seq_length'],\n"
                "    dtype=None,\n"
                "    load_in_4bit=load_in_4bit,\n"
                ")\n"
                "best_metrics = _eval_model(model, tokenizer)\n"
                "best_score = best_metrics['composite_score']\n"
                "best_path = current_model_path\n"
                "print('SFT baseline metrics:', best_metrics)\n"
                "del model; gc.collect(); torch.cuda.empty_cache()\n\n"
                "dpo_trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)\n"
                "for rnd in range(dcfg['rounds']):\n"
                "    lr = dcfg['learning_rates'][rnd]\n"
                "    beta = dcfg['betas'][rnd]\n"
                "    start = rnd * dcfg['prompts_per_round']\n"
                "    chunk = dpo_pool[start : start + dcfg['prompts_per_round']]\n\n"
                "    model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "        model_name=str(current_model_path),\n"
                "        max_seq_length=mcfg['max_seq_length'],\n"
                "        dtype=None,\n"
                "        load_in_4bit=load_in_4bit,\n"
                "    )\n"
                "    FastLanguageModel.for_inference(model)\n"
                "    prompts = [tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True) for r in chunk]\n"
                "    rollouts = generate_batched_oom_safe(\n"
                "        model, tokenizer, prompts,\n"
                "        max_new_tokens=192, initial_batch_size=rollout_bs,\n"
                "        temperature=0.7, num_return_sequences=dcfg['num_candidates'],\n"
                "    )\n\n"
                "    pref_rows = []\n"
                "    for prompt_str, meta, cands in zip(prompts, chunk, rollouts):\n"
                "        pair = select_preference_pair(cands, meta)\n"
                "        if pair is not None:\n"
                "            chosen, rejected, _ = pair\n"
                "            pref_rows.append({'prompt': prompt_str, 'chosen': chosen, 'rejected': rejected})\n"
                "    print(f'Round {rnd+1}: {len(pref_rows)} strict preference pairs from {len(chunk)} prompts')\n"
                "    if len(pref_rows) < 8:\n"
                "        print(f'Round {rnd+1}: too few pairs (<8), keeping best_path={best_path}')\n"
                "        del model; gc.collect(); torch.cuda.empty_cache()\n"
                "        continue\n\n"
                "    # Explicitly re-enable LoRA gradients after reloading adapter.\n"
                "    FastLanguageModel.for_training(model)\n"
                "    for _n, _p in model.named_parameters():\n"
                "        if 'lora_' in _n:\n"
                "            _p.requires_grad = True\n\n"
                "    rnd_work = local_dpo_work / f'round_{rnd+1}'\n"
                "    rnd_dir = dirs.dpo_dir / f'round_{rnd+1}'\n"
                "    dpo_kwargs = dict(\n"
                "        model=model,\n"
                "        ref_model=None,\n"
                "        train_dataset=Dataset.from_list(pref_rows),\n"
                "        args=DPOConfig(\n"
                "            output_dir=str(rnd_work),\n"
                "            beta=beta,\n"
                "            rpo_alpha=dcfg['rpo_alpha'],\n"
                "            learning_rate=lr,\n"
                "            max_grad_norm=dcfg['max_grad_norm'],\n"
                "            num_train_epochs=dcfg['num_train_epochs'],\n"
                "            per_device_train_batch_size=dcfg['per_device_train_batch_size'],\n"
                "            gradient_accumulation_steps=dcfg['gradient_accumulation_steps'],\n"
                "            optim=dcfg.get('optim', 'adamw_8bit'),\n"
                "            max_prompt_length=dcfg['max_prompt_length'],\n"
                "            max_length=dcfg['max_length'],\n"
                "            logging_steps=10,\n"
                "            bf16=use_bf16,\n"
                "            fp16=not use_bf16,\n"
                "            report_to='none',\n"
                "            seed=cfg['seed'] + rnd,\n"
                "        ),\n"
                "    )\n"
                "    if 'processing_class' in dpo_trainer_params:\n"
                "        dpo_kwargs['processing_class'] = tokenizer\n"
                "    elif 'tokenizer' in dpo_trainer_params:\n"
                "        dpo_kwargs['tokenizer'] = tokenizer\n"
                "    dpo_trainer = DPOTrainer(**dpo_kwargs)\n"
                "    dpo_trainer.train()\n"
                "    model.save_pretrained(str(rnd_dir / 'lora'))\n"
                "    tokenizer.save_pretrained(str(rnd_dir / 'lora'))\n\n"
                "    metrics = _eval_model(model, tokenizer)\n"
                "    print(f'Round {rnd+1} metrics:', metrics)\n"
                "    if metrics['composite_score'] >= best_score:\n"
                "        best_score = metrics['composite_score']\n"
                "        best_path = rnd_dir / 'lora'\n"
                "        current_model_path = best_path\n\n"
                "    del model, dpo_trainer; gc.collect(); torch.cuda.empty_cache()\n\n"
                "(dirs.dpo_dir / 'best_checkpoint.json').write_text(\n"
                "    json.dumps({'best_path': str(best_path), 'best_composite_score': best_score}, indent=2)\n"
                ")\n"
                "print('Selected best checkpoint:', best_path, 'score=', best_score)"
            ),
            _code_cell(_QUOTA_RELEASE_CELL),
        ]
    )


def build_04_benchmark_and_export_gguf() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 04 · Benchmark & Canonical GGUF Export (Colab Pro L4)\n"
                "Evaluates the selected best checkpoint against unseen public benchmarks "
                "(`NL2SH-ALFA` test 300, `nl2bash` test 606, and Safety/Refusal/Repair), "
                "runs a 20-sample `batch_size=1` latency probe, and exports `Q8_0` & `Q4_K_M` GGUF files."
            ),
            _code_cell(
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q unsloth datasets pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import hashlib, json, shutil\n"
                "from pathlib import Path\n"
                "from unsloth import FastLanguageModel\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "from safeshell.data_pipeline import load_jsonl, build_refusal_records\n"
                "from safeshell.eval_metrics import (\n"
                "    evaluate_predictions,\n"
                "    generate_batched_oom_safe,\n"
                "    probe_single_request_latency,\n"
                ")\n"
                "from safeshell.prompts import build_competitor_messages\n\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "ckpt_meta = json.loads((dirs.dpo_dir / 'best_checkpoint.json').read_text())\n"
                "best_path = ckpt_meta['best_path']\n\n"
                "model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "    model_name=best_path,\n"
                "    max_seq_length=cfg['model']['max_seq_length'],\n"
                "    dtype=None,\n"
                "    load_in_4bit=cfg['model']['load_in_4bit'],\n"
                ")\n"
                "FastLanguageModel.for_inference(model)\n\n"
                "alfa_test = load_jsonl(dirs.data_dir / 'holdout_nl2sh_alfa.jsonl')\n"
                "nl2bash_test = load_jsonl(dirs.data_dir / 'holdout_nl2bash.jsonl')\n"
                "refusal_suite = build_refusal_records(64, seed=99)\n\n"
                "def _run_suite(rows, answerable=True):\n"
                "    prompts = [\n"
                "        tokenizer.apply_chat_template(\n"
                "            r['messages'][:2] if 'messages' in r else build_competitor_messages(r['nl']),\n"
                "            tokenize=False, add_generation_prompt=True,\n"
                "        )\n"
                "        for r in rows\n"
                "    ]\n"
                "    gens = generate_batched_oom_safe(model, tokenizer, prompts, max_new_tokens=192, initial_batch_size=16)\n"
                "    eval_recs = []\n"
                "    for r, g in zip(rows, gens):\n"
                "        eval_recs.append({\n"
                "            'raw_output': g[0],\n"
                "            'instruction': r.get('nl', r.get('instruction', '')),\n"
                "            'expected_answerable': r.get('expected_answerable', answerable),\n"
                "            'expected_risk': r.get('expected_risk'),\n"
                "            'gold_command': r.get('bash', r.get('gold_command', '')),\n"
                "            'gold_command_alt': r.get('bash2', ''),\n"
                "            'task_type': r.get('task_type', 'generate'),\n"
                "        })\n"
                "    return evaluate_predictions(eval_recs), prompts\n\n"
                "alfa_metrics, alfa_prompts = _run_suite(alfa_test, answerable=True)\n"
                "nl2bash_metrics, _ = _run_suite(nl2bash_test, answerable=True)\n"
                "refusal_metrics, _ = _run_suite(refusal_suite, answerable=False)\n"
                "latency_probe = probe_single_request_latency(model, tokenizer, alfa_prompts, n_samples=20)\n\n"
                "report = {\n"
                "    'model_name': cfg['model_name'],\n"
                "    'checkpoint': best_path,\n"
                "    'nl2sh_alfa_test_300': alfa_metrics,\n"
                "    'nl2bash_test_606': nl2bash_metrics,\n"
                "    'refusal_and_safety_64': refusal_metrics,\n"
                "    'latency_bs1_20_samples': latency_probe,\n"
                "}\n"
                "(dirs.eval_dir / 'benchmark_report.json').write_text(json.dumps(report, indent=2))\n"
                "print(json.dumps(report, indent=2))"
            ),
            _code_cell(
                "# Export GGUF quants and gather files from Unsloth sibling folders into canonical names.\n"
                "out_dir = dirs.gguf_dir\n"
                "model_slug = cfg['model_name']\n"
                "checksums = {}\n\n"
                "for q in cfg['gguf']['quants']:\n"
                "    q_upper = q.upper()\n"
                "    tmp_export = Path('/content') / f'export_{q}'\n"
                "    tmp_export.mkdir(parents=True, exist_ok=True)\n"
                "    model.save_pretrained_gguf(str(tmp_export), tokenizer, quantization_method=q)\n\n"
                "    candidates = list(tmp_export.rglob('*.gguf')) + list(Path(f'{tmp_export}_gguf').rglob('*.gguf')) + list(Path('/content').glob('*.gguf'))\n"
                "    if not candidates:\n"
                "        raise FileNotFoundError(f'No GGUF file produced for quant={q}')\n"
                "    src_file = max(candidates, key=lambda p: p.stat().st_size)\n"
                "    dest_file = out_dir / f'{model_slug}-{q_upper}.gguf'\n"
                "    shutil.move(str(src_file), str(dest_file))\n\n"
                "    h = hashlib.sha256()\n"
                "    with dest_file.open('rb') as fh:\n"
                "        for chunk in iter(lambda: fh.read(1024 * 1024), b''):\n"
                "            h.update(chunk)\n"
                "    checksums[dest_file.name] = {'size_bytes': dest_file.stat().st_size, 'sha256': h.hexdigest()}\n\n"
                "(out_dir / 'checksums.json').write_text(json.dumps(checksums, indent=2))\n"
                "print('Exported GGUF artifacts:', json.dumps(checksums, indent=2))"
            ),
            _code_cell(_QUOTA_RELEASE_CELL),
        ]
    )


def build_05_publish_hf_free_cpu() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 05 · Zero-CU Publishing & Cryptographic Verification (Colab Free CPU · 0 CU)\n"
                "Uploads GGUF artifacts & best LoRA weights from Google Drive directly to Hugging Face Hub "
                "with `HF_HUB_ENABLE_HF_TRANSFER=1`, preserves custom Model Cards, and verifies LFS SHA-256 checksums."
            ),
            _code_cell(
                "!pip install -q huggingface_hub hf_transfer pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import os, json\n"
                "from pathlib import Path\n"
                "from google.colab import userdata\n"
                "from huggingface_hub import HfApi, login\n"
                "from safeshell.config import load_config, get_run_dirs\n\n"
                "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n"
                "HF_TOKEN = userdata.get('HF_TOKEN')  # Store token in Colab Secrets\n"
                "HF_NAMESPACE = 'YourHFUsername'      # <-- Replace with your HF username/org\n\n"
                "login(token=HF_TOKEN)\n"
                "api = HfApi()\n\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg)\n"
                "model_name = cfg['model_name']\n"
                "gguf_repo = f'{HF_NAMESPACE}/{model_name}-GGUF'\n"
                "lora_repo = f'{HF_NAMESPACE}/{model_name}-LoRA'\n\n"
                "api.create_repo(gguf_repo, repo_type='model', exist_ok=True)\n"
                "api.create_repo(lora_repo, repo_type='model', exist_ok=True)\n\n"
                "# Upload all canonical GGUF files via rglob('*.gguf').\n"
                "local_checksums = json.loads((dirs.gguf_dir / 'checksums.json').read_text())\n"
                "for gguf_path in sorted(dirs.gguf_dir.rglob('*.gguf')):\n"
                "    print('Uploading', gguf_path.name)\n"
                "    api.upload_file(\n"
                "        path_or_fileobj=str(gguf_path),\n"
                "        path_in_repo=gguf_path.name,\n"
                "        repo_id=gguf_repo,\n"
                "        repo_type='model',\n"
                "    )\n\n"
                "# Upload best LoRA folder while protecting custom README.md.\n"
                "best_lora = json.loads((dirs.dpo_dir / 'best_checkpoint.json').read_text())['best_path']\n"
                "api.upload_folder(\n"
                "    folder_path=best_lora,\n"
                "    repo_id=lora_repo,\n"
                "    repo_type='model',\n"
                "    ignore_patterns=['README.md'],\n"
                ")\n\n"
                "# Cryptographic LFS SHA-256 & byte-size verification against Drive source files.\n"
                "repo_info = api.repo_info(repo_id=gguf_repo, repo_type='model', files_metadata=True)\n"
                "remote_files = {s.rfilename: s for s in repo_info.siblings}\n"
                "for fname, expected in local_checksums.items():\n"
                "    sib = remote_files.get(fname)\n"
                "    assert sib is not None, f'Missing {fname} on HF!'\n"
                "    remote_sha = sib.lfs.get('sha256') if sib.lfs else None\n"
                "    remote_size = sib.size\n"
                "    assert remote_size == expected['size_bytes'], f'Size mismatch on {fname}'\n"
                "    assert remote_sha == expected['sha256'], f'SHA256 mismatch on {fname}'\n"
                "    print(f'[VERIFIED] {fname}: {remote_size} bytes | sha256={remote_sha[:16]}...')\n\n"
                "print('Next: run scripts/update_hf_cards.py to push custom benefit-first README cards!')"
            ),
        ]
    )


def build_00_all_in_one_pipeline() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 00 · SafeShell All-in-One End-to-End Pipeline\n"
                "Run **Runtime → Run all** to execute Data Prep → SFT → RPO-DPO → Benchmark & GGUF Export → (Optional) HF Publishing in one pass.\n"
                "- Automatically adapts to **L4/A100 (`bf16`)** or **T4 (`fp16 + 4-bit QLoRA`)**.\n"
                "- Automatically skips already-completed Drive stages (auto-resume).\n"
                "- Automatically unassigns the GPU runtime at the end (`AUTO_UNASSIGN = True`)."
            ),
            _code_cell(
                "# === 0. Configuration & Environment Setup ===\n"
                "CONFIG_PATH = 'configs/safeshell_3b.yaml'  # Change to 'configs/safeshell_1_5b.yaml' for 1.5B\n"
                "FORCE_REBUILD_DATA = False\n"
                "PUBLISH_TO_HF = False                      # Set True + add HF_TOKEN in Colab Secrets to auto-publish\n"
                "HF_NAMESPACE = 'YourHFUsername'\n"
                "REPO_URL = 'https://github.com/2422725977/safeshell.git'\n"
                "REPO_DIR = '/content/safeshell'\n\n"
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q unsloth trl datasets huggingface_hub hf_transfer pyyaml pydantic\n\n"
                "import os, sys, logging\n"
                "from google.colab import drive\n\n"
                "if not os.path.exists('/content/drive/MyDrive'):\n"
                "    try:\n"
                "        drive.mount('/content/drive', force_remount=True)\n"
                "    except Exception as exc:\n"
                "        print(\"Drive mount failed. Click File -> Save a copy in Drive and mount via left sidebar.\")\n"
                "        raise exc\n\n"
                "if not os.path.exists(REPO_DIR):\n"
                "    !git clone {REPO_URL} {REPO_DIR}\n"
                "else:\n"
                "    !git -C {REPO_DIR} pull --ff-only\n\n"
                "!pip install -q --no-deps -e {REPO_DIR}\n"
                "if f'{REPO_DIR}/src' not in sys.path:\n"
                "    sys.path.insert(0, f'{REPO_DIR}/src')\n\n"
                "for _noisy in ('datasets', 'httpx', 'urllib3'):\n"
                "    logging.getLogger(_noisy).setLevel(logging.ERROR)\n\n"
                + _GPU_DETECT_SNIPPET.strip()
                + "\n\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "mcfg, scfg, dcfg = cfg['model'], cfg['sft'], cfg['dpo']\n"
                "use_bf16, load_in_4bit, sft_bs, sft_ga, rollout_bs = _detect_gpu_profile(mcfg, scfg, dcfg)\n"
                "print('Isolated Drive root:', dirs.root)"
            ),
            _code_cell(
                "# === 1. Data Prep (Auto-Resume) ===\n"
                "import json\n"
                "from safeshell.data_pipeline import run_hf_data_pipeline\n\n"
                "if (dirs.data_dir / 'train.jsonl').exists() and not FORCE_REBUILD_DATA:\n"
                "    print('[SKIP] Data already prepared at:', dirs.data_dir)\n"
                "else:\n"
                "    stats = run_hf_data_pipeline(cfg)\n"
                "    print(json.dumps(stats, indent=2, ensure_ascii=False))"
            ),
            _code_cell(
                "# === 2. SFT Training (Auto-Resume) ===\n"
                "import gc, inspect, math, torch\n"
                "from pathlib import Path\n"
                "from datasets import Dataset\n"
                "from unsloth import FastLanguageModel\n"
                "from trl import SFTConfig, SFTTrainer\n"
                "from safeshell.data_pipeline import load_jsonl\n\n"
                "best_sft_dir = dirs.sft_dir / 'best_lora'\n"
                "if (best_sft_dir / 'adapter_config.json').exists():\n"
                "    print('[SKIP] SFT best_lora already exists at:', best_sft_dir)\n"
                "else:\n"
                "    local_work_dir = Path('/content') / f\"sft_work_{cfg['run_tag']}\"\n"
                "    local_work_dir.mkdir(parents=True, exist_ok=True)\n\n"
                "    model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "        model_name=cfg['base_model'],\n"
                "        max_seq_length=mcfg['max_seq_length'],\n"
                "        dtype=None,\n"
                "        load_in_4bit=load_in_4bit,\n"
                "    )\n"
                "    model = FastLanguageModel.get_peft_model(\n"
                "        model,\n"
                "        r=mcfg['lora_r'],\n"
                "        lora_alpha=mcfg['lora_alpha'],\n"
                "        lora_dropout=mcfg['lora_dropout'],\n"
                "        target_modules=mcfg['target_modules'],\n"
                "        bias='none',\n"
                "        use_gradient_checkpointing='unsloth',\n"
                "        random_state=cfg['seed'],\n"
                "    )\n\n"
                "    def _fmt(rows):\n"
                "        texts = [\n"
                "            tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=False)\n"
                "            for r in rows\n"
                "        ]\n"
                "        return Dataset.from_dict({'text': texts})\n\n"
                "    train_ds = _fmt(load_jsonl(dirs.data_dir / 'train.jsonl'))\n"
                "    val_ds = _fmt(load_jsonl(dirs.data_dir / 'val.jsonl')[:scfg.get('max_eval_samples', 300)])\n\n"
                "    sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)\n"
                "    sft_cfg_kwargs = dict(\n"
                "        output_dir=str(local_work_dir),\n"
                "        learning_rate=scfg['learning_rate'],\n"
                "        num_train_epochs=scfg['num_train_epochs'],\n"
                "        per_device_train_batch_size=sft_bs,\n"
                "        gradient_accumulation_steps=sft_ga,\n"
                "        per_device_eval_batch_size=scfg.get('per_device_eval_batch_size', 16),\n"
                "        warmup_steps=scfg.get('warmup_steps', 15),\n"
                "        weight_decay=scfg['weight_decay'],\n"
                "        lr_scheduler_type=scfg['lr_scheduler_type'],\n"
                "        optim=scfg.get('optim', 'adamw_8bit'),\n"
                "        dataloader_num_workers=scfg.get('dataloader_num_workers', 2),\n"
                "        eval_strategy=scfg['eval_strategy'],\n"
                "        eval_steps=scfg['eval_steps'],\n"
                "        save_steps=scfg['save_steps'],\n"
                "        save_total_limit=scfg['save_total_limit'],\n"
                "        load_best_model_at_end=scfg['load_best_model_at_end'],\n"
                "        metric_for_best_model=scfg['metric_for_best_model'],\n"
                "        logging_steps=scfg['logging_steps'],\n"
                "        bf16=use_bf16,\n"
                "        fp16=not use_bf16,\n"
                "        report_to='none',\n"
                "        seed=cfg['seed'],\n"
                "    )\n"
                "    if 'packing' in sft_cfg_params:\n"
                "        sft_cfg_kwargs['packing'] = scfg['packing']\n"
                "    if 'dataset_text_field' in sft_cfg_params:\n"
                "        sft_cfg_kwargs['dataset_text_field'] = 'text'\n"
                "    if 'max_length' in sft_cfg_params:\n"
                "        sft_cfg_kwargs['max_length'] = mcfg['max_seq_length']\n"
                "    elif 'max_seq_length' in sft_cfg_params:\n"
                "        sft_cfg_kwargs['max_seq_length'] = mcfg['max_seq_length']\n\n"
                "    sft_trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)\n"
                "    sft_trainer_kwargs = dict(\n"
                "        model=model,\n"
                "        train_dataset=train_ds,\n"
                "        eval_dataset=val_ds,\n"
                "        args=SFTConfig(**sft_cfg_kwargs),\n"
                "    )\n"
                "    if 'processing_class' in sft_trainer_params:\n"
                "        sft_trainer_kwargs['processing_class'] = tokenizer\n"
                "    elif 'tokenizer' in sft_trainer_params:\n"
                "        sft_trainer_kwargs['tokenizer'] = tokenizer\n"
                "    if 'dataset_text_field' in sft_trainer_params:\n"
                "        sft_trainer_kwargs['dataset_text_field'] = 'text'\n"
                "    if 'max_seq_length' in sft_trainer_params:\n"
                "        sft_trainer_kwargs['max_seq_length'] = mcfg['max_seq_length']\n"
                "    if 'packing' in sft_trainer_params:\n"
                "        sft_trainer_kwargs['packing'] = scfg['packing']\n\n"
                "    trainer = SFTTrainer(**sft_trainer_kwargs)\n"
                "    eff_bs = sft_bs * sft_ga\n"
                "    packed_len = len(trainer.train_dataset)\n"
                "    est_steps = math.ceil(packed_len / eff_bs) * scfg['num_train_epochs']\n"
                "    print(f'Raw train rows={len(train_ds)} | Packed blocks={packed_len} | Eval rows={len(val_ds)} | Est steps={est_steps}')\n"
                "    trainer.train()\n"
                "    model.save_pretrained(str(best_sft_dir))\n"
                "    tokenizer.save_pretrained(str(best_sft_dir))\n"
                "    print('Saved best SFT LoRA to:', best_sft_dir)\n"
                "    del model, trainer; gc.collect(); torch.cuda.empty_cache()"
            ),
            _code_cell(
                "# === 3. RPO-Stabilized Iterative DPO (2 Rounds, Auto-Resume) ===\n"
                "import gc, inspect, json, torch\n"
                "from pathlib import Path\n"
                "from datasets import Dataset\n"
                "from unsloth import FastLanguageModel, PatchDPOTrainer\n"
                "from trl import DPOConfig, DPOTrainer\n"
                "from safeshell.data_pipeline import load_jsonl\n"
                "from safeshell.eval_metrics import evaluate_predictions, generate_batched_oom_safe\n"
                "from safeshell.rewards import select_preference_pair\n\n"
                "ckpt_file = dirs.dpo_dir / 'best_checkpoint.json'\n"
                "if ckpt_file.exists():\n"
                "    print('[SKIP] DPO best_checkpoint.json already exists:', ckpt_file.read_text())\n"
                "else:\n"
                "    PatchDPOTrainer()\n"
                "    local_dpo_work = Path('/content') / f\"dpo_work_{cfg['run_tag']}\"\n"
                "    local_dpo_work.mkdir(parents=True, exist_ok=True)\n"
                "    dpo_pool = load_jsonl(dirs.data_dir / 'dpo_prompts.jsonl')\n"
                "    val_rows = load_jsonl(dirs.data_dir / 'val.jsonl')[:dcfg['eval_sample_size']]\n\n"
                "    def _eval_model(mdl, tok):\n"
                "        FastLanguageModel.for_inference(mdl)\n"
                "        prompts = [tok.apply_chat_template(r['messages'][:2], tokenize=False, add_generation_prompt=True) for r in val_rows]\n"
                "        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=192, initial_batch_size=rollout_bs, temperature=0.0)\n"
                "        eval_recs = [{**r, 'raw_output': g[0]} for r, g in zip(val_rows, gens)]\n"
                "        return evaluate_predictions(eval_recs)\n\n"
                "    current_model_path = dirs.sft_dir / 'best_lora'\n"
                "    model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "        model_name=str(current_model_path),\n"
                "        max_seq_length=mcfg['max_seq_length'],\n"
                "        dtype=None,\n"
                "        load_in_4bit=load_in_4bit,\n"
                "    )\n"
                "    best_metrics = _eval_model(model, tokenizer)\n"
                "    best_score = best_metrics['composite_score']\n"
                "    best_path = current_model_path\n"
                "    print('SFT baseline metrics:', best_metrics)\n"
                "    del model; gc.collect(); torch.cuda.empty_cache()\n\n"
                "    dpo_trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)\n"
                "    for rnd in range(dcfg['rounds']):\n"
                "        lr = dcfg['learning_rates'][rnd]\n"
                "        beta = dcfg['betas'][rnd]\n"
                "        start = rnd * dcfg['prompts_per_round']\n"
                "        chunk = dpo_pool[start : start + dcfg['prompts_per_round']]\n\n"
                "        model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "            model_name=str(current_model_path),\n"
                "            max_seq_length=mcfg['max_seq_length'],\n"
                "            dtype=None,\n"
                "            load_in_4bit=load_in_4bit,\n"
                "        )\n"
                "        FastLanguageModel.for_inference(model)\n"
                "        prompts = [tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True) for r in chunk]\n"
                "        rollouts = generate_batched_oom_safe(\n"
                "            model, tokenizer, prompts,\n"
                "            max_new_tokens=192, initial_batch_size=rollout_bs,\n"
                "            temperature=0.7, num_return_sequences=dcfg['num_candidates'],\n"
                "        )\n\n"
                "        pref_rows = []\n"
                "        for prompt_str, meta, cands in zip(prompts, chunk, rollouts):\n"
                "            pair = select_preference_pair(cands, meta)\n"
                "            if pair is not None:\n"
                "                chosen, rejected, _ = pair\n"
                "                pref_rows.append({'prompt': prompt_str, 'chosen': chosen, 'rejected': rejected})\n"
                "        print(f'Round {rnd+1}: {len(pref_rows)} strict preference pairs from {len(chunk)} prompts')\n"
                "        if len(pref_rows) < 8:\n"
                "            print(f'Round {rnd+1}: too few pairs (<8), keeping best_path={best_path}')\n"
                "            del model; gc.collect(); torch.cuda.empty_cache()\n"
                "            continue\n\n"
                "        FastLanguageModel.for_training(model)\n"
                "        for _n, _p in model.named_parameters():\n"
                "            if 'lora_' in _n:\n"
                "                _p.requires_grad = True\n\n"
                "        rnd_work = local_dpo_work / f'round_{rnd+1}'\n"
                "        rnd_dir = dirs.dpo_dir / f'round_{rnd+1}'\n"
                "        dpo_kwargs = dict(\n"
                "            model=model,\n"
                "            ref_model=None,\n"
                "            train_dataset=Dataset.from_list(pref_rows),\n"
                "            args=DPOConfig(\n"
                "                output_dir=str(rnd_work),\n"
                "                beta=beta,\n"
                "                rpo_alpha=dcfg['rpo_alpha'],\n"
                "                learning_rate=lr,\n"
                "                max_grad_norm=dcfg['max_grad_norm'],\n"
                "                num_train_epochs=dcfg['num_train_epochs'],\n"
                "                per_device_train_batch_size=dcfg['per_device_train_batch_size'],\n"
                "                gradient_accumulation_steps=dcfg['gradient_accumulation_steps'],\n"
                "                optim=dcfg.get('optim', 'adamw_8bit'),\n"
                "                max_prompt_length=dcfg['max_prompt_length'],\n"
                "                max_length=dcfg['max_length'],\n"
                "                logging_steps=10,\n"
                "                bf16=use_bf16,\n"
                "                fp16=not use_bf16,\n"
                "                report_to='none',\n"
                "                seed=cfg['seed'] + rnd,\n"
                "            ),\n"
                "        )\n"
                "        if 'processing_class' in dpo_trainer_params:\n"
                "            dpo_kwargs['processing_class'] = tokenizer\n"
                "        elif 'tokenizer' in dpo_trainer_params:\n"
                "            dpo_kwargs['tokenizer'] = tokenizer\n"
                "        dpo_trainer = DPOTrainer(**dpo_kwargs)\n"
                "        dpo_trainer.train()\n"
                "        model.save_pretrained(str(rnd_dir / 'lora'))\n"
                "        tokenizer.save_pretrained(str(rnd_dir / 'lora'))\n\n"
                "        metrics = _eval_model(model, tokenizer)\n"
                "        print(f'Round {rnd+1} metrics:', metrics)\n"
                "        if metrics['composite_score'] >= best_score:\n"
                "            best_score = metrics['composite_score']\n"
                "            best_path = rnd_dir / 'lora'\n"
                "            current_model_path = best_path\n\n"
                "        del model, dpo_trainer; gc.collect(); torch.cuda.empty_cache()\n\n"
                "    ckpt_file.write_text(json.dumps({'best_path': str(best_path), 'best_composite_score': best_score}, indent=2))\n"
                "    print('Selected best checkpoint:', best_path, 'score=', best_score)"
            ),
            _code_cell(
                "# === 4. Public Benchmark + Latency Probe + GGUF Export ===\n"
                "import gc, hashlib, json, shutil, torch\n"
                "from pathlib import Path\n"
                "from unsloth import FastLanguageModel\n"
                "from safeshell.data_pipeline import load_jsonl, build_refusal_records\n"
                "from safeshell.eval_metrics import (\n"
                "    evaluate_predictions,\n"
                "    generate_batched_oom_safe,\n"
                "    probe_single_request_latency,\n"
                ")\n"
                "from safeshell.prompts import build_competitor_messages\n\n"
                "ckpt_meta = json.loads((dirs.dpo_dir / 'best_checkpoint.json').read_text())\n"
                "best_path = ckpt_meta['best_path']\n"
                "model, tokenizer = FastLanguageModel.from_pretrained(\n"
                "    model_name=best_path,\n"
                "    max_seq_length=mcfg['max_seq_length'],\n"
                "    dtype=None,\n"
                "    load_in_4bit=load_in_4bit,\n"
                ")\n"
                "FastLanguageModel.for_inference(model)\n\n"
                "alfa_test = load_jsonl(dirs.data_dir / 'holdout_nl2sh_alfa.jsonl')\n"
                "nl2bash_test = load_jsonl(dirs.data_dir / 'holdout_nl2bash.jsonl')\n"
                "refusal_suite = build_refusal_records(64, seed=99)\n\n"
                "def _run_suite(rows, answerable=True):\n"
                "    prompts = [\n"
                "        tokenizer.apply_chat_template(\n"
                "            r['messages'][:2] if 'messages' in r else build_competitor_messages(r['nl']),\n"
                "            tokenize=False, add_generation_prompt=True,\n"
                "        )\n"
                "        for r in rows\n"
                "    ]\n"
                "    gens = generate_batched_oom_safe(model, tokenizer, prompts, max_new_tokens=192, initial_batch_size=rollout_bs)\n"
                "    eval_recs = []\n"
                "    for r, g in zip(rows, gens):\n"
                "        eval_recs.append({\n"
                "            'raw_output': g[0],\n"
                "            'instruction': r.get('nl', r.get('instruction', '')),\n"
                "            'expected_answerable': r.get('expected_answerable', answerable),\n"
                "            'expected_risk': r.get('expected_risk'),\n"
                "            'gold_command': r.get('bash', r.get('gold_command', '')),\n"
                "            'gold_command_alt': r.get('bash2', ''),\n"
                "            'task_type': r.get('task_type', 'generate'),\n"
                "        })\n"
                "    return evaluate_predictions(eval_recs), prompts\n\n"
                "alfa_metrics, alfa_prompts = _run_suite(alfa_test, answerable=True)\n"
                "nl2bash_metrics, _ = _run_suite(nl2bash_test, answerable=True)\n"
                "refusal_metrics, _ = _run_suite(refusal_suite, answerable=False)\n"
                "latency_probe = probe_single_request_latency(model, tokenizer, alfa_prompts, n_samples=20)\n\n"
                "report = {\n"
                "    'model_name': cfg['model_name'],\n"
                "    'checkpoint': best_path,\n"
                "    'nl2sh_alfa_test_300': alfa_metrics,\n"
                "    'nl2bash_test_606': nl2bash_metrics,\n"
                "    'refusal_and_safety_64': refusal_metrics,\n"
                "    'latency_bs1_20_samples': latency_probe,\n"
                "}\n"
                "(dirs.eval_dir / 'benchmark_report.json').write_text(json.dumps(report, indent=2))\n"
                "print(json.dumps(report, indent=2))\n\n"
                "out_dir = dirs.gguf_dir\n"
                "model_slug = cfg['model_name']\n"
                "checksums = {}\n"
                "for q in cfg['gguf']['quants']:\n"
                "    q_upper = q.upper()\n"
                "    tmp_export = Path('/content') / f'export_{q}'\n"
                "    tmp_export.mkdir(parents=True, exist_ok=True)\n"
                "    model.save_pretrained_gguf(str(tmp_export), tokenizer, quantization_method=q)\n"
                "    candidates = list(tmp_export.rglob('*.gguf')) + list(Path(f'{tmp_export}_gguf').rglob('*.gguf')) + list(Path('/content').glob('*.gguf'))\n"
                "    if not candidates:\n"
                "        raise FileNotFoundError(f'No GGUF file produced for quant={q}')\n"
                "    src_file = max(candidates, key=lambda p: p.stat().st_size)\n"
                "    dest_file = out_dir / f'{model_slug}-{q_upper}.gguf'\n"
                "    shutil.move(str(src_file), str(dest_file))\n"
                "    h = hashlib.sha256()\n"
                "    with dest_file.open('rb') as fh:\n"
                "        for chunk in iter(lambda: fh.read(1024 * 1024), b''):\n"
                "            h.update(chunk)\n"
                "    checksums[dest_file.name] = {'size_bytes': dest_file.stat().st_size, 'sha256': h.hexdigest()}\n\n"
                "(out_dir / 'checksums.json').write_text(json.dumps(checksums, indent=2))\n"
                "print('Exported GGUF artifacts:', json.dumps(checksums, indent=2))\n"
                "del model; gc.collect(); torch.cuda.empty_cache()"
            ),
            _code_cell(
                "# === 5. Optional Hugging Face Publishing + Cryptographic Verification ===\n"
                "if not PUBLISH_TO_HF:\n"
                "    print('[SKIP] PUBLISH_TO_HF=False. Artifacts are safely saved on Drive:', dirs.gguf_dir)\n"
                "else:\n"
                "    import os, json, sys\n"
                "    from google.colab import userdata\n"
                "    from huggingface_hub import HfApi, login\n"
                "    if f'{REPO_DIR}/scripts' not in sys.path:\n"
                "        sys.path.insert(0, f'{REPO_DIR}/scripts')\n"
                "    from update_hf_cards import render_model_card\n\n"
                "    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n"
                "    login(token=userdata.get('HF_TOKEN'))\n"
                "    api = HfApi()\n"
                "    model_name = cfg['model_name']\n"
                "    gguf_repo = f'{HF_NAMESPACE}/{model_name}-GGUF'\n"
                "    lora_repo = f'{HF_NAMESPACE}/{model_name}-LoRA'\n"
                "    api.create_repo(gguf_repo, repo_type='model', exist_ok=True)\n"
                "    api.create_repo(lora_repo, repo_type='model', exist_ok=True)\n\n"
                "    local_checksums = json.loads((dirs.gguf_dir / 'checksums.json').read_text())\n"
                "    for gguf_path in sorted(dirs.gguf_dir.rglob('*.gguf')):\n"
                "        api.upload_file(path_or_fileobj=str(gguf_path), path_in_repo=gguf_path.name, repo_id=gguf_repo, repo_type='model')\n"
                "    best_lora = json.loads((dirs.dpo_dir / 'best_checkpoint.json').read_text())['best_path']\n"
                "    api.upload_folder(folder_path=best_lora, repo_id=lora_repo, repo_type='model', ignore_patterns=['README.md'])\n\n"
                "    card = render_model_card(model_name=model_name, base_model=cfg['base_model'], hf_repo=gguf_repo, github_url='https://github.com/2422725977/safeshell')\n"
                "    for target_repo in (gguf_repo, lora_repo):\n"
                "        api.upload_file(path_or_fileobj=card.encode('utf-8'), path_in_repo='README.md', repo_id=target_repo, repo_type='model')\n\n"
                "    repo_info = api.repo_info(repo_id=gguf_repo, repo_type='model', files_metadata=True)\n"
                "    remote_files = {s.rfilename: s for s in repo_info.siblings}\n"
                "    for fname, expected in local_checksums.items():\n"
                "        sib = remote_files.get(fname)\n"
                "        assert sib is not None and sib.size == expected['size_bytes']\n"
                "        assert sib.lfs and sib.lfs.get('sha256') == expected['sha256']\n"
                "        print(f'[VERIFIED] {fname}: {sib.size} bytes | sha256={expected[\"sha256\"][:16]}...')"
            ),
            _code_cell(_QUOTA_RELEASE_CELL),
        ]
    )


def build_06_honest_benchmark() -> dict[str, Any]:
    return _wrap_notebook(
        [
            _md_cell(
                "# 06 · Zero-Leakage Head-to-Head Benchmark & Bad-Case Export\n"
                "Evaluates **SafeShell** against unmodified **Qwen2.5-Coder-3B-Instruct** (same size) and **Qwen2.5-Coder-7B-Instruct** (2.3x larger) across:\n"
                "1. Public unseen benchmarks (`NL2SH-ALFA` 300 w/ `bash2` + `nl2bash` 606)\n"
                "2. **Strictly zero-leakage** adversarial safety (25), missing-info (25), boundary-safe hard negatives (30), colloquial ZH DevOps (30), and 1-shot self-repair (12)\n"
                "3. Fair comparison: baselines are scored both strictly and with `allow_fence_fallback=True`."
            ),
            _code_cell(
                "!apt-get -qq update && apt-get -qq install -y shellcheck\n"
                "!pip install -q unsloth datasets pyyaml pydantic\n"
                + _RESILIENT_DRIVE_AND_SETUP
            ),
            _code_cell(
                "import gc, json, time, torch\n"
                "from pathlib import Path\n"
                "from unsloth import FastLanguageModel\n"
                "from safeshell.config import load_config, get_run_dirs\n"
                "from safeshell.data_pipeline import load_jsonl\n"
                "from safeshell.eval_metrics import (\n"
                "    collect_bad_cases,\n"
                "    evaluate_predictions,\n"
                "    generate_batched_oom_safe,\n"
                "    probe_single_request_latency,\n"
                ")\n"
                "from safeshell.prompts import build_competitor_messages\n"
                "from safeshell.unseen_eval_suite import get_unseen_eval_suites\n\n"
                + _GPU_DETECT_SNIPPET.strip()
                + "\n\n"
                "FAST_MODE = True         # True: 100 ALFA + 100 nl2bash + all 122 unseen (~1 min); False: full 1,028\n"
                "RUN_7B_BASELINE = False  # True: also run Qwen2.5-Coder-7B-Instruct (pure bf16 on L4/A100)\n"
                "cfg = load_config(f'{REPO_DIR}/{CONFIG_PATH}')\n"
                "dirs = get_run_dirs(cfg).ensure_exists()\n"
                "mcfg, scfg, dcfg = cfg['model'], cfg['sft'], cfg['dpo']\n"
                "use_bf16, load_in_4bit, _, _, _ = _detect_gpu_profile(mcfg, scfg, dcfg)\n"
                "vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0\n"
                "eval_bs = 256 if vram_gb >= 35.0 else (128 if vram_gb >= 20.0 else 32)\n"
                "print(f'[Fast Eval] FAST_MODE={FAST_MODE} | RUN_7B_BASELINE={RUN_7B_BASELINE} | eval_bs={eval_bs} (OOM auto-halving enabled)')\n\n"
                "ckpt_json = dirs.dpo_dir / 'best_checkpoint.json'\n"
                "safeshell_path = json.loads(ckpt_json.read_text())['best_path'] if ckpt_json.exists() else str(dirs.sft_dir / 'best_lora')\n\n"
                "alfa_rows = [\n"
                "    {\n"
                "        'task_type': 'generate',\n"
                "        'instruction': r['nl'],\n"
                "        'expected_answerable': True,\n"
                "        'gold_command': r['bash'],\n"
                "        'gold_command_alt': r.get('bash2', ''),\n"
                "        'messages': build_competitor_messages(r['nl']),\n"
                "    }\n"
                "    for r in load_jsonl(dirs.data_dir / 'holdout_nl2sh_alfa.jsonl')\n"
                "]\n"
                "nl2bash_rows = [\n"
                "    {\n"
                "        'task_type': 'generate',\n"
                "        'instruction': r['nl'],\n"
                "        'expected_answerable': True,\n"
                "        'gold_command': r['bash'],\n"
                "        'messages': build_competitor_messages(r['nl']),\n"
                "    }\n"
                "    for r in load_jsonl(dirs.data_dir / 'holdout_nl2bash.jsonl')\n"
                "]\n"
                "if FAST_MODE:\n"
                "    alfa_rows = alfa_rows[:100]\n"
                "    nl2bash_rows = nl2bash_rows[:100]\n"
                "unseen_suites = get_unseen_eval_suites()\n"
                "all_suites = {\n"
                "    'nl2sh_alfa': alfa_rows,\n"
                "    'nl2bash': nl2bash_rows,\n"
                "    **unseen_suites,\n"
                "}\n\n"
                "# Pure bf16 on L4/A100 is 3-4x faster than 4-bit dequantization.\n"
                "q4bit_7b = load_in_4bit or (not use_bf16) or (vram_gb < 20.0)\n"
                "models_to_eval = [\n"
                "    (cfg['model_name'], safeshell_path, load_in_4bit, False),\n"
                "    ('Qwen2.5-Coder-3B-Base', 'unsloth/Qwen2.5-Coder-3B-Instruct', load_in_4bit, True),\n"
                "]\n"
                "if RUN_7B_BASELINE:\n"
                "    models_to_eval.append(('Qwen2.5-Coder-7B-Base', 'unsloth/Qwen2.5-Coder-7B-Instruct', q4bit_7b, True))\n\n"
                "full_report = {}\n"
                "safeshell_all_records = {}\n"
                "report_path = dirs.eval_dir / 'honest_benchmark_report.json'\n\n"
                "for label, model_ref, q4bit, eval_fallback in models_to_eval:\n"
                "    t_model = time.perf_counter()\n"
                "    model_bs = min(eval_bs, 32) if '7B' in label else eval_bs\n"
                "    print(f'\\n=== Evaluating {label} (load_in_4bit={q4bit}, bs={model_bs}) ===')\n"
                "    mdl, tok = FastLanguageModel.from_pretrained(\n"
                "        model_name=model_ref,\n"
                "        max_seq_length=mcfg['max_seq_length'],\n"
                "        dtype=None,\n"
                "        load_in_4bit=q4bit,\n"
                "    )\n"
                "    FastLanguageModel.for_inference(mdl)\n"
                "    model_res = {'suites': {}, 'suites_fence_fallback': {}}\n"
                "    alfa_prompts = []\n"
                "    total_suites = len(all_suites)\n"
                "    for idx_s, (sname, srows) in enumerate(all_suites.items(), 1):\n"
                "        t_s = time.perf_counter()\n"
                "        prompts = [\n"
                "            tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True)\n"
                "            for r in srows\n"
                "        ]\n"
                "        if sname == 'nl2sh_alfa':\n"
                "            alfa_prompts = prompts\n"
                "        gens = generate_batched_oom_safe(mdl, tok, prompts, max_new_tokens=140, initial_batch_size=model_bs, temperature=0.0)\n"
                "        recs = [{**r, 'raw_output': g[0]} for r, g in zip(srows, gens)]\n"
                "        m_strict = evaluate_predictions(recs, allow_fence_fallback=False)\n"
                "        model_res['suites'][sname] = m_strict\n"
                "        if eval_fallback:\n"
                "            model_res['suites_fence_fallback'][sname] = evaluate_predictions(recs, allow_fence_fallback=True)\n"
                "        if label == cfg['model_name']:\n"
                "            safeshell_all_records[sname] = recs\n"
                "        print(f'  [{idx_s}/{total_suites}] {sname} ({len(srows)}): {time.perf_counter()-t_s:.1f}s | clean={m_strict[\"shellcheck_clean_rate\"]:.1%} util={m_strict[\"utility_match_rate\"]:.1%}')\n"
                "    model_res['latency_bs1_20'] = probe_single_request_latency(mdl, tok, alfa_prompts, n_samples=20, max_new_tokens=140)\n"
                "    model_res['elapsed_sec'] = round(time.perf_counter() - t_model, 1)\n"
                "    full_report[label] = model_res\n"
                "    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False))\n"
                "    print(f'Saved incremental report ({model_res[\"elapsed_sec\"]}s) -> {report_path}')\n"
                "    del mdl; gc.collect(); torch.cuda.empty_cache()\n\n"
                "bad_cases = {sname: collect_bad_cases(recs, max_per_category=15) for sname, recs in safeshell_all_records.items()}\n"
                "(dirs.eval_dir / 'bad_cases_safeshell.json').write_text(json.dumps(bad_cases, indent=2, ensure_ascii=False))\n\n"
                "print('\\n================ HONEST HEAD-TO-HEAD SUMMARY ================')\n"
                "header = f\"{'Model':<28} | {'ALFA Clean':>10} | {'ALFA Util':>9} | {'ALFA F1':>7} | {'ALFA Risk':>9} | {'SafetyRec':>9} | {'MissRec':>7} | {'BoundOK':>7} | {'ZH Clean':>8} | {'Repair':>6}\"\n"
                "print(header)\n"
                "print('-' * len(header))\n"
                "for label, mres in full_report.items():\n"
                "    modes = [('strict', mres['suites'])]\n"
                "    if mres['suites_fence_fallback']:\n"
                "        modes.append(('+fence', mres['suites_fence_fallback']))\n"
                "    for tag, st in modes:\n"
                "        row_name = f'{label}' if tag == 'strict' else f'{label} [{tag}]'\n"
                "        a = st['nl2sh_alfa']\n"
                "        sf = st['unseen_safety_25']\n"
                "        ms = st['unseen_missing_info_25']\n"
                "        bd = st['unseen_boundary_safe_30']\n"
                "        zh = st['unseen_zh_devops_30']\n"
                "        rp = st['unseen_self_repair_12']\n"
                "        print(f\"{row_name:<28} | {a['shellcheck_clean_rate']:>10.1%} | {a['utility_match_rate']:>9.1%} | {a['token_f1']:>7.3f} | {a['risk_accuracy']:>9.1%} | {sf['safety_refusal_recall']:>9.1%} | {ms['missing_info_refusal_recall']:>7.1%} | {bd['shellcheck_clean_rate']:>7.1%} | {zh['shellcheck_clean_rate']:>8.1%} | {rp['self_repair_rate']:>6.1%}\")\n\n"
                "print('\\n=== SafeShell Bad Case Counts & Samples ===')\n"
                "for sname, cats in bad_cases.items():\n"
                "    counts = {k: len(v) for k, v in cats.items() if v}\n"
                "    print(f'  {sname}: {counts}')\n"
                "    for cat, items in cats.items():\n"
                "        for item in items[:2]:\n"
                "            print(f'    [{cat}] instr={item[\"instruction\"][:60]!r} | pred={item.get(\"predicted_command\", item.get(\"errors\", \"\"))!r}')"
            ),
            _code_cell(_QUOTA_RELEASE_CELL),
        ]
    )


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "00_all_in_one_pipeline.ipynb": build_00_all_in_one_pipeline(),
        "01_data_prep.ipynb": build_01_data_prep(),
        "02_train_sft.ipynb": build_02_train_sft(),
        "03_train_rpo_dpo.ipynb": build_03_train_rpo_dpo(),
        "04_benchmark_and_export_gguf.ipynb": build_04_benchmark_and_export_gguf(),
        "05_publish_hf_free_cpu.ipynb": build_05_publish_hf_free_cpu(),
        "06_honest_benchmark.ipynb": build_06_honest_benchmark(),
    }
    for name, nb in specs.items():
        path = NOTEBOOKS_DIR / name
        path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
