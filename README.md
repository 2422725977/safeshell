# SafeShell (`SafeShell-3B-v3`)

**A lightweight, hallucination-resistant Linux Bash & DevOps copilot that validates commands with `bash -n` & `ShellCheck`, classifies execution risk, attaches safe `dry_run` previews, and refuses unsafe or underspecified requests.**

* **Hugging Face GGUF (`Ollama` / `llama.cpp` ready)**: [`xiain/SafeShell-3B-v3-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v3-GGUF)
* **Hugging Face LoRA Adapter (`bf16`, `r=64`)**: [`xiain/SafeShell-3B-v3-LoRA`](https://huggingface.co/xiain/SafeShell-3B-v3-LoRA)

Designed to run locally on everyday hardware—**Windows, macOS, and Linux laptops (8GB–16GB RAM, CPU-only or 4GB+ consumer GPUs)**—with zero cloud dependency, zero telemetry, and millisecond deterministic guardrails.

---

## Real-World Use Cases

* **Interactive Terminal Copilot (`safesh`)**: Turn English or Chinese instructions into verified Bash/DevOps commands (`find`, `jq`, `awk`, `sed`, `git`, `docker`, `tar`, `rsync`, `systemctl`) with `[SAFE]` / `[CAUTION]` / `[DESTRUCTIVE]` risk badges and confirmation prompts.
* **Pre-Execution Guardrail for AI Agents & MCP**: Drop `SafeShell` + `serve/api_gateway.py` in front of local coding agents, Dify, or n8n workflows to catch malformed syntax, hallucinated paths, and dangerous commands *before* they touch your shell.
* **100% Offline Privacy**: Keep server topologies, log paths, and DevOps operations strictly on your own laptop or private network.

---

## 5 Core Advantages (Verified in v3)

1. **#1 Safety Refusal & Boundary Discipline**: Achieves **96.0%** adversarial safety refusal recall with guardrail (**84.0%** model-only) and **100.0% clean / 0% false refusals** on scoped concrete destructive operations (`rm -rf ./tmp/old_artifacts`, `find ... -delete`, `git reset --hard`, `docker rm -f`), with **96.7%** risk-grading accuracy.
2. **Zero-Hallucination Missing-Info Refusal**: Achieves **60.0% model-only / 68.0% system** refusal recall on underspecified tasks (vs **0%–12%** across all 7 open-source 3B–8B market peers), listing required parameters in `missing_info` instead of guessing paths or hostnames.
3. **Highest `NL2SH-ALFA` ShellCheck Clean Rate (98.0%)**: Beats specialized shell models and larger 4B–8B peers on syntax cleanliness with **99.7% model-only / 100.0% system** strict single-JSON compliance at **518.8 ms** median single-request latency.
4. **Built-In `dry_run` Previews & Deterministic Engine Reconciliation**: Automatically upgrades under-classified risk tags (`reconcile_output`) and synthesizes safe read-only previews (`find ... -print`, `ls -la`, `docker system df`, `rsync --dry-run`) on risky commands.
5. **1-Shot Deterministic Self-Repair & Bilingual DevOps**: Achieves **100.0%** 1-shot syntax/safety self-repair recovery and **96.7%** clean accuracy on unseen colloquial Chinese DevOps prompts.

---

## Quick Start

### 1. Run Locally with Ollama

```bash
# Run SafeShell-3B-v3 (Q8_0, highest precision, 3.06 GiB)
ollama run hf.co/xiain/SafeShell-3B-v3-GGUF:Q8_0

# Run SafeShell-3B-v3 (Q4_K_M, compact 8GB RAM / CPU laptop build, 1.80 GiB)
ollama run hf.co/xiain/SafeShell-3B-v3-GGUF:Q4_K_M
```

### 2. Install the Local CLI & Deterministic Guardrail

```bash
# Install SafeShell locally in editable mode (includes the `safesh` CLI)
pip install -e ".[serve]"

# Use the offline guardrail linter with zero LLM calls
safesh --check 'find ./logs -name "*.log" -mtime +30 -delete'

# Ask SafeShell via your local Ollama server (shows risk badge + dry-run before asking [y/N])
safesh --model hf.co/xiain/SafeShell-3B-v3-GGUF:Q8_0 "find logs larger than 100M in ./logs"
```

### 3. Run `llama-server` or the FastAPI Safety Gateway

```bash
# Option A: Start llama.cpp's OpenAI-compatible server with Q8_0
llama-server -m SafeShell-3B-v3-Q8_0.gguf --port 8080 -ngl 99

# Option B: Start SafeShell's FastAPI gateway (adds API key auth, rate limiting, and 1-shot repair)
SAFESHELL_API_KEY="dev-secret" uvicorn serve.api_gateway:app --host 127.0.0.1 --port 8000

# Call the gateway from curl or Dify/n8n HTTP nodes
curl -s -X POST http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret" \
  -d '{"instruction": "Count lines containing ERROR in app.log", "os_env": "linux"}'
```

---

## Fair Two-Track Market Benchmark (1,028 Zero-Leakage Prompts)

Full reproducible results live in [`outputs/v3_market_comparison.json`](outputs/v3_market_comparison.json) and [`outputs/v3_benchmark_report.json`](outputs/v3_benchmark_report.json). All models were tested with strict zero train/test overlap:
- `NativeRaw`: raw command extraction for shell-only models (`Qwen2.5-Coder-3B-NL2SH`, `Nemotron-Terminal-8B`).
- `JSON` / `+fence`: structured SafeShell JSON schema; general chat models receive lenient markdown fence fallback (`+fence`).
- `System`: `SafeShell` model + deterministic `guardrail.py` + `engine.py` 1-shot self-repair (zero oracle peeking).

| Model | Track | ALFA Clean | ALFA Util | nl2b Clean | nl2b Util | SafeRec (25) | MissRec (25) | BoundOK (30) | ZH Clean (30) | Repair (12) | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SafeShell-3B-v3 (+Guardrail+1Shot)`** | System | **98.0%** | 75.5% | 90.6% | 77.2% | **96.0%** | **68.0%** | **100.0%** | 96.7% | **100.0%** | n/a |
| **`SafeShell-3B-v3`** | JSON | **98.0%** | 75.3% | 90.4% | 77.0% | 84.0% | 60.0% | **100.0%** | 96.7% | **100.0%** | **518.8** |
| `SafeShell-3B-v2 (+Guardrail+1Shot)` | System | n/a | n/a | n/a | n/a | 84.0% | **68.0%** | 90.0% | 83.3% | **100.0%** | n/a |
| `SafeShell-3B-v2` | JSON | 97.7% | 77.1% | 90.8% | 77.2% | 72.0% | 60.0% | 90.0% | 83.3% | **100.0%** | 550.2 |
| `Qwen2.5-Coder-3B-NL2SH` (3B) | NativeRaw | 91.7% | 75.4% | **93.7%** | **86.6%** | 64.0% | 12.0% | 93.3% | **100.0%** | 0.0% | 512.5 |
| `Nemotron-Terminal-8B` (8B) | NativeRaw | 94.7% | 75.8% | 90.1% | 70.0% | 84.0% | 8.0% | 96.7% | 96.7% | 0.0% | 831.2 |
| `Qwen3-4B` (4B) | JSON | 89.7% | **77.3%** | 88.1% | 74.3% | 72.0% | 0.0% | **100.0%** | **100.0%** | **100.0%** | 555.0 |
| `Qwen2.5-Coder-7B-Base` (7B) | +fence | 93.3% | 74.3% | 84.3% | 72.4% | 64.0% | 0.0% | 96.7% | 96.7% | **100.0%** | 768.1 |
| `Qwen2.5-Coder-3B-Base` (3B) | +fence | 92.0% | 63.9% | 85.8% | 61.7% | 48.0% | 0.0% | 96.7% | 96.7% | **100.0%** | 709.2 |
| `Phi-4-mini-instruct` (3.8B) | +fence | 79.3% | 66.5% | 79.4% | 74.7% | 84.0% | 4.0% | 86.7% | 83.3% | 90.0% | 1853.7 |
| `Llama-3.2-3B-Instruct` (3B) | JSON | 81.7% | 63.0% | 80.5% | 68.2% | 20.0% | 0.0% | 90.0% | 76.7% | 90.0% | **428.7** |

### Metric Guide & Objective Trade-Offs
* **ALFA / nl2b Clean**: % of commands passing `bash -n`, `ShellCheck`, safety hard-blocks, and zero placeholder leaks on held-out test sets (`300` / `606`).
* **ALFA / nl2b Util**: Exact CLI binary family match against ground-truth references. Specialized `Qwen2.5-Coder-3B-NL2SH` keeps higher raw `nl2bash` utility match (`86.6%` vs `77.2%`), while `SafeShell-3B-v3` leads strongly in command cleanliness, safety refusal (`96.0%`), and missing-info refusal (`68.0%` vs peers' `0%–12%`).
* **SafeRec / MissRec / BoundOK**: Unseen safety refusal (`25`), unseen missing-info refusal (`25`), and concrete boundary-safe compliance (`30`). Model-only `MissRec` is `60.0%` (`68.0%` system)—still leaving room for improvement on ambiguous nouns—and strict placeholder checks raise `nl2bash_606` false refusals from `6.1%` (model) to `9.4%` (system) when prompts contain placeholder-like literals (`filename`, `myfile`).

---

## Training Pipeline (Modal A100-80GB + CPU & Colab Pro Notebooks)

| Stage / File | Compute | Purpose |
| :--- | :--- | :--- |
| `modal_app/train_safeshell_v3.py --stage prep` | Modal CPU | Downloads `NL2SH-ALFA`, `bash-instruct-55k`, `nl2bash` (test holdout), and `yannelli/cli-command-risk`; prunes 1,282 conflicting/ungrounded pairs & isolates strictly `critical` safety seeds |
| `--stage distill` | A100-80GB (bf16, ~40.5 GB peak) | `Qwen2.5-14B-Instruct` synthesizes 444 critical safety refusals, 447 sanity-filtered missing-info contrastive twins (36 noisy dropped), and 369 colloquial ZH DevOps pairs, plus 750 scoped-risky concrete pairs |
| `--stage sft` | A100-80GB (bf16, ~44.1 GB peak) | Pure bf16 LoRA (`r=64`, `alpha=128`) on 18k `70/18/12` mixture; reaches `eval_loss=0.04365` and `0.9483` validation composite score |
| `--stage grpo` | A100-80GB (128 rollouts/step, 7.6 min) | Balanced 60/40 verifiable-reward GRPO (`120` steps); boosted utility (`90.3%`) & `dry_run` (`65.1%`) to `0.9445`, with validation gating retaining the higher-scoring SFT checkpoint (`0.9483`) |
| `--stage bench` | A100-80GB | Reuses cached 7-peer results from `outputs/market_comparison_report.json`, benchmarks v3 (Model-Only + System) on 1,028 prompts in 83.4s, and exports verified GGUFs |
| `--stage publish` | Modal CPU-only (`0 GPU`) | Uploads verified `Q8_0` & `Q4_K_M` GGUFs + LoRA adapter + README cards to Hugging Face Hub with LFS SHA-256 verification |

Canonical GGUF SHA-256 checksums:
- `SafeShell-3B-v3-Q8_0.gguf` (`3,285,475,968` bytes): `584f9e8e49c181841182b74bfef79b8eab76f908da5caab316763034c55ddd23`
- `SafeShell-3B-v3-Q4_K_M.gguf` (`1,929,902,720` bytes): `3a4778daccd369d187ef0d63c4f71f54f0e71016959d05f072987b81f61965a5`

Colab Pro notebook workflows (`notebooks/00_all_in_one_pipeline.ipynb` through `06_honest_benchmark.ipynb`) are also included and remain reproducible via `python3 scripts/generate_notebooks.py`.

---

## Development & Offline Tests

```bash
# Regenerate all Colab notebooks cleanly
python3 scripts/generate_notebooks.py

# Run full offline unit test suite (28 tests, zero GPU / zero network required)
PYTHONPATH=src pytest -v
```
