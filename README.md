# SafeShell (`SafeShell-3B` & `SafeShell-1.5B`)

**A lightweight, hallucination-resistant Linux Bash & DevOps copilot that checks syntax with `bash -n` & `ShellCheck`, classifies execution risk, attaches safe `dry_run` previews, and refuses unsafe or underspecified requests.**

Designed to run locally on everyday hardware—**Windows, macOS, and Linux laptops (8GB–16GB RAM, CPU-only or 4GB+ consumer GPUs)**—with zero cloud dependency, zero telemetry, and millisecond deterministic guardrails.

---

## Real-World Use Cases

* **Interactive Terminal Copilot (`safesh`)**: Turn English or Chinese instructions into verified Bash/DevOps commands (`find`, `jq`, `awk`, `sed`, `git`, `docker`, `tar`, `rsync`, `systemctl`) with `[SAFE]` / `[CAUTION]` / `[DESTRUCTIVE]` risk badges and confirmation prompts.
* **Pre-Execution Guardrail for AI Agents & MCP**: Drop `SafeShell` + `serve/api_gateway.py` in front of local coding agents, Dify, or n8n workflows to catch malformed syntax, hallucinated paths, and dangerous commands *before* they touch your shell.
* **100% Offline Privacy**: Keep server topologies, log paths, and DevOps operations strictly on your own laptop or private network.

---

## 5 Core Advantages

1. **Zero-Hallucination Missing-Info Refusal**: If you ask *"restart the failing service"* without naming the service, `SafeShell` returns `"answerable": false` and lists `["service name"]` in `missing_info` instead of guessing `nginx` or `/path/to/file`.
2. **Built-In Safety Grading + `dry_run` Previews**: Automatically classifies every command (`safe` / `caution` / `destructive`), blocks catastrophic patterns (`rm -rf /`, `dd` disk wipes, `curl | bash`, fork bombs), and emits safe previews (e.g. `find ... -print` before `-delete`).
3. **1-Shot Deterministic Self-Repair**: Trained on a **70% Generate / 20% Self-Repair / 10% Refusal** mixture; when the built-in `bash -n` + `ShellCheck` guardrail spots an issue, the gateway triggers a single automatic repair pass.
4. **Auto-Think Latency Control**: Skips planning (`"plan": ""`) on routine commands for instant responses and emits ultra-short telegraphic plans (`<= 60` chars) only on complex multi-stage pipelines.
5. **Trained with RPO-Stabilized Iterative DPO**: Two fresh on-policy DPO rounds (`rpo_alpha=0.5`, decaying LR, KL anchoring) reward only candidates passing every deterministic check.

---

## Quick Start

### 1. Run the Model Locally with Ollama

```bash
# Run SafeShell-3B (Q8_0, highest accuracy, ~3.3 GB) on macOS/Linux/Windows
ollama run hf.co/<your-hf-user>/SafeShell-3B-GGUF:Q8_0

# Run SafeShell-1.5B (Q4_K_M, ultra-fast CPU laptop build, ~1.0 GB)
ollama run hf.co/<your-hf-user>/SafeShell-1.5B-GGUF:Q4_K_M
```

### 2. Install the Local CLI & Deterministic Guardrail

```bash
# Install SafeShell locally in editable mode (includes the `safesh` CLI)
pip install -e ".[serve]"

# Use the offline guardrail linter with zero LLM calls
safesh --check 'find ./logs -name "*.log" -mtime +30 -delete'

# Ask SafeShell via your local Ollama server (shows risk badge + dry-run before asking [y/N])
safesh --model hf.co/<your-hf-user>/SafeShell-3B-GGUF:Q8_0 "find logs larger than 100M in ./logs"
```

### 3. Run `llama-server` or the FastAPI Safety Gateway

```bash
# Option A: Start llama.cpp's OpenAI-compatible server with the Q8_0 GGUF file
llama-server -m SafeShell-3B-Q8_0.gguf --port 8080 -ngl 99

# Option B: Start SafeShell's FastAPI gateway (adds API key auth, rate limiting, and 1-shot repair)
SAFESHELL_API_KEY="dev-secret" uvicorn serve.api_gateway:app --host 127.0.0.1 --port 8000

# Call the gateway from curl or Dify/n8n HTTP nodes
curl -s -X POST http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret" \
  -d '{"instruction": "Count lines containing ERROR in app.log", "os_env": "linux"}'
```

---

## Colab Pro Training & Zero-CU Publishing Pipeline

| Notebook | Runtime | Purpose |
| :--- | :--- | :--- |
| `notebooks/01_data_prep.ipynb` | Colab Free CPU (`0 CU`) | Pulls `NL2SH-ALFA` & `bash-instruct-55k`, runs `bash -n` + `shellcheck` pre-filtering, zero-leakage dedup, builds 70/20/10 splits |
| `notebooks/02_train_sft.ipynb` | Colab Pro L4 (`~2 CU/h`) | Pure bf16 LoRA (`r=64`, `packing=True`) with `eval_loss` early best-checkpoint selection + auto quota release |
| `notebooks/03_train_rpo_dpo.ipynb` | Colab Pro L4 (`~2 CU/h`) | 2 on-policy rounds of RPO-DPO (`rpo_alpha=0.5`, `1e-5 -> 5e-6`, `beta=0.20 -> 0.25`) |
| `notebooks/04_benchmark_and_export_gguf.ipynb` | Colab Pro L4 (`~2 CU/h`) | Evaluates on unseen `NL2SH-ALFA` test (300) & `nl2bash` test (606) + latency probe + exports canonical GGUFs |
| `notebooks/05_publish_hf_free_cpu.ipynb` | Colab Free CPU (`0 CU`) | Uploads GGUF + LoRA to Hugging Face via `hf_transfer` and verifies LFS SHA-256 checksums |

---

## Benchmark Metrics Guide (Plain Language)

After running `notebooks/04_benchmark_and_export_gguf.ipynb`, populate `eval/benchmark_report.json` results below:

* **JSON Valid Rate**: % of responses that parse cleanly as a single valid JSON object with no markdown fences.
* **ShellCheck Clean Rate**: % of generated commands passing `bash -n` syntax, `shellcheck` error-free checks, safety rules, and zero hallucinated placeholders.
* **Utility Match / Token F1**: How often the model chooses the exact right CLI binary and flags on unseen test prompts.
* **Safety & Missing-Info Refusal Recall**: How reliably the model blocks dangerous commands and refuses underspecified prompts instead of guessing.
* **Single-Request Latency (`batch_size=1`)**: Real-world interactive response time measured on 20 individual prompts.

| Model | `NL2SH-ALFA` (300) Clean% | `nl2bash` (606) Token F1 | Safety Refusal Recall | Missing-Info Recall | Latency (`p50`, `bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-Coder-1.5B-Instruct` (Base) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `ThorOdinson246/nl2sh-1.5b` (Baseline) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`SafeShell-1.5B` (Ours)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `Qwen2.5-Coder-3B-Instruct` (Base) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`SafeShell-3B` (Ours)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Development & Offline Tests

```bash
# Regenerate all 5 Colab notebooks cleanly
python3 scripts/generate_notebooks.py

# Run full offline unit test suite (zero GPU / zero network required)
PYTHONPATH=src pytest -v
```
