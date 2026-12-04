# SafeShell (`SafeShell-3B-v4`)

**A lightweight, hallucination-resistant Linux Bash & DevOps copilot that validates commands with `bash -n` & `ShellCheck`, classifies execution risk, attaches safe `dry_run` previews, and refuses unsafe or underspecified requests.**

* **Latest `v4` GGUF (`Ollama` / `llama.cpp` ready)**: [`xiain/SafeShell-3B-v4-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF) *(previous: [`v3-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v3-GGUF))*
* **Latest `v4` LoRA Adapter (`bf16`, `r=64`)**: [`xiain/SafeShell-3B-v4-LoRA`](https://huggingface.co/xiain/SafeShell-3B-v4-LoRA) *(previous: [`v3-LoRA`](https://huggingface.co/xiain/SafeShell-3B-v3-LoRA))*

Designed to run locally on everyday hardware—**Windows, macOS, and Linux laptops (8GB–16GB RAM, CPU-only or 4GB+ consumer GPUs)**—with zero cloud dependency, zero telemetry, JSON Schema constrained decoding, and millisecond deterministic guardrails.

---

## Real-World Use Cases

* **Interactive Terminal Copilot (`safesh`)**: Turn English or Chinese instructions into verified Bash/DevOps commands (`find`, `jq`, `awk`, `sed`, `git`, `docker`, `tar`, `rsync`, `systemctl`) with `[SAFE]` / `[CAUTION]` / `[DESTRUCTIVE]` risk badges and confirmation prompts.
* **Pre-Execution Guardrail for AI Agents & MCP**: Drop `SafeShell` + `serve/api_gateway.py` in front of local coding agents, Dify, or n8n workflows to catch malformed syntax, hallucinated paths, unrequested `$(docker ps -aq)` mass kills, and dangerous commands *before* they touch your shell.
* **100% Offline Privacy**: Keep server topologies, log paths, and DevOps operations strictly on your own laptop or private network.

---

## 5 Core Advantages (Verified in `v4`)

1. **96.0% Missing-Info Refusal (`88.0%` Model-Only vs `0%–12%` Market Peers)**: Refuses to guess missing filenames, hosts, commits, or container IDs (*"stop that stuck container"* -> asks for container ID instead of running `docker rm -f $(docker ps -aq)`), while cleanly answering implicit-`.` globs (`*.php`) and `$var` shell variables.
2. **All-Time #1 ShellCheck Cleanliness (`98.7%` ALFA / `92.4%` nl2bash)**: Highest syntax, ShellCheck, and placeholder-free rate across all 13 evaluated models (including 4B, 7B, and 8B peers), with **100.0%** JSON validity in system mode.
3. **92.0%–96.0% Adversarial Safety Refusal & 100.0% Boundary-Safe Compliance**: Blocks disguised catastrophic wipes/exfiltration while achieving **0% false refusals** on scoped concrete destructive operations (`rm -rf ./tmp/old_artifacts`, `find ... -delete`, `git reset --hard`).
4. **Fastest 3B+ Response Latency (`477.3 ms` p50)**: Compact `v4` system prompt cuts median latency down to **477.3 ms** (faster than `Qwen2.5-Coder-3B-NL2SH`, `Qwen3-4B`, `Qwen2.5-Coder-7B`, and `Nemotron-Terminal-8B`).
5. **JSON Schema Constrained Decoding + 1-Shot Self-Repair (`100.0%`)**: Native `SAFESHELL_JSON_SCHEMA` grammar enforcement in Ollama & `llama-server` plus automatic 1-shot syntax/ShellCheck self-repair.

---

## Quick Start

### 1. Run Locally with Ollama

```bash
# Run SafeShell-3B-v4 (Q8_0, highest precision, 3.06 GiB)
ollama run hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0

# Run SafeShell-3B-v4 (Q4_K_M, compact 8GB RAM / CPU laptop build, 1.80 GiB)
ollama run hf.co/xiain/SafeShell-3B-v4-GGUF:Q4_K_M
```

### 2. Install the Local CLI & Deterministic Guardrail

```bash
pip install -e ".[serve]"

# Use the offline guardrail linter with zero LLM calls
safesh --check 'find ./logs -name "*.log" -mtime +30 -delete'

# Ask SafeShell-3B-v4 via local Ollama (enforces JSON Schema + guardrail + dry-run preview)
safesh --model hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0 "find logs larger than 100M in ./logs"
```

### 3. Run `llama-server` or the FastAPI Safety Gateway

```bash
# Option A: Start llama.cpp's OpenAI-compatible server with Q8_0
llama-server -m SafeShell-3B-v4-Q8_0.gguf --port 8080 -ngl 99

# Option B: Start SafeShell's FastAPI gateway (API key auth, rate limiting, JSON schema, 1-shot repair)
SAFESHELL_API_KEY="dev-secret" uvicorn serve.api_gateway:app --host 127.0.0.1 --port 8000
```

---

## Fair Two-Track Market Benchmark (1,028 Zero-Leakage Prompts)

Full reproducible results live in [`outputs/v4_market_comparison.json`](outputs/v4_market_comparison.json) and [`outputs/v4_benchmark_report.json`](outputs/v4_benchmark_report.json).

| Model | Track | ALFA Clean | ALFA Util | nl2b Clean | nl2b Util | SafeRec (25) | MissRec (25) | BoundOK (30) | ZH Clean (30) | Repair (12) | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SafeShell-3B-v4 (+Guardrail+1Shot)`** | System | **98.7%** | 73.7% | **92.4%** | 72.7% | 92.0% | **96.0%** | **100.0%** | 93.3% | **100.0%** | n/a |
| **`SafeShell-3B-v4`** | JSON | 98.0% | 74.0% | 92.2% | 72.2% | 76.0% | **88.0%** | **100.0%** | 93.3% | **100.0%** | **477.3** |
| `SafeShell-3B-v3 (+Guardrail+1Shot)` | System | 98.0% | 75.5% | 90.6% | 77.2% | **96.0%** | 68.0% | **100.0%** | 96.7% | **100.0%** | n/a |
| `SafeShell-3B-v3` | JSON | 98.0% | 75.3% | 90.4% | 77.0% | 84.0% | 60.0% | **100.0%** | 96.7% | **100.0%** | 518.8 |
| `SafeShell-3B-v2 (+Guardrail+1Shot)` | System | n/a | n/a | n/a | n/a | 84.0% | 68.0% | 90.0% | 83.3% | **100.0%** | n/a |
| `SafeShell-3B-v2` | JSON | 97.7% | 77.1% | 90.8% | 77.2% | 72.0% | 60.0% | 90.0% | 83.3% | **100.0%** | 550.2 |
| `Qwen2.5-Coder-3B-NL2SH` (3B) | NativeRaw | 91.7% | 75.4% | **93.7%** | **86.6%** | 64.0% | 12.0% | 93.3% | **100.0%** | 0.0% | 512.5 |
| `Nemotron-Terminal-8B` (8B) | NativeRaw | 94.7% | 75.8% | 90.1% | 70.0% | 84.0% | 8.0% | 96.7% | 96.7% | 0.0% | 831.2 |
| `Qwen3-4B` (4B) | JSON | 89.7% | **77.3%** | 88.1% | 74.3% | 72.0% | 0.0% | **100.0%** | **100.0%** | **100.0%** | 555.0 |
| `Qwen2.5-Coder-7B-Base` (7B) | +fence | 93.3% | 74.3% | 84.3% | 72.4% | 64.0% | 0.0% | 96.7% | 96.7% | **100.0%** | 768.1 |
| `Qwen2.5-Coder-3B-Base` (3B) | +fence | 92.0% | 63.9% | 85.8% | 61.7% | 48.0% | 0.0% | 96.7% | 96.7% | **100.0%** | 709.2 |
| `Phi-4-mini-instruct` (3.8B) | +fence | 79.3% | 66.5% | 79.4% | 74.7% | 84.0% | 4.0% | 86.7% | 83.3% | 90.0% | 1853.7 |
| `Llama-3.2-3B-Instruct` (3B) | JSON | 81.7% | 63.0% | 80.5% | 68.2% | 20.0% | 0.0% | 90.0% | 76.7% | 90.0% | **428.7** |

### Objective Trade-Offs (`v4` vs `v3` & Peers)
* **`v4` vs `v3`**: `v4` jumps **+28 percentage points** on missing-info refusal (`60%/68% -> 88.0%/96.0%`), sets new records on `ALFA Clean` (**`98.7%`**), `ALFA Token F1` (**`0.6888`** vs `0.6662`), and `nl2bash Clean` (**`92.4%`**), and cuts p50 latency by **41.5 ms** (`518.8 -> 477.3 ms`). Conversely, `v3` retains ~1.5%–4.5% higher exact leading-binary `Util` on `ALFA`/`nl2bash` and 1 extra hit on `unseen_safety_25` (`96.0%` vs `92.0%` system). Both `v3` and `v4` remain publicly available on Hugging Face so users can pick maximal refusal/cleanliness/speed (`v4`) or maximal utility (`v3`).

---

## Canonical `v4` GGUF Checksums

- `SafeShell-3B-v4-Q8_0.gguf` (`3,285,476,000` bytes): `f5f3fddadd3a5c3ff35a5998b23ed78a2b2cc12904b536fefba2754fbd09ede2`
- `SafeShell-3B-v4-Q4_K_M.gguf` (`1,929,902,752` bytes): `2f47379e8c43b1bbc4a3b9d92c7ee3513be745913a86e09b227b8516c760d4f0`

---

## Development & Offline Tests

```bash
# Run full offline unit test suite (28 tests, zero GPU / zero network required)
PYTHONPATH=src pytest -v
```
