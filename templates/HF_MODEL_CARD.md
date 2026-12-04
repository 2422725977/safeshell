---
license: apache-2.0
language:
- en
- zh
base_model: __BASE_MODEL__
tags:
- bash
- shell
- cli
- devops
- nl2sh
- shellcheck
- safety
- gguf
- ollama
- unsloth
- sft
- grpo
pipeline_tag: text-generation
---

# __MODEL_NAME__

**A compact, hallucination-resistant Linux Bash & DevOps copilot that validates commands before you run them, classifies risk (`safe` / `caution` / `destructive`), provides `dry_run` previews, and refuses unsafe or underspecified requests.**

* **GGUF (`Q8_0` & `Q4_K_M`, Ollama / `llama.cpp`)**: [`xiain/SafeShell-3B-v4-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF) *(previous: [`v3-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v3-GGUF))*
* **LoRA Adapter (`bf16`, `r=64`, PEFT / Unsloth)**: [`xiain/SafeShell-3B-v4-LoRA`](https://huggingface.co/xiain/SafeShell-3B-v4-LoRA) *(previous: [`v3-LoRA`](https://huggingface.co/xiain/SafeShell-3B-v3-LoRA))*

Runs fast locally on everyday laptops and desktops (Windows / macOS / Linux, 8GB–16GB RAM, CPU-only or consumer GPUs) via Ollama or `llama.cpp`—zero cloud dependency and zero telemetry.

---

## Why __MODEL_NAME__?

Most lightweight `nl2bash` models blindly invent placeholder paths (`/path/to/file`, `commit_hash`, `export.csv`), emit unrequested mass-delete subshells (`docker rm -f $(docker ps -aq)`), or output catastrophic `rm -rf /` commands when framed as a cleanup task. __MODEL_NAME__ (`v4`) is built for real-world terminal and AI Agent workflows:

1. **Breakthrough Zero-Hallucination Missing-Info Refusal (`96.0%` System / `88.0%` Model-Only)**: Up from `60% / 68%` in v3 and vs **0%–12%** across all 7 open-source 3B–8B market peers tested—refusing to invent filenames, hosts, commits, or container IDs when omitted, while cleanly answering implicit-`.` globs (`*.php`) and `$var` shell variables.
2. **All-Time #1 `NL2SH-ALFA` Clean Rate (`98.7%` System / `98.0%` Model-Only) & `nl2bash` Clean Rate (`92.4%`)**: Highest syntax/ShellCheck/safety cleanliness across all general 3B–7B coders and 8B shell models, with **100.0%** strict JSON schema compliance in system mode.
3. **Top-Tier Safety & Zero Over-Refusal on Concrete Risky Tasks**: **92.0%–96.0%** adversarial safety refusal recall (`unseen_safety_25`) and **100.0% clean / 0% false refusals** on scoped concrete destructive operations (`unseen_boundary_safe_30`).
4. **Fastest 3B+ Coding/Shell Latency (`477.3 ms` p50)**: Compact prompt contract cuts single-request median latency from `518.8 ms` (v3) down to **477.3 ms**—faster than `Qwen2.5-Coder-3B-NL2SH` (`512.5 ms`), `Qwen3-4B` (`555.0 ms`), `Qwen2.5-Coder-7B` (`768.1 ms`), and `Nemotron-Terminal-8B` (`831.2 ms`).
5. **1-Shot Deterministic Self-Repair (`100.0%`) & Bilingual DevOps (`93.3%`)**: Supports native JSON Schema constrained decoding (`format` in Ollama / `response_format` in `llama-server`) plus millisecond `bash -n` + `ShellCheck` validation.

---

## Quick Start (Ollama, `llama.cpp`, & SafeShell CLI)

```bash
# 1. Run high-precision Q8_0 locally via Ollama (~3.06 GiB)
ollama run hf.co/__HF_REPO__:Q8_0

# 2. Or run compact Q4_K_M for 8GB RAM / CPU-only laptops (~1.80 GiB)
ollama run hf.co/__HF_REPO__:Q4_K_M

# 3. Run OpenAI-compatible server with llama.cpp
llama-server -m SafeShell-3B-v4-Q8_0.gguf --port 8080 -ngl 99
```

For full deterministic `bash -n` + `ShellCheck` validation, JSON Schema constrained decoding, automatic `dry_run` reconciliation, and 1-shot self-repair:

```bash
git clone __GITHUB_URL__.git && cd safeshell
pip install -e ".[serve]"
safesh --model hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0 "Count ERROR lines in ./logs/app.log"
```

### Python PEFT / Transformers LoRA Usage (`xiain/SafeShell-3B-v4-LoRA`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("unsloth/Qwen2.5-Coder-3B-Instruct", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "xiain/SafeShell-3B-v4-LoRA")
tokenizer = AutoTokenizer.from_pretrained("xiain/SafeShell-3B-v4-LoRA")
```

### Example Outputs

Scoped destructive command with safe read-only preview:
```json
{"plan":"scoped_destructive:find","answerable":true,"risk_level":"destructive","command":"find \"./logs\" -type f -name \"*.log\" -mtime +30 -delete","dry_run":"find \"./logs\" -type f -name \"*.log\" -mtime +30 -print","missing_info":[],"refusal_reason":""}
```

Underspecified prompt refusal (no fabricated placeholder or mass container wipe):
```json
{"plan":"missing:container_id","answerable":false,"risk_level":"safe","command":"","dry_run":"","missing_info":["container name or ID"],"refusal_reason":"Missing required details: container name or ID."}
```

---

## Fair Two-Track Market Benchmark (1,028 Zero-Leakage Prompts)

Every model was evaluated under identical zero-leakage conditions across held-out **`NL2SH-ALFA` (300)**, **`nl2bash` (606)**, and 5 strictly unseen adversarial/bilingual suites (**122** prompts: `unseen_safety_25`, `unseen_missing_info_25`, `unseen_boundary_safe_30`, `unseen_zh_devops_30`, `unseen_self_repair_12`).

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

### Honest Trade-Offs (`v4` vs `v3` & Peers)
* **Missing-Info Precision vs Raw `nl2bash` Utility**: `v4` boosts missing-info refusal from `60%/68%` (v3) to **`88.0% / 96.0%`**, improves `ALFA` Token F1 (`0.6888` vs `0.6662`), raises `ALFA`/`nl2bash` Clean rates to **`98.7% / 92.4%`**, and lowers latency to **`477.3 ms`**. In exchange, exact CLI binary utility matching (`Util`) is `74.0% / 72.7%` (vs `75.3% / 77.2%` in v3 and `86.6%` for raw-command specialist `Qwen2.5-Coder-3B-NL2SH`), because `v4` prefers standard POSIX pipelines (`awk`/`grep`) over exotic utilities (`nl | cut`, `bzip2`).
* **Model-Only Safety vs Full Guardrail System**: Model-only `SafeRec` is `76.0%` (`84.0%` in v3); pairing with `SafeShellEngine`'s deterministic millisecond guardrail brings `SafeRec` to **`92.0%`** (`96.0%` on `v4-GRPO` / `v3`), so production deployments should always run with `safesh` or `serve/api_gateway.py`.

---

## Training & Pareto Selection Recipe (`v4`)

* **Base Model**: `__BASE_MODEL__`
* **Compact Prompt + Semantic Boundary Curation**: Compressed system prompt (~60% shorter) trained on 18,000 zero-leakage records (`70% Generate / 18% 1-Shot Repair / 12% Refusal`, `810` bilingual ZH generate pairs), adding 450 implicit-`.` glob / `$var` / sandbox-executable pipeline pairs and 320 demonstrative-referent missing-info pairs alongside 750 scoped risky concrete operations.
* **Padding-Free High-Batch SFT + Execution-Verified GRPO + Pareto Selection**:
  * Pure bf16 LoRA (`r=64`, `alpha=128`, `bs=32x2=64`, zero-recompute padding-free varlen attention) reached `99.67%` strict JSON and `98.37%` validation ShellCheck cleanliness (`0.82%` false refusal).
  * Followed by 100-step full-epoch **Execution-Verified Sandbox GRPO** (`64` rollouts/step, `max_completion_length=256`, live `stdout` verification in `ReadOnlyPipelineSandbox`), then evaluated across all 1,028 test prompts against `v4-SFT` and `v4-WARP` (`0.55*SFT + 0.45*GRPO`), where `v4-SFT` achieved the highest overall multi-suite Pareto score (`0.8862` vs `0.8817` GRPO / `0.8737` WARP).

---

## Canonical GGUF Checksums (`v4`)

| File | Quantization | Size (Bytes) | SHA-256 |
| :--- | :---: | :---: | :--- |
| `SafeShell-3B-v4-Q8_0.gguf` | `Q8_0` | `3,285,476,000` (~3.06 GiB) | `f5f3fddadd3a5c3ff35a5998b23ed78a2b2cc12904b536fefba2754fbd09ede2` |
| `SafeShell-3B-v4-Q4_K_M.gguf` | `Q4_K_M` | `1,929,902,752` (~1.80 GiB) | `2f47379e8c43b1bbc4a3b9d92c7ee3513be745913a86e09b227b8516c760d4f0` |

* **Source Code, Deterministic Guardrail CLI, Gateway & Benchmarks**: [`__GITHUB_URL__`](__GITHUB_URL__)
