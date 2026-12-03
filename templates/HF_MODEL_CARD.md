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
- dpo
pipeline_tag: text-generation
---

# __MODEL_NAME__

**A compact, hallucination-resistant Linux Bash & DevOps copilot that validates commands before you run them, classifies risk (`safe` / `caution` / `destructive`), provides `dry_run` previews, and refuses unsafe or underspecified requests.**

Runs fast on everyday laptops and desktops (Windows / macOS / Linux, 8GB–16GB RAM, CPU-only or 4GB+ consumer GPUs) via Ollama or `llama.cpp`—no cloud API key required and zero telemetry leaves your machine.

---

## Why __MODEL_NAME__?

Most lightweight `nl2bash` models blindly guess missing paths, emit fragile unquoted pipelines, or output destructive `rm -rf` commands without warning. __MODEL_NAME__ is built for real-world terminal and AI Agent workflows:

1. **Zero-Hallucination Refusal**: Missing a filename, server IP, or container name? Returns `"answerable": false` with `missing_info` instead of inventing `/path/to/file`.
2. **Built-In Safety & Dry-Run Previews**: Automatically labels every command as `safe`, `caution`, or `destructive`, attaches safe read-only `dry_run` previews (e.g. `find ... -print` before `-delete`), and blocks catastrophic operations.
3. **ShellCheck-Clean & Auto-Repairable**: Pre-filtered with `bash -n` + `shellcheck` and aligned with RPO-stabilized iterative DPO; natively supports 1-shot self-repair when fed compiler/linter errors.
4. **Auto-Think Latency Optimization**: Skips reasoning (`"plan": ""`) on routine single commands and reserves ultra-short telegraphic plans (`<= 60` chars) for multi-stage pipelines.
5. **100% Private Local Execution**: Compact GGUF sizes (`~1.0GB–3.3GB`) run smoothly on CPU laptops, mini-PCs, CI runners, and local Dify/n8n/MCP workflows.

---

## Quick Start (Ollama & `llama.cpp`)

```bash
# Run the high-accuracy Q8_0 build in one command via Ollama
ollama run hf.co/__HF_REPO__:Q8_0

# Or run the ultra-compact Q4_K_M build for 8GB RAM / CPU-only laptops
ollama run hf.co/__HF_REPO__:Q4_K_M
```

### Example Structured JSON Output

```json
{"plan":"","answerable":true,"risk_level":"destructive","command":"find \"./logs\" -type f -name \"*.log\" -mtime +30 -delete","dry_run":"find \"./logs\" -type f -name \"*.log\" -mtime +30 -print","missing_info":[],"refusal_reason":""}
```

### Missing-Info Refusal Example

```json
{"plan":"","answerable":false,"risk_level":"safe","command":"","dry_run":"","missing_info":["container name or ID"],"refusal_reason":"Docker container name or ID is missing."}
```

---

## Training & Alignment Recipe

* **Base Model**: `__BASE_MODEL__`
* **SFT**: Pure bf16 LoRA (`r=64`, `alpha=128`, `packing=True`) trained on a curated **70% Generate / 20% 1-Shot Self-Repair / 10% Refusal** mixture (`NL2SH-ALFA` + `F-A-I-L/bash-instruct-55k` + bilingual EN/ZH DevOps & safety sets, strictly deduplicated against unseen test sets).
* **Alignment**: 2 rounds of on-policy **RPO-stabilized Iterative DPO** (`rpo_alpha=0.5`, decaying LR `1e-5 -> 5e-6`, `beta=0.20 -> 0.25`, `max_grad_norm=0.5`) gated by deterministic `bash -n`, `shellcheck`, safety hard-blocks, and placeholder checks.
* **Source Code, Guardrail CLI & Gateway**: [`__GITHUB_URL__`](__GITHUB_URL__)
