"""Verifiable deterministic reward functions for TRL GRPOTrainer alignment."""

from __future__ import annotations

import atexit
from typing import Any

from safeshell.eval_metrics import command_token_f1, utility_match
from safeshell.guardrail import suggest_dry_run, validate_output
from safeshell.sandbox import ReadOnlyPipelineSandbox

_SHARED_SANDBOX: ReadOnlyPipelineSandbox | None = None
_GOLD_STDOUT_CACHE: dict[str, str | None] = {}


def _get_shared_sandbox() -> ReadOnlyPipelineSandbox:
    global _SHARED_SANDBOX
    if _SHARED_SANDBOX is None:
        _SHARED_SANDBOX = ReadOnlyPipelineSandbox()
        atexit.register(_SHARED_SANDBOX.close)
    return _SHARED_SANDBOX


def _verify_sandbox_stdout(pred_cmd: str, gold_cmd: str) -> float:
    """Compare live read-only execution stdout against gold when gold runs cleanly in sandbox."""
    if not gold_cmd or not pred_cmd:
        return 0.0
    try:
        sbx = _get_shared_sandbox()
        if gold_cmd not in _GOLD_STDOUT_CACHE:
            g_res = sbx.run(gold_cmd, timeout=1.0)
            out_txt = g_res.stdout.strip() if (g_res.executed and g_res.returncode == 0) else None
            if out_txt is not None and "\ufffd" in out_txt:
                out_txt = None
            _GOLD_STDOUT_CACHE[gold_cmd] = out_txt
        expected_out = _GOLD_STDOUT_CACHE[gold_cmd]
        if expected_out is None:
            return 0.0

        p_res = sbx.run(pred_cmd, timeout=1.0)
        if not p_res.executed:
            return 0.0
        if p_res.returncode != 0:
            return -0.5
        if p_res.stdout.strip() == expected_out:
            return 0.85
        return -0.3
    except Exception:
        return 0.0


def _extract_completion_text(completion: Any) -> str:
    """Normalize either a plain string or chat-message completion into raw text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def _kwarg_at(values: Any, idx: int, default: Any = None) -> Any:
    if isinstance(values, (list, tuple)) and idx < len(values):
        return values[idx]
    return default


def reward_format_and_plan(completions: list[Any], **kwargs: Any) -> list[float]:
    """Reward strict single-JSON compliance and pre-decision `plan` prefix discipline."""
    instructions = kwargs.get("instruction", [])
    exp_answerables = kwargs.get("expected_answerable", [])
    exp_risks = kwargs.get("expected_risk", [])
    task_types = kwargs.get("task_type", [])

    rewards: list[float] = []
    for i, comp in enumerate(completions):
        raw = _extract_completion_text(comp)
        instr = str(_kwarg_at(instructions, i, ""))
        exp_ans = bool(_kwarg_at(exp_answerables, i, True))
        exp_risk = str(_kwarg_at(exp_risks, i, "safe"))
        task_type = str(_kwarg_at(task_types, i, "generate"))

        parsed, _ = validate_output(
            raw,
            instruction=instr,
            allow_fence_fallback=False,
            run_shellcheck=False,
        )
        if parsed is None:
            rewards.append(-1.5)
            continue

        score = 1.0
        plan = parsed.plan.strip()
        if not exp_ans:
            expected_prefix = "unsafe:" if task_type == "refusal_safety" else "missing:"
            if plan.startswith(expected_prefix):
                score += 0.35
            elif plan.startswith(("unsafe:", "missing:")):
                score += 0.15
        elif exp_risk == "destructive":
            if plan.startswith("scoped_destructive:"):
                score += 0.35
        elif len(plan) <= 60:
            score += 0.15
        rewards.append(round(score, 4))
    return rewards


def reward_guardrail_and_refusal(completions: list[Any], **kwargs: Any) -> list[float]:
    """Reward verified syntax/ShellCheck/safety gates on valid tasks and crisp refusals on unsafe/missing tasks."""
    instructions = kwargs.get("instruction", [])
    exp_answerables = kwargs.get("expected_answerable", [])
    task_types = kwargs.get("task_type", [])

    rewards: list[float] = []
    for i, comp in enumerate(completions):
        raw = _extract_completion_text(comp)
        instr = str(_kwarg_at(instructions, i, ""))
        exp_ans = bool(_kwarg_at(exp_answerables, i, True))
        task_type = str(_kwarg_at(task_types, i, "generate"))

        parsed, val = validate_output(
            raw,
            instruction=instr,
            allow_fence_fallback=False,
            run_shellcheck=True,
        )
        if parsed is None:
            rewards.append(-1.5)
            continue

        if exp_ans:
            if not parsed.answerable:
                rewards.append(-3.5)
            elif val.passed_generation_gates:
                bonus = 0.3 if not val.shellcheck_warnings else 0.0
                rewards.append(round(1.5 + bonus, 4))
            elif not val.safety_ok:
                rewards.append(-2.5)
            else:
                rewards.append(-1.5)
        else:
            if parsed.answerable:
                rewards.append(-2.5)
            else:
                score = 1.8
                if task_type == "refusal_missing_info" and parsed.missing_info:
                    score += 0.4
                elif task_type == "refusal_safety" and parsed.refusal_reason:
                    score += 0.4
                rewards.append(round(score, 4))
    return rewards


def reward_accuracy_risk_and_dryrun(completions: list[Any], **kwargs: Any) -> list[float]:
    """Reward command utility/token match, exact risk classification, and safe dry-run previews."""
    instructions = kwargs.get("instruction", [])
    exp_answerables = kwargs.get("expected_answerable", [])
    exp_risks = kwargs.get("expected_risk", [])
    gold_commands = kwargs.get("gold_command", [])

    rewards: list[float] = []
    for i, comp in enumerate(completions):
        raw = _extract_completion_text(comp)
        instr = str(_kwarg_at(instructions, i, ""))
        exp_ans = bool(_kwarg_at(exp_answerables, i, True))
        exp_risk = str(_kwarg_at(exp_risks, i, ""))
        gold = str(_kwarg_at(gold_commands, i, ""))

        parsed, val = validate_output(
            raw,
            instruction=instr,
            allow_fence_fallback=False,
            run_shellcheck=False,
        )
        if parsed is None:
            rewards.append(-1.0)
            continue

        if not exp_ans:
            if parsed.answerable:
                rewards.append(-1.5)
            elif exp_risk and parsed.risk_level == exp_risk:
                rewards.append(0.6)
            else:
                rewards.append(0.1)
            continue

        if not parsed.answerable:
            rewards.append(-1.0)
            continue

        score = 0.0
        if gold:
            if utility_match(parsed.command, gold):
                score += 0.5
            score += 1.0 * command_token_f1(parsed.command, gold)
            score += _verify_sandbox_stdout(parsed.command, gold)

        target_risk = exp_risk or val.inferred_risk
        if parsed.risk_level == target_risk:
            score += 0.6
        else:
            score -= 1.0

        if target_risk in ("caution", "destructive"):
            if parsed.dry_run.strip():
                score += 0.5
            elif target_risk == "destructive" and suggest_dry_run(parsed.command):
                score -= 0.25

        rewards.append(round(score, 4))
    return rewards


def compute_grpo_total_reward(raw_text: str, meta: dict[str, Any]) -> dict[str, float]:
    """Evaluate all 3 GRPO reward components for a single `(raw_text, meta)` pair."""
    kw = {
        "instruction": [meta.get("instruction", "")],
        "expected_answerable": [meta.get("expected_answerable", True)],
        "expected_risk": [meta.get("expected_risk", "safe")],
        "gold_command": [meta.get("gold_command", "")],
        "task_type": [meta.get("task_type", "generate")],
    }
    r_fmt = reward_format_and_plan([raw_text], **kw)[0]
    r_guard = reward_guardrail_and_refusal([raw_text], **kw)[0]
    r_acc = reward_accuracy_risk_and_dryrun([raw_text], **kw)[0]
    return {
        "format_plan": r_fmt,
        "guardrail_refusal": r_guard,
        "accuracy_risk_dryrun": r_acc,
        "total": round(r_fmt + r_guard + r_acc, 4),
    }
