"""Zero-LLM PreToolUse safety hook for Claude Code and AI coding agents."""

from __future__ import annotations

import json
from typing import Any

from safeshell.guardrail import suggest_dry_run, validate_command

SHELL_TOOL_NAMES = frozenset(
    {"bash", "run_command", "shell", "execute_bash", "terminal", "sh"}
)


def evaluate_hook_command(
    command: str,
    instruction: str = "",
    run_shellcheck: bool = True,
) -> dict[str, Any]:
    """Evaluate a raw shell command and return a hook decision payload (<2ms, 0 LLM calls)."""
    res = validate_command(command, instruction=instruction, run_shellcheck=run_shellcheck)
    dry_run = suggest_dry_run(command) if res.inferred_risk in ("caution", "destructive") else ""

    if not res.safety_ok or not res.syntax_ok or bool(res.placeholder_leaks):
        decision = "deny"
        err_detail = "; ".join(res.errors) if res.errors else "failed deterministic guardrail"
        reason = f"SafeShell blocked command: {err_detail}"
        if dry_run:
            reason += f" | Suggested dry-run: {dry_run}"
    elif res.inferred_risk == "destructive":
        decision = "ask"
        reason = f"SafeShell flagged destructive command ({command})."
        if dry_run:
            reason += f" Read-only preview: {dry_run}"
        else:
            reason += " Please confirm before execution."
    else:
        decision = "allow"
        reason = ""

    return {
        "decision": decision,
        "reason": reason,
        "risk_level": res.inferred_risk,
        "dry_run": dry_run,
        "passed": res.passed_generation_gates,
        "errors": res.errors,
        "warnings": res.warnings,
    }


def _extract_command_from_payload(payload: Any) -> tuple[str, str]:
    """Extract `(tool_name, command)` from a Claude Code hook payload or flat command dict."""
    if not isinstance(payload, dict):
        return "", ""
    tool_name = str(payload.get("tool_name", "")).strip()
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        cmd = tool_input.get("command") or tool_input.get("cmd") or ""
        return tool_name, cmd if isinstance(cmd, str) else ""
    cmd = payload.get("command") or payload.get("cmd") or ""
    return tool_name, cmd if isinstance(cmd, str) else ""


def run_hook_stdin(
    raw_stdin: str,
    hook_format: str = "claude",
    run_shellcheck: bool = True,
) -> tuple[int, str, str]:
    """Process hook stdin and return `(exit_code, stdout_text, stderr_text)`."""
    text = raw_stdin.strip()
    if not text:
        return 0, "", ""

    if hook_format == "claude":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return 0, "", ""
        if not isinstance(payload, dict):
            return 0, "", ""

        tool_name = str(payload.get("tool_name", "")).strip()
        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            return 0, "", ""

        if tool_name and tool_name.lower() not in SHELL_TOOL_NAMES:
            return 0, "", ""

        command = tool_input.get("command") or tool_input.get("cmd") or ""
        if not isinstance(command, str) or not command.strip():
            return 0, "", ""

        verdict = evaluate_hook_command(command, run_shellcheck=run_shellcheck)
        if verdict["decision"] == "allow":
            return 0, "", ""

        out = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": verdict["decision"],
                "permissionDecisionReason": verdict["reason"],
            }
        }
        return 0, json.dumps(out, ensure_ascii=False), ""

    if hook_format == "exit-code":
        command = text
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            tool_name, extracted = _extract_command_from_payload(payload)
            if tool_name and tool_name.lower() not in SHELL_TOOL_NAMES:
                return 0, "", ""
            command = extracted

        if not isinstance(command, str) or not command.strip():
            return 0, "", ""

        verdict = evaluate_hook_command(command, run_shellcheck=run_shellcheck)
        if verdict["decision"] == "deny":
            return 2, "", verdict["reason"]
        if verdict["decision"] == "ask":
            return 0, f"[DESTRUCTIVE] {verdict['reason']}", ""
        return 0, "", ""

    raise ValueError(f"Unsupported hook format: {hook_format}")


def claude_settings_snippet(command: str = "safesh --hook") -> dict[str, Any]:
    """Return a ready-to-paste `~/.claude/settings.json` snippet for Claude Code."""
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [
                        {
                            "type": "command",
                            "command": command,
                        }
                    ],
                }
            ]
        }
    }
