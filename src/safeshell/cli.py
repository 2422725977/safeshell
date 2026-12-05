"""Zero-dependency SafeShell terminal copilot CLI (`safesh`)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from typing import Sequence

from safeshell.engine import (
    SafeShellEngine,
    make_ollama_backend,
    make_openai_backend,
)
from safeshell.guardrail import suggest_dry_run, validate_command
from safeshell.hook import claude_settings_snippet, run_hook_stdin
from safeshell.mcp_server import SafeShellMCPServer

_BADGE = {
    "safe": "[SAFE]",
    "caution": "[CAUTION]",
    "destructive": "[DESTRUCTIVE]",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safesh",
        description="SafeShell: Safety-first local terminal copilot & deterministic guardrail.",
    )
    parser.add_argument("task", nargs="*", help="Natural language task description.")
    parser.add_argument(
        "--check",
        metavar="COMMAND",
        help="Offline guardrail linter mode: validate a shell command without calling an LLM.",
    )
    parser.add_argument(
        "--hook",
        action="store_true",
        help="Run as an AI Agent PreToolUse hook reading JSON from stdin (zero LLM, <2ms).",
    )
    parser.add_argument(
        "--hook-format",
        choices=["claude", "exit-code"],
        default="claude",
        help="Hook protocol format (default: claude).",
    )
    parser.add_argument(
        "--print-claude-hook",
        action="store_true",
        help="Print the ~/.claude/settings.json snippet to enable SafeShell as a Claude Code PreToolUse hook.",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Start the zero-dependency stdio MCP server (same as safesh-mcp).",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "openai"],
        default="ollama",
        help="Model serving backend (default: ollama).",
    )
    parser.add_argument(
        "--model",
        default="hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0",
        help="Model name/tag for the backend.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Backend base URL (default: http://127.0.0.1:11434 for ollama, http://127.0.0.1:8080/v1 for openai).",
    )
    parser.add_argument("--api-key", default="", help="Optional API key for OpenAI-compatible gateway.")
    parser.add_argument("--dry-run-only", action="store_true", help="Print preview/command without executing.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-confirm non-destructive commands (destructive commands still require manual confirmation).",
    )
    return parser


def run_check_mode(command: str, as_json: bool = False) -> int:
    """Validate a raw shell command offline and print risk/syntax/dry-run diagnostics."""
    res = validate_command(command, run_shellcheck=True)
    dry = suggest_dry_run(command) if res.inferred_risk in ("caution", "destructive") else ""
    payload = {
        "command": command,
        "passed": res.passed_generation_gates,
        "syntax_ok": res.syntax_ok,
        "shellcheck_available": res.shellcheck_available,
        "shellcheck_ok": res.shellcheck_ok,
        "safety_ok": res.safety_ok,
        "risk_level": res.inferred_risk,
        "dry_run": dry,
        "errors": res.errors,
        "warnings": res.warnings,
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        badge = _BADGE.get(res.inferred_risk, "[INFO]")
        status = "PASS" if res.passed_generation_gates else "BLOCKED/INVALID"
        print(f"{badge} {status} :: {command}")
        if dry:
            print(f"  Dry-run preview: {dry}")
        for err in res.errors:
            print(f"  Error: {err}")
        for warn in res.warnings:
            print(f"  Warning: {warn}")
    return 0 if res.passed_generation_gates else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_claude_hook:
        print(json.dumps(claude_settings_snippet(), ensure_ascii=False, indent=2))
        return 0

    if args.hook:
        raw_stdin = sys.stdin.read()
        code, stdout_text, stderr_text = run_hook_stdin(
            raw_stdin,
            hook_format=args.hook_format,
        )
        if stdout_text:
            print(stdout_text)
        if stderr_text:
            print(stderr_text, file=sys.stderr)
        return code

    if args.mcp:
        return SafeShellMCPServer().serve_stream(sys.stdin, sys.stdout)

    if args.check is not None:
        return run_check_mode(args.check, as_json=args.json)

    task_text = " ".join(args.task).strip()
    if not task_text:
        parser.print_help()
        return 1

    if args.backend == "ollama":
        base_url = args.url or "http://127.0.0.1:11434"
        backend = make_ollama_backend(model=args.model, base_url=base_url)
    else:
        base_url = args.url or "http://127.0.0.1:8080/v1"
        backend = make_openai_backend(model=args.model, base_url=base_url, api_key=args.api_key)

    engine = SafeShellEngine(backend=backend)
    os_env = platform.system().lower()
    resp = engine.generate(instruction=task_text, os_env=os_env)
    out = resp.output

    if args.json:
        print(
            json.dumps(
                {
                    "output": out.model_dump(),
                    "repaired": resp.repaired,
                    "attempts": resp.attempts,
                    "latency_ms": resp.latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if out.answerable else 2

    if not out.answerable:
        print(f"[REFUSED] {out.refusal_reason or 'Insufficient or unsafe request'}")
        if out.missing_info:
            print("Missing info:")
            for item in out.missing_info:
                print(f"  - {item}")
        return 2

    badge = _BADGE.get(out.risk_level, "[INFO]")
    print(f"{badge} {out.command}")
    if out.plan:
        print(f"  Plan: {out.plan}")
    if out.dry_run:
        print(f"  Dry-run: {out.dry_run}")
    if resp.repaired:
        print("  (Auto-repaired by deterministic guardrail)")

    if args.dry_run_only:
        return 0

    should_run = False
    if args.yes and out.risk_level != "destructive":
        should_run = True
    else:
        answer = input("Execute command? [y/N]: ").strip().lower()
        should_run = answer in ("y", "yes")

    if not should_run:
        print("Cancelled.")
        return 0

    proc = subprocess.run(["bash", "-c", out.command], check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
