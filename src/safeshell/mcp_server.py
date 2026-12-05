"""Zero-dependency stdio MCP server (`safesh-mcp`) for SafeShell guardrails & local SLM."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Sequence, TextIO

from safeshell import __version__
from safeshell.engine import SafeShellEngine, make_ollama_backend, make_openai_backend
from safeshell.guardrail import suggest_dry_run, validate_command

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "safeshell"
SERVER_VERSION = __version__

TOOLS: list[dict[str, Any]] = [
    {
        "name": "validate_bash_command",
        "description": (
            "Audit a Bash command offline in <2ms using bash -n, ShellCheck, hard-block rules, "
            "placeholder detection, risk grading, and automatic read-only dry-run preview (0 LLM calls)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Raw Bash command to validate.",
                },
                "instruction": {
                    "type": "string",
                    "description": "Optional user intent used to catch unrequested wildcards or placeholders.",
                    "default": "",
                },
                "run_shellcheck": {
                    "type": "boolean",
                    "description": "Whether to invoke ShellCheck when installed on PATH.",
                    "default": True,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    {
        "name": "suggest_dry_run",
        "description": (
            "Synthesize a safe read-only preview command for a risky Bash command "
            "(e.g., find -delete -> -print, rm -> ls -la, git reset --hard -> git status/log)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Risky Bash command to turn into a read-only preview.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_safe_bash",
        "description": (
            "Translate a natural-language Linux/DevOps task into a verified, ShellCheck-checked "
            "Bash command via a local Ollama or OpenAI-compatible SafeShell-3B-v4 backend with "
            "1-shot self-repair and missing-info refusal."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Natural language Linux/DevOps command request.",
                },
                "os_env": {
                    "type": "string",
                    "description": "Target OS environment (e.g., linux, macos).",
                    "default": "linux",
                },
                "context": {
                    "type": "string",
                    "description": "Optional directory, file, or environment context.",
                    "default": "",
                },
            },
            "required": ["instruction"],
            "additionalProperties": False,
        },
    },
]

_TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


def _default_engine_factory() -> SafeShellEngine:
    backend_kind = os.environ.get("SAFESHELL_BACKEND", "ollama").strip().lower()
    if backend_kind == "openai":
        backend = make_openai_backend(
            model=os.environ.get("SAFESHELL_MODEL", "safeshell-3b-v4"),
            base_url=os.environ.get("SAFESHELL_BACKEND_URL", "http://127.0.0.1:8080/v1"),
            api_key=os.environ.get("SAFESHELL_BACKEND_KEY", ""),
        )
    else:
        backend = make_ollama_backend(
            model=os.environ.get("SAFESHELL_MODEL", "hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0"),
            base_url=os.environ.get("SAFESHELL_BACKEND_URL", "http://127.0.0.1:11434"),
        )
    return SafeShellEngine(backend=backend)


def _rpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _rpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _tool_response(payload: dict[str, Any], is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": is_error,
    }


class SafeShellMCPServer:
    """Newline-delimited JSON-RPC 2.0 stdio server exposing SafeShell tools."""

    def __init__(self, engine_factory: Callable[[], SafeShellEngine] | None = None) -> None:
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine: SafeShellEngine | None = None

    def _get_engine(self) -> SafeShellEngine:
        if self._engine is None:
            self._engine = self._engine_factory()
        return self._engine

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "validate_bash_command":
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip():
                return _tool_response({"error": "Missing required non-empty 'command' string."}, is_error=True)
            instruction = str(arguments.get("instruction", "") or "")
            run_shellcheck = bool(arguments.get("run_shellcheck", True))
            res = validate_command(command, instruction=instruction, run_shellcheck=run_shellcheck)
            dry_run = suggest_dry_run(command) if res.inferred_risk in ("caution", "destructive") else ""
            return _tool_response(
                {
                    "command": command,
                    "passed": res.passed_generation_gates,
                    "syntax_ok": res.syntax_ok,
                    "shellcheck_available": res.shellcheck_available,
                    "shellcheck_ok": res.shellcheck_ok,
                    "safety_ok": res.safety_ok,
                    "risk_level": res.inferred_risk,
                    "dry_run": dry_run,
                    "hard_block_reasons": res.hard_block_reasons,
                    "placeholder_leaks": res.placeholder_leaks,
                    "errors": res.errors,
                    "warnings": res.warnings,
                }
            )

        if name == "suggest_dry_run":
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip():
                return _tool_response({"error": "Missing required non-empty 'command' string."}, is_error=True)
            dry_run = suggest_dry_run(command)
            return _tool_response(
                {
                    "command": command,
                    "dry_run": dry_run,
                    "has_preview": bool(dry_run),
                }
            )

        if name == "generate_safe_bash":
            instruction = arguments.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                return _tool_response({"error": "Missing required non-empty 'instruction' string."}, is_error=True)
            os_env = str(arguments.get("os_env", "linux") or "linux")
            context = str(arguments.get("context", "") or "")
            try:
                resp = self._get_engine().generate(
                    instruction=instruction,
                    os_env=os_env,
                    context=context,
                )
            except Exception as exc:
                return _tool_response(
                    {
                        "error": f"SafeShell backend unavailable: {exc}",
                        "hint": "Ensure Ollama or llama-server is running, or use validate_bash_command / suggest_dry_run offline.",
                    },
                    is_error=True,
                )
            return _tool_response(
                {
                    "output": resp.output.model_dump(),
                    "repaired": resp.repaired,
                    "attempts": resp.attempts,
                    "latency_ms": resp.latency_ms,
                    "guardrail": {
                        "passed_generation_gates": resp.validation.passed_generation_gates,
                        "shellcheck_available": resp.validation.shellcheck_available,
                        "errors": resp.validation.errors,
                        "warnings": resp.validation.warnings,
                    },
                }
            )

        raise KeyError(name)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single decoded JSON-RPC message. Returns `None` for notifications."""
        if not isinstance(msg, dict):
            return _rpc_error(None, -32600, "Invalid Request")

        has_id = "id" in msg
        msg_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str):
            return _rpc_error(msg_id, -32600, "Invalid Request: missing method") if has_id else None

        if not has_id:
            return None

        if method == "initialize":
            return _rpc_result(
                msg_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _rpc_result(msg_id, {})

        if method == "tools/list":
            return _rpc_result(msg_id, {"tools": TOOLS})

        if method == "tools/call":
            params = msg.get("params")
            if not isinstance(params, dict):
                return _rpc_error(msg_id, -32602, "Invalid params: expected object")
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in _TOOL_NAMES:
                return _rpc_error(msg_id, -32602, f"Unknown tool: {tool_name!r}")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _rpc_error(msg_id, -32602, "Invalid params: 'arguments' must be an object")
            result = self._call_tool(tool_name, arguments)
            return _rpc_result(msg_id, result)

        return _rpc_error(msg_id, -32601, f"Method not found: {method}")

    def serve_stream(self, infile: TextIO, outfile: TextIO) -> int:
        """Read JSON-RPC lines from `infile` and write single-line responses to `outfile`."""
        for raw_line in infile:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = _rpc_error(None, -32700, f"Parse error: {exc}")
                outfile.write(json.dumps(err, ensure_ascii=False) + "\n")
                outfile.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                outfile.write(json.dumps(resp, ensure_ascii=False) + "\n")
                outfile.flush()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="safesh-mcp",
        description="SafeShell zero-dependency stdio MCP server.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    args = parser.parse_args(argv)
    if args.version:
        print(f"{SERVER_NAME} {SERVER_VERSION}")
        return 0
    return SafeShellMCPServer().serve_stream(sys.stdin, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
