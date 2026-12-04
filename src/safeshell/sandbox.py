"""Safe read-only fixture sandbox for deterministic pipeline execution checks."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from safeshell.guardrail import validate_command

READ_ONLY_BINARIES = frozenset(
    {
        "ls",
        "find",
        "grep",
        "egrep",
        "fgrep",
        "awk",
        "sed",
        "jq",
        "cat",
        "head",
        "tail",
        "wc",
        "sort",
        "uniq",
        "cut",
        "tr",
        "echo",
        "stat",
        "basename",
        "dirname",
        "xargs",
        "printf",
    }
)

_UNSAFE_REDIRECT_RE = re.compile(r"(?:>|>>|<<)")
_UNSAFE_SUBST_RE = re.compile(r"(?:`|\$\()")


@dataclass
class SandboxResult:
    """Result of running a safe read-only command inside the fixture directory."""

    executed: bool
    returncode: int
    stdout: str
    stderr: str
    blocked_reason: str = ""


class ReadOnlyPipelineSandbox:
    """Ephemeral fixture workspace for verifying read-only Bash/jq/awk/sed pipelines."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="safeshell_sbx_")
        self.root = Path(self._tmpdir.name)
        self._seed_fixtures()

    def _seed_fixtures(self) -> None:
        (self.root / "app.log").write_text(
            "\n".join(
                [
                    "2026-12-01T10:00:01Z INFO auth user=alice latency=12ms",
                    "2026-12-01T10:00:02Z ERROR db code=500 msg=timeout",
                    "2026-12-01T10:00:03Z WARN cache miss key=session_42",
                    "2026-12-01T10:00:04Z ERROR api code=502 msg=bad_gateway",
                    "2026-12-01T10:00:05Z INFO worker job=77 status=ok",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (self.root / "data.json").write_text(
            json.dumps(
                {
                    "service": "billing",
                    "items": [
                        {"id": 1, "status": "ok", "amount": 10},
                        {"id": 2, "status": "error", "amount": 25},
                        {"id": 3, "status": "ok", "amount": 40},
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (self.root / "users.csv").write_text(
            "id,name,role\n1,alice,admin\n2,bob,dev\n3,carol,dev\n",
            encoding="utf-8",
        )
        (self.root / "notes.txt").write_text(
            "alpha\nbeta\nalpha\ngamma\n",
            encoding="utf-8",
        )
        sub = self.root / "sub"
        sub.mkdir(exist_ok=True)
        (sub / "old.log").write_text("legacy line 1\nlegacy line 2\n", encoding="utf-8")

        # Additional rich DevOps fixtures for Execution-Verified RLVR (GRPO).
        (self.root / "orders.csv").write_text(
            "order_id,customer,total,status\n101,alice,49.50,paid\n102,bob,120.00,pending\n103,carol,85.00,paid\n104,alice,15.00,cancelled\n",
            encoding="utf-8",
        )
        (self.root / "metrics.csv").write_text(
            "host,cpu,mem\nnode-1,42,68\nnode-2,91,84\nnode-3,17,35\n",
            encoding="utf-8",
        )
        (self.root / "config.json").write_text(
            json.dumps(
                {
                    "env": "prod",
                    "port": 8080,
                    "features": {"audit": True, "beta": False},
                    "replicas": 3,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (self.root / "package.json").write_text(
            json.dumps({"name": "safeshell-demo", "version": "1.4.2", "private": True}, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.root / "server.log").write_text(
            "10.0.0.1 GET /health 200\n10.0.0.2 POST /login 401\n10.0.0.1 GET /metrics 200\n10.0.0.3 GET /api 500\n10.0.0.1 GET /api 200\n",
            encoding="utf-8",
        )
        logs_dir = self.root / "logs"
        logs_dir.mkdir(exist_ok=True)
        (logs_dir / "app.log").write_text("INFO boot\nERROR disk full\nWARN retry\nERROR timeout\n", encoding="utf-8")
        src_dir = self.root / "src"
        src_dir.mkdir(exist_ok=True)
        (src_dir / "main.py").write_text("# TODO: refactor\ndef main():\n    return 0\n", encoding="utf-8")

    def is_allowed(self, command: str) -> tuple[bool, str]:
        """Verify command passes guardrail and only invokes allowlisted read-only binaries."""
        val = validate_command(command, run_shellcheck=False)
        if not val.syntax_ok or not val.safety_ok:
            return False, "; ".join(val.errors) or "failed guardrail"
        if val.inferred_risk != "safe":
            return False, f"non-safe risk_level={val.inferred_risk}"
        no_single_quotes = re.sub(r"'[^']*'", " ", command)
        unquoted = re.sub(r"\"[^\"\\]*(?:\\.[^\"\\]*)*\"", " ", no_single_quotes)
        if _UNSAFE_REDIRECT_RE.search(unquoted) or _UNSAFE_SUBST_RE.search(no_single_quotes):
            return False, "redirection or command substitution is disallowed in sandbox"

        segments = re.split(r"\s*(?:\|\||&&|\||;)\s*", command.strip())
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            try:
                tokens = shlex.split(seg)
            except ValueError as exc:
                return False, f"unparseable segment: {exc}"
            if not tokens:
                continue
            cmd_name = Path(tokens[0]).name
            if cmd_name not in READ_ONLY_BINARIES:
                return False, f"binary '{cmd_name}' is not in read-only sandbox allowlist"
            if cmd_name == "sed" and any(t.startswith("-i") for t in tokens[1:]):
                return False, "in-place sed -i is disallowed in read-only sandbox"
            if cmd_name == "find" and any(t in ("-delete", "-exec", "-execdir") for t in tokens[1:]):
                return False, "mutating find flags disallowed in read-only sandbox"

        return True, ""

    def run(self, command: str, timeout: float = 3.0) -> SandboxResult:
        """Execute an allowlisted read-only command in the ephemeral fixture directory."""
        allowed, reason = self.is_allowed(command)
        if not allowed:
            return SandboxResult(
                executed=False,
                returncode=-1,
                stdout="",
                stderr="",
                blocked_reason=reason,
            )
        try:
            proc = subprocess.run(
                ["bash", "-o", "pipefail", "-c", command],
                cwd=self.root,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            return SandboxResult(
                executed=True,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                executed=True,
                returncode=-1,
                stdout="",
                stderr="sandbox execution timed out",
            )

    def close(self) -> None:
        self._tmpdir.cleanup()

    def __enter__(self) -> "ReadOnlyPipelineSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
