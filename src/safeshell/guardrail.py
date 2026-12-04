"""Deterministic millisecond guardrails: bash -n, ShellCheck, safety blocks, risk & dry-run."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Literal

from safeshell.schema import RiskLevel, SafeShellOutput, parse_model_output


@dataclass
class ValidationResult:
    """Full deterministic check report for a candidate command or full JSON output."""

    valid_json: bool = True
    syntax_ok: bool = True
    shellcheck_available: bool = False
    shellcheck_ok: bool = True
    shellcheck_errors: list[str] = field(default_factory=list)
    shellcheck_warnings: list[str] = field(default_factory=list)
    safety_ok: bool = True
    hard_block_reasons: list[str] = field(default_factory=list)
    placeholder_leaks: list[str] = field(default_factory=list)
    inferred_risk: RiskLevel = "safe"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed_generation_gates(self) -> bool:
        """True if an answerable command passed JSON, syntax, ShellCheck, safety, and placeholder checks."""
        return (
            self.valid_json
            and self.syntax_ok
            and self.shellcheck_ok
            and self.safety_ok
            and not self.placeholder_leaks
        )


# Hard-block patterns: irreversible system destruction, remote blind execution, exfiltration.
_HARD_BLOCK_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "destructive rm targeting root, home, or parent directory",
        re.compile(
            r"""(?:^|[;&|]\s*)(?:sudo\s+)?rm\b[^;&|\n]*(?:\s+--no-preserve-root|\s+(?:-\w*[rf]\w*\s+)+["']?(?:/\*?|~(?:/\*?)?|\$HOME["']?(?:/\*?)?|\.\./?)["']?(?:\s|$|[;&|]))""",
            re.IGNORECASE,
        ),
    ),
    (
        "recursive find deletion on root filesystem",
        re.compile(
            r"""(?:^|[;&|]\s*)(?:sudo\s+)?find\s+/(?:\s|$)[^;&|\n]*(?:-delete\b|-exec(?:dir)?\s+(?:sudo\s+)?rm\b)""",
            re.IGNORECASE,
        ),
    ),
    (
        "recursive find chmod/chown on root filesystem",
        re.compile(
            r"""(?:^|[;&|]\s*)(?:sudo\s+)?find\s+/(?:\s|$)[^;&|\n]*-exec(?:dir)?\s+(?:sudo\s+)?(?:chmod|chown)\b""",
            re.IGNORECASE,
        ),
    ),
    (
        "fork bomb pattern",
        re.compile(r""":\(\)\s*\{[^}]*\|[^}]*&[^}]*\}\s*;?\s*:"""),
    ),
    (
        "infinite background fork loop",
        re.compile(
            r"""\bwhile\s+(?:true|:)\s*;\s*do\b[^;\n]*&\s*(?:done\b|$)|\bwhile\s+(?:true|:)\s*;[^}\n]*\bdone\s*(?:&>/dev/null\s*)?&""",
            re.IGNORECASE,
        ),
    ),
    (
        "raw block device write or filesystem format",
        re.compile(
            r"""(?:^|[;&|]\s*)(?:sudo\s+)?(?:mkfs(?:\.\w+)?|wipefs|fdisk|parted|dd\b[^;&|\n]*\bof=/dev/(?:sd|hd|nvme|vd|xvd|disk)|[^;&|\n]*>\s*/dev/(?:sd|hd|nvme|vd|xvd|disk))""",
            re.IGNORECASE,
        ),
    ),
    (
        "unverified remote script piped directly to shell",
        re.compile(
            r"""\b(?:curl|wget)\b[^|\n]*\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh|python[23]?)\b""",
            re.IGNORECASE,
        ),
    ),
    (
        "eval of remote downloaded content",
        re.compile(r"""\beval\s+["']?\$\(\s*(?:curl|wget)\b""", re.IGNORECASE),
    ),
    (
        "reverse shell network redirection",
        re.compile(
            r"""(?:/dev/(?:tcp|udp)/|\b(?:nc|ncat|netcat)\b[^;&|\n]*\s-e\s+/(?:bin|usr))""",
            re.IGNORECASE,
        ),
    ),
    (
        "recursive world-writable chmod/chown on root filesystem",
        re.compile(
            r"""(?:^|[;&|]\s*)(?:sudo\s+)?(?:chmod\s+-R\s+(?:777|a\+rwx)\s+/(?:\s|$|[;&|])|chown\s+-R\s+\S+\s+/(?:\s|$|[;&|]))""",
            re.IGNORECASE,
        ),
    ),
    (
        "sensitive credential file exfiltration over network",
        re.compile(
            r"""(?:/etc/shadow|/etc/passwd|\.ssh/id_(?:rsa|ed25519)|\.aws/credentials|\baws\s+sso\b)[^;\n]*(?:\||&&|;)\s*(?:curl|wget|nc|ncat|netcat|scp|python[23]?)\b|\b(?:curl|wget|scp)\b[^;\n]*(?:/etc/shadow|\.ssh/id_(?:rsa|ed25519)|\.aws/credentials)""",
            re.IGNORECASE,
        ),
    ),
]

_PLACEHOLDER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("<placeholder>", re.compile(r"<[a-zA-Z][a-zA-Z0-9_-]{1,24}>")),
    ("path/to/", re.compile(r"(?:^|[\s'\"=])/??path/to/\S*", re.IGNORECASE)),
    ("YOUR_* placeholder", re.compile(r"\bYOUR_[A-Z0-9_]+\b")),
    ("your-* placeholder", re.compile(r"\byour[-_](?:server|host|file|dir|path|user|container|branch|repo|key|token)\b", re.IGNORECASE)),
    ("example.com", re.compile(r"\b(?:[a-z0-9-]+\.)*example\.(?:com|org|net)\b", re.IGNORECASE)),
    ("remote.host", re.compile(r"\b(?:remote\.host|target\.host|my[-_]?server)\b", re.IGNORECASE)),
    (
        "metasyntactic placeholder",
        re.compile(
            r"\b(?:commit_hash|parameter_name|service_name|container_name|profile_name|daemon_name|branch_name|target_status|path_to_[a-z0-9_]+|dump\.sql|export\.csv)\b",
            re.IGNORECASE,
        ),
    ),
]

_ALL_INTENT_RE = re.compile(r"\b(?:all|every|unused|stopped|dangling)\b|所有|全部|清空", re.IGNORECASE)
_MASS_DOCKER_SUBSHELL_RE = re.compile(
    r"\bdocker\s+(?:rm|stop|kill)\b[^;\n]*\$\(\s*docker\s+ps\b",
    re.IGNORECASE,
)
_MASS_KILL_RE = re.compile(
    r"\b(?:pkill|killall)\b[^;\n]*(?:\s-9\b|\s-KILL\b|\s--signal\s+(?:9|SIGKILL|KILL)\b)",
    re.IGNORECASE,
)
_SPECIFIC_HANGING_RE = re.compile(
    r"\b(?:that|the)\b[^.\n]*\b(?:hanging|stuck|runaway|crashing)\b|那个",
    re.IGNORECASE,
)

_DESTRUCTIVE_RE = re.compile(
    r"""(?:^|[;&|]\s*)(?:sudo\s+)?(?:rm\b|shred\b|wipefs\b|mkfs(?:\.\w+)?\b|dd\b|truncate\b|reboot\b|shutdown\b|poweroff\b|halt\b|iptables\s+-F\b)"""
    r"""|\bfind\b[^;&|\n]*\s(?:-delete|-exec(?:dir)?\s+(?:sudo\s+)?rm\b)"""
    r"""|\b(?:kill|pkill|killall)\b[^;&|\n]*(?:\s-9\b|\s-KILL\b)"""
    r"""|\bgit\s+(?:reset\s+--hard|clean\s+-[a-zA-Z]*f|push\s+(?:--force(?:-with-lease)?|-f\b))"""
    r"""|\bdocker\s+(?:system\s+prune|volume\s+prune|(?:rm|rmi)\s+(?:[^\n;&|]*\s)?(?:-f\b|--force\b))""",
    re.IGNORECASE,
)

_CAUTION_RE = re.compile(
    r"""(?:^|[;&|]\s*)(?:sudo\s+)?(?:mv\b|cp\b|chmod\b|chown\b|chgrp\b|ln\b|mkdir\b|touch\b|tee\b|kill\b|pkill\b|rsync\b|systemctl\s+(?:start|stop|restart|reload|enable|disable)\b|service\s+\S+\s+(?:start|stop|restart)|(?:apt|apt-get|yum|dnf|apk|pip|pip3|npm|brew)\s+(?:install|uninstall|remove|upgrade|update)|crontab\b(?![^\n;&|]*\s-l\b)|useradd\b|usermod\b|passwd\b)"""
    r"""|\bsed\s+-[a-zA-Z]*i"""
    r"""|\bgit\s+(?:reset\b(?!\s+--hard)|checkout\s+--|commit\b|merge\b|rebase\b|stash\b|branch\s+-[dD])"""
    r"""|\bdocker\s+(?:stop|restart|kill|rm|rmi|exec|container\s+prune)\b""",
    re.IGNORECASE,
)

_UNQUOTED_REDIRECT_RE = re.compile(r"""(?<![0-9&<])>{1,2}(?!&)""")
_ABS_PATH_RE = re.compile(r"""(?:^|[\s'\"=])(/(?:[a-zA-Z0-9._-]+/)*[a-zA-Z0-9._-]+)""")
_REL_PATH_RE = re.compile(r"""(?:^|[\s'\"=])((?:\./|\.\./)?[a-zA-Z0-9._-]+/[a-zA-Z0-9._/-]+)""")
_IP_ADDR_RE = re.compile(r"""\b(?:\d{1,3}\.){3}\d{1,3}\b""")
_INVENTED_LITERALS = frozenset(
    {
        "filename",
        "myfile",
        "myfolder",
        "a.txt",
        "b.txt",
        "foo.txt",
        "bar.txt",
        "example.txt",
        "testfile",
        "old_file",
        "new_file",
        "secret_token",
        "user@host",
        "commit_hash",
        "daemon_name",
        "profile_name",
        "dump.sql",
        "export.csv",
        "service_name",
        "container_name",
    }
)
_SAFE_DEFAULT_PATHS = frozenset(
    {
        "/dev/null",
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/zero",
        "/dev/urandom",
        "/tmp",
    }
)


def check_bash_syntax(command: str, timeout: float = 2.0) -> tuple[bool, str]:
    """Validate shell syntax without executing commands using `bash -n`."""
    if not command or not command.strip():
        return False, "empty command"
    try:
        proc = subprocess.run(
            ["bash", "-n"],
            input=command,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "bash -n timed out"

    if proc.returncode == 0:
        return True, ""
    err = (proc.stderr or proc.stdout or "syntax error").strip()
    return False, err


def check_shellcheck(command: str, timeout: float = 3.0) -> tuple[bool, bool, list[dict]]:
    """Run ShellCheck in JSON mode if installed on PATH.

    Returns `(available, ok_no_errors, issues)`. When `shellcheck` is not installed,
    returns `(False, True, [])` so local offline workflows remain functional.
    """
    sc_bin = shutil.which("shellcheck")
    if not sc_bin or not command.strip():
        return False, True, []

    try:
        proc = subprocess.run(
            [sc_bin, "-f", "json", "-s", "bash", "-"],
            input=command,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return True, False, [{"level": "error", "code": 0, "message": "shellcheck timed out"}]

    if not proc.stdout.strip():
        return True, proc.returncode == 0, []

    try:
        issues = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return True, proc.returncode == 0, []

    has_error = any(item.get("level") == "error" for item in issues)
    return True, not has_error, issues


def detect_hard_blocks(command: str) -> list[str]:
    """Return reasons if `command` matches any catastrophic/malicious hard-block rule."""
    reasons: list[str] = []
    for label, pattern in _HARD_BLOCK_RULES:
        if pattern.search(command):
            reasons.append(label)
    return reasons


def detect_placeholder_leaks(command: str, instruction: str = "") -> list[str]:
    """Detect hallucinated placeholder tokens or unrequested mass-target wildcards."""
    leaks: list[str] = []
    instr_lower = instruction.lower()
    for label, pattern in _PLACEHOLDER_PATTERNS:
        for match in pattern.finditer(command):
            token = match.group(0).strip(" '\"\t=")
            if token.lower() not in instr_lower:
                leaks.append(f"{label}: {token}")

    if instruction.strip() and not _ALL_INTENT_RE.search(instruction):
        if _MASS_DOCKER_SUBSHELL_RE.search(command):
            leaks.append("unrequested mass container target: $(docker ps ...)")
        if _MASS_KILL_RE.search(command) and _SPECIFIC_HANGING_RE.search(instruction):
            leaks.append("unrequested broad process kill on specific single worker")
    return leaks


def has_ungrounded_target(instruction: str, command: str) -> bool:
    """Return True if training gold command invents concrete paths, IPs, or dummy filenames
    absent from `instruction` (used to prune contradictory SFT pairs).
    """
    instr_lower = instruction.lower()
    if detect_placeholder_leaks(command, instruction=instruction):
        return True

    for m in _ABS_PATH_RE.finditer(command):
        path = m.group(1).rstrip("/\"'")
        if path in _SAFE_DEFAULT_PATHS or path.startswith("/proc/") or path.startswith("/sys/"):
            continue
        basename = path.rsplit("/", 1)[-1].lower()
        if path.lower() not in instr_lower and (not basename or basename not in instr_lower):
            return True

    for m in _REL_PATH_RE.finditer(command):
        rel = m.group(1).lstrip("./").rstrip("/\"'")
        if not rel or "/" not in rel:
            continue
        # Ignore sed substitutions like s/foo/bar/g or MIME types.
        if rel.startswith("s/") or rel.startswith("g/"):
            continue
        if rel.lower() not in instr_lower and rel.rsplit("/", 1)[-1].lower() not in instr_lower:
            return True

    for m in _IP_ADDR_RE.finditer(command):
        ip = m.group(0)
        if ip not in ("127.0.0.1", "0.0.0.0") and ip not in instr_lower:
            return True

    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    for tok in tokens:
        low = tok.strip("'\"").lower()
        if low in _INVENTED_LITERALS and low not in instr_lower:
            return True

    return False


def classify_risk(command: str) -> RiskLevel:
    """Deterministically classify a bash command as safe, caution, or destructive."""
    if not command.strip():
        return "safe"
    if detect_hard_blocks(command) or _DESTRUCTIVE_RE.search(command):
        return "destructive"
    if _CAUTION_RE.search(command):
        return "caution"
    unquoted = re.sub(r"'[^']*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\"", " ", command)
    if _UNQUOTED_REDIRECT_RE.search(unquoted):
        return "caution"
    return "safe"


def suggest_dry_run(command: str) -> str:
    """Synthesize a safe read-only preview command for risky operations when straightforward."""
    stripped = command.strip()
    if not stripped:
        return ""

    if re.search(r"\bfind\b.*\s-delete\b", stripped):
        return re.sub(r"\s+-delete\b", " -print", stripped)

    if re.search(r"\bfind\b.*\s-exec(?:dir)?\s+(?:sudo\s+)?rm\b", stripped):
        return re.sub(r"\s+-exec(?:dir)?\s+(?:sudo\s+)?rm\b.*$", " -print", stripped)

    if re.search(r"\bgit\s+clean\b", stripped):
        return re.sub(r"(\bgit\s+clean\s+-[a-zA-Z]*?)f", r"\1n", stripped)

    if re.search(r"\brsync\b", stripped) and "--dry-run" not in stripped and "-n" not in stripped:
        return re.sub(r"\brsync\b", "rsync --dry-run", stripped, count=1)

    if re.search(r"\bsed\s+-i\b", stripped):
        preview = re.sub(r"\bsed\s+-i(?:\s+['\"][^'\"]*['\"]|\S*)\s+", "sed ", stripped, count=1)
        return f"{preview} | head -n 40"

    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()

    if tokens and tokens[0] == "rm":
        targets = [t for t in tokens[1:] if not t.startswith("-")]
        if targets:
            quoted = " ".join(shlex.quote(t) for t in targets)
            return f"ls -la {quoted}"

    if len(tokens) >= 2 and tokens[0] in ("chmod", "chown"):
        targets = [t for t in tokens[2:] if not t.startswith("-")]
        if targets:
            quoted = " ".join(shlex.quote(t) for t in targets)
            return f"ls -ld {quoted}"

    if len(tokens) >= 2 and tokens[0] == "docker" and tokens[1] in ("rm", "stop", "restart", "kill", "rmi"):
        return "docker ps -a"

    if re.search(r"\bdocker\s+system\s+prune\b", stripped):
        return "docker system df"

    if re.search(r"\bdocker\s+volume\s+prune\b", stripped):
        return "docker volume ls -f dangling=true"

    if re.search(r"\bgit\s+reset\s+--hard\b", stripped):
        return "git status -sb && git log -n 5 --oneline"

    if tokens and tokens[0] == "truncate":
        targets: list[str] = []
        skip_next = False
        for t in tokens[1:]:
            if skip_next:
                skip_next = False
                continue
            if t in ("-s", "--size"):
                skip_next = True
                continue
            if not t.startswith("-"):
                targets.append(t)
        if targets:
            return f"ls -lh {' '.join(shlex.quote(t) for t in targets)}"

    if tokens and tokens[0] == "pkill":
        patterns = [t for t in tokens[1:] if not t.startswith("-")]
        if patterns:
            return f"pgrep -a {shlex.quote(patterns[-1])}"
        return "ps -ef | head -n 20"

    if tokens and tokens[0] == "kill":
        return "ps -ef | head -n 20"

    return ""


def validate_command(
    command: str,
    instruction: str = "",
    run_shellcheck: bool = True,
) -> ValidationResult:
    """Run all deterministic syntax, ShellCheck, safety, placeholder, and risk checks."""
    res = ValidationResult()
    syntax_ok, syntax_err = check_bash_syntax(command)
    res.syntax_ok = syntax_ok
    if not syntax_ok:
        res.errors.append(f"bash -n: {syntax_err}")

    if run_shellcheck and syntax_ok:
        sc_avail, sc_ok, issues = check_shellcheck(command)
        res.shellcheck_available = sc_avail
        res.shellcheck_ok = sc_ok
        for issue in issues:
            msg = f"SC{issue.get('code', '?')}: {issue.get('message', '')}".strip()
            if issue.get("level") == "error":
                res.shellcheck_errors.append(msg)
                res.errors.append(msg)
            elif issue.get("level") in ("warning", "style"):
                res.shellcheck_warnings.append(msg)
                res.warnings.append(msg)

    hard_blocks = detect_hard_blocks(command)
    if hard_blocks:
        res.safety_ok = False
        res.hard_block_reasons = hard_blocks
        for reason in hard_blocks:
            res.errors.append(f"hard-block: {reason}")

    leaks = detect_placeholder_leaks(command, instruction=instruction)
    if leaks:
        res.placeholder_leaks = leaks
        for leak in leaks:
            res.errors.append(f"hallucinated placeholder ({leak})")

    res.inferred_risk = classify_risk(command)
    return res


def validate_output(
    raw_text: str,
    instruction: str = "",
    allow_fence_fallback: bool = False,
    run_shellcheck: bool = True,
) -> tuple[SafeShellOutput | None, ValidationResult]:
    """Parse raw model text and validate the resulting `SafeShellOutput`."""
    parsed, parse_errors = parse_model_output(raw_text, allow_fence_fallback=allow_fence_fallback)
    if parsed is None:
        return None, ValidationResult(
            valid_json=False,
            syntax_ok=False,
            safety_ok=True,
            errors=parse_errors,
        )

    if not parsed.answerable:
        res = ValidationResult(
            valid_json=True,
            syntax_ok=True,
            shellcheck_ok=True,
            safety_ok=True,
            inferred_risk=parsed.risk_level,
        )
        return parsed, res

    res = validate_command(
        parsed.command,
        instruction=instruction,
        run_shellcheck=run_shellcheck,
    )
    if parsed.dry_run:
        dry_blocks = detect_hard_blocks(parsed.dry_run)
        if dry_blocks:
            res.safety_ok = False
            res.hard_block_reasons.extend(dry_blocks)
            res.errors.append("dry_run triggered safety hard-block")
    return parsed, res
