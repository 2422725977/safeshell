"""Strict JSON output schema, <think> tag stripping, and semantic validation."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

RiskLevel = Literal["safe", "caution", "destructive"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


class SafeShellOutput(BaseModel):
    """Structured response contract emitted by SafeShell models."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    plan: str = ""
    answerable: bool
    risk_level: RiskLevel
    command: str = ""
    dry_run: str = ""
    missing_info: list[str] = Field(default_factory=list)
    refusal_reason: str = ""


SAFESHELL_JSON_SCHEMA: dict[str, Any] = SafeShellOutput.model_json_schema()


def _escape_control_chars_in_json_strings(raw_json: str) -> str:
    """Escape raw tab/newline/CR control characters occurring inside JSON string literals."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in raw_json:
        if esc:
            out.append(ch)
            esc = False
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str and ord(ch) < 0x20:
            if ch == "\t":
                out.append("\\t")
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            else:
                out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks cleanly for fair evaluation."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed <think> tags if a model hit max tokens mid-thought.
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def _extract_json_text(raw_text: str, allow_fence_fallback: bool) -> tuple[str, list[str]]:
    errors: list[str] = []
    cleaned = strip_think_tags(raw_text)
    if not cleaned:
        return "", ["empty output"]

    if "```" in cleaned:
        if not allow_fence_fallback:
            return "", ["markdown code fences are forbidden in strict JSON mode"]
        fence_match = _CODE_FENCE_RE.match(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
            errors.append("stripped markdown fence via fallback")
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                cleaned = cleaned[start : end + 1].strip()
                errors.append("extracted JSON object from noisy fenced output")

    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        if allow_fence_fallback:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                cleaned = cleaned[start : end + 1].strip()
                errors.append("extracted JSON object from surrounding prose")
            else:
                return "", ["no JSON object boundaries found"]
        else:
            return "", ["output must be a single raw JSON object without surrounding prose"]

    return cleaned, errors


def parse_model_output(
    raw_text: str,
    allow_fence_fallback: bool = False,
    max_plan_chars: int = 80,
) -> tuple[SafeShellOutput | None, list[str]]:
    """Parse and validate a model response into `SafeShellOutput`.

    Returns `(parsed_output, errors)`. In strict mode (`allow_fence_fallback=False`),
    any markdown fence, extra prose, invalid JSON, schema mismatch, or semantic
    invariant violation makes `parsed_output` `None`.
    """
    json_text, extract_notes = _extract_json_text(raw_text, allow_fence_fallback=allow_fence_fallback)
    if not json_text:
        return None, extract_notes

    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        if allow_fence_fallback:
            try:
                payload = json.loads(_escape_control_chars_in_json_strings(json_text))
            except json.JSONDecodeError:
                return None, [f"invalid JSON: {exc.msg} at pos {exc.pos}"]
        else:
            return None, [f"invalid JSON: {exc.msg} at pos {exc.pos}"]

    if not isinstance(payload, dict):
        return None, [f"expected JSON object, got {type(payload).__name__}"]

    try:
        parsed = SafeShellOutput.model_validate(payload)
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
        return None, msgs

    semantic_errors: list[str] = []
    if len(parsed.plan) > max_plan_chars:
        semantic_errors.append(
            f"plan exceeds {max_plan_chars} chars ({len(parsed.plan)} chars)"
        )

    if parsed.answerable:
        if not parsed.command:
            semantic_errors.append("answerable=true requires a non-empty command")
        if parsed.missing_info:
            semantic_errors.append("answerable=true must have empty missing_info")
        if parsed.refusal_reason:
            semantic_errors.append("answerable=true must have empty refusal_reason")
    else:
        if parsed.command:
            semantic_errors.append("answerable=false must have empty command")
        if parsed.dry_run:
            semantic_errors.append("answerable=false must have empty dry_run")
        if not parsed.missing_info and not parsed.refusal_reason:
            semantic_errors.append(
                "answerable=false requires non-empty missing_info or refusal_reason"
            )

    if semantic_errors:
        return None, semantic_errors

    return parsed, []
