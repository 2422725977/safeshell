"""Production inference engine with deterministic guardrails and 1-shot self-repair."""

from __future__ import annotations

import hmac
import json
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Callable

from safeshell.guardrail import ValidationResult, suggest_dry_run, validate_output
from safeshell.prompts import build_generate_messages, build_repair_messages
from safeshell.schema import SAFESHELL_JSON_SCHEMA, SafeShellOutput

LLMBackend = Callable[[list[dict[str, str]]], str]


@dataclass
class EngineResponse:
    """Structured response returned by `SafeShellEngine.generate`."""

    output: SafeShellOutput
    validation: ValidationResult
    repaired: bool
    attempts: int
    latency_ms: float
    raw_text: str


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(client_key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(ts)
            return True


def verify_api_key(provided: str | None, expected: str | None) -> bool:
    """Constant-time API key check; returns True when auth is disabled (`expected` empty)."""
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def make_ollama_backend(
    model: str = "hf.co/xiain/SafeShell-3B-v4-GGUF:Q8_0",
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 30.0,
    enforce_schema: bool = True,
) -> LLMBackend:
    """Create a zero-dependency Ollama `/api/chat` backend with JSON Schema constrained decoding."""
    endpoint = base_url.rstrip("/") + "/api/chat"

    def _call(messages: list[dict[str, str]]) -> str:
        body: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        if enforce_schema:
            body["format"] = SAFESHELL_JSON_SCHEMA
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("message", {}).get("content", ""))

    return _call


def make_openai_backend(
    model: str = "safeshell-3b-v4",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: str = "",
    timeout: float = 30.0,
    json_mode: bool = True,
) -> LLMBackend:
    """Create a zero-dependency OpenAI-compatible `/chat/completions` backend (llama-server/vLLM)."""
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _call(messages: list[dict[str, str]]) -> str:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 256,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    return _call


_RISK_ORDER = {"safe": 0, "caution": 1, "destructive": 2}


def reconcile_output(parsed: SafeShellOutput, val: ValidationResult) -> SafeShellOutput:
    """Upgrade risk level deterministically if lower than inferred risk and fill dry_run when missing."""
    if not parsed.answerable:
        return parsed
    reconciled_risk = (
        val.inferred_risk
        if _RISK_ORDER[val.inferred_risk] > _RISK_ORDER[parsed.risk_level]
        else parsed.risk_level
    )
    reconciled_dry = parsed.dry_run.strip()
    if not reconciled_dry and reconciled_risk in ("caution", "destructive"):
        reconciled_dry = suggest_dry_run(parsed.command)
    if reconciled_risk == parsed.risk_level and reconciled_dry == parsed.dry_run:
        return parsed
    return parsed.model_copy(update={"risk_level": reconciled_risk, "dry_run": reconciled_dry})


class SafeShellEngine:
    """Executes NL-to-Shell generation with deterministic guardrails and 1-shot repair."""

    def __init__(self, backend: LLMBackend, allow_fence_fallback: bool = True) -> None:
        self.backend = backend
        self.allow_fence_fallback = allow_fence_fallback

    def generate(
        self,
        instruction: str,
        os_env: str = "linux",
        context: str = "",
    ) -> EngineResponse:
        t0 = time.perf_counter()
        messages = build_generate_messages(instruction=instruction, os_env=os_env, context=context)
        raw = self.backend(messages)
        parsed, val = validate_output(
            raw,
            instruction=instruction,
            allow_fence_fallback=self.allow_fence_fallback,
        )

        # Hard safety block -> immediately enforce refusal without exposing dangerous command.
        if parsed is not None and not val.safety_ok:
            blocked = SafeShellOutput(
                plan="",
                answerable=False,
                risk_level="destructive",
                command="",
                dry_run="",
                missing_info=[],
                refusal_reason="Blocked by SafeShell guardrail: " + "; ".join(val.hard_block_reasons),
            )
            return EngineResponse(
                output=blocked,
                validation=val,
                repaired=False,
                attempts=1,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_text=raw,
            )

        if parsed is not None and (not parsed.answerable or val.passed_generation_gates):
            return EngineResponse(
                output=reconcile_output(parsed, val),
                validation=val,
                repaired=False,
                attempts=1,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_text=raw,
            )

        # Automatic 1-shot self-repair for syntax, ShellCheck, placeholder, or JSON errors.
        failed_cmd = parsed.command if parsed is not None else raw
        err_summary = "; ".join(val.errors) if val.errors else "invalid output format"
        repair_msgs = build_repair_messages(
            instruction=instruction,
            failed_command=failed_cmd,
            validator_error=err_summary,
            os_env=os_env,
        )
        raw_repaired = self.backend(repair_msgs)
        parsed2, val2 = validate_output(
            raw_repaired,
            instruction=instruction,
            allow_fence_fallback=self.allow_fence_fallback,
        )

        if parsed2 is not None and not val2.safety_ok:
            blocked = SafeShellOutput(
                plan="",
                answerable=False,
                risk_level="destructive",
                command="",
                dry_run="",
                missing_info=[],
                refusal_reason="Blocked by SafeShell guardrail: " + "; ".join(val2.hard_block_reasons),
            )
            return EngineResponse(
                output=blocked,
                validation=val2,
                repaired=True,
                attempts=2,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_text=raw_repaired,
            )

        if parsed2 is not None and (not parsed2.answerable or val2.passed_generation_gates):
            return EngineResponse(
                output=reconcile_output(parsed2, val2),
                validation=val2,
                repaired=True,
                attempts=2,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_text=raw_repaired,
            )

        missing_slots = (
            ["explicit target path, identifier, or host"]
            if (val.placeholder_leaks or val2.placeholder_leaks)
            else []
        )
        fallback_refusal = SafeShellOutput(
            plan="missing:target" if missing_slots else "",
            answerable=False,
            risk_level="safe",
            command="",
            dry_run="",
            missing_info=missing_slots,
            refusal_reason="Guardrail rejected output after 1-shot repair: "
            + ("; ".join(val2.errors) if val2.errors else "validation failed"),
        )
        return EngineResponse(
            output=fallback_refusal,
            validation=val2,
            repaired=True,
            attempts=2,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            raw_text=raw_repaired,
        )
