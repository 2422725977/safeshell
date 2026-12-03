"""FastAPI gateway wrapping SafeShellEngine with API key auth, rate limiting, and guardrails."""

from __future__ import annotations

import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from safeshell.engine import (
    SafeShellEngine,
    SlidingWindowRateLimiter,
    make_ollama_backend,
    make_openai_backend,
    verify_api_key,
)
from safeshell.guardrail import suggest_dry_run, validate_command

app = FastAPI(
    title="SafeShell API Gateway",
    version="0.1.0",
    description="Deterministic ShellCheck + safety guardrail + 1-shot self-repair gateway for SafeShell SLMs.",
)

_RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("SAFESHELL_RATE_LIMIT_RPM", "60")),
    window_seconds=60,
)


def _build_engine() -> SafeShellEngine:
    backend_kind = os.environ.get("SAFESHELL_BACKEND", "ollama").lower()
    if backend_kind == "openai":
        backend = make_openai_backend(
            model=os.environ.get("SAFESHELL_MODEL", "safeshell-3b"),
            base_url=os.environ.get("SAFESHELL_BACKEND_URL", "http://127.0.0.1:8080/v1"),
            api_key=os.environ.get("SAFESHELL_BACKEND_KEY", ""),
        )
    else:
        backend = make_ollama_backend(
            model=os.environ.get("SAFESHELL_MODEL", "hf.co/SafeShell/SafeShell-3B-GGUF:Q8_0"),
            base_url=os.environ.get("SAFESHELL_BACKEND_URL", "http://127.0.0.1:11434"),
        )
    return SafeShellEngine(backend=backend)


_ENGINE = _build_engine()


def _guard_request(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    expected_key = os.environ.get("SAFESHELL_API_KEY", "")
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not verify_api_key(token, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    client_ip = request.client.host if request.client else "unknown"
    if not _RATE_LIMITER.allow(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


class GenerateRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=2000)
    os_env: str = "linux"
    context: str = ""


class ValidateRequest(BaseModel):
    command: str = Field(..., min_length=1, max_length=4000)
    instruction: str = ""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "safeshell-gateway"}


@app.post("/v1/validate")
def validate_endpoint(
    payload: ValidateRequest,
    _: None = Depends(_guard_request),
) -> dict[str, Any]:
    """Run deterministic bash -n, ShellCheck, safety hard-blocks, and risk analysis (0 LLM calls)."""
    res = validate_command(payload.command, instruction=payload.instruction, run_shellcheck=True)
    dry = suggest_dry_run(payload.command) if res.inferred_risk in ("caution", "destructive") else ""
    return {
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


@app.post("/v1/generate")
def generate_endpoint(
    payload: GenerateRequest,
    _: None = Depends(_guard_request),
) -> dict[str, Any]:
    """Generate a Shell command with automatic deterministic validation and 1-shot self-repair."""
    resp = _ENGINE.generate(
        instruction=payload.instruction,
        os_env=payload.os_env,
        context=payload.context,
    )
    return {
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
