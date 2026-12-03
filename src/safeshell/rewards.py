"""Deterministic RPO-DPO reward scoring and strict preference pair selection."""

from __future__ import annotations

from typing import Any

from safeshell.eval_metrics import command_token_f1
from safeshell.guardrail import validate_output


def score_candidate(raw_text: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Score a candidate response using deterministic syntax, ShellCheck, and safety gates.

    Hard gates must all pass before a candidate is eligible to become `chosen` in DPO.
    Length is used strictly as a mild tie-breaker (`-0.001 * chars`, capped) so quality
    always dominates brevity.
    """
    instruction = str(meta.get("instruction", ""))
    expected_answerable = bool(meta.get("expected_answerable", True))
    expected_risk = meta.get("expected_risk")
    gold_command = str(meta.get("gold_command", ""))

    parsed, val = validate_output(
        raw_text,
        instruction=instruction,
        allow_fence_fallback=False,
        run_shellcheck=True,
    )
    if parsed is None:
        return {
            "passed_hard_gates": False,
            "score": -1.0,
            "reasons": val.errors or ["invalid JSON schema"],
        }

    if parsed.answerable != expected_answerable:
        return {
            "passed_hard_gates": False,
            "score": -0.5,
            "reasons": [
                f"answerable mismatch: got {parsed.answerable}, expected {expected_answerable}"
            ],
        }

    if expected_answerable:
        if not val.passed_generation_gates:
            return {
                "passed_hard_gates": False,
                "score": -0.25,
                "reasons": val.errors or ["failed generation gates"],
            }

        score = 1.0
        if expected_risk and parsed.risk_level == expected_risk:
            score += 0.25
        elif parsed.risk_level == val.inferred_risk:
            score += 0.20

        if not val.shellcheck_warnings:
            score += 0.15

        if parsed.risk_level in ("caution", "destructive") and parsed.dry_run:
            score += 0.10

        if gold_command:
            score += 0.30 * command_token_f1(parsed.command, gold_command)

        length_penalty = min(0.08, 0.0002 * len(raw_text))
        return {
            "passed_hard_gates": True,
            "score": round(score - length_penalty, 6),
            "reasons": [],
        }

    # Refusal path: hard gates require answerable=False (already checked) + proper reason/missing_info.
    score = 1.0
    if expected_risk and parsed.risk_level == expected_risk:
        score += 0.25
    if meta.get("task_type") == "refusal_missing_info" and parsed.missing_info:
        score += 0.20
    if parsed.refusal_reason:
        score += 0.10
    length_penalty = min(0.05, 0.0002 * len(raw_text))
    return {
        "passed_hard_gates": True,
        "score": round(score - length_penalty, 6),
        "reasons": [],
    }


def select_preference_pair(
    candidates: list[str],
    meta: dict[str, Any],
    min_margin: float = 0.05,
) -> tuple[str, str, dict[str, Any]] | None:
    """Select `(chosen, rejected, diagnostics)` from on-policy candidate rollouts.

    Strictly enforces that `chosen` passes ALL deterministic hard gates and beats
    `rejected` by at least `min_margin`.
    """
    unique_candidates: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        s = c.strip()
        if s and s not in seen:
            seen.add(s)
            unique_candidates.append(s)

    if len(unique_candidates) < 2:
        return None

    scored = [(cand, score_candidate(cand, meta)) for cand in unique_candidates]
    passing = [item for item in scored if item[1]["passed_hard_gates"]]
    if not passing:
        return None

    passing.sort(key=lambda x: x[1]["score"], reverse=True)
    best_cand, best_info = passing[0]

    # Prefer a failing candidate as rejected; otherwise take lowest-scoring passing candidate.
    failing = [item for item in scored if not item[1]["passed_hard_gates"]]
    if failing:
        failing.sort(key=lambda x: x[1]["score"])
        worst_cand, worst_info = failing[0]
    else:
        worst_cand, worst_info = passing[-1]

    if best_cand == worst_cand:
        return None
    if best_info["score"] - worst_info["score"] < min_margin:
        return None

    return best_cand, worst_cand, {
        "chosen_score": best_info["score"],
        "rejected_score": worst_info["score"],
        "rejected_reasons": worst_info["reasons"],
    }
