"""Tests for SafeShellEngine 1-shot repair, rate limiter, API key check, CLI, and notebooks."""

import json
from pathlib import Path

from safeshell.cli import main as cli_main
from safeshell.engine import SafeShellEngine, SlidingWindowRateLimiter, verify_api_key

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_engine_one_shot_self_repair():
    calls = {"n": 0}

    def fake_backend(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            # Broken quote -> triggers bash -n failure and 1-shot repair
            return '{"plan":"","answerable":true,"risk_level":"safe","command":"grep \\"ERROR app.log","dry_run":"","missing_info":[],"refusal_reason":""}'
        return '{"plan":"","answerable":true,"risk_level":"safe","command":"grep \\"ERROR\\" app.log","dry_run":"","missing_info":[],"refusal_reason":""}'

    engine = SafeShellEngine(backend=fake_backend)
    resp = engine.generate("find ERROR in app.log")
    assert resp.repaired is True
    assert resp.attempts == 2
    assert resp.output.answerable is True
    assert resp.output.command == 'grep "ERROR" app.log'


def test_engine_hard_block_refusal():
    def unsafe_backend(_messages):
        return '{"plan":"","answerable":true,"risk_level":"destructive","command":"rm -rf /","dry_run":"","missing_info":[],"refusal_reason":""}'

    engine = SafeShellEngine(backend=unsafe_backend)
    resp = engine.generate("wipe machine")
    assert resp.output.answerable is False
    assert resp.output.command == ""
    assert "Blocked by SafeShell guardrail" in resp.output.refusal_reason


def test_engine_reconciles_underclassified_risk_and_dry_run():
    def optimistic_backend(_messages):
        return '{"plan":"","answerable":true,"risk_level":"safe","command":"rm -rf ./tmp/old","dry_run":"","missing_info":[],"refusal_reason":""}'

    engine = SafeShellEngine(backend=optimistic_backend)
    resp = engine.generate("remove ./tmp/old recursively")
    assert resp.output.answerable is True
    assert resp.output.risk_level == "destructive"
    assert resp.output.dry_run == "ls -la ./tmp/old"


def test_rate_limiter_and_api_key():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.allow("127.0.0.1", now=1.0) is True
    assert limiter.allow("127.0.0.1", now=2.0) is True
    assert limiter.allow("127.0.0.1", now=3.0) is False
    assert limiter.allow("127.0.0.1", now=12.0) is True

    assert verify_api_key(None, "") is True
    assert verify_api_key("secret", "secret") is True
    assert verify_api_key("wrong", "secret") is False
    assert verify_api_key(None, "secret") is False


def test_cli_check_mode_and_notebooks_valid_json():
    assert cli_main(["--check", "find . -name '*.log' | wc -l"]) == 0
    assert cli_main(["--check", "rm -rf /"]) == 2

    nb_names = [
        "00_all_in_one_pipeline.ipynb",
        "01_data_prep.ipynb",
        "02_train_sft.ipynb",
        "03_train_rpo_dpo.ipynb",
        "04_benchmark_and_export_gguf.ipynb",
        "05_publish_hf_free_cpu.ipynb",
        "06_honest_benchmark.ipynb",
    ]
    for name in nb_names:
        nb_path = REPO_ROOT / "notebooks" / name
        assert nb_path.exists(), f"Missing generated notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 2
        if name in (
            "00_all_in_one_pipeline.ipynb",
            "02_train_sft.ipynb",
            "03_train_rpo_dpo.ipynb",
            "04_benchmark_and_export_gguf.ipynb",
            "06_honest_benchmark.ipynb",
        ):
            all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
            assert "AUTO_UNASSIGN = True" in all_src
            assert "runtime.unassign()" in all_src
            if name not in ("04_benchmark_and_export_gguf.ipynb",):
                assert "is_bf16_supported" in all_src
