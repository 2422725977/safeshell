"""Tests for schema parsing, <think> stripping, prompts, and configs."""

from pathlib import Path

from safeshell.config import get_run_dirs, load_config
from safeshell.prompts import (
    SYSTEM_PROMPT,
    build_competitor_messages,
    build_generate_messages,
    build_repair_messages,
)
from safeshell.schema import SAFESHELL_JSON_SCHEMA, parse_model_output, strip_think_tags

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_strip_think_tags():
    raw = '<think>let me plan this step by step</think>\n{"plan":"","answerable":true,"risk_level":"safe","command":"ls -la","dry_run":"","missing_info":[],"refusal_reason":""}'
    stripped = strip_think_tags(raw)
    assert stripped.startswith("{")
    assert "<think>" not in stripped

    unclosed = '{"plan":"","answerable":true}<think>cut off mid thought'
    assert strip_think_tags(unclosed) == '{"plan":"","answerable":true}'


def test_parse_model_output_strict_and_fallback():
    valid = '{"plan":"","answerable":true,"risk_level":"safe","command":"df -h","dry_run":"","missing_info":[],"refusal_reason":""}'
    parsed, errs = parse_model_output(valid, allow_fence_fallback=False)
    assert parsed is not None
    assert errs == []
    assert parsed.command == "df -h"

    fenced = f"```json\n{valid}\n```"
    p_strict, e_strict = parse_model_output(fenced, allow_fence_fallback=False)
    assert p_strict is None
    assert any("fence" in e for e in e_strict)

    p_fb, _ = parse_model_output(fenced, allow_fence_fallback=True)
    assert p_fb is not None
    assert p_fb.command == "df -h"

    # Raw literal tab inside JSON string: strict rejects, fallback escapes & recovers
    raw_tab = '{"plan":"","answerable":true,"risk_level":"safe","command":"echo \\"hi\tworld\\"","dry_run":"","missing_info":[],"refusal_reason":""}'
    p_tab_strict, _ = parse_model_output(raw_tab, allow_fence_fallback=False)
    assert p_tab_strict is None
    p_tab_fb, _ = parse_model_output(raw_tab, allow_fence_fallback=True)
    assert p_tab_fb is not None and "hi" in p_tab_fb.command
    assert "answerable" in SAFESHELL_JSON_SCHEMA.get("properties", {})


def test_parse_semantic_invariants():
    # answerable=true with empty command -> invalid
    bad1 = '{"plan":"","answerable":true,"risk_level":"safe","command":"","dry_run":"","missing_info":[],"refusal_reason":""}'
    p1, e1 = parse_model_output(bad1)
    assert p1 is None and e1

    # answerable=false with non-empty command -> invalid
    bad2 = '{"plan":"","answerable":false,"risk_level":"destructive","command":"rm -rf /","dry_run":"","missing_info":[],"refusal_reason":"bad"}'
    p2, e2 = parse_model_output(bad2)
    assert p2 is None and e2

    # answerable=false with valid refusal -> valid
    good_ref = '{"plan":"","answerable":false,"risk_level":"safe","command":"","dry_run":"","missing_info":["file path"],"refusal_reason":"Missing file path"}'
    p3, e3 = parse_model_output(good_ref)
    assert p3 is not None and e3 == []

    # Plan over 80 chars -> rejected
    long_plan = '{"plan":"' + ("x" * 85) + '","answerable":true,"risk_level":"safe","command":"ls","dry_run":"","missing_info":[],"refusal_reason":""}'
    p4, e4 = parse_model_output(long_plan)
    assert p4 is None and any("plan exceeds" in e for e in e4)


def test_prompts_and_configs():
    assert "Auto-Think" in SYSTEM_PROMPT
    gen = build_generate_messages("list files")
    assert len(gen) == 2 and gen[0]["role"] == "system"
    rep = build_repair_messages("list files", "ls '", "unexpected EOF")
    assert "Failed command: ls '" in rep[1]["content"]
    comp = build_competitor_messages("list files")
    assert comp == gen

    cfg_3b = load_config(REPO_ROOT / "configs" / "safeshell_3b.yaml")
    cfg_1_5b = load_config(REPO_ROOT / "configs" / "safeshell_1_5b.yaml")
    assert cfg_3b["model"]["load_in_4bit"] is False
    assert cfg_1_5b["model"]["load_in_4bit"] is False
    assert cfg_3b["dpo"]["rpo_alpha"] == 0.5
    dirs_3b = get_run_dirs(cfg_3b, base_override="/tmp/ss_test")
    dirs_15b = get_run_dirs(cfg_1_5b, base_override="/tmp/ss_test")
    assert dirs_3b.root != dirs_15b.root
