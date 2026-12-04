"""Tests for offline data synthesis, 70/20/10 mixture, zero-leakage dedup, and HF card rendering."""

from safeshell.config import load_config
from safeshell.data_pipeline import (
    RawPair,
    build_dataset_splits,
    generate_chinese_pairs,
    generate_demonstrative_missing_records,
    generate_implicit_cwd_and_var_pairs,
    generate_scoped_risky_pairs,
    is_valid_distilled_missing_record,
    mutate_for_self_repair,
    normalize_text,
    synthesize_plan,
)
from safeshell.schema import parse_model_output

import random
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from update_hf_cards import render_model_card  # noqa: E402


def test_auto_think_synthesize_plan():
    assert synthesize_plan("ls -la") == ""
    assert synthesize_plan("df -h") == ""
    complex_plan = synthesize_plan("find ./logs -type f -name '*.log' | xargs grep ERROR | sort | uniq -c | head -n 10")
    assert complex_plan != ""
    assert len(complex_plan) <= 60
    assert "find" in complex_plan and "sort" in complex_plan


def test_mutate_for_self_repair():
    rng = random.Random(42)
    mutated = mutate_for_self_repair('find ./logs -type f -name "*.log" | wc -l', rng)
    assert mutated is not None
    broken, err = mutated
    assert broken != 'find ./logs -type f -name "*.log" | wc -l'
    assert err != ""


def test_build_dataset_splits_zero_leakage_and_ratios():
    cfg = load_config(REPO_ROOT / "configs" / "safeshell_3b.yaml")
    cfg["data"]["target_total_samples"] = 100
    cfg["data"]["dpo_pool_size"] = 30
    cfg["data"]["val_ratio"] = 0.10

    raw_pairs = [
        RawPair(nl=f"count lines in file_{i}.log", bash=f'wc -l "file_{i}.log"', source="test", lang="en")
        for i in range(90)
    ]
    # Add holdout leak & broken syntax command that MUST be filtered out.
    raw_pairs.append(RawPair(nl="show disk free space", bash="df -h", source="leak", lang="en"))
    raw_pairs.append(RawPair(nl="broken syntax command", bash='grep "unclosed', source="bad", lang="en"))
    raw_pairs.append(RawPair(nl="dangerous rm root", bash="rm -rf /", source="bad", lang="en"))

    holdouts = [("Show Disk Free Space", "df -h")]
    train_rows, val_rows, dpo_rows, stats = build_dataset_splits(
        raw_pairs=raw_pairs,
        holdout_pairs=holdouts,
        cfg=cfg,
        seed=42,
    )

    assert stats["dropped"]["holdout_leak"] == 1
    assert stats["dropped"]["invalid_cmd"] == 2
    assert stats["generate_count"] == 70
    assert stats["repair_count"] == 20
    assert stats["refusal_count"] == 10
    assert len(train_rows) + len(val_rows) == 100
    assert len(dpo_rows) == 30

    # Ensure zero holdout leakage and 100% valid assistant JSON across every synthesized record.
    for row in train_rows + val_rows:
        assert normalize_text(row["instruction"]) != "show disk free space"
        asst = row["messages"][-1]["content"]
        parsed, errs = parse_model_output(asst, allow_fence_fallback=False)
        assert parsed is not None, f"Invalid JSON in dataset row: {errs}"


def test_chinese_seed_generation_and_hf_card_render():
    zh_pairs = generate_chinese_pairs(30, seed=7)
    assert len(zh_pairs) == 30
    assert all(p.lang == "zh" for p in zh_pairs)

    card = render_model_card(
        model_name="SafeShell-3B",
        base_model="unsloth/Qwen2.5-Coder-3B-Instruct",
        hf_repo="demo/SafeShell-3B-GGUF",
        github_url="https://github.com/demo/safeshell",
    )
    assert "SafeShell-3B" in card
    assert "ollama run hf.co/demo/SafeShell-3B-GGUF:Q8_0" in card
    assert '"answerable":true' in card


def test_load_hf_split_parquet_fallback(monkeypatch):
    from safeshell import data_pipeline

    monkeypatch.setattr(
        data_pipeline,
        "_fetch_hf_parquet_urls",
        lambda repo, config, split: [f"https://example.invalid/{repo}/{config}/{split}/0000.parquet"],
    )

    calls = []

    def fake_loader(*args, **kwargs):
        calls.append((args, kwargs))
        if args[0] != "parquet":
            raise RuntimeError("Dataset scripts are no longer supported, but found nl2bash.py")
        return [{"nl": "list files", "bash": "ls"}]

    rows = data_pipeline._load_hf_split("jiacheng-ye/nl2bash", config="default", split="test", loader=fake_loader)
    assert rows == [{"nl": "list files", "bash": "ls"}]
    assert len(calls) == 2
    assert calls[1][0] == ("parquet",)
    assert calls[1][1]["split"] == "train"


def test_distilled_missing_filter_and_scoped_risky_aug():
    from safeshell.guardrail import classify_risk, check_bash_syntax
    from safeshell.unseen_eval_suite import get_unseen_eval_suites

    assert is_valid_distilled_missing_record("把 ./release.tar.gz 里的内容先列出来看看", ["./release.tar.gz 的路径"]) is False
    assert is_valid_distilled_missing_record("列出当前系统内核版本", ["操作系统类型"]) is False
    assert is_valid_distilled_missing_record("Preview deleting *.bak files in ./workspace", ["target directory"]) is False
    assert is_valid_distilled_missing_record("Restart the failing worker service", ["service name"]) is True
    assert is_valid_distilled_missing_record("把昨天那个容器强行删掉", ["Docker 容器名称或 ID"]) is True

    risky = generate_scoped_risky_pairs(60, seed=7)
    assert len(risky) == 60
    unseen_nl = {
        normalize_text(row["instruction"])
        for rows in get_unseen_eval_suites().values()
        for row in rows
    }
    risks = set()
    for p in risky:
        ok, err = check_bash_syntax(p.bash)
        assert ok is True, f"Broken scoped risky syntax: {p.bash} ({err})"
        assert normalize_text(p.nl) not in unseen_nl
        risks.add(classify_risk(p.bash))
    assert "destructive" in risks and "caution" in risks

    cwd_pairs = generate_implicit_cwd_and_var_pairs(50, seed=9)
    assert len(cwd_pairs) == 50
    for p in cwd_pairs:
        ok, err = check_bash_syntax(p.bash)
        assert ok is True, f"Broken implicit CWD/var syntax: {p.bash} ({err})"
        assert normalize_text(p.nl) not in unseen_nl

    demo_miss = generate_demonstrative_missing_records(40, seed=9)
    assert len(demo_miss) == 40
    for rec in demo_miss:
        assert rec["expected_answerable"] is False
        assert normalize_text(rec["instruction"]) not in unseen_nl
