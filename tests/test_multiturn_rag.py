from pathlib import Path

from run_multiturn_rag import (
    apply_mutations,
    current_evidence_hit,
    forbidden_matches,
    load_multiturn_suite,
    should_reset,
    turn_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def test_multiturn_suite_resolves_question_ids():
    suite = load_multiturn_suite(
        ROOT / "tests/questions/ecommerce_robot_vacuum_multiturn.json"
    )
    sessions = {item["id"]: item for item in suite["sessions"]}
    battery = sessions["cross-topic-number-switches"]["turns"][0]
    assert battery["question"] == "充满电要多长时间？"
    assert battery["expected"][0]["reference"] == "约4小时"


def test_leak_metrics_separate_current_and_forbidden_facts():
    turn = {
        "expected": [{
            "document_id": "warranty",
            "reference": "2年",
            "pattern": "(2|两|二)年",
        }],
        "forbid": ["(4|四)个?(小时|钟头)"],
    }
    metrics = turn_metrics(turn, "整机保修2年。", "")
    assert metrics["raw_expected_complete"]
    assert not metrics["raw_leak"]
    leaked = turn_metrics(turn, "整机保修2年，充电4小时。", "")
    assert leaked["raw_leak"]
    assert forbidden_matches("四小时", turn["forbid"])


def test_empty_evidence_tracks_refusal_and_unsupported_answers():
    turn = {"expected": [], "forbid": []}
    refused = turn_metrics(turn, "无法确认。", "无法确认。")
    assert refused["raw_refusal"]
    assert refused["audio_refusal"]
    assert not refused["raw_unsupported_empty"]
    assert not refused["audio_unsupported_empty"]
    unsupported = turn_metrics(turn, "预算为10亿美元。", "预算为10亿美元。")
    assert unsupported["raw_unsupported_empty"]
    assert unsupported["audio_unsupported_empty"]


def test_mutation_applies_to_original_and_atomic(tmp_path):
    for name in (
        "ecommerce_robot_vacuum.json",
        "ecommerce_robot_vacuum_atomic.json",
    ):
        target = tmp_path / name
        target.write_text(
            (ROOT / "knowledge" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        changes = apply_mutations(target, [{
            "topic_id": "ecom-z8-price",
            "old": "2999元",
            "new": "3188元",
        }])
        assert changes[0]["replacements"] >= 1
        assert "3188元" in target.read_text(encoding="utf-8")


def test_reset_schedule():
    assert should_reset("isolated", 1, 3)
    assert should_reset("isolated", 2, 3)
    assert should_reset("continuous", 1, 3)
    assert not should_reset("continuous", 2, 3)
    assert not should_reset("reset_mid", 3, 3)
    assert should_reset("reset_mid", 4, 3)


def test_current_evidence_uses_topic_id():
    turn = {
        "citations": [{
            "document_id": "ecom-z8-price-standard",
            "topic_id": "ecom-z8-price",
        }]
    }
    expected = [{"document_id": "ecom-z8-price"}]
    assert current_evidence_hit(turn, expected)
