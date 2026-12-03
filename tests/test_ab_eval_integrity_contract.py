"""External A/B ballots must be uniquely decoded, not silently counted twice."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eq_layer.ab_eval import (
    DIMENSIONS,
    load_jsonl,
    prepare_blinded,
    score_blinded,
    score_multiple_blinded,
)


def _row(case_id: str, vote: str = "A") -> dict:
    return {
        "id": case_id,
        "ratings": {dimension: vote for dimension in DIMENSIONS},
    }


@pytest.mark.parametrize(
    "bad",
    [
        '{"id":"one","id":"two"}',
        '{"nested":{"id":"one","id":"two"}}',
        '{"score":NaN}',
        '{"score":Infinity}',
        '{"score":1e9999}',
        r'{"text":"\ud800"}',
        '["not", "an", "object"]',
    ],
)
def test_ab_jsonl_rejects_ambiguous_rows_with_source_line(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "votes.jsonl"
    path.write_text('{"id":"valid"}\n' + bad + '\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"votes\.jsonl:2:"):
        load_jsonl(path)


def test_valid_multilingual_ab_jsonl_keeps_rows(tmp_path: Path) -> None:
    path = tmp_path / "votes.jsonl"
    rows = [{"id": "Türkçe", "answer": "日本語 😀"}, {"id": "β", "votes": 2}]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    assert load_jsonl(path) == rows


def test_repeated_ballot_id_does_not_duplicate_significance_trials() -> None:
    key = {"case-1": {"A": "eq", "B": "baseline"}}
    with pytest.raises(ValueError, match="Duplicate case id"):
        score_blinded([_row("case-1"), _row("case-1")], key)


def test_repeated_excluded_id_is_still_invalid() -> None:
    with pytest.raises(ValueError, match="Duplicate case id"):
        score_blinded([_row("case-1"), _row("case-1")], {}, exclude_ids={"case-1"})


@pytest.mark.parametrize(
    "mapping",
    [
        {"A": "eq", "B": "eq"},
        {"A": "baseline", "B": "baseline"},
        {"A": "eq"},
        {"A": "eq", "B": "baseline", "C": "eq"},
    ],
)
def test_single_rater_cannot_score_corrupted_decode_key(mapping: dict) -> None:
    with pytest.raises(ValueError, match="non-blinded decode key"):
        score_blinded([_row("case-1")], {"case-1": mapping})


def test_multi_rater_also_rejects_corrupted_decode_key() -> None:
    ballot = [_row("case-1")]
    with pytest.raises(ValueError, match="non-blinded decode key"):
        score_multiple_blinded(
            {"a": ballot, "b": ballot}, {"case-1": {"A": "eq", "B": "eq"}}
        )


def test_legitimate_blinding_and_votes_keep_expected_count() -> None:
    original = [{"id": "case-1", "baseline": "control", "eq": "treatment"}]
    ballot, key = prepare_blinded(original, seed=9)
    for row in ballot:
        eq_side = "A" if key[row["id"]]["A"] == "eq" else "B"
        row["ratings"] = {dimension: eq_side for dimension in DIMENSIONS}
    report = score_blinded(ballot, key)
    assert report["dimensions"]["overall"]["eq_wins"] == 1
    assert report["dimensions"]["overall"]["eq_losses"] == 0


# --- control arms the primary endpoint actually builds ---------------------


def _decode_key(mapping: dict) -> dict:
    return {"case-1": mapping}


@pytest.mark.parametrize(
    "control",
    [
        "baseline",
        "length_matched",
        "length_matched:answer_only",
        "length_matched:direct",
        "length_matched:three_sentence",
        "length_matched:two_sentence",
        "length_matched:one_sentence",
        "length_matched:shortest_complete",
        "length_matched:eq_matched",
    ],
)
def test_every_supported_control_arm_scores_like_the_baseline_arm(control: str) -> None:
    reference = score_blinded(
        [_row("case-1", "A")], _decode_key({"A": "eq", "B": "baseline"})
    )
    scored = score_blinded([_row("case-1", "A")], _decode_key({"A": "eq", "B": control}))
    assert scored["dimensions"] == reference["dimensions"]
    assert scored["control_arms"] == [control]


def test_a_length_matched_key_scores_on_either_side() -> None:
    control = "length_matched:one_sentence"
    key = _decode_key({"A": control, "B": "eq"})
    lost = score_blinded([_row("case-1", "A")], key)
    assert lost["dimensions"]["overall"]["eq_losses"] == 1
    assert lost["dimensions"]["overall"]["eq_wins"] == 0
    won = score_blinded([_row("case-1", "B")], key)
    assert won["dimensions"]["overall"]["eq_wins"] == 1
    assert won["dimensions"]["overall"]["eq_losses"] == 0
    assert won["control_arms"] == [control]


def test_the_generated_primary_endpoint_key_is_scorable() -> None:
    """The ballot eval/prepare_selected_ballot.py builds must not be unscorable."""
    pairs = [{"id": "case-1", "baseline": "control reply", "eq": "eq response"}]
    ballot, key = prepare_blinded(
        pairs, seed=1, arm_names=("eq", "length_matched:one_sentence")
    )
    eq_side = "A" if key["case-1"]["A"] == "eq" else "B"
    for row in ballot:
        row["ratings"] = {dimension: eq_side for dimension in DIMENSIONS}
    report = score_blinded(ballot, key)
    assert report["dimensions"]["overall"]["eq_wins"] == 1
    assert report["control_arms"] == ["length_matched:one_sentence"]


@pytest.mark.parametrize(
    "mapping",
    [
        {"A": "eq", "B": "length_matched:does_not_exist"},
        {"A": "eq", "B": "length_matched:"},
        {"A": "eq", "B": "length_matched:eq_matched:extra"},
        {"A": "eq", "B": "unknown_arm"},
        {"A": "eq", "B": 42},
        {"A": "eq", "B": None},
        {"A": "baseline", "B": "length_matched:one_sentence"},
        {"A": "length_matched", "B": "length_matched:one_sentence"},
        {"A": "length_matched:one_sentence", "B": "length_matched:one_sentence"},
        {"A": "eq", "B": "eq"},
        {"A": "baseline", "B": "baseline"},
    ],
)
def test_unsupported_or_non_blinded_arm_pairs_stay_refused(mapping: dict) -> None:
    with pytest.raises(
        ValueError, match="Invalid or non-blinded decode key for case: case-1"
    ):
        score_blinded([_row("case-1")], _decode_key(mapping))


def test_the_report_records_the_original_control_arm_names() -> None:
    key = {
        "case-1": {"A": "eq", "B": "length_matched:one_sentence"},
        "case-2": {"A": "length_matched:two_sentence", "B": "eq"},
    }
    report = score_blinded([_row("case-1", "A"), _row("case-2", "B")], key)
    assert report["control_arms"] == [
        "length_matched:one_sentence",
        "length_matched:two_sentence",
    ]


def test_the_existing_report_keys_are_unchanged() -> None:
    report = score_blinded(
        [_row("case-1", "A")], _decode_key({"A": "eq", "B": "baseline"})
    )
    assert {"design", "unit", "excluded_ids", "n_excluded", "dimensions"} <= set(report)
    assert report["control_arms"] == ["baseline"]


def test_an_excluded_case_does_not_record_its_control_arm() -> None:
    report = score_blinded(
        [_row("case-1", "A")],
        _decode_key({"A": "eq", "B": "baseline"}),
        exclude_ids={"case-1"},
    )
    assert report["n_excluded"] == 1
    assert report["control_arms"] == []
