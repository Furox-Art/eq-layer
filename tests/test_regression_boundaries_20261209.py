"""Regression tests for finite/budget/text boundaries found in the code scan."""

from __future__ import annotations

import pytest

from eq_layer.auditor import AuditContext, ResponseAuditor
from eq_layer.intent_belief import IntentBelief, fuse_dialogue_evidence
from eq_layer.model_state import ModelStateError, validate_state
from eq_layer.policies import Selector
from eq_layer.steer import specificity_score
from eq_layer.trained_affect import TrainedAffect


def test_from_mapping_rejects_non_finite_probability() -> None:
    with pytest.raises(ValueError, match="question"):
        IntentBelief.from_mapping({"question": float("inf")})


def test_from_mapping_rejects_boolean_probability() -> None:
    with pytest.raises(ValueError, match="question"):
        IntentBelief.from_mapping({"question": True})  # type: ignore[dict-item]


def test_fuse_rejects_non_finite_confidence() -> None:
    belief = IntentBelief.from_mapping({"question": 0.5, "statement": 0.5})
    with pytest.raises(ValueError, match="act_confidence"):
        fuse_dialogue_evidence(belief, text="hi", dialogue_act="question", act_confidence=float("nan"))


def test_decide_rejects_non_finite_belief_instead_of_stop_iteration() -> None:
    from eq_layer.intent_belief import INTENT_LABELS, decide_intent_action

    belief = IntentBelief(probabilities=tuple((label, float("nan")) for label in INTENT_LABELS))
    with pytest.raises(ValueError, match="non-finite"):
        decide_intent_action(belief)


def test_clamp_rejects_non_finite_value() -> None:
    with pytest.raises(ValueError, match="finite"):
        TrainedAffect._clamp(float("nan"), 0.0, 1.0)


def _context(question_budget: int) -> AuditContext:
    return AuditContext(
        task_move="respond_contextually",
        social_move="neutral",
        repair_move="none",
        verbosity="normal",
        question_budget=question_budget,
        no_guess=False,
    )


def test_auditor_counts_fullwidth_and_arabic_questions() -> None:
    result = ResponseAuditor().audit("What？ Really？", _context(question_budget=0))
    assert result.question_count == 2
    assert not result.passed
    result_ar = ResponseAuditor().audit("ماذا؟", _context(question_budget=0))
    assert result_ar.question_count == 1
    assert not result_ar.passed


def test_audit_context_rejects_fractional_budget() -> None:
    with pytest.raises(ValueError, match="question_budget"):
        _context(question_budget=1.9)  # type: ignore[arg-type]


def test_turkish_capital_i_folds_in_intent_constraints() -> None:
    from eq_layer.intent import HeuristicIntent

    brief = HeuristicIntent().infer([{"role": "user", "content": "KISA cevap ver"}])
    assert "brief" in brief.constraints
    detailed = HeuristicIntent().infer([{"role": "user", "content": "DETAYLI anlat"}])
    assert "detailed" in detailed.constraints


def test_specificity_uses_word_boundaries_and_turkish_fold() -> None:
    assert specificity_score("category theory", {"expected_concepts": ["cat"]}) == 0.0
    assert specificity_score("IŞIK", {"expected_concepts": ["ışık"]}) == 1.0
    assert specificity_score("anything", {"expected_concepts": [""]}) == 0.0


def test_validate_state_rejects_bool_for_numeric_field() -> None:
    with pytest.raises(ModelStateError, match="bool"):
        validate_state({"t": True}, model="probe", optional={"t": (int, float)})


def test_selector_unknown_default_raises_value_error() -> None:
    from eq_layer.affect import AffectState

    state = AffectState(0.0, 0.5, 0.2, "unknown", "", 0)
    with pytest.raises(ValueError, match="Unknown default policy"):
        Selector(default="nope").select(state)
