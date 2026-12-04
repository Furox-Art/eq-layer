"""Review tests added on top of PR #43 (i18n / Russian / TransformerIntent).

These are reviewer-side checks: they do not re-test what the PR already
covers, they probe the invariants the PR relies on and the regression surface
it touches (Turkish and English behaviour, lexicon registry consistency,
dialogue-reference safety, adapter validation).
"""

from __future__ import annotations

import pytest

from eq_layer import i18n
from eq_layer.dialogue_reference import infer_dialogue_reference
from eq_layer.i18n import SUPPORTED_LANGUAGES, get_lexicon
from eq_layer.intent import HeuristicIntent
from eq_layer.textnorm import normalise_light, normalise_plain

# Attributes every per-language module must define so that the merged registry
# stays complete when a fourth language is added.
REQUIRED_ATTRS = (
    "ACTION_MARKERS",
    "STATUS_MARKERS",
    "EXPLANATION_MARKERS",
    "VAGUE_FORMS",
    "CONSTRAINT_MARKERS",
    "ESCALATION_MARKERS",
    "SOFTENERS",
    "CORRECTION_MARKERS",
    "DISCLOSURE_MARKERS",
    "QUESTION_OPENERS",
    "CONTINUE_FORMS",
    "EXECUTE_REFERENCE_FORMS",
    "REVISE_REFERENCE_FORMS",
    "ASSISTANT_OFFER_MARKERS",
    "USER_GOAL_MARKERS",
    "ABSOLUTE_PRIVACY_PROMISES",
    "STANCE_ADMISSIONS",
    "GENERIC_PHRASES",
)


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_merged_registry_contains_every_language_entry(lang: str) -> None:
    module = get_lexicon(lang)
    for attr in REQUIRED_ATTRS:
        merged = getattr(i18n, attr)
        per_language = getattr(module, attr)
        if isinstance(per_language, set):
            missing = per_language - merged
        else:
            missing = [item for item in per_language if item not in merged]
        assert not missing, f"{lang}.{attr} not merged into eq_layer.i18n: {missing}"


def test_merged_registry_has_no_duplicate_entries() -> None:
    # Duplicates are not fatal, but they signal a copy-paste error between the
    # language modules and inflate matching cost.
    for attr in REQUIRED_ATTRS:
        values = getattr(i18n, attr)
        if isinstance(values, set):
            continue
        assert len(values) == len(set(values)), f"duplicate entries in {attr}"


def test_get_lexicon_all_is_the_merged_module() -> None:
    assert get_lexicon("all") is i18n
    assert get_lexicon() is i18n


def test_russian_revise_reference_resolves_against_assistant_output() -> None:
    messages = [
        {"role": "user", "content": "Сделай таблицу по данным"},
        {"role": "assistant", "content": "Готовая таблица ниже."},
        {"role": "user", "content": "исправь это"},
    ]
    ref = infer_dialogue_reference(messages)
    assert ref.active is True
    assert ref.form == "revise_reference"
    assert ref.resolved is True
    assert ref.target_turn_index == 1


def test_russian_continue_blocked_by_assistant_question() -> None:
    # A pending assistant question must not be silently treated as "continue
    # the previous goal" — same safety rule the Turkish path follows.
    messages = [
        {"role": "user", "content": "Запусти тесты"},
        {"role": "assistant", "content": "Это может занять время. Продолжать?"},
        {"role": "user", "content": "продолжай"},
    ]
    ref = infer_dialogue_reference(messages)
    assert ref.active is True
    assert ref.resolved is False
    assert ref.requires_clarification is True


def test_english_dialogue_forms_still_resolve() -> None:
    messages = [
        {"role": "user", "content": "Run the tests"},
        {"role": "assistant", "content": "I can continue with the report next."},
        {"role": "user", "content": "continue"},
    ]
    ref = infer_dialogue_reference(messages)
    assert ref.form == "continue"
    assert ref.resolved is True
    assert ref.target_turn_index == 1


def test_turkish_intent_regression_after_lexicon_split() -> None:
    intent = HeuristicIntent()
    cases = {
        "Neden bu böyle oluyor?": "explanation",
        "Şunu düzelt": "action_request",
        "Son durum ne?": "status_check",
    }
    for text, expected in cases.items():
        state = intent.infer([{"role": "user", "content": text}])
        assert state.kind == expected, f"{text!r} -> {state.kind!r}"


def test_textnorm_yo_folding_is_scoped_to_cyrillic_yo() -> None:
    assert normalise_light("ЁЛКА и всё") == "елка и все"
    assert normalise_plain("Ещё раз!") == "еще раз"
    # Folding must be idempotent and must not disturb Turkish letters.
    assert normalise_light(normalise_light("всё ЁЖ")) == "все еж"
    assert normalise_light("ÇĞİÖŞÜ") == "çği̇öşü"


def test_new_lexicon_entries_do_not_create_intent_false_positives() -> None:
    # Russian markers are merged into the global tuples; a Turkish-only sentence
    # must not start matching them.
    state = HeuristicIntent().infer([{"role": "user", "content": "Bu sabah hava çok güzel"}])
    assert state.kind == "statement"


def test_transformer_intent_rejects_unknown_classifier_labels() -> None:
    from eq_layer.intent_belief import IntentBelief

    with pytest.raises(ValueError, match="Unsupported intent labels"):
        IntentBelief.from_mapping({"greeting": 0.9, "unknown": 0.1})


def test_transformer_intent_fit_requires_two_labels() -> None:
    np = pytest.importorskip("numpy")
    from eq_layer.transformer_intent import TransformerIntent

    class _Embedder:
        def embed(self, texts, batch_size: int = 32):  # noqa: ANN001
            return np.zeros((len(texts), 4))

    adapter = TransformerIntent(embedder=_Embedder())
    single_label = [
        {"text": "a", "label": "action_request"},
        {"text": "b", "label": "action_request"},
    ]
    with pytest.raises(ValueError, match="at least two labels"):
        adapter.fit(single_label)


def test_transformer_intent_belief_is_normalised_and_matches_decision() -> None:
    np = pytest.importorskip("numpy")
    from eq_layer.transformer_intent import TransformerIntent

    class _Embedder:
        def embed(self, texts, batch_size: int = 32):  # noqa: ANN001
            rows = []
            for text in texts:
                rows.append([len(text) % 7, float("а" in text), 1.0, float(text.endswith("?"))])
            return np.asarray(rows, dtype=float)

    records = [
        {"text": "Исправь ошибку", "label": "action_request"},
        {"text": "Добавь файл", "label": "action_request"},
        {"text": "Почему падает тест", "label": "explanation"},
        {"text": "Как работает алгоритм", "label": "explanation"},
        {"text": "Какой статус сборки", "label": "status_check"},
        {"text": "Что по деплою", "label": "status_check"},
    ]
    adapter = TransformerIntent(embedder=_Embedder()).fit(records)
    state = adapter.infer([{"role": "user", "content": "Исправь ошибку"}])

    assert state.belief is not None
    total = sum(state.belief.as_dict().values())
    assert total == pytest.approx(1.0)
    assert state.risk_decision is not None
    assert state.kind == (state.risk_decision.selected_intent or "unknown")
    assert any(ev.startswith("model:") for ev in state.evidence)
