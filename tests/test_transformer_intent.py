"""Unit tests for the pluggable TransformerIntent adapter."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from eq_layer import transformer_intent as ti
from eq_layer._deps import OptionalDependencyError
from eq_layer.intent import IntentState
from eq_layer.transformer_intent import (
    TransformerIntent,
    _missing_transformer,
)


class MockTransformerEmbedder:
    """Deterministic mock embedder for offline testing."""

    def __init__(self, dim: int = 312) -> None:
        self.dim = dim

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = []
        for text in texts:
            # Deterministic pseudo-embedding from text hash
            val = sum(ord(c) for c in text)
            np.random.seed(val % 10000)
            vectors.append(np.random.randn(self.dim))
        return np.vstack(vectors)


def test_missing_transformer_dependency_error() -> None:
    exc = _missing_transformer("TestTransformer", ImportError("No module named 'torch'"))
    assert isinstance(exc, OptionalDependencyError)
    assert "transformers and torch" in str(exc)
    assert 'pip install "eq-layer[transformers]"' in str(exc)


def test_transformer_intent_fit_and_infer_end_to_end() -> None:
    records = [
        {"text": "Исправь эту ошибку", "label": "action_request"},
        {"text": "Сделай коммит", "label": "action_request"},
        {"text": "Добавь файл в репозиторий", "label": "action_request"},
        {"text": "Какой сейчас статус сборки?", "label": "status_check"},
        {"text": "Что по статусу деплоя?", "label": "status_check"},
        {"text": "Сколько еще осталось?", "label": "status_check"},
        {"text": "Почему падает сервер?", "label": "explanation"},
        {"text": "Как работает этот алгоритм?", "label": "explanation"},
    ]

    mock_embedder = MockTransformerEmbedder()
    adapter = TransformerIntent(embedder=mock_embedder)
    adapter.fit(records)

    assert adapter.training_examples == len(records)
    assert len(adapter.classes_) == 3

    # Inference on action request
    state = adapter.infer([{"role": "user", "content": "Исправь ошибку"}])
    assert state.kind in ("action_request", "status_check", "explanation", "unknown")
    assert state.confidence > 0.0
    assert state.belief is not None
    assert state.risk_decision is not None
    assert any("transformer_prediction" in ev for ev in state.evidence)


def test_transformer_intent_empty_turn() -> None:
    adapter = TransformerIntent(embedder=MockTransformerEmbedder())
    adapter.classifier = object()  # fitted stub
    state = adapter.infer([{"role": "user", "content": "   "}])
    assert state.kind == "unknown"
    assert state.needs_clarification is True
    assert "transformer:empty_user_turn" in state.evidence


def test_transformer_intent_unfitted_raises() -> None:
    adapter = TransformerIntent()
    with pytest.raises(RuntimeError, match="is not fitted"):
        adapter.infer([{"role": "user", "content": "тест"}])


def test_transformer_intent_reconciles_dialogue_evidence_in_pipeline() -> None:
    from types import SimpleNamespace

    from eq_layer.affect import HeuristicAffect
    from eq_layer.policies import Selector
    from eq_layer.response_experiment import FullEQPipeline
    from eq_layer.tracker import ConversationTracker
    from eq_layer.trained_subtext import SubtextDecision

    class StubSubtext:
        def infer(self, messages, affect, annotated=None):  # noqa: ANN001
            return SubtextDecision(
                label="statement",
                confidence=1.0,
                signals=SimpleNamespace(act="directive", act_confidence=0.9),
                evidence_level="derived",
                evidence=(),
            )

    records = [
        {"text": "Исправь эту ошибку", "label": "action_request"},
        {"text": "Добавь файл", "label": "action_request"},
        {"text": "Почему падает сервер?", "label": "explanation"},
        {"text": "Как работает алгоритм?", "label": "explanation"},
    ]
    adapter = TransformerIntent(embedder=MockTransformerEmbedder()).fit(records)
    pipeline = FullEQPipeline(
        tracker=ConversationTracker(affect=HeuristicAffect(), subtext=StubSubtext()),
        intent=adapter,
        selector=Selector(),
    )

    steered, metadata = pipeline.steer_messages(
        [{"role": "user", "content": "Исправь ошибку"}]
    )

    assert steered[0]["role"] == "system"
    assert "intent_kind_raw" in metadata
    assert "intent_belief_raw" in metadata


class _FakeTensor:
    def __init__(self, array: object) -> None:
        self.array = np.asarray(array, dtype=float)

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self.array, dim))

    def expand(self, *shape: object) -> _FakeTensor:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(np.broadcast_to(self.array, shape))

    def float(self) -> _FakeTensor:
        return self

    def size(self) -> tuple[int, ...]:
        return self.array.shape

    def sum(self, dim: int) -> _FakeTensor:
        return _FakeTensor(self.array.sum(axis=dim))

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.array

    def __mul__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.array * other.array)

    def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.array / other.array)


class _FakeBatch(dict):
    def to(self, device: str) -> _FakeBatch:
        return self


class _FakeTokenizer:
    @classmethod
    def from_pretrained(cls, model_name: str) -> _FakeTokenizer:
        return cls()

    def __call__(self, batch: list[str], **kwargs: object) -> _FakeBatch:
        return _FakeBatch(
            {
                "input_ids": _FakeTensor(np.ones((len(batch), 3))),
                "attention_mask": _FakeTensor(np.ones((len(batch), 3))),
            }
        )


class _FakeModel:
    @classmethod
    def from_pretrained(cls, model_name: str) -> _FakeModel:
        return cls()

    def to(self, device: str) -> _FakeModel:
        return self

    def eval(self) -> _FakeModel:
        return self

    def __call__(self, **encoded: object) -> SimpleNamespace:
        batch = len(encoded["input_ids"].array)  # type: ignore[attr-defined]
        return SimpleNamespace(last_hidden_state=_FakeTensor(np.ones((batch, 3, 4))))


def _fake_torch() -> SimpleNamespace:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: nullcontext(),
        sum=lambda tensor, dim: tensor.sum(dim),
        clamp=lambda tensor, min: _FakeTensor(np.maximum(tensor.array, min)),
    )


def test_transformer_embedding_pipeline_embeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_FakeModel, AutoTokenizer=_FakeTokenizer),
    )

    pipeline = ti.TransformerEmbeddingPipeline(device="cpu")
    vectors = pipeline.embed(["a", "b"], batch_size=2)

    assert vectors.shape == (2, 4)


def test_transformer_embedding_pipeline_requires_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(OptionalDependencyError):
        ti.TransformerEmbeddingPipeline()


def test_transformer_embedding_pipeline_reports_model_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenModel(_FakeModel):
        @classmethod
        def from_pretrained(cls, model_name: str) -> _BrokenModel:
            raise RuntimeError("no weights")

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=_BrokenModel, AutoTokenizer=_FakeTokenizer),
    )

    with pytest.raises(RuntimeError, match="Failed to load transformer model"):
        ti.TransformerEmbeddingPipeline()


def test_transformer_intent_from_bundled_uses_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubPipeline:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
            return np.zeros((len(texts), 4))

    monkeypatch.setattr(ti, "TransformerEmbeddingPipeline", _StubPipeline)

    adapter = ti.TransformerIntent.from_bundled()

    assert adapter.training_examples > 0
    assert adapter.classifier is not None


def test_transformer_intent_fit_requires_sklearn(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("sklearn"):
            raise ImportError("sklearn is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    class _Embedder:
        def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
            return np.zeros((len(texts), 4))

    records = [
        {"text": "a", "label": "action_request"},
        {"text": "b", "label": "explanation"},
    ]
    with pytest.raises(OptionalDependencyError):
        ti.TransformerIntent(embedder=_Embedder()).fit(records)


def test_transformer_intent_reconcile_without_belief_returns_state() -> None:
    adapter = TransformerIntent()
    state = IntentState(
        kind="unknown",
        canonical_request="",
        response_mode="clarify",
        confidence=0.0,
        explicit=False,
        needs_clarification=True,
        constraints=(),
        evidence=(),
    )

    assert adapter.reconcile_with_dialogue_evidence(state, [], None) is state


def test_transformer_intent_reconcile_records_fusion_evidence() -> None:
    records = [
        {"text": "Исправь ошибку", "label": "action_request"},
        {"text": "Добавь файл", "label": "action_request"},
        {"text": "Почему падает тест", "label": "explanation"},
        {"text": "Как работает алгоритм", "label": "explanation"},
    ]
    adapter = TransformerIntent(embedder=MockTransformerEmbedder()).fit(records)
    raw = adapter.infer([{"role": "user", "content": "Исправь ошибку"}])

    fused = adapter.reconcile_with_dialogue_evidence(
        raw,
        [{"role": "user", "content": "Исправь ошибку"}],
        SimpleNamespace(act="directive", act_confidence=1.0),
    )

    assert any(ev.startswith("belief_fusion:") for ev in fused.evidence)
    assert fused.belief is not None
    assert fused.risk_decision is not None


def test_transformer_intent_reconcile_without_signals_keeps_state() -> None:
    records = [
        {"text": "Исправь ошибку", "label": "action_request"},
        {"text": "Добавь файл", "label": "action_request"},
        {"text": "Почему падает тест", "label": "explanation"},
        {"text": "Как работает алгоритм", "label": "explanation"},
    ]
    adapter = TransformerIntent(embedder=MockTransformerEmbedder()).fit(records)
    raw = adapter.infer([{"role": "user", "content": "Исправь ошибку"}])

    assert (
        adapter.reconcile_with_dialogue_evidence(
            raw,
            [{"role": "user", "content": "Исправь ошибку"}],
            None,
        )
        is raw
    )
