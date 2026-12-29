"""Unit tests for the intent prediction service and probability confidence output."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from find_merkato_ai.models.intent_classifier import IntentClassifier, IntentClassifierConfig
from find_merkato_ai.services.intent_prediction import (
    IntentPredictionService,
    ModelNotTrainedError,
)


class _DummyTokenizer:
    def __call__(self, texts: List[str], **kwargs: Any) -> Dict[str, Any]:
        torch = pytest.importorskip("torch")
        return {
            "input_ids": torch.ones((len(texts), 4), dtype=torch.long),
            "attention_mask": torch.ones((len(texts), 4), dtype=torch.long),
        }


class _DummyModel:
    def __init__(self, logits: List[List[float]]) -> None:
        self._logits = logits
        self.config = SimpleNamespace(
            id2label={0: "search_product", 1: "search_shop", 2: "get_directions"}
        )

    def eval(self) -> None:
        return None

    def __call__(self, **kwargs: Any) -> Any:
        torch = pytest.importorskip("torch")
        return SimpleNamespace(logits=torch.tensor(self._logits, dtype=torch.float32))


def test_intent_service_raises_when_checkpoint_missing(tmp_path) -> None:
    service = IntentPredictionService(model_dir=tmp_path / "missing_checkpoint")
    with pytest.raises(ModelNotTrainedError, match="No trained intent classifier checkpoint"):
        service.predict("Where can I buy berbere?", language="en")


def test_intent_service_rejects_empty_text(tmp_path) -> None:
    service = IntentPredictionService(model_dir=tmp_path / "missing_checkpoint")
    with pytest.raises(ValueError, match="non-empty"):
        service.predict("   ", language="en")


def test_intent_prediction_uses_model_softmax_probabilities() -> None:
    pytest.importorskip("torch")
    raw_logits = [[3.0, 1.0, 0.0]]
    exp_vals = [math.exp(x) for x in raw_logits[0]]
    expected_conf = exp_vals[0] / sum(exp_vals)

    cfg = IntentClassifierConfig(
        num_labels=3,
        id2label={0: "search_product", 1: "search_shop", 2: "get_directions"},
        label2id={"search_product": 0, "search_shop": 1, "get_directions": 2},
    )
    classifier = IntentClassifier(
        config=cfg,
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(raw_logits),
        device="cpu",
    )
    service = IntentPredictionService(classifier=classifier)

    result = service.predict("Where can I buy berbere?", language="en")
    assert result["text"] == "Where can I buy berbere?"
    assert result["language"] == "en"
    assert result["intent"] == "search_product"
    assert result["confidence"] == pytest.approx(expected_conf, abs=1e-5)
