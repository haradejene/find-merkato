"""Unit tests for leakage-aware bilingual intent dataset splitting."""

from __future__ import annotations

import pytest

from find_merkato_ai.data.dataset_splitting import split_intent_dataset
from find_merkato_ai.data.intent_cleaning import SUPPORTED_INTENTS


def test_split_intent_dataset_ratios_and_reproducibility() -> None:
    records = []
    for idx in range(40):
        intent = SUPPORTED_INTENTS[idx % len(SUPPORTED_INTENTS)]
        lang = "en" if idx % 2 == 0 else "am"
        records.append({"text": f"Sample utterance {idx}", "language": lang, "intent": intent})

    splits_a = split_intent_dataset(
        records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    splits_b = split_intent_dataset(
        records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    assert splits_a.summary() == {"train": 28, "validation": 6, "test": 6, "total": 40}
    assert splits_a.train == splits_b.train
    assert splits_a.validation == splits_b.validation
    assert splits_a.test == splits_b.test


def test_split_intent_dataset_prevents_paraphrase_and_speaker_leakage() -> None:
    records = [
        {
            "text": "Where can I buy berbere?",
            "language": "en",
            "intent": "search_product",
            "paraphrase_group": "g1",
        },
        {
            "text": "Where is berbere sold?",
            "language": "en",
            "intent": "search_product",
            "paraphrase_group": "g1",
        },
        {
            "text": "Speaker one greeting",
            "language": "en",
            "intent": "greeting",
            "speaker_id": "spk_1",
        },
        {
            "text": "Speaker one second query",
            "language": "en",
            "intent": "search_shop",
            "speaker_id": "spk_1",
        },
        {"text": "Independent query 1", "language": "en", "intent": "get_directions"},
        {"text": "Independent query 2", "language": "am", "intent": "search_landmark"},
        {"text": "Independent query 3", "language": "am", "intent": "market_information"},
        {"text": "Independent query 4", "language": "en", "intent": "alternative_route"},
        {"text": "Independent query 5", "language": "en", "intent": "unknown"},
        {"text": "Independent query 6", "language": "am", "intent": "search_product"},
    ]

    splits = split_intent_dataset(records, seed=123)

    def _find_split(predicate) -> set[str]:
        found = set()
        for name, items in (
            ("train", splits.train),
            ("validation", splits.validation),
            ("test", splits.test),
        ):
            if any(predicate(item) for item in items):
                found.add(name)
        return found

    assert len(_find_split(lambda r: r.get("paraphrase_group") == "g1")) == 1
    assert len(_find_split(lambda r: r.get("speaker_id") == "spk_1")) == 1


def test_split_intent_dataset_validates_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        split_intent_dataset([])

    with pytest.raises(ValueError, match="sum to 1.0"):
        split_intent_dataset(
            [{"text": "hi", "language": "en", "intent": "greeting"}],
            train_ratio=0.8,
            val_ratio=0.2,
            test_ratio=0.2,
        )
