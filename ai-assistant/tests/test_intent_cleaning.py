"""Unit tests for bilingual intent validation, normalization, and cleaning."""

from __future__ import annotations

from find_merkato_ai.data.intent_cleaning import (
    SUPPORTED_INTENTS,
    clean_intent_dataset,
    normalize_intent_text,
)


def test_supported_intents_contains_eight_defined_classes() -> None:
    expected = {
        "search_product",
        "search_shop",
        "get_directions",
        "alternative_route",
        "search_landmark",
        "market_information",
        "greeting",
        "unknown",
    }
    assert set(SUPPORTED_INTENTS) == expected
    assert len(SUPPORTED_INTENTS) == 8


def test_normalize_intent_text_preserves_amharic_and_cleans_whitespace() -> None:
    am_text = "  በርበሬ   የት   መግዛት   እችላለሁ?  "
    assert normalize_intent_text(am_text, language="am") == "በርበሬ የት መግዛት እችላለሁ?"

    en_text = "  Where   can I buy   Berbere? "
    assert normalize_intent_text(en_text, language="en") == "where can i buy berbere?"


def test_clean_intent_dataset_filters_invalid_and_deduplicates() -> None:
    raw_records = [
        {"text": "Where can I buy berbere?", "language": "en", "intent": "search_product"},
        {"text": "  where  can i buy berbere? ", "language": "en", "intent": "search_product"},
        {"text": "በርበሬ የት መግዛት እችላለሁ?", "language": "am", "intent": "search_product"},
        {"text": "", "language": "en", "intent": "greeting"},
        {"text": "Where is Anwar Mosque?", "language": "fr", "intent": "search_landmark"},
        {"text": "Open the door", "language": "en", "intent": "invalid_intent_name"},
        {"text": "Where can I buy berbere?", "language": "en", "intent": "search_shop"},
    ]

    cleaned, report = clean_intent_dataset(raw_records, deduplicate=True)

    assert len(cleaned) == 2
    assert report.total_input == 7
    assert report.valid_count == 2
    assert report.rejected_missing == 1
    assert report.rejected_invalid_language == 1
    assert report.rejected_invalid_intent == 1
    assert report.duplicates_removed == 2
    assert report.conflicting_duplicate_labels == 1
