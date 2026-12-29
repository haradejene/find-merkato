"""Validation and normalization utilities for the bilingual intent dataset."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_INTENTS: Tuple[str, ...] = (
    "search_product",
    "search_shop",
    "get_directions",
    "alternative_route",
    "search_landmark",
    "market_information",
    "greeting",
    "unknown",
)

SUPPORTED_LANGUAGES: Tuple[str, ...] = ("am", "en")

_WHITESPACE_RE = re.compile(r"\s+")
_ETHIOPIC_CHAR_RE = re.compile(r"[\u1200-\u137F]")


@dataclass
class IntentCleaningReport:
    """Summary of validation and cleaning applied to intent records."""

    total_input: int
    valid_count: int
    rejected_missing: int = 0
    rejected_invalid_intent: int = 0
    rejected_invalid_language: int = 0
    duplicates_removed: int = 0
    conflicting_duplicate_labels: int = 0
    language_script_warnings: int = 0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert report metrics into a serializable dictionary."""
        return {
            "total_input": self.total_input,
            "valid_count": self.valid_count,
            "rejected_missing": self.rejected_missing,
            "rejected_invalid_intent": self.rejected_invalid_intent,
            "rejected_invalid_language": self.rejected_invalid_language,
            "duplicates_removed": self.duplicates_removed,
            "conflicting_duplicate_labels": self.conflicting_duplicate_labels,
            "language_script_warnings": self.language_script_warnings,
            "errors": self.errors,
        }


def normalize_intent_text(text: str, language: str = "en") -> str:
    """Normalize Amharic or English utterance text.

    Applies Unicode NFC normalization and collapses repeated whitespace.
    English text is lowercased for deduplication/consistency while Ethiopic
    characters in Amharic text are preserved untouched.

    Args:
        text: Raw utterance text.
        language: Language code (``"am"`` or ``"en"``).

    Returns:
        Cleaned utterance string.
    """
    normalized = unicodedata.normalize("NFC", text).strip()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    if language == "en":
        normalized = normalized.lower()
    return normalized


def validate_intent_record(
    record: Dict[str, Any],
    *,
    supported_intents: Sequence[str] = SUPPORTED_INTENTS,
    supported_languages: Sequence[str] = SUPPORTED_LANGUAGES,
) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate a single intent dataset record.

    Returns:
        Tuple ``(is_valid, failure_category, error_message)`` where
        ``failure_category`` is one of ``"missing"``, ``"invalid_language"``,
        or ``"invalid_intent"``.
    """
    if not isinstance(record, dict):
        return False, "missing", "Record must be a dictionary."

    for required_field in ("text", "language", "intent"):
        value = record.get(required_field)
        if not isinstance(value, str) or not value.strip():
            return False, "missing", f"Missing or empty required field '{required_field}'."

    language = record["language"].strip().lower()
    if language not in set(supported_languages):
        return (
            False,
            "invalid_language",
            f"Unsupported language '{language}'. Allowed: {list(supported_languages)}",
        )

    intent = record["intent"].strip()
    if intent not in set(supported_intents):
        return (
            False,
            "invalid_intent",
            f"Unsupported intent '{intent}'. Allowed: {list(supported_intents)}",
        )

    return True, None, None


def clean_intent_dataset(
    records: Iterable[Dict[str, Any]],
    *,
    supported_intents: Sequence[str] = SUPPORTED_INTENTS,
    supported_languages: Sequence[str] = SUPPORTED_LANGUAGES,
    deduplicate: bool = True,
    lowercase_english: bool = False,
) -> Tuple[List[Dict[str, Any]], IntentCleaningReport]:
    """Validate, normalize, and deduplicate bilingual intent records.

    Args:
        records: Iterable of raw intent JSONL dictionaries.
        supported_intents: Allowed intent labels.
        supported_languages: Allowed ISO language codes.
        deduplicate: If ``True``, removes duplicate ``(normalized_text, language)`` entries.
        lowercase_english: If ``True``, stores lowercased English text in output records.
            Deduplication always compares normalized text case-insensitively for English.

    Returns:
        Tuple of ``(cleaned_records, IntentCleaningReport)``.
    """
    raw_list = list(records)
    report = IntentCleaningReport(total_input=len(raw_list), valid_count=0)
    cleaned: List[Dict[str, Any]] = []
    seen_keys: Dict[Tuple[str, str], str] = {}

    for idx, record in enumerate(raw_list):
        is_valid, category, err_msg = validate_intent_record(
            record,
            supported_intents=supported_intents,
            supported_languages=supported_languages,
        )
        if not is_valid:
            if category == "missing":
                report.rejected_missing += 1
            elif category == "invalid_language":
                report.rejected_invalid_language += 1
            elif category == "invalid_intent":
                report.rejected_invalid_intent += 1
            report.errors.append(f"Row {idx}: {err_msg}")
            continue

        language = record["language"].strip().lower()
        intent = record["intent"].strip()
        raw_text = record["text"]

        dedup_text = normalize_intent_text(raw_text, language=language)
        output_text = (
            dedup_text
            if (lowercase_english or language != "en")
            else _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", raw_text).strip())
        )

        has_ethiopic = bool(_ETHIOPIC_CHAR_RE.search(output_text))
        if language == "am" and not has_ethiopic:
            report.language_script_warnings += 1
            logger.warning("Row %d tagged as 'am' has no Ethiopic script characters.", idx)
        elif language == "en" and has_ethiopic:
            report.language_script_warnings += 1
            logger.warning("Row %d tagged as 'en' contains Ethiopic characters.", idx)

        dedup_key = (dedup_text, language)
        if dedup_key in seen_keys:
            if seen_keys[dedup_key] != intent:
                report.conflicting_duplicate_labels += 1
                logger.warning(
                    "Conflicting intent labels for duplicate utterance '%s' (%s): %s vs %s",
                    dedup_text,
                    language,
                    seen_keys[dedup_key],
                    intent,
                )
            if deduplicate:
                report.duplicates_removed += 1
                continue
        else:
            seen_keys[dedup_key] = intent

        cleaned_record = dict(record)
        cleaned_record["text"] = output_text
        cleaned_record["language"] = language
        cleaned_record["intent"] = intent
        cleaned.append(cleaned_record)

    report.valid_count = len(cleaned)
    return cleaned, report
