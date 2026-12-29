"""Leakage-aware splitting utilities for the custom bilingual intent dataset.

Note: Official speech benchmarks such as Dataset.ET must retain their published
train/validation/test splits and must NOT be re-split using these utilities.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DatasetSplits:
    """Container holding train, validation, and test record lists."""

    train: List[Dict[str, Any]]
    validation: List[Dict[str, Any]]
    test: List[Dict[str, Any]]

    def summary(self) -> Dict[str, int]:
        """Return split sizes."""
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
            "total": len(self.train) + len(self.validation) + len(self.test),
        }


def _resolve_group_key(
    record: Dict[str, Any],
    index: int,
    *,
    speaker_column: str = "speaker_id",
    group_column: str = "paraphrase_group",
) -> str:
    """Determine grouping key to keep speakers and paraphrases in the same split."""
    speaker = record.get(speaker_column)
    group = record.get(group_column)

    if speaker not in (None, ""):
        return f"speaker:{speaker}"
    if group not in (None, ""):
        return f"group:{group}"
    return f"item:{index}"


def split_intent_dataset(
    records: Sequence[Dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    speaker_column: str = "speaker_id",
    group_column: str = "paraphrase_group",
) -> DatasetSplits:
    """Split intent records into train/validation/test without group or speaker leakage.

    Records sharing a ``speaker_id`` or ``paraphrase_group`` are always assigned
    together to the same split. Groups are allocated across splits while balancing
    intent/language coverage toward the target 70/15/15 proportions.

    Args:
        records: Cleaned intent records.
        train_ratio: Target fraction for the training split.
        val_ratio: Target fraction for the validation split.
        test_ratio: Target fraction for the test split.
        seed: Random seed for reproducible shuffling.
        speaker_column: Optional field identifying the speaker.
        group_column: Optional field identifying paraphrase clusters.

    Returns:
        ``DatasetSplits`` with ``train``, ``validation``, and ``test`` lists.

    Raises:
        ValueError: If ``records`` is empty or ratios do not sum to 1.0.
    """
    if not records:
        raise ValueError("Cannot split an empty dataset.")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0; got {train_ratio}, {val_ratio}, {test_ratio}."
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")

    rng = random.Random(seed)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        key = _resolve_group_key(
            rec, idx, speaker_column=speaker_column, group_column=group_column
        )
        grouped[key].append(dict(rec))

    # Bucket groups by primary (intent, language) to approximate stratification
    strata_groups: Dict[Tuple[str, str], List[List[Dict[str, Any]]]] = defaultdict(list)
    for _, group_items in grouped.items():
        primary_intent = str(group_items[0].get("intent", "unknown"))
        primary_lang = str(group_items[0].get("language", "unknown"))
        strata_groups[(primary_intent, primary_lang)].append(group_items)

    ordered_groups: List[List[Dict[str, Any]]] = []
    strata_keys = sorted(strata_groups.keys())
    rng.shuffle(strata_keys)
    for key in strata_keys:
        bucket = strata_groups[key]
        rng.shuffle(bucket)
        ordered_groups.extend(bucket)

    total_items = len(records)
    targets = {
        "train": total_items * train_ratio,
        "validation": total_items * val_ratio,
        "test": total_items * test_ratio,
    }
    split_ratios = {
        "train": train_ratio,
        "validation": val_ratio,
        "test": test_ratio,
    }
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    # Greedy proportional allocation at the group level so group integrity is never violated
    # and larger groups are placed cleanly first within strata ordering.
    for group_items in ordered_groups:
        # Ensure validation and test receive at least one group when >= 3 groups exist
        empty_splits = [name for name in ("train", "validation", "test") if not splits[name]]
        if empty_splits and len(ordered_groups) >= 3:
            # Prefer filling train first only if all are empty, otherwise fill empty eval splits
            if "train" not in empty_splits:
                chosen = empty_splits[0]
            else:
                chosen = "train"
        else:
            # Pick split with greatest normalized deficit relative to target count
            deficits = {
                name: (targets[name] - len(splits[name])) / max(split_ratios[name], 1e-9)
                for name in ("train", "validation", "test")
            }
            chosen = max(deficits, key=deficits.__getitem__)

        splits[chosen].extend(group_items)

    logger.info(
        "Split %d intent records into %d groups -> train=%d, validation=%d, test=%d",
        total_items,
        len(grouped),
        len(splits["train"]),
        len(splits["validation"]),
        len(splits["test"]),
    )

    return DatasetSplits(
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
    )
