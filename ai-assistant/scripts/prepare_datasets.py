"""Prepare and validate the bilingual intent dataset and generate dataset reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from find_merkato_ai.data.dataset_loader import load_intent_jsonl, save_intent_jsonl
from find_merkato_ai.data.dataset_splitting import split_intent_dataset
from find_merkato_ai.data.intent_cleaning import clean_intent_dataset
from find_merkato_ai.utils.config import load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, validate, and split the bilingual intent JSONL dataset."
    )
    parser.add_argument(
        "--raw-intents",
        type=Path,
        default=None,
        help="Optional override path to raw bilingual intents JSONL file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    intents_cfg = cfg.dataset["intents"]
    seed = int(cfg.dataset.get("random_seed", 42))

    raw_path = args.raw_intents or cfg.resolve_path(intents_cfg["raw_file"])
    raw_records = load_intent_jsonl(raw_path)

    cleaned_records, cleaning_report = clean_intent_dataset(
        raw_records,
        supported_intents=intents_cfg["supported_intents"],
        supported_languages=intents_cfg["supported_languages"],
    )

    ratios = intents_cfg["split_ratios"]
    splits = split_intent_dataset(
        cleaned_records,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["validation"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
        speaker_column=intents_cfg.get("speaker_column", "speaker_id"),
        group_column=intents_cfg.get("group_column", "paraphrase_group"),
    )

    save_intent_jsonl(splits.train, cfg.resolve_path(intents_cfg["train_file"]))
    save_intent_jsonl(splits.validation, cfg.resolve_path(intents_cfg["validation_file"]))
    save_intent_jsonl(splits.test, cfg.resolve_path(intents_cfg["test_file"]))

    reports_dir = cfg.resolve_path(cfg.dataset["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "cleaning": cleaning_report.to_dict(),
        "splits": splits.summary(),
    }
    report_path = reports_dir / "intent_dataset_report.json"
    report_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Intent dataset preparation complete. Report saved to %s", report_path)


if __name__ == "__main__":
    main()
