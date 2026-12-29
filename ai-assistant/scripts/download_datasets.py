"""CLI script to download and inspect speech datasets on explicit user request.

Does NOT run automatically during project setup. Large datasets are cached under
``datasets/raw/`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from find_merkato_ai.data.dataset_loader import (
    inspect_hf_speech_splits,
    load_dataset_et,
    load_fleurs_subsets,
)
from find_merkato_ai.utils.config import load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and inspect Dataset.ET and/or Google FLEURS subsets."
    )
    parser.add_argument(
        "--dataset",
        choices=["dataset_et", "fleurs", "all"],
        required=True,
        help="Which speech dataset to download/inspect.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream dataset metadata without downloading full audio archives.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    reports_dir = cfg.resolve_path(cfg.dataset["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("dataset_et", "all"):
        et_cfg = cfg.dataset["speech"]["dataset_et"]
        et_cache = cfg.resolve_path(et_cfg["raw_dir"])
        et_ds = load_dataset_et(
            dataset_id=et_cfg["hf_dataset_id"],
            revision=et_cfg.get("revision"),
            cache_dir=et_cache,
            streaming=args.streaming,
        )
        summary = inspect_hf_speech_splits(et_ds, "dataset_et")
        summary_path = Path(reports_dir) / "dataset_et_inspection.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Wrote Dataset.ET inspection report to %s", summary_path)

    if args.dataset in ("fleurs", "all"):
        fleurs_cfg = cfg.dataset["speech"]["fleurs"]
        fleurs_cache = cfg.resolve_path(fleurs_cfg["raw_dir"])
        subsets = list(fleurs_cfg["subsets"].values())
        fleurs_ds = load_fleurs_subsets(
            subsets=subsets,
            dataset_id=fleurs_cfg["hf_dataset_id"],
            cache_dir=fleurs_cache,
            streaming=args.streaming,
        )
        fleurs_summary = {
            code: inspect_hf_speech_splits(ds, f"fleurs_{code}")
            for code, ds in fleurs_ds.items()
        }
        summary_path = Path(reports_dir) / "fleurs_inspection.json"
        summary_path.write_text(json.dumps(fleurs_summary, indent=2), encoding="utf-8")
        logger.info("Wrote Google FLEURS inspection report to %s", summary_path)


if __name__ == "__main__":
    main()
