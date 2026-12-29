"""CLI script to train and evaluate the bilingual intent classifier."""

from __future__ import annotations

import argparse

from find_merkato_ai.evaluation.evaluate_intent import run_evaluation_from_config
from find_merkato_ai.training.train_intent import train_intent_classifier
from find_merkato_ai.utils.config import load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Find Merkato bilingual intent classifier."
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip test-set evaluation after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    summary = train_intent_classifier(cfg)
    logger.info("Training finished. Best model saved to: %s", summary["best_model_dir"])

    if not args.skip_eval:
        test_metrics = run_evaluation_from_config(cfg, split_name="test")
        logger.info(
            "Test evaluation complete. Overall accuracy=%.4f, F1-macro=%.4f",
            test_metrics["overall"]["accuracy"],
            test_metrics["overall"]["f1_macro"],
        )


if __name__ == "__main__":
    main()
