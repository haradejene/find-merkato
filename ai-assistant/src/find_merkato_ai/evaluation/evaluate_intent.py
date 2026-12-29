"""Evaluation runner for trained bilingual intent classification models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from find_merkato_ai.data.dataset_loader import load_intent_jsonl
from find_merkato_ai.data.intent_cleaning import SUPPORTED_INTENTS
from find_merkato_ai.evaluation.metrics import (
    compute_bilingual_intent_metrics,
    save_confusion_matrix_plot,
)
from find_merkato_ai.models.intent_classifier import IntentClassifier
from find_merkato_ai.utils.config import ProjectConfig, load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_intent_model(
    model_dir: Path | str,
    test_file: Path | str,
    *,
    reports_dir: Path | str,
    split_name: str = "test",
    max_length: int = 128,
    save_plot: bool = True,
) -> Dict[str, Any]:
    """Evaluate a saved intent classifier checkpoint on a JSONL evaluation split."""
    records = load_intent_jsonl(test_file)
    classifier = IntentClassifier.from_pretrained(model_dir, max_length=max_length)

    predictions = classifier.predict_batch(records)
    y_true = [rec["intent"] for rec in records]
    y_pred = [pred["intent"] for pred in predictions]
    languages = [rec["language"] for rec in records]

    metrics = compute_bilingual_intent_metrics(
        y_true=y_true,
        y_pred=y_pred,
        languages=languages,
        labels=SUPPORTED_INTENTS,
    )

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"intent_{split_name}_metrics.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    logger.info("Saved %s evaluation metrics to %s", split_name, report_path)

    if save_plot:
        cm_path = out_dir / f"intent_{split_name}_confusion_matrix.png"
        save_confusion_matrix_plot(
            metrics["overall"]["confusion_matrix"],
            labels=metrics["overall"]["labels"],
            output_path=cm_path,
            title=f"Find Merkato Intent Classifier ({split_name})",
        )

    return metrics


def run_evaluation_from_config(
    config: Optional[ProjectConfig] = None,
    *,
    model_dir: Optional[Path | str] = None,
    split_name: str = "test",
) -> Dict[str, Any]:
    """Load YAML project config and run intent evaluation."""
    cfg = config or load_config()
    resolved_model_dir = (
        Path(model_dir)
        if model_dir
        else cfg.resolve_path(cfg.training["intent_training"]["best_model_dir"])
    )
    split_key = f"{split_name}_file"
    test_file = cfg.resolve_path(cfg.dataset["intents"][split_key])
    reports_dir = cfg.resolve_path(cfg.training["intent_training"]["reports_dir"])
    max_length = int(cfg.model["intent_classifier"].get("max_length", 128))
    save_plot = bool(cfg.training["evaluation"].get("save_confusion_matrix", True))

    return evaluate_intent_model(
        model_dir=resolved_model_dir,
        test_file=test_file,
        reports_dir=reports_dir,
        split_name=split_name,
        max_length=max_length,
        save_plot=save_plot,
    )
