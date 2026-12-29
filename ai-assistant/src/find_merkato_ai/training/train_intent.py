"""Training pipeline for the bilingual (Amharic & English) intent classifier."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

from find_merkato_ai.data.dataset_loader import load_intent_jsonl
from find_merkato_ai.evaluation.metrics import compute_intent_metrics
from find_merkato_ai.models.intent_classifier import (
    IntentClassifier,
    IntentClassifierConfig,
    IntentDataset,
)
from find_merkato_ai.utils.config import ProjectConfig, load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def _set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_intent_classifier(config: Optional[ProjectConfig] = None) -> Dict[str, Any]:
    """Train and validate a Hugging Face intent classifier using YAML configuration.

    Args:
        config: Optional ``ProjectConfig`` instance. Loads default YAML configs when omitted.

    Returns:
        Dictionary containing validation metrics and saved checkpoint path.
    """
    import numpy as np
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    cfg = config or load_config()
    seed = int(cfg.training.get("seed", 42))
    _set_global_seed(seed)

    model_section = cfg.model["intent_classifier"]
    train_section = cfg.training["intent_training"]
    intent_data_section = cfg.dataset["intents"]

    train_path = cfg.resolve_path(intent_data_section["train_file"])
    val_path = cfg.resolve_path(intent_data_section["validation_file"])

    train_records = load_intent_jsonl(train_path)
    val_records = load_intent_jsonl(val_path)
    if not train_records or not val_records:
        raise ValueError("Training and validation intent files must be non-empty.")

    raw_id2label = model_section["id2label"]
    id2label = {int(k): v for k, v in raw_id2label.items()}
    label2id = {str(k): int(v) for k, v in model_section["label2id"].items()}

    clf_config = IntentClassifierConfig(
        pretrained_model_name=str(model_section["pretrained_model_name"]),
        max_length=int(model_section.get("max_length", 128)),
        num_labels=int(model_section.get("num_labels", len(id2label))),
        id2label=id2label,
        label2id=label2id,
    )
    classifier = IntentClassifier(clf_config)
    classifier.initialize()

    train_encodings = classifier.tokenize([r["text"] for r in train_records])
    val_encodings = classifier.tokenize([r["text"] for r in val_records])

    train_labels = [label2id[r["intent"]] for r in train_records]
    val_labels = [label2id[r["intent"]] for r in val_records]

    train_dataset = IntentDataset(train_encodings, train_labels)
    val_dataset = IntentDataset(val_encodings, val_labels)

    output_dir = cfg.resolve_path(train_section["output_dir"])
    best_model_dir = cfg.resolve_path(train_section["best_model_dir"])
    logs_dir = cfg.resolve_path(train_section["logs_dir"])
    reports_dir = cfg.resolve_path(train_section["reports_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    def _compute_trainer_metrics(eval_pred: Any) -> Dict[str, float]:
        logits, true_ids = eval_pred
        pred_ids = np.argmax(logits, axis=-1)
        y_true_str = [id2label[int(i)] for i in true_ids]
        y_pred_str = [id2label[int(i)] for i in pred_ids]
        metrics = compute_intent_metrics(
            y_true_str,
            y_pred_str,
            labels=[id2label[i] for i in sorted(id2label.keys())],
        )
        return {
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        logging_dir=str(logs_dir),
        per_device_train_batch_size=int(train_section.get("batch_size", 16)),
        per_device_eval_batch_size=int(train_section.get("eval_batch_size", 32)),
        learning_rate=float(train_section.get("learning_rate", 2e-5)),
        weight_decay=float(train_section.get("weight_decay", 0.01)),
        num_train_epochs=float(train_section.get("num_epochs", 5)),
        warmup_ratio=float(train_section.get("warmup_ratio", 0.1)),
        fp16=bool(train_section.get("fp16", False)),
        eval_strategy=str(train_section.get("evaluation_strategy", "epoch")),
        save_strategy=str(train_section.get("save_strategy", "epoch")),
        load_best_model_at_end=bool(train_section.get("load_best_model_at_end", True)),
        metric_for_best_model=str(train_section.get("metric_for_best_model", "f1_macro")),
        seed=seed,
        report_to="none",
    )

    patience = int(train_section.get("early_stopping_patience", 2))
    callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)] if patience > 0 else []

    trainer = Trainer(
        model=classifier.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=_compute_trainer_metrics,
        callbacks=callbacks,
    )

    logger.info(
        "Starting intent classifier training with %d train / %d val examples.",
        len(train_dataset),
        len(val_dataset),
    )
    trainer.train()
    eval_results = trainer.evaluate()

    classifier.model = trainer.model
    classifier.save_pretrained(best_model_dir)

    summary = {
        "pretrained_model_name": clf_config.pretrained_model_name,
        "train_examples": len(train_dataset),
        "validation_examples": len(val_dataset),
        "validation_metrics": eval_results,
        "best_model_dir": str(best_model_dir),
    }
    summary_path = Path(reports_dir) / "intent_training_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("Saved training summary to %s", summary_path)

    return summary
