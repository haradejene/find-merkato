"""Evaluation metrics for bilingual intent classification and ASR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def compute_intent_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Optional[Sequence[str]] = None,
    average: str = "macro",
    zero_division: int = 0,
) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, and confusion matrix.

    Args:
        y_true: Ground-truth intent labels.
        y_pred: Predicted intent labels.
        labels: Ordered list of possible intent labels for confusion matrix alignment.
        average: Averaging mode for precision, recall, and F1 (``"macro"`` or ``"weighted"``).
        zero_division: Value to return when a class has zero predicted/true samples.

    Returns:
        Dictionary containing scalar metrics, confusion matrix, and label order.
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred)})."
        )
    if not y_true:
        raise ValueError("Cannot compute intent metrics on empty label sequences.")

    label_order = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))

    acc = float(accuracy_score(y_true, y_pred))
    precision = float(
        precision_score(
            y_true, y_pred, labels=label_order, average=average, zero_division=zero_division
        )
    )
    recall = float(
        recall_score(
            y_true, y_pred, labels=label_order, average=average, zero_division=zero_division
        )
    )
    f1 = float(
        f1_score(
            y_true, y_pred, labels=label_order, average=average, zero_division=zero_division
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_order).tolist()
    per_class = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        output_dict=True,
        zero_division=zero_division,
    )

    return {
        "support": len(y_true),
        "accuracy": round(acc, 6),
        f"precision_{average}": round(precision, 6),
        f"recall_{average}": round(recall, 6),
        f"f1_{average}": round(f1, 6),
        "labels": label_order,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def compute_bilingual_intent_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    languages: Sequence[str],
    *,
    labels: Optional[Sequence[str]] = None,
    average: str = "macro",
    zero_division: int = 0,
) -> Dict[str, Any]:
    """Compute overall and per-language (Amharic and English) intent metrics."""
    if not (len(y_true) == len(y_pred) == len(languages)):
        raise ValueError("y_true, y_pred, and languages must have identical lengths.")

    results: Dict[str, Any] = {
        "overall": compute_intent_metrics(
            y_true,
            y_pred,
            labels=labels,
            average=average,
            zero_division=zero_division,
        ),
        "by_language": {},
    }

    for lang in sorted(set(languages)):
        indices = [i for i, item_lang in enumerate(languages) if item_lang == lang]
        lang_true = [y_true[i] for i in indices]
        lang_pred = [y_pred[i] for i in indices]
        results["by_language"][lang] = compute_intent_metrics(
            lang_true,
            lang_pred,
            labels=labels,
            average=average,
            zero_division=zero_division,
        )

    return results


def save_confusion_matrix_plot(
    confusion_matrix_values: Sequence[Sequence[int]],
    labels: Sequence[str],
    output_path: Path | str,
    *,
    title: str = "Intent Classification Confusion Matrix",
) -> Path:
    """Render and save a confusion matrix heatmap image."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        confusion_matrix_values,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    ax.set_title(title)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(dest, dpi=150)
    plt.close(fig)

    logger.info("Saved confusion matrix plot to %s", dest)
    return dest


def compute_asr_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) for ASR outputs.

    Uses Hugging Face ``evaluate`` when available, with ``jiwer`` fallback.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses."
        )
    if not references:
        raise ValueError("Cannot compute ASR metrics on empty sequences.")

    refs = list(references)
    hyps = list(hypotheses)

    try:
        import evaluate  # type: ignore

        wer_metric = evaluate.load("wer")
        cer_metric = evaluate.load("cer")
        wer_score = float(wer_metric.compute(references=refs, predictions=hyps))
        cer_score = float(cer_metric.compute(references=refs, predictions=hyps))
    except Exception:
        import jiwer  # type: ignore

        wer_score = float(jiwer.wer(refs, hyps))
        cer_score = float(jiwer.cer(refs, hyps))

    return {
        "wer": round(wer_score, 6),
        "cer": round(cer_score, 6),
        "num_utterances": len(refs),
    }
