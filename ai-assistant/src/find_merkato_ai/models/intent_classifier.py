"""Bilingual (Amharic & English) intent classification model built on Hugging Face Transformers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from find_merkato_ai.data.intent_cleaning import SUPPORTED_INTENTS
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IntentClassifierConfig:
    """Configuration for initializing or loading the intent classifier."""

    pretrained_model_name: str = "xlm-roberta-base"
    max_length: int = 128
    num_labels: int = len(SUPPORTED_INTENTS)
    id2label: Dict[int, str] = field(
        default_factory=lambda: {idx: label for idx, label in enumerate(SUPPORTED_INTENTS)}
    )
    label2id: Dict[str, int] = field(
        default_factory=lambda: {label: idx for idx, label in enumerate(SUPPORTED_INTENTS)}
    )


class IntentDataset:
    """PyTorch-compatible dataset for tokenized intent classification examples."""

    def __init__(
        self,
        encodings: Dict[str, Any],
        labels: Optional[Sequence[int]] = None,
    ) -> None:
        self.encodings = encodings
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        first_key = next(iter(self.encodings))
        return len(self.encodings[first_key])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class IntentClassifier:
    """Wrapper around Hugging Face sequence classification models for intent detection."""

    def __init__(
        self,
        config: Optional[IntentClassifierConfig] = None,
        *,
        tokenizer: Any = None,
        model: Any = None,
        device: Optional[str] = None,
    ) -> None:
        self.config = config or IntentClassifierConfig()
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def initialize(self) -> None:
        """Load pretrained tokenizer and classification head from Hugging Face Hub or local path."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_name = self.config.pretrained_model_name
        logger.info("Initializing intent classifier from '%s'", model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=self.config.num_labels,
            id2label=self.config.id2label,
            label2id=self.config.label2id,
        )

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    @property
    def is_ready(self) -> bool:
        """Return ``True`` when both tokenizer and model are loaded."""
        return self.tokenizer is not None and self.model is not None

    def tokenize(self, texts: Sequence[str]) -> Dict[str, Any]:
        """Tokenize input utterances using the configured Hugging Face tokenizer."""
        if self.tokenizer is None:
            raise RuntimeError(
                "Tokenizer is not initialized. Call initialize() or from_pretrained() first."
            )

        return self.tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
        )

    def predict(self, text: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Predict intent and softmax confidence score for a single utterance.

        Args:
            text: Input user query in Amharic or English.
            language: Optional ISO language tag (``"am"`` or ``"en"``).

        Returns:
            Dictionary matching ``{"text", "language", "intent", "confidence"}``.
        """
        results = self.predict_batch([{"text": text, "language": language}])
        return results[0]

    def predict_batch(self, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Predict intents and probability-derived confidence scores for a batch of items."""
        if not self.is_ready:
            raise RuntimeError(
                "IntentClassifier model and tokenizer are not loaded. "
                "Train a checkpoint or load a saved model with from_pretrained()."
            )
        if not items:
            return []

        import torch

        texts = [str(item["text"]) for item in items]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )

        target_device = self.device or "cpu"
        encoded = {k: v.to(target_device) for k, v in encoded.items()}

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            confidences, predicted_ids = torch.max(probabilities, dim=-1)

        id2label = getattr(self.model.config, "id2label", None) or self.config.id2label
        predictions: List[Dict[str, Any]] = []
        for item, pred_id, conf in zip(items, predicted_ids.tolist(), confidences.tolist()):
            intent_label = id2label.get(pred_id) or id2label.get(str(pred_id), "unknown")
            predictions.append(
                {
                    "text": item["text"],
                    "language": item.get("language"),
                    "intent": intent_label,
                    "confidence": round(float(conf), 6),
                }
            )
        return predictions

    def save_pretrained(self, output_dir: Path | str) -> Path:
        """Persist fine-tuned model weights and tokenizer to disk."""
        if not self.is_ready:
            raise RuntimeError("Cannot save IntentClassifier before model/tokenizer are loaded.")
        dest = Path(output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(dest))
        self.tokenizer.save_pretrained(str(dest))
        logger.info("Saved intent classifier checkpoint to %s", dest)
        return dest

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path | str,
        *,
        max_length: int = 128,
        device: Optional[str] = None,
    ) -> "IntentClassifier":
        """Load a saved intent classifier checkpoint and tokenizer from disk."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(model_dir)
        if not path.exists():
            raise FileNotFoundError(f"Saved intent classifier directory not found: {path}")

        logger.info("Loading intent classifier from %s", path)
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(resolved_device)

        raw_id2label = getattr(model.config, "id2label", {})
        id2label = {int(k): v for k, v in raw_id2label.items()}
        label2id = {v: k for k, v in id2label.items()}

        cfg = IntentClassifierConfig(
            pretrained_model_name=str(path),
            max_length=max_length,
            num_labels=len(id2label) or len(SUPPORTED_INTENTS),
            id2label=id2label or {idx: lbl for idx, lbl in enumerate(SUPPORTED_INTENTS)},
            label2id=label2id or {lbl: idx for idx, lbl in enumerate(SUPPORTED_INTENTS)},
        )
        return cls(config=cfg, tokenizer=tokenizer, model=model, device=resolved_device)
