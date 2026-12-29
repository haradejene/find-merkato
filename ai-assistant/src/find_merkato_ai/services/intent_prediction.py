"""Intent prediction service wrapping a trained bilingual intent classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from find_merkato_ai.models.intent_classifier import IntentClassifier
from find_merkato_ai.utils.config import load_config
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


class ModelNotTrainedError(RuntimeError):
    """Raised when an inference request is made without a trained checkpoint."""


class IntentPredictionService:
    """Service layer for predicting user intent and probability confidence."""

    def __init__(
        self,
        model_dir: Optional[Path | str] = None,
        *,
        classifier: Optional[IntentClassifier] = None,
        max_length: int = 128,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self._classifier = classifier
        self.max_length = max_length

    @classmethod
    def from_config(cls) -> "IntentPredictionService":
        """Create a service instance configured from YAML files and environment variables."""
        cfg = load_config()
        model_path_str = (
            cfg.env.intent_model_path
            or cfg.training["intent_training"]["best_model_dir"]
        )
        max_length = int(cfg.model["intent_classifier"].get("max_length", 128))
        return cls(model_dir=cfg.resolve_path(model_path_str), max_length=max_length)

    def load_model(self) -> None:
        """Load the trained checkpoint from ``model_dir`` if not already loaded."""
        if self._classifier is not None and self._classifier.is_ready:
            return
        if self.model_dir is None or not self.model_dir.exists():
            raise ModelNotTrainedError(
                f"No trained intent classifier checkpoint found at '{self.model_dir}'. "
                "Train the model first using scripts/run_training.py."
            )
        self._classifier = IntentClassifier.from_pretrained(
            self.model_dir,
            max_length=self.max_length,
        )

    def predict(self, text: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Predict intent for a single utterance.

        Args:
            text: Spoken transcription or text query.
            language: Optional language tag (``"am"`` or ``"en"``).

        Returns:
            Dictionary with keys ``text``, ``language``, ``intent``, and ``confidence``.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input 'text' must be a non-empty string.")

        self.load_model()
        assert self._classifier is not None

        prediction = self._classifier.predict(text.strip(), language=language)
        return {
            "text": prediction["text"],
            "language": prediction.get("language"),
            "intent": prediction["intent"],
            "confidence": float(prediction["confidence"]),
        }

    def predict_batch(self, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Predict intents for a batch of ``{"text": ..., "language": ...}`` dicts."""
        self.load_model()
        assert self._classifier is not None
        return self._classifier.predict_batch(items)
