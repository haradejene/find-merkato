"""Text-to-speech (TTS) service interface placeholder for Amharic and English."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_TTS_LANGUAGES: Tuple[str, ...] = ("am", "en")


@dataclass
class SynthesizedSpeech:
    """Container for synthesized waveform output."""

    audio: Any
    sampling_rate: int
    language: str
    text: str


class TextToSpeechService:
    """Placeholder TTS interface for future Amharic & English voice synthesis."""

    def __init__(self, provider: str = "placeholder", sampling_rate: int = 22050) -> None:
        self.provider = provider
        self.sampling_rate = sampling_rate

    def synthesize(self, text: str, language: str = "am") -> SynthesizedSpeech:
        """Synthesize spoken audio from text.

        Raises:
            ValueError: If text is empty or language is unsupported.
            NotImplementedError: Until a concrete TTS backend (e.g. MMS-TTS/VITS) is wired.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input 'text' must be a non-empty string.")

        lang = language.strip().lower()
        if lang not in SUPPORTED_TTS_LANGUAGES:
            raise ValueError(
                f"Unsupported TTS language '{language}'. Supported: {list(SUPPORTED_TTS_LANGUAGES)}"
            )

        logger.info("TTS requested for language='%s' using provider='%s'.", lang, self.provider)
        raise NotImplementedError(
            "Text-to-speech synthesis is not implemented yet. "
            "Configure a pretrained bilingual/Amharic TTS backend in future milestones."
        )
