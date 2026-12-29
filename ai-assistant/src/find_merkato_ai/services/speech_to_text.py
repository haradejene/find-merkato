"""Speech-to-text (ASR) interface supporting Whisper and wav2vec 2.0 pretrained models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from find_merkato_ai.data.audio_validation import validate_audio_file
from find_merkato_ai.data.speech_cleaning import prepare_audio_array
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_ASR_LANGUAGES: Dict[str, str] = {
    "am": "amharic",
    "en": "english",
}


@dataclass
class TranscriptionResult:
    """Structured ASR transcription output."""

    text: str
    language: str
    model_name: str
    sampling_rate: int
    duration_sec: float


class SpeechToTextService:
    """Clean ASR interface for loading, preprocessing, and transcribing Amharic/English speech.

    Supports Hugging Face Whisper and wav2vec 2.0 architectures. Pretrained weights
    are loaded lazily on demand rather than during package initialization.
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        *,
        target_sampling_rate: int = 16000,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.target_sampling_rate = target_sampling_rate
        self.device = device
        self._processor: Any = None
        self._model: Any = None
        self._architecture: Optional[str] = None

    def load_audio(self, file_path: Path | str) -> Tuple[Any, int]:
        """Validate and load an audio file from disk."""
        path = Path(file_path)
        validation = validate_audio_file(
            path,
            target_sampling_rate=self.target_sampling_rate,
        )
        if not validation.is_valid:
            raise ValueError(
                f"Invalid audio input '{path}': {'; '.join(validation.errors)}"
            )

        import librosa

        samples, sr = librosa.load(str(path), sr=None, mono=False)
        return samples, int(sr)

    def preprocess_audio(self, samples: Any, orig_sampling_rate: int) -> Tuple[Any, int]:
        """Convert audio samples to mono float32 at the model's target sampling rate."""
        return prepare_audio_array(
            samples,
            orig_sampling_rate=orig_sampling_rate,
            target_sampling_rate=self.target_sampling_rate,
        )

    def load_model(self) -> None:
        """Lazily load pretrained Whisper or wav2vec 2.0 processor and model."""
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import (
            AutoModelForCTC,
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
        )

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading ASR model '%s' on device '%s'", self.model_name, self.device)
        self._processor = AutoProcessor.from_pretrained(self.model_name)

        lower_name = self.model_name.lower()
        if "whisper" in lower_name:
            self._architecture = "whisper"
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(self.model_name)
        else:
            self._architecture = "wav2vec2"
            self._model = AutoModelForCTC.from_pretrained(self.model_name)

        self._model.to(self.device)
        self._model.eval()

    def transcribe(
        self,
        audio_input: Path | str | Tuple[Any, int],
        *,
        language: str = "am",
    ) -> TranscriptionResult:
        """Transcribe an audio file path or ``(samples, sampling_rate)`` tuple.

        Args:
            audio_input: Audio file path or ``(waveform, sampling_rate)`` tuple.
            language: Target language code (``"am"`` or ``"en"``).

        Returns:
            ``TranscriptionResult`` containing decoded text and metadata.
        """
        lang = language.strip().lower()
        if lang not in SUPPORTED_ASR_LANGUAGES:
            raise ValueError(
                f"Unsupported ASR language '{language}'. Supported: {list(SUPPORTED_ASR_LANGUAGES)}"
            )

        if isinstance(audio_input, (str, Path)):
            raw_samples, orig_sr = self.load_audio(audio_input)
        else:
            raw_samples, orig_sr = audio_input

        waveform, sr = self.preprocess_audio(raw_samples, orig_sr)
        duration_sec = len(waveform) / float(sr)

        self.load_model()
        assert self._processor is not None and self._model is not None

        import torch

        inputs = self._processor(
            waveform,
            sampling_rate=sr,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            if self._architecture == "whisper":
                forced_decoder_ids = self._processor.get_decoder_prompt_ids(
                    language=SUPPORTED_ASR_LANGUAGES[lang],
                    task="transcribe",
                )
                generated_ids = self._model.generate(
                    inputs["input_features"],
                    forced_decoder_ids=forced_decoder_ids,
                )
                text = self._processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0].strip()
            else:
                logits = self._model(**inputs).logits
                predicted_ids = torch.argmax(logits, dim=-1)
                text = self._processor.batch_decode(predicted_ids)[0].strip()

        return TranscriptionResult(
            text=text,
            language=lang,
            model_name=self.model_name,
            sampling_rate=sr,
            duration_sec=round(duration_sec, 4),
        )

    def transcribe_amharic(self, audio_input: Path | str | Tuple[Any, int]) -> TranscriptionResult:
        """Transcribe Amharic speech audio."""
        return self.transcribe(audio_input, language="am")

    def transcribe_english(self, audio_input: Path | str | Tuple[Any, int]) -> TranscriptionResult:
        """Transcribe English speech audio."""
        return self.transcribe(audio_input, language="en")
