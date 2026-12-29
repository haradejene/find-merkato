"""Speech transcription normalization, audio preprocessing, and record cleaning."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

from find_merkato_ai.data.audio_validation import validate_audio_array
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class SpeechCleaningReport:
    """Quality summary produced when cleaning a speech dataset split."""

    dataset_name: str
    split_name: str
    total_records: int
    valid_records: int
    missing_transcription_count: int = 0
    invalid_audio_count: int = 0
    duplicate_audio_count: int = 0
    total_duration_sec: float = 0.0
    unique_speakers: int = 0
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "split_name": self.split_name,
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "missing_transcription_count": self.missing_transcription_count,
            "invalid_audio_count": self.invalid_audio_count,
            "duplicate_audio_count": self.duplicate_audio_count,
            "total_duration_hours": round(self.total_duration_sec / 3600.0, 4),
            "unique_speakers": self.unique_speakers,
        }


def normalize_transcription(text: str, language: str = "am") -> str:
    """Normalize ASR transcription text while preserving Ethiopic script.

    Args:
        text: Raw transcription string.
        language: ISO code (``"am"`` or ``"en"``).

    Returns:
        Normalized transcription string.
    """
    cleaned = unicodedata.normalize("NFC", text).strip()
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    if language == "en":
        cleaned = cleaned.lower()
    return cleaned


def prepare_audio_array(
    samples: Any,
    orig_sampling_rate: int,
    target_sampling_rate: int = 16000,
) -> Tuple[Any, int]:
    """Convert audio array to mono float32 at ``target_sampling_rate``.

    Args:
        samples: Input waveform array (1D or 2D numpy array / sequence).
        orig_sampling_rate: Original sampling rate in Hz.
        target_sampling_rate: Target sampling rate in Hz.

    Returns:
        Tuple of ``(processed_waveform, target_sampling_rate)``.
    """
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        # Collapse channels to mono
        arr = arr.mean(axis=0 if arr.shape[0] <= arr.shape[1] else 1)

    if orig_sampling_rate != target_sampling_rate:
        import librosa

        arr = librosa.resample(
            arr, orig_sr=orig_sampling_rate, target_sr=target_sampling_rate
        )

    return arr, target_sampling_rate


def inspect_and_clean_speech_records(
    records: Iterable[Dict[str, Any]],
    *,
    dataset_name: str,
    split_name: str,
    language: str,
    text_column: str = "transcription",
    audio_column: str = "audio",
    speaker_column: str = "speaker_id",
    prompt_column: str = "prompt",
    target_sampling_rate: int = 16000,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
) -> Tuple[List[Dict[str, Any]], SpeechCleaningReport]:
    """Validate and clean speech dataset records while preserving metadata.

    Checks missing transcriptions, unreadable/invalid audio, and duplicate audio
    hashes while retaining original ``speaker_id``, ``prompt``, ``language``, and ``split``.
    """
    raw_records = list(records)
    report = SpeechCleaningReport(
        dataset_name=dataset_name,
        split_name=split_name,
        total_records=len(raw_records),
        valid_records=0,
    )
    cleaned_manifests: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()
    speakers: set[str] = set()

    for idx, record in enumerate(raw_records):
        raw_text = record.get(text_column)
        if not isinstance(raw_text, str) or not raw_text.strip():
            report.missing_transcription_count += 1
            continue

        audio_obj = record.get(audio_column)
        if not isinstance(audio_obj, dict) or "array" not in audio_obj:
            report.invalid_audio_count += 1
            report.issues.append(f"{split_name}[{idx}]: missing audio array dictionary.")
            continue

        sr = int(audio_obj.get("sampling_rate", 0))
        validation = validate_audio_array(
            audio_obj["array"],
            sampling_rate=sr,
            source=f"{dataset_name}:{split_name}:{idx}",
            target_sampling_rate=target_sampling_rate,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )
        if not validation.is_valid:
            report.invalid_audio_count += 1
            report.issues.extend(validation.errors)
            continue

        content_key = (
            validation.content_hash
            or hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        )
        if content_key in seen_hashes:
            report.duplicate_audio_count += 1
            continue
        seen_hashes.add(content_key)

        speaker_val = record.get(speaker_column)
        if speaker_val is not None:
            speakers.add(str(speaker_val))

        duration = validation.duration_sec or 0.0
        report.total_duration_sec += duration

        cleaned_manifests.append(
            {
                "id": record.get("id", f"{dataset_name}_{split_name}_{idx}"),
                "dataset_source": dataset_name,
                "split": split_name,
                "language": language,
                "transcription": normalize_transcription(raw_text, language=language),
                "speaker_id": speaker_val,
                "prompt": record.get(prompt_column),
                "sampling_rate": sr,
                "needs_resampling": validation.needs_resampling,
                "duration_sec": round(duration, 4),
                "audio_path": audio_obj.get("path"),
                "audio_hash": content_key,
            }
        )

    report.valid_records = len(cleaned_manifests)
    report.unique_speakers = len(speakers)
    return cleaned_manifests, report
