"""Audio validation utilities for speech datasets and inference inputs."""

from __future__ import annotations

import hashlib
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SUPPORTED_FORMATS = (".wav", ".flac", ".mp3", ".ogg")


@dataclass
class AudioValidationResult:
    """Validation outcome for a single audio file or array."""

    source: str
    is_valid: bool
    sampling_rate: Optional[int] = None
    channels: Optional[int] = None
    duration_sec: Optional[float] = None
    num_samples: Optional[int] = None
    needs_resampling: bool = False
    needs_mono_conversion: bool = False
    content_hash: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class AudioBatchReport:
    """Aggregated validation summary for a collection of audio recordings."""

    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_count: int
    resampling_needed_count: int
    total_duration_sec: float
    results: List[AudioValidationResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize summary statistics into a JSON-friendly dictionary."""
        return {
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "invalid_records": self.invalid_records,
            "duplicate_count": self.duplicate_count,
            "resampling_needed_count": self.resampling_needed_count,
            "total_duration_sec": round(self.total_duration_sec, 3),
        }


def _compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of an audio file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_audio_metadata_and_samples(file_path: Path) -> Tuple[List[float], int, int]:
    """Read audio samples, sampling rate, and channel count with error handling.

    Uses ``soundfile`` when available and falls back to Python's standard ``wave``
    module for uncompressed PCM WAV files.
    """
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(file_path), always_2d=True)
        channels = int(data.shape[1])
        mono_samples = data[:, 0].tolist()
        return mono_samples, int(sr), channels
    except ImportError:
        if file_path.suffix.lower() != ".wav":
            raise RuntimeError(
                "soundfile is required to validate non-WAV audio formats."
            )
        with wave.open(str(file_path), "rb") as wav_file:
            sr = wav_file.getframerate()
            channels = wav_file.getnchannels()
            n_frames = wav_file.getnframes()
            sample_width = wav_file.getsampwidth()
            raw_frames = wav_file.readframes(n_frames)

        if sample_width != 2:
            # Normalize length-only check when sample width isn't 16-bit PCM
            samples = [float(b) for b in raw_frames[: n_frames * channels]]
        else:
            import struct

            total_ints = len(raw_frames) // 2
            unpacked = struct.unpack(f"<{total_ints}h", raw_frames)
            samples = [val / 32768.0 for val in unpacked[:: max(channels, 1)]]
        return samples, sr, channels


def validate_audio_array(
    samples: Sequence[float] | Any,
    sampling_rate: int,
    *,
    source: str = "<in-memory>",
    target_sampling_rate: int = 16000,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
    channels: int = 1,
) -> AudioValidationResult:
    """Validate an in-memory audio waveform array.

    Args:
        samples: 1D or 2D sequence/array of audio samples.
        sampling_rate: Audio sampling rate in Hz.
        source: Identifier for logging and reporting.
        target_sampling_rate: Expected target sampling rate for ASR/TTS.
        min_duration_sec: Minimum allowed clip duration in seconds.
        max_duration_sec: Maximum allowed clip duration in seconds.
        channels: Number of audio channels.

    Returns:
        ``AudioValidationResult`` describing validity and metadata.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if sampling_rate <= 0:
        errors.append(f"Invalid sampling rate: {sampling_rate}")
        return AudioValidationResult(
            source=source,
            is_valid=False,
            sampling_rate=sampling_rate,
            channels=channels,
            errors=errors,
        )

    try:
        flat_samples = list(samples)
    except TypeError as exc:
        errors.append(f"Audio samples are not iterable: {exc}")
        return AudioValidationResult(source=source, is_valid=False, errors=errors)

    # Handle 2D frames if passed as list of frames
    if flat_samples and isinstance(flat_samples[0], (list, tuple)):
        channels = len(flat_samples[0])
        flat_samples = [float(frame[0]) for frame in flat_samples]

    num_samples = len(flat_samples)
    if num_samples == 0:
        errors.append("Audio waveform is empty.")
        return AudioValidationResult(
            source=source,
            is_valid=False,
            sampling_rate=sampling_rate,
            channels=channels,
            num_samples=0,
            duration_sec=0.0,
            errors=errors,
        )

    duration_sec = num_samples / float(sampling_rate)

    if any(math.isnan(float(x)) or math.isinf(float(x)) for x in flat_samples):
        errors.append("Audio waveform contains NaN or Inf values.")

    if duration_sec < min_duration_sec:
        errors.append(
            f"Audio duration {duration_sec:.3f}s is below minimum {min_duration_sec:.3f}s."
        )
    elif duration_sec > max_duration_sec:
        errors.append(
            f"Audio duration {duration_sec:.3f}s exceeds maximum {max_duration_sec:.3f}s."
        )

    max_abs = max((abs(float(x)) for x in flat_samples), default=0.0)
    if max_abs == 0.0:
        warnings.append("Audio waveform is completely silent.")

    needs_resampling = sampling_rate != target_sampling_rate
    if needs_resampling:
        warnings.append(
            f"Sampling rate {sampling_rate} Hz differs from target {target_sampling_rate} Hz."
        )

    needs_mono = channels != 1
    if needs_mono:
        warnings.append(f"Audio has {channels} channels; mono conversion recommended.")

    content_bytes = ",".join(f"{float(x):.5f}" for x in flat_samples[:4096]).encode("utf-8")
    content_hash = hashlib.sha256(content_bytes).hexdigest()

    return AudioValidationResult(
        source=source,
        is_valid=len(errors) == 0,
        sampling_rate=sampling_rate,
        channels=channels,
        duration_sec=duration_sec,
        num_samples=num_samples,
        needs_resampling=needs_resampling,
        needs_mono_conversion=needs_mono,
        content_hash=content_hash,
        errors=errors,
        warnings=warnings,
    )


def validate_audio_file(
    file_path: Path | str,
    *,
    target_sampling_rate: int = 16000,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
    supported_formats: Sequence[str] = DEFAULT_SUPPORTED_FORMATS,
) -> AudioValidationResult:
    """Validate an audio file on disk for readability, format, rate, and duration.

    Args:
        file_path: Path to the audio file.
        target_sampling_rate: Expected target sampling rate in Hz.
        min_duration_sec: Minimum allowed clip duration in seconds.
        max_duration_sec: Maximum allowed clip duration in seconds.
        supported_formats: Allowed file extensions (lowercase with leading dot).

    Returns:
        ``AudioValidationResult`` with validation status and extracted audio metadata.
    """
    path = Path(file_path)
    source = str(path)

    if not path.exists() or not path.is_file():
        return AudioValidationResult(
            source=source,
            is_valid=False,
            errors=[f"Audio file not found: {source}"],
        )

    if path.stat().st_size == 0:
        return AudioValidationResult(
            source=source,
            is_valid=False,
            errors=[f"Audio file is empty (0 bytes): {source}"],
        )

    allowed = {fmt.lower() for fmt in supported_formats}
    if path.suffix.lower() not in allowed:
        return AudioValidationResult(
            source=source,
            is_valid=False,
            errors=[f"Unsupported audio format '{path.suffix}'. Allowed: {sorted(allowed)}"],
        )

    try:
        samples, sr, channels = _read_audio_metadata_and_samples(path)
        file_hash = _compute_file_hash(path)
    except Exception as exc:
        logger.warning("Corrupted or unreadable audio file %s: %s", source, exc)
        return AudioValidationResult(
            source=source,
            is_valid=False,
            errors=[f"Unreadable or corrupted audio file: {exc}"],
        )

    result = validate_audio_array(
        samples,
        sampling_rate=sr,
        source=source,
        target_sampling_rate=target_sampling_rate,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        channels=channels,
    )
    result.content_hash = file_hash
    return result


def validate_audio_batch(
    file_paths: Iterable[Path | str],
    *,
    target_sampling_rate: int = 16000,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
    supported_formats: Sequence[str] = DEFAULT_SUPPORTED_FORMATS,
) -> AudioBatchReport:
    """Validate multiple audio files and detect duplicate recordings by content hash."""
    seen_hashes: Dict[str, str] = {}
    results: List[AudioValidationResult] = []
    duplicate_count = 0
    resampling_needed = 0
    total_duration = 0.0

    for item in file_paths:
        res = validate_audio_file(
            item,
            target_sampling_rate=target_sampling_rate,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            supported_formats=supported_formats,
        )
        if res.content_hash:
            if res.content_hash in seen_hashes:
                duplicate_count += 1
                res.warnings.append(
                    f"Duplicate audio content matching {seen_hashes[res.content_hash]}."
                )
            else:
                seen_hashes[res.content_hash] = res.source

        if res.needs_resampling:
            resampling_needed += 1
        if res.duration_sec is not None:
            total_duration += res.duration_sec
        results.append(res)

    valid_count = sum(1 for r in results if r.is_valid)
    return AudioBatchReport(
        total_records=len(results),
        valid_records=valid_count,
        invalid_records=len(results) - valid_count,
        duplicate_count=duplicate_count,
        resampling_needed_count=resampling_needed,
        total_duration_sec=total_duration,
        results=results,
    )
