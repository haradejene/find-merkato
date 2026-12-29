"""Unit tests for audio validation utilities."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from find_merkato_ai.data.audio_validation import (
    validate_audio_array,
    validate_audio_batch,
    validate_audio_file,
)


def _create_sine_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    duration_sec: float = 0.6,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> Path:
    num_frames = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for idx in range(num_frames):
            value = int(16000 * math.sin(2.0 * math.pi * freq_hz * idx / sample_rate))
            for _ in range(channels):
                frames.extend(struct.pack("<h", value))
        wav_file.writeframes(bytes(frames))
    return path


def test_validate_audio_file_valid_wav(tmp_path: Path) -> None:
    wav_path = _create_sine_wav(tmp_path / "valid.wav", sample_rate=16000, duration_sec=0.8)
    result = validate_audio_file(wav_path, target_sampling_rate=16000)

    assert result.is_valid is True
    assert result.sampling_rate == 16000
    assert result.channels == 1
    assert result.needs_resampling is False
    assert result.duration_sec is not None and 0.79 <= result.duration_sec <= 0.81
    assert result.content_hash is not None


def test_validate_audio_file_flags_resampling_and_short_duration(tmp_path: Path) -> None:
    resample_wav = _create_sine_wav(tmp_path / "8khz.wav", sample_rate=8000, duration_sec=0.6)
    res_8k = validate_audio_file(resample_wav, target_sampling_rate=16000)
    assert res_8k.is_valid is True
    assert res_8k.needs_resampling is True

    short_wav = _create_sine_wav(tmp_path / "short.wav", sample_rate=16000, duration_sec=0.1)
    res_short = validate_audio_file(short_wav, min_duration_sec=0.3)
    assert res_short.is_valid is False
    assert any("below minimum" in err for err in res_short.errors)


def test_validate_audio_file_rejects_corrupted_missing_and_unsupported(tmp_path: Path) -> None:
    missing_res = validate_audio_file(tmp_path / "does_not_exist.wav")
    assert missing_res.is_valid is False

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not audio", encoding="utf-8")
    ext_res = validate_audio_file(txt_file)
    assert ext_res.is_valid is False
    assert any("Unsupported audio format" in err for err in ext_res.errors)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF\x00\x00\x00\x00INVALID_AUDIO_HEADER")
    corrupt_res = validate_audio_file(corrupt_wav)
    assert corrupt_res.is_valid is False


def test_validate_audio_batch_detects_duplicates(tmp_path: Path) -> None:
    wav_a = _create_sine_wav(tmp_path / "a.wav", sample_rate=16000, duration_sec=0.5)
    wav_b = _create_sine_wav(tmp_path / "b.wav", sample_rate=16000, duration_sec=0.5)
    wav_c = _create_sine_wav(tmp_path / "c.wav", sample_rate=16000, duration_sec=0.5, freq_hz=880.0)

    report = validate_audio_batch([wav_a, wav_b, wav_c])
    assert report.total_records == 3
    assert report.valid_records == 3
    assert report.duplicate_count == 1


def test_validate_audio_array_rejects_nan_and_empty() -> None:
    nan_res = validate_audio_array([0.1, float("nan"), 0.2] * 3000, sampling_rate=16000)
    assert nan_res.is_valid is False
    assert any("NaN or Inf" in err for err in nan_res.errors)

    empty_res = validate_audio_array([], sampling_rate=16000)
    assert empty_res.is_valid is False
