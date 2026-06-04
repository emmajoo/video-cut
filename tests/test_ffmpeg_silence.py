from __future__ import annotations

import wave
from pathlib import Path

from src.utils import ffmpeg as ffmpeg_utils


def test_write_silent_wav_creates_valid_wav(tmp_path: Path) -> None:
    p = tmp_path / "silent.wav"
    ffmpeg_utils._write_silent_wav(p, duration_sec=1.0, sample_rate=16000)  # type: ignore[attr-defined]
    assert p.exists() and p.stat().st_size > 44
    with wave.open(str(p), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() >= 16000

