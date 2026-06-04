from __future__ import annotations

import logging
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioWindowFeatures:
    t: float
    rms: float
    z: float
    is_spike: bool


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:  # pragma: no cover
        raise ValueError(f"Unsupported wav sample width: {sampwidth}")

    if nch > 1:
        audio = audio.reshape((-1, nch)).mean(axis=1)
    return audio, sr


def compute_audio_window_features(
    wav_path: str | Path,
    window_sec: float,
    spike_z_threshold: float,
) -> list[AudioWindowFeatures]:
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(wav_path)

    audio, sr = _read_wav_mono(wav_path)
    window_size = max(1, int(round(window_sec * sr)))
    n = int(math.ceil(len(audio) / window_size))
    rms = np.zeros(n, dtype=np.float32)

    for i in range(n):
        s = i * window_size
        e = min(len(audio), (i + 1) * window_size)
        chunk = audio[s:e]
        if len(chunk) == 0:
            rms[i] = 0.0
        else:
            rms[i] = float(np.sqrt(np.mean(chunk * chunk)))

    mean = float(np.mean(rms))
    std = float(np.std(rms)) or 1e-6
    z = (rms - mean) / std

    feats: list[AudioWindowFeatures] = []
    for i in range(n):
        t = i * window_sec
        feats.append(AudioWindowFeatures(t=t, rms=float(rms[i]), z=float(z[i]), is_spike=bool(z[i] >= spike_z_threshold)))
    logger.info("Computed audio RMS windows=%d (window_sec=%.2f).", n, window_sec)
    return feats

