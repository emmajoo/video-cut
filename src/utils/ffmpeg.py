from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
import wave

logger = logging.getLogger(__name__)


class ToolMissingError(RuntimeError):
    pass


def _project_root() -> Path:
    # .../football-highlight-detector/src/utils/ffmpeg.py -> root is parents[2]
    return Path(__file__).resolve().parents[2]


def require_tool(name: str) -> str:
    # Allow env overrides (useful for repo-local installs).
    env_key = "FFMPEG_BIN" if name == "ffmpeg" else "FFPROBE_BIN" if name == "ffprobe" else None
    if env_key:
        env_val = os.environ.get(env_key)
        if env_val and Path(env_val).exists():
            return env_val

    # Prefer repo-local bin/ if present.
    local = _project_root() / "bin" / name
    if local.exists():
        return str(local)

    p = shutil.which(name)
    if not p:
        raise ToolMissingError(f"Missing required tool '{name}' in PATH.")
    return p


def ffprobe_duration_sec(video_path: str | Path) -> float:
    ffprobe = require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_entries",
        "format=duration",
        str(video_path),
    ]
    out = subprocess.check_output(cmd)
    data = json.loads(out.decode("utf-8"))
    dur = float(data["format"]["duration"])
    return dur


def has_audio_stream(video_path: str | Path) -> bool:
    ffprobe = require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "json",
        str(video_path),
    ]
    out = subprocess.check_output(cmd)
    data = json.loads(out.decode("utf-8"))
    streams = data.get("streams") or []
    return bool(streams)


def _write_silent_wav(out_wav: Path, *, duration_sec: float, sample_rate: int) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    nframes = max(1, int(round(float(duration_sec) * int(sample_rate))))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(int(sample_rate))
        wf.writeframes(b"\x00\x00" * nframes)


def extract_audio_wav(video_path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> bool:
    ffmpeg = require_tool("ffmpeg")
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Some sources (e.g., DASH video-only exports) contain no audio stream.
    # In that case, generate a silent wav so the pipeline can still run (scene/OCR-based),
    # and skip transcription/audio spike detection downstream.
    try:
        if not has_audio_stream(video_path):
            dur = ffprobe_duration_sec(video_path)
            logger.warning("No audio stream detected; writing silent wav (duration=%.1fs).", float(dur))
            _write_silent_wav(out_wav, duration_sec=float(dur), sample_rate=int(sample_rate))
            return False
    except Exception as e:
        logger.warning("Audio stream probe failed (will attempt extraction anyway): %s", e)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(out_wav),
    ]
    logger.info("Extracting audio: %s", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
        return True
    except subprocess.CalledProcessError as e:
        # If extraction fails and there's no audio stream, fall back to silent wav
        # instead of failing the whole job (common for video-only DASH MP4s).
        try:
            if not has_audio_stream(video_path):
                dur = ffprobe_duration_sec(video_path)
                logger.warning("Audio extract failed but no audio stream exists; writing silent wav (duration=%.1fs).", float(dur))
                _write_silent_wav(out_wav, duration_sec=float(dur), sample_rate=int(sample_rate))
                return False
        except Exception as e2:
            logger.warning("Audio extract failed and audio probe failed: %s", e2)
        raise e


def export_clip(
    video_path: str | Path,
    out_path: str | Path,
    start_sec: float,
    end_sec: float,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 20,
    preset: str = "veryfast",
) -> None:
    ffmpeg = require_tool("ffmpeg")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end_sec - start_sec)
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        video_codec,
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        audio_codec,
        str(out_path),
    ]
    logger.info("Export clip: %s", " ".join(cmd))
    subprocess.check_call(cmd)
