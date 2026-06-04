from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from .models import TranscriptSegment

logger = logging.getLogger(__name__)


class TranscriptionError(RuntimeError):
    pass


def _segments_from_whisper_py(result: dict) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for s in result.get("segments", []) or []:
        start = float(s.get("start", 0.0))
        end = float(s.get("end", start))
        text = str(s.get("text", "")).strip()
        if text:
            segments.append(TranscriptSegment(start=start, end=end, text=text))
    return segments


def _segments_from_whispercpp_json(data: dict) -> list[TranscriptSegment]:
    """
    Parse whisper.cpp JSON output.

    Common format:
      { "transcription": [ { "offsets": {"from": 0, "to": 3600}, "text": "..." }, ... ] }
    Offsets are usually in milliseconds.
    """
    segs: list[TranscriptSegment] = []
    items = data.get("transcription", []) or []
    if not isinstance(items, list):
        return []
    for it in items:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", "") or "").strip()
        offs = it.get("offsets") or {}
        try:
            t_from = float((offs.get("from") if isinstance(offs, dict) else None) or 0.0) / 1000.0
            t_to = float((offs.get("to") if isinstance(offs, dict) else None) or t_from) / 1000.0
        except Exception:
            t_from, t_to = 0.0, 0.0
        if not text:
            continue
        # Ensure non-decreasing end.
        if t_to < t_from:
            t_to = t_from
        segs.append(TranscriptSegment(start=t_from, end=t_to, text=text))
    return segs


def load_transcript_json(path: str | Path) -> list[TranscriptSegment]:
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "segments" in data:
        return _segments_from_whisper_py(data)
    if isinstance(data, dict) and "transcription" in data:
        segs = _segments_from_whispercpp_json(data)
        if segs:
            return segs
    text = str(data.get("text", "")).strip() if isinstance(data, dict) else ""
    return [TranscriptSegment(start=0.0, end=0.0, text=text)] if text else []


def transcribe_audio(
    audio_wav_path: str | Path,
    *,
    enabled: bool,
    backend: str,
    language: str = "en",
    whispercpp_bin: str = "whisper-cli",
    whispercpp_model: str = "models/ggml-base.en.bin",
    out_json_path: str | Path | None = None,
    whispercpp_no_gpu: bool = False,
) -> list[TranscriptSegment]:
    if not enabled:
        return []

    audio_wav_path = Path(audio_wav_path)
    if not audio_wav_path.exists():
        raise TranscriptionError(f"Audio wav not found: {audio_wav_path}")

    if backend == "whisper":
        try:
            import whisper  # type: ignore
        except Exception as e:  # pragma: no cover
            raise TranscriptionError(
                "Python whisper backend requested, but 'openai-whisper' is not installed. "
                "Install with: pip install -e '.[whisper]'"
            ) from e
        logger.info("Transcribing with python whisper (language=%s)...", language)
        model = whisper.load_model("base")
        result = model.transcribe(str(audio_wav_path), language=language)
        if out_json_path:
            Path(out_json_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return _segments_from_whisper_py(result)

    if backend == "whispercpp":
        if not shutil.which(whispercpp_bin):
            raise TranscriptionError(
                f"whisper.cpp binary not found in PATH: {whispercpp_bin}. "
                "Set transcription.whispercpp_bin in config or disable transcription."
            )
        # We try to use whisper.cpp's JSON output if available; otherwise, we fail with a helpful message.
        # Many builds support: --output-json --output-file <prefix>
        out_json_path = Path(out_json_path) if out_json_path else None
        if out_json_path is None:
            out_json_path = audio_wav_path.with_suffix(".whispercpp.json")
        out_prefix = str(out_json_path).removesuffix(".json")

        cmd = [
            whispercpp_bin,
            "-m",
            whispercpp_model,
            "-f",
            str(audio_wav_path),
            "--language",
            language,
            "--output-json",
            "--output-file",
            out_prefix,
        ]
        if whispercpp_no_gpu:
            cmd.insert(1, "--no-gpu")
        logger.info("Transcribing with whisper.cpp: %s", " ".join(cmd))
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as e:  # pragma: no cover
            raise TranscriptionError(
                "whisper.cpp transcription failed. If your binary doesn't support JSON flags, "
                "use backend=whisper (python) or adjust your whisper.cpp build/flags."
            ) from e
        json_path = Path(out_prefix + ".json")
        if not json_path.exists():  # pragma: no cover
            raise TranscriptionError(f"Expected whisper.cpp JSON output not found: {json_path}")
        data = json.loads(json_path.read_text(encoding="utf-8"))
        # whisper.cpp json formats vary; prefer timestamped segments when available.
        if "segments" in data:
            segments = _segments_from_whisper_py(data)
        elif "transcription" in data:
            segments = _segments_from_whispercpp_json(data)
        else:
            text = str(data.get("text", "")).strip()
            segments = [TranscriptSegment(start=0.0, end=0.0, text=text)] if text else []
        if out_json_path != json_path:
            out_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return segments

    raise TranscriptionError(f"Unknown transcription backend: {backend}")
