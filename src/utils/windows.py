from __future__ import annotations

from ..models import OCRSample, TranscriptSegment, Window


def make_windows(duration_sec: float, window_sec: float) -> list[Window]:
    out: list[Window] = []
    t = 0.0
    while t < duration_sec:
        out.append(Window(start=t, end=min(duration_sec, t + window_sec)))
        t += window_sec
    return out


def transcript_text_for_window(w: Window, segments: list[TranscriptSegment]) -> str:
    parts: list[str] = []
    for s in segments:
        if s.end < w.start:
            continue
        if s.start > w.end:
            break
        parts.append(s.text)
    return " ".join(parts).strip()


def nearest_ocr_sample(t: float, samples: list[OCRSample]) -> OCRSample | None:
    if not samples:
        return None
    return min(samples, key=lambda s: abs(s.t - t))
