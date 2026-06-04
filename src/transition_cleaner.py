from __future__ import annotations

import json
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2  # type: ignore
import numpy as np  # type: ignore

from .utils.ffmpeg import ffprobe_duration_sec, require_tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedInterval:
    start_time: float
    end_time: float
    reason: str
    confidence: float
    detected_by: str = "opencv_scan"


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(lo if x < lo else hi if x > hi else x)


def _merge_intervals(intervals: list[DetectedInterval], *, merge_gap_sec: float) -> list[DetectedInterval]:
    if not intervals:
        return []
    ints = sorted(intervals, key=lambda it: (float(it.start_time), float(it.end_time)))
    out: list[DetectedInterval] = []
    cur = ints[0]
    for it in ints[1:]:
        if float(it.start_time) <= float(cur.end_time) + float(merge_gap_sec):
            cur = DetectedInterval(
                start_time=min(float(cur.start_time), float(it.start_time)),
                end_time=max(float(cur.end_time), float(it.end_time)),
                reason="merged",
                confidence=max(float(cur.confidence), float(it.confidence)),
                detected_by=cur.detected_by,
            )
        else:
            out.append(cur)
            cur = it
    out.append(cur)
    return out


def detect_transition_overlays_opencv(
    video_path: str | Path,
    *,
    sample_fps: float = 3.0,
    min_segment_sec: float = 0.35,
    merge_gap_sec: float = 1.0,
    pad_sec: float = 0.4,
    max_scan_sec: float | None = None,
) -> list[dict]:
    """
    Scan the full video at ~sample_fps and detect abstract/broadcast overlay segments.
    Returns list of dict intervals: {start_time,end_time,reason,confidence,detected_by}.

    This is a best-effort generic detector (not tied to a single pattern).
    """
    video_path = Path(video_path)
    dur = float(ffprobe_duration_sec(video_path))
    scan_dur = min(dur, float(max_scan_sec)) if max_scan_sec else dur
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
    step_frames = max(1, int(round(fps / max(0.5, float(sample_fps)))))

    bad_ts: list[tuple[float, str, float]] = []
    frame_idx = 0
    ok, frame = cap.read()
    while ok:
        t = float(frame_idx) / max(0.1, fps)
        if t > scan_dur:
            break
        if frame_idx % step_frames == 0:
            # downscale for speed
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            s_mean = float(np.mean(s))
            s_std = float(np.std(s))
            v_std = float(np.std(v))

            # edge density: overlays often have flat blocks + crisp edges; we catch both cases
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 160)
            edge_density = float(np.mean(edges > 0))

            # palette dominance approximation: quantize HSV and count dominant bins
            # Large abstract graphics tend to have few dominant bins.
            qh = (h // 16).astype(np.int32)
            qs = (s // 32).astype(np.int32)
            qv = (v // 32).astype(np.int32)
            bins = (qh * 64 + qs * 8 + qv).flatten()
            hist = np.bincount(bins, minlength=1024).astype(np.float64)
            total = float(hist.sum() or 1.0)
            top = np.sort(hist)[::-1]
            top1 = float(top[0] / total) if top.size else 0.0
            top4 = float(np.sum(top[:4]) / total) if top.size >= 4 else float(top1)

            # green/broken frames: strong green dominance and low texture
            b, g, r = cv2.split(small)
            r_mean = float(np.mean(r))
            g_mean = float(np.mean(g))
            b_mean = float(np.mean(b))
            g_dom = ((g_mean - (r_mean + b_mean) / 2.0) > 35.0) and (g_mean > 85.0)

            # Heuristic decisions
            reason = None
            conf = 0.0
            if g_dom and edge_density < 0.06:
                reason = "green_or_broken_frame"
                conf = 0.92
            else:
                # abstract overlay: very saturated + low texture OR few dominant colors with flat-ish texture
                flatish = v_std < 38.0 and s_std < 55.0
                saturatedish = s_mean > 95.0
                graphic_like = (top4 > 0.72 and top1 > 0.22) or (flatish and saturatedish and top4 > 0.62)
                # also catch full-screen bumpers: high saturation and very low edges
                bumper_like = (s_mean > 110.0 and edge_density < 0.03 and v_std < 42.0)
                if graphic_like or bumper_like:
                    reason = "graphic_like_frame"
                    conf = 0.88 if graphic_like else 0.84

            if reason:
                bad_ts.append((t, reason, conf))

        frame_idx += 1
        ok, frame = cap.read()
    cap.release()

    if not bad_ts:
        return []

    # group consecutive samples into intervals
    intervals: list[DetectedInterval] = []
    cur_a = None
    cur_reason = None
    cur_conf = 0.0
    last_t = None
    max_gap = max(0.35, 1.0 / max(0.5, float(sample_fps)) * 1.6)
    for t, reason, conf in bad_ts:
        if cur_a is None:
            cur_a = float(t)
            cur_reason = str(reason)
            cur_conf = float(conf)
            last_t = float(t)
            continue
        if float(t) - float(last_t or t) <= max_gap:
            last_t = float(t)
            cur_conf = max(float(cur_conf), float(conf))
            continue
        # flush
        a = float(cur_a)
        b = float(last_t or cur_a)
        if (b - a) >= float(min_segment_sec):
            intervals.append(DetectedInterval(a, b, str(cur_reason or "graphic_like_frame"), float(cur_conf)))
        cur_a = float(t)
        cur_reason = str(reason)
        cur_conf = float(conf)
        last_t = float(t)
    if cur_a is not None:
        a = float(cur_a)
        b = float(last_t or cur_a)
        if (b - a) >= float(min_segment_sec):
            intervals.append(DetectedInterval(a, b, str(cur_reason or "graphic_like_frame"), float(cur_conf)))

    # merge near-by detections
    intervals = _merge_intervals(intervals, merge_gap_sec=float(merge_gap_sec))

    # pad safety buffers
    padded: list[DetectedInterval] = []
    for it in intervals:
        padded.append(
            DetectedInterval(
                start_time=max(0.0, float(it.start_time) - float(pad_sec)),
                end_time=min(dur, float(it.end_time) + float(pad_sec)),
                reason=str(it.reason),
                confidence=float(it.confidence),
                detected_by=str(it.detected_by),
            )
        )

    # final merge after padding
    padded = _merge_intervals(padded, merge_gap_sec=0.05)
    return [
        {
            "start_time": float(it.start_time),
            "end_time": float(it.end_time),
            "reason": it.reason,
            "confidence": float(it.confidence),
            "detected_by": it.detected_by,
        }
        for it in padded
    ]


def clean_video_remove_transition_overlays(
    input_video_path: str | Path,
    *,
    out_dir: str | Path,
    sample_fps: float = 3.0,
    merge_gap_sec: float = 1.0,
    pad_sec: float = 0.4,
) -> tuple[Path, list[dict]]:
    """
    Returns (cleaned_video_path, detected_intervals).
    If nothing detected, returns original path.
    """
    input_video_path = Path(input_video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import os
    mode = (os.environ.get("RENDER_QUALITY_MODE") or "final").strip().lower()
    detected = detect_transition_overlays_opencv(
        input_video_path,
        sample_fps=float(sample_fps),
        merge_gap_sec=float(merge_gap_sec),
        pad_sec=float(pad_sec),
    )
    if not detected:
        logger.info("No transition overlays detected in %s; using raw source.", str(input_video_path))
        return input_video_path, []

    dur = float(ffprobe_duration_sec(input_video_path))
    bad = [(float(it["start_time"]), float(it["end_time"])) for it in detected]
    bad.sort()

    # compute keep intervals as complement
    keep: list[tuple[float, float]] = []
    t = 0.0
    for a, b in bad:
        if a > t + 0.05:
            keep.append((t, a))
        t = max(t, b)
    if t < dur - 0.05:
        keep.append((t, dur))

    keep = [(a, b) for a, b in keep if (b - a) >= 0.25]
    if not keep:
        logger.warning("All content marked as overlay; falling back to raw source.")
        return input_video_path, detected

    # Localhost preview mode: if cleaning would require stitching a huge number of tiny keeps,
    # skip the expensive cleaned-video rebuild and rely on interval-aware render trimming instead.
    if mode == "preview":
        if len(keep) > 80 or len(detected) > 60:
            logger.warning(
                "Preview mode cleaner fallback: too many keep/overlay intervals (keep=%d detected=%d), using raw source with interval metadata only.",
                len(keep),
                len(detected),
            )
            return input_video_path, detected

    cleaned_path = out_dir / f"{input_video_path.stem}.cleaned.mp4"

    ffmpeg = require_tool("ffmpeg")
    # Use filter_complex trim+concat (single input) for accuracy; re-encode for stable timestamps.
    filters: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []
    for i, (a, b) in enumerate(keep):
        filters.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        filters.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}]")
        v_labels.append(f"[v{i}]")
        a_labels.append(f"[a{i}]")
    concat_inputs = "".join([f"{v}{a}" for v, a in zip(v_labels, a_labels, strict=False)])
    filters.append(concat_inputs + f"concat=n={len(v_labels)}:v=1:a=1[vout][aout]")
    fc = ";".join(filters)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_video_path),
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(cleaned_path),
    ]
    logger.info("Clean video (remove overlays) -> %s", " ".join(cmd))
    subprocess.check_call(cmd)
    return cleaned_path, detected
