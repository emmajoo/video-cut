from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .branding import BrandingAssets, asset_has_audio, normalize_branding_asset
from .debug_artifacts import DebugArtifacts, make_contact_sheet
from .config import AppConfig
from .recap60 import RecapSegment, select_recap_segments_from_analysis
from .utils.ffmpeg import ffprobe_duration_sec, has_audio_stream, require_tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RenderQuality:
    video_codec: str = "libx264"
    preset: str = "medium"
    crf: int = 16
    pix_fmt: str = "yuv420p"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    maxrate: str = "12M"
    bufsize: str = "24M"
    movflags: str = "+faststart"
    color_primaries: str = "bt709"
    color_trc: str = "bt709"
    colorspace: str = "bt709"


def quality_from_env() -> RenderQuality:
    mode = (os.environ.get("RENDER_QUALITY_MODE") or "final").strip().lower()
    if mode == "preview":
        return RenderQuality(preset="veryfast", crf=20)
    return RenderQuality()


def branding_fx_from_env() -> tuple[bool, bool]:
    deband = (os.environ.get("ENABLE_BRANDING_DEBAND") or "true").strip().lower() in {"1", "true", "yes", "y"}
    dither = (os.environ.get("ENABLE_BRANDING_DITHER") or "true").strip().lower() in {"1", "true", "yes", "y"}
    return deband, dither


@dataclass(frozen=True)
class RenderResult:
    out_path: str
    exported: int = 0


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(lo if x < lo else hi if x > hi else x)


def _fmt(x: float) -> str:
    return f"{float(x):.3f}"


def _vf_fit(width: int, height: int) -> str:
    return f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"


def _vf_vertical_9x16() -> str:
    # Normalize to 1080x1920 with center crop.
    return "scale=-2:1920:flags=lanczos,crop=1080:1920"


def _atempo_chain(speed: float) -> str:
    # ffmpeg atempo supports 0.5..2.0; chain if outside.
    s = float(speed)
    if s <= 0:
        return "atempo=1.0"
    parts: list[float] = []
    while s < 0.5:
        parts.append(0.5)
        s /= 0.5
    while s > 2.0:
        parts.append(2.0)
        s /= 2.0
    parts.append(s)
    return ",".join([f"atempo={p:.4f}" for p in parts])


def detect_source_transitions(
    scenes: list[dict],
    *,
    short_scene_sec: float = 0.85,
    pad_sec: float = 0.25,
    cluster_window_sec: float = 2.0,
    cluster_min_scenes: int = 4,
) -> list[dict]:
    """
    Best-effort detector for broadcast wipes/graphics/replay transitions using scene cuts.
    Heuristics:
    - very short scenes (flash cuts)
    - clusters of scene boundaries in a short window
    Returns intervals to avoid/trim around.
    """
    cuts: list[float] = []
    intervals: list[dict] = []
    for s in scenes:
        try:
            a = float(s.get("start", 0.0))
            b = float(s.get("end", 0.0))
        except Exception:
            continue
        if b <= a:
            continue
        cuts.append(a)
        cuts.append(b)
        if (b - a) <= float(short_scene_sec):
            intervals.append(
                {
                    "start_time": max(0.0, a - pad_sec),
                    "end_time": b + pad_sec,
                    "reason": "very_short_scene",
                    "confidence": 0.65,
                    "detected_by": "short_scene",
                }
            )
    cuts = sorted({round(c, 3) for c in cuts if c >= 0})
    # cluster detection on boundary density
    for i in range(len(cuts)):
        j = i
        while j < len(cuts) and (cuts[j] - cuts[i]) <= cluster_window_sec:
            j += 1
        if (j - i) >= int(cluster_min_scenes):
            intervals.append(
                {
                    "start_time": max(0.0, cuts[i] - pad_sec),
                    "end_time": cuts[j - 1] + pad_sec,
                    "reason": "scene_cut_cluster",
                    "confidence": 0.75,
                    "detected_by": "scene_cluster",
                }
            )
    # Merge overlaps but keep a summary reason.
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda d: (float(d["start_time"]), float(d["end_time"])))
    merged: list[dict] = []
    cur = dict(intervals[0])
    for it in intervals[1:]:
        a = float(it["start_time"])
        b = float(it["end_time"])
        if a <= float(cur["end_time"]) + 0.01:
            cur["end_time"] = max(float(cur["end_time"]), b)
            cur["confidence"] = max(float(cur.get("confidence", 0.0)), float(it.get("confidence", 0.0)))
            cur["reason"] = "merged"
            cur["detected_by"] = "scene_cluster+short_scene"
        else:
            merged.append(cur)
            cur = dict(it)
    merged.append(cur)
    return merged


def detect_source_transitions_with_frames(
    *,
    video_path: str | Path,
    scenes: list[dict],
    sample_max: int = 120,
) -> list[dict]:
    """
    Upgrade transition detection by sampling frames at the midpoint of suspicious short scenes.
    Adds detected_by: color_anomaly / graphic_like_frame and adjusts confidence.
    """
    from PIL import Image, ImageStat

    video_path = Path(video_path)
    suspects = detect_source_transitions(scenes)
    if not suspects:
        return []
    # Only sample up to N intervals to avoid huge runtime.
    suspects = suspects[: int(sample_max)]
    ffmpeg = require_tool("ffmpeg")
    out: list[dict] = []
    tmp_dir = Path("/tmp") / f"fh_frames_{video_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def sample_frame(t: float, out_jpg: Path) -> bool:
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{float(t):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=320:-2:flags=bicubic",
            str(out_jpg),
        ]
        try:
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return out_jpg.exists() and out_jpg.stat().st_size > 1000
        except Exception:
            return False

    for idx, it in enumerate(suspects):
        a = float(it.get("start_time", 0.0))
        b = float(it.get("end_time", 0.0))
        mid = (a + b) / 2.0
        jpg = tmp_dir / f"{idx:03d}.jpg"
        if not sample_frame(mid, jpg):
            out.append(it)
            continue
        try:
            im = Image.open(jpg).convert("RGB")
            stat = ImageStat.Stat(im)
            r, g, bch = (stat.mean[0], stat.mean[1], stat.mean[2])
            sr, sg, sb = (stat.stddev[0], stat.stddev[1], stat.stddev[2])
            mean = (r + g + bch) / 3.0
            green_dom = (g - (r + bch) / 2.0) > 35.0 and g > 80.0
            # palette dominance heuristic: graphics/wipes have few dominant colors
            pal = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
            hist = pal.histogram()
            total = sum(hist) or 1
            top = sorted(hist, reverse=True)
            top1 = top[0] / total
            top4 = sum(top[:4]) / total
            # flat-ish / saturated-ish heuristic
            flatish = (sr + sg + sb) / 3.0 < 42.0
            saturatedish = (max(r, g, bch) - min(r, g, bch)) > 70.0 and mean > 50.0
            graphic_like = bool((top4 > 0.72 and top1 > 0.22) or (flatish and saturatedish and top4 > 0.62))
            if green_dom:
                it = {**it, "reason": "green_or_broken_frame", "confidence": max(float(it.get("confidence", 0.0)), 0.92), "detected_by": "color_anomaly"}
            elif graphic_like:
                it = {**it, "reason": "graphic_like_frame", "confidence": max(float(it.get("confidence", 0.0)), 0.88), "detected_by": "graphic_like_frame"}
        except Exception:
            pass
        out.append(it)
    return out


def _classify_frame_graphic_like(*, video_path: Path, t: float, tmp_dir: Path) -> tuple[bool, str, float]:
    """
    Best-effort frame classifier for non-football interstitials:
    - green/broken frames
    - graphic/wipe-like frames (few dominant colors, flat+saturated blocks)
    Returns (is_suspect, reason, confidence).
    """
    from PIL import Image, ImageStat

    ffmpeg = require_tool("ffmpeg")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    jpg = tmp_dir / f"fr_{int(round(float(t) * 1000)):09d}.jpg"
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{float(t):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        "scale=320:-2:flags=bicubic",
        str(jpg),
    ]
    try:
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not jpg.exists() or jpg.stat().st_size < 900:
            return False, "unreadable_frame", 0.0
        im = Image.open(jpg).convert("RGB")
        stat = ImageStat.Stat(im)
        r, g, bch = (stat.mean[0], stat.mean[1], stat.mean[2])
        sr, sg, sb = (stat.stddev[0], stat.stddev[1], stat.stddev[2])
        mean = (r + g + bch) / 3.0
        green_dom = (g - (r + bch) / 2.0) > 35.0 and g > 80.0
        pal = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
        hist = pal.histogram()
        total = sum(hist) or 1
        top = sorted(hist, reverse=True)
        top1 = top[0] / total
        top4 = sum(top[:4]) / total
        flatish = (sr + sg + sb) / 3.0 < 42.0
        saturatedish = (max(r, g, bch) - min(r, g, bch)) > 70.0 and mean > 50.0
        graphic_like = bool((top4 > 0.72 and top1 > 0.22) or (flatish and saturatedish and top4 > 0.62))
        if green_dom:
            return True, "green_or_broken_frame", 0.92
        if graphic_like:
            return True, "graphic_like_frame", 0.88
        return False, "ok", 0.0
    except Exception:
        return False, "error", 0.0


def detect_source_transitions_boundary_scan(
    *,
    video_path: str | Path,
    windows: list[tuple[float, float]],
    step_sec: float = 0.20,
    min_run_sec: float = 0.35,
    pad_sec: float = 0.20,
    sample_cap: int = 220,
) -> list[dict]:
    """
    Detect suspect broadcast/source transitions inside small windows by sampling frames directly.
    This catches long single-scene wipes/graphics that scene-cut heuristics miss.
    Returns interval dicts compatible with debug/cleanup.
    """
    video_path = Path(video_path)
    tmp_dir = Path("/tmp") / f"fh_bscan_{video_path.stem}"
    out: list[dict] = []
    samples_used = 0
    for w0, w1 in windows:
        a = float(min(w0, w1))
        b = float(max(w0, w1))
        if b <= a:
            continue
        t = a
        run_start: float | None = None
        run_reason: str | None = None
        run_conf: float = 0.0
        while t <= b + 1e-6 and samples_used < int(sample_cap):
            samples_used += 1
            suspect, reason, conf = _classify_frame_graphic_like(video_path=video_path, t=float(t), tmp_dir=tmp_dir)
            if suspect:
                if run_start is None:
                    run_start = float(t)
                    run_reason = reason
                    run_conf = float(conf)
                else:
                    run_conf = max(float(run_conf), float(conf))
                    # keep the first reason label (good enough)
            else:
                if run_start is not None:
                    run_end = float(t)
                    if (run_end - run_start) >= float(min_run_sec):
                        out.append(
                            {
                                "start_time": max(0.0, run_start - pad_sec),
                                "end_time": run_end + pad_sec,
                                "reason": str(run_reason or "graphic_like_frame"),
                                "confidence": float(run_conf or 0.85),
                                "detected_by": "boundary_scan",
                            }
                        )
                    run_start = None
                    run_reason = None
                    run_conf = 0.0
            t += float(step_sec)
        # flush a trailing run
        if run_start is not None:
            run_end = float(b)
            if (run_end - run_start) >= float(min_run_sec):
                out.append(
                    {
                        "start_time": max(0.0, run_start - pad_sec),
                        "end_time": run_end + pad_sec,
                        "reason": str(run_reason or "graphic_like_frame"),
                        "confidence": float(run_conf or 0.85),
                        "detected_by": "boundary_scan",
                    }
                )
    if not out:
        return []
    out = sorted(out, key=lambda d: (float(d["start_time"]), float(d["end_time"])))
    merged: list[dict] = []
    cur = dict(out[0])
    for it in out[1:]:
        a = float(it["start_time"])
        b = float(it["end_time"])
        if a <= float(cur["end_time"]) + 0.05:
            cur["end_time"] = max(float(cur["end_time"]), b)
            cur["confidence"] = max(float(cur.get("confidence", 0.0)), float(it.get("confidence", 0.0)))
            cur["reason"] = "merged"
            cur["detected_by"] = "boundary_scan"
        else:
            merged.append(cur)
            cur = dict(it)
    merged.append(cur)
    return merged


def _nudge_away_from_intervals(t: float, intervals: list[tuple[float, float]], *, radius_sec: float = 0.2) -> float:
    tt = float(t)
    for a, b in intervals:
        if (a - radius_sec) <= tt <= (b + radius_sec):
            # push to the nearest edge
            left = a - radius_sec
            right = b + radius_sec
            tt = left if abs(tt - left) < abs(tt - right) else right
    return float(tt)


def _interval_dicts_to_tuples(intervals: list[dict]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for it in intervals:
        try:
            out.append((float(it.get("start_time", 0.0)), float(it.get("end_time", 0.0))))
        except Exception:
            continue
    return out


def _trim_bounds_away_from_intervals(
    start: float,
    end: float,
    intervals: list[tuple[float, float]],
    *,
    min_len_sec: float = 0.6,
    pad_sec: float = 0.15,
) -> tuple[float, float]:
    """
    If [start,end] overlaps suspected transition intervals, shrink/nudge bounds inward.
    Best-effort; preserves ordering and keeps at least min_len_sec if possible.
    """
    st = float(start)
    en = float(end)
    if en <= st:
        return st, en
    for a, b in intervals:
        a = float(a) - pad_sec
        b = float(b) + pad_sec
        if en <= a or st >= b:
            continue
        # overlap: if the interval hits the start, push start forward; if it hits the end, pull end back.
        if st < b and st >= a:
            st = b
        if en > a and en <= b:
            en = a
        # interval fully inside segment: prefer trimming out by cutting the shorter side
        if st < a and en > b:
            left_len = a - st
            right_len = en - b
            if left_len >= right_len:
                en = a
            else:
                st = b
        if en - st < min_len_sec:
            break
    return float(st), float(en)


def _split_around_intervals(
    start: float,
    end: float,
    intervals: list[tuple[float, float]],
    *,
    max_remove_len_sec: float = 2.0,
    min_chunk_sec: float = 0.4,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    Remove short intervals inside [start,end] by splitting around them.
    Returns (kept_chunks, removed_intervals_used).
    """
    st = float(start)
    en = float(end)
    if en <= st:
        return [], []
    removed: list[tuple[float, float]] = []
    cuts = [(st, en)]
    for a, b in intervals:
        a = float(a)
        b = float(b)
        if b <= a:
            continue
        if (b - a) > float(max_remove_len_sec):
            continue
        new_cuts: list[tuple[float, float]] = []
        for x0, x1 in cuts:
            if x1 <= a or x0 >= b:
                new_cuts.append((x0, x1))
                continue
            # overlap: split
            if x0 < a:
                new_cuts.append((x0, a))
            if b < x1:
                new_cuts.append((b, x1))
            removed.append((max(x0, a), min(x1, b)))
        cuts = new_cuts
    kept = [(a, b) for a, b in cuts if (b - a) >= float(min_chunk_sec)]
    return kept, removed


def _concat_av_segments(
    *,
    inputs: list[tuple[Path, str, str]],
    out_path: Path,
    video_codec: str,
    audio_codec: str,
    crf: int,
    preset: str,
) -> str:
    """
    inputs: list of (path, v_label, a_label) label pairs produced by filter_complex.
    """
    ffmpeg = require_tool("ffmpeg")
    cmd = [ffmpeg, "-y"]
    for p, _, _ in inputs:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex",
        "PLACEHOLDER",
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        video_codec,
        "-preset",
        preset,
        "-crf",
        str(int(crf)),
        "-c:a",
        audio_codec,
        str(out_path),
    ]
    raise RuntimeError("internal: should not call _concat_av_segments directly")


def build_vertical_highlight_clip_from_full_match(
    *,
    video_path: str | Path,
    event: dict,
    analysis_json_path: str | Path | None = None,
    out_path: str | Path,
    cfg: AppConfig,
    target_total_sec: float = 30.0,
    branding: BrandingAssets | None = None,
    branding_preset: str = "none",
    debug: DebugArtifacts | None = None,
    opening_sec: float = 2.0,
    transition_sec: float = 1.0,
    closing_sec: float = 3.0,
    dry_run: bool = False,
) -> str:
    """
    Output B: 9:16 highlight clip, cut from original full match video.
    Uses simple 3-phase speed ramp around event peak.
    """
    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # target_total_sec counts: (football footage + branded transition if present).
    # Intro/outro are added outside this budget, so branded outputs typically land around 30-40s total.
    total = float(target_total_sec)
    have_branding = bool(branding and branding.enabled)
    q = quality_from_env()
    if not have_branding:
        transition_sec = 0.0
    else:
        # Always keep intro/outro full length; do not use opening_sec/closing_sec trimming.
        opening_sec = 0.0
        closing_sec = 0.0
        # Keep transition as a short eye-break.
        transition_sec = min(1.0, float(transition_sec))
    # We must plan in output-seconds, but clip from source-seconds.
    # After speed ramps, output becomes shorter than source, so compute the required source window.
    main_out_sec = max(3.0, total - transition_sec)

    peak = float(event.get("peak_time", (float(event.get("start_sec", 0.0)) + float(event.get("end_sec", 0.0))) / 2.0))
    fam = str(event.get("primary_family", "") or "")
    goal_like = fam in {"goal", "penalty_scored"}
    # Requested pacing for 30s highlights (output time):
    pre_speed = 1.18 if not goal_like else 1.10
    impact_speed = 1.00
    post_speed = 1.00

    impact_out = _clamp(main_out_sec * 0.18, 2.0, 5.2)
    pre_out = max(0.6, (main_out_sec - impact_out) * 0.62)
    post_out = max(0.6, main_out_sec - impact_out - pre_out)

    impact_src = impact_out * impact_speed
    pre_src = pre_out * pre_speed
    post_src = post_out * post_speed

    impact_a0 = peak - impact_src * 0.5
    impact_b0 = impact_a0 + impact_src
    clip_start = impact_a0 - pre_src
    clip_end = impact_b0 + post_src

    dur = ffprobe_duration_sec(video_path)
    clip_start = _clamp(clip_start, 0.0, max(0.0, dur - 0.2))
    clip_end = _clamp(clip_end, 0.0, dur)
    if clip_end - clip_start < 2.0:
        clip_end = min(dur, clip_start + 2.0)

    # Best-effort source transition avoidance using scene cut clusters.
    intervals: list[tuple[float, float]] = []
    interval_dicts: list[dict] = []
    try:
        if analysis_json_path:
            ap = Path(analysis_json_path)
            if ap.exists():
                data = json.loads(ap.read_text(encoding="utf-8"))
                try:
                    cleaned_hint = str(data.get("cleaned_video_path") or "")
                    is_cleaned_source = bool(cleaned_hint and (Path(cleaned_hint).name == Path(video_path).name)) or str(Path(video_path).name).endswith(".cleaned.mp4")
                except Exception:
                    is_cleaned_source = False
                # Prefer cleaner intervals captured during full-video cleaning.
                if is_cleaned_source:
                    interval_dicts = []
                elif isinstance(data.get("cleaner_removed_intervals"), list) and data.get("cleaner_removed_intervals"):
                    interval_dicts = list(data.get("cleaner_removed_intervals") or [])
                else:
                    interval_dicts = detect_source_transitions_with_frames(video_path=video_path, scenes=data.get("scenes") or [])
                intervals = _interval_dicts_to_tuples(interval_dicts)
            else:
                intervals = []
        else:
            intervals = []
    except Exception:
        intervals = []

    peak = _nudge_away_from_intervals(peak, intervals, radius_sec=0.4)
    original_start, original_end = clip_start, clip_end
    clip_start, clip_end = _trim_bounds_away_from_intervals(clip_start, clip_end, intervals, min_len_sec=2.0, pad_sec=0.25)
    if interval_dicts:
        logger.info("Detected %d suspected source transition intervals (highlights30).", len(interval_dicts))
    if debug:
        for it in interval_dicts:
            debug.transition_intervals.append({**it, "applied_to": "highlights30"})
        debug.quality_report.setdefault("render_sources", {})["highlights30"] = str(video_path)
        if clip_start != original_start or clip_end != original_end:
            removed = []
            for a, b in intervals:
                if (original_start < b) and (original_end > a):
                    removed.append({"start_time": a, "end_time": b})
            debug.removed_segments.append(
                {
                    "output_type": "highlights30",
                    "clip_name": str(Path(out_path).name),
                    "original_start": float(original_start),
                    "original_end": float(original_end),
                    "trimmed_start": float(clip_start),
                    "trimmed_end": float(clip_end),
                    "removed_intervals": removed,
                    "reason": "trim_bounds_away_from_source_transitions",
                }
            )
            logger.info("Removed %d source transition intervals from %s (highlights30).", len(removed), str(Path(out_path).name))

    # carve the main part into 3 phases centered around peak (source time)
    main_start = clip_start
    main_end = clip_end
    main_end = max(main_end, main_start + 1.0)

    impact_center = _clamp(peak, main_start + 0.5, main_end - 0.5)
    impact_w_src = _clamp(impact_src, 1.2, min(6.0, max(1.6, (main_end - main_start) * 0.33)))
    impact_a = _clamp(impact_center - impact_w_src * 0.5, main_start, main_end)
    impact_b = _clamp(impact_a + impact_w_src, main_start, main_end)

    pre_a, pre_b = main_start, max(main_start, impact_a)
    post_a, post_b = min(main_end, impact_b), main_end

    # Faster pacing for excitement:
    # - buildup faster, impact readable, reaction near normal

    ffmpeg = require_tool("ffmpeg")
    use_audio = bool(has_audio_stream(video_path))
    filters: list[str] = []

    def add_part(idx: int, a: float, b: float, speed: float, audio_boost: float) -> None:
        v = (
            f"[0:v]trim=start={_fmt(a)}:end={_fmt(b)},setpts=(PTS-STARTPTS)/{speed:.4f},"
            f"{_vf_vertical_9x16()},fps=25,setsar=1[v{idx}]"
        )
        filters.append(v)
        if use_audio:
            a_chain = f"atrim=start={_fmt(a)}:end={_fmt(b)},asetpts=PTS-STARTPTS,{_atempo_chain(speed)},aresample=48000"
            if audio_boost != 1.0:
                a_chain += f",volume={audio_boost:.3f}"
            filters.append(f"[0:a]{a_chain}[a{idx}]")
        else:
            filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt((b-a)/speed)}[a{idx}]")

    part_idx = 0
    if pre_b - pre_a > 0.15:
        add_part(part_idx, pre_a, pre_b, pre_speed, 1.0)
        part_idx += 1
    if impact_b - impact_a > 0.15:
        add_part(part_idx, impact_a, impact_b, impact_speed, 1.08 if goal_like else 1.0)
        part_idx += 1
    if post_b - post_a > 0.15:
        add_part(part_idx, post_a, post_b, post_speed, 1.0)
        part_idx += 1

    n_main = part_idx
    concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(n_main))
    filters.append(concat_inputs + f"concat=n={n_main}:v=1:a=1[vmain][amain]")

    seg_inputs: list[str] = []
    seg_inputs_a: list[str] = []
    seg_count = 0

    def add_brand(seg_v: str, seg_a: str) -> None:
        nonlocal seg_count
        seg_inputs.append(seg_v)
        seg_inputs_a.append(seg_a)
        seg_count += 1

    # Add intro/transition/outro as additional inputs (extra -i's)
    extra_inputs: list[Path] = []

    # Normalize branding assets once (high quality) to avoid repeated lossy encodes.
    enable_deband, enable_dither = branding_fx_from_env()
    if analysis_json_path:
        norm_cache = Path(analysis_json_path).parent / "_branding_norm"
    else:
        norm_cache = out_path.parent / "_branding_norm"
    norm_intro = None
    norm_trans = None
    norm_outro = None
    branding_reencodes = 0
    if have_branding and branding and branding.intro:
        norm_intro, c = normalize_branding_asset(
            src_path=branding.intro,
            cache_dir=norm_cache,
            target_w=1080,
            target_h=1920,
            kind="intro",
            enable_deband=enable_deband,
            enable_dither=enable_dither,
        )
        branding_reencodes += c
        extra_inputs.append(norm_intro)
    if have_branding and branding and branding.transitions and transition_sec > 0:
        norm_trans, c = normalize_branding_asset(
            src_path=branding.transitions[0],
            cache_dir=norm_cache,
            target_w=1080,
            target_h=1920,
            kind="transition",
            enable_deband=enable_deband,
            enable_dither=enable_dither,
        )
        branding_reencodes += c
        extra_inputs.append(norm_trans)
    if have_branding and branding and branding.outro:
        norm_outro, c = normalize_branding_asset(
            src_path=branding.outro,
            cache_dir=norm_cache,
            target_w=1080,
            target_h=1920,
            kind="outro",
            enable_deband=enable_deband,
            enable_dither=enable_dither,
        )
        branding_reencodes += c
        extra_inputs.append(norm_outro)
    if debug and have_branding:
        debug.quality_report.setdefault("branding_reencodes", 0)
        debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(branding_reencodes)

    input_offset = 1  # main match is input 0
    for k, p in enumerate(extra_inputs):
        has_a = asset_has_audio(p)
        vf = _vf_fit(1080, 1920)
        # k=0 intro (full), k=1 transition (trimmed to transition_sec), k=2 outro (full)
        if k == 0:
            filters.append(f"[{input_offset+k}:v]setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[bv{k}]")
            if has_a:
                filters.append(f"[{input_offset+k}:a]asetpts=PTS-STARTPTS,aresample=48000[ba{k}]")
            else:
                try:
                    bd = max(0.2, ffprobe_duration_sec(p))
                except Exception:
                    bd = 2.0
                filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(bd)}[ba{k}]")
            add_brand(f"[bv{k}]", f"[ba{k}]")
        elif k == 1 and transition_sec > 0:
            filters.append(f"[{input_offset+k}:v]trim=end={_fmt(transition_sec)},setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[bv{k}]")
            if has_a:
                filters.append(f"[{input_offset+k}:a]atrim=end={_fmt(transition_sec)},asetpts=PTS-STARTPTS,aresample=48000[ba{k}]")
            else:
                filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(transition_sec)}[ba{k}]")
            add_brand(f"[bv{k}]", f"[ba{k}]")
        elif k == 2:
            filters.append(f"[{input_offset+k}:v]setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[bv{k}]")
            if has_a:
                filters.append(f"[{input_offset+k}:a]asetpts=PTS-STARTPTS,aresample=48000[ba{k}]")
            else:
                try:
                    bd = max(0.2, ffprobe_duration_sec(p))
                except Exception:
                    bd = 3.0
                filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(bd)}[ba{k}]")
            add_brand(f"[bv{k}]", f"[ba{k}]")

    # Insert main segment between branding elements (intro -> transition -> main -> outro)
    if have_branding:
        ordered_v: list[str] = []
        ordered_a: list[str] = []
        if seg_count >= 1 and len(seg_inputs) >= 1 and (branding and branding.intro):
            ordered_v.append(seg_inputs[0])
            ordered_a.append(seg_inputs_a[0])
        if seg_count >= 2 and transition_sec > 0 and (branding and branding.transitions):
            ordered_v.append(seg_inputs[1])
            ordered_a.append(seg_inputs_a[1])
            if debug and branding and branding.transitions:
                debug.transition_usage.append(
                    {
                        "output_type": "highlights30",
                        "transition_preset": str(branding_preset),
                        "transition_asset_used": str(branding.transitions[0]),
                        "insert_position": "after_intro",
                        "before_segment_label": "intro",
                        "after_segment_label": "football_content",
                        "duration": float(transition_sec),
                    }
                )
        ordered_v.append("[vmain]")
        ordered_a.append("[amain]")
        if seg_count >= 3 and len(seg_inputs) >= 3 and (branding and branding.outro):
            ordered_v.append(seg_inputs[2])
            ordered_a.append(seg_inputs_a[2])
        concat_inputs2 = "".join([f"{v}{a}" for v, a in zip(ordered_v, ordered_a, strict=False)])
        filters.append(concat_inputs2 + f"concat=n={len(ordered_v)}:v=1:a=1[vpre][apre]")
        # Ensure the (transition+football) content portion is exactly ~target_total_sec, while keeping intro/outro intact.
        intro_dur = 0.0
        outro_dur = 0.0
        try:
            if branding and branding.intro:
                intro_dur = max(0.0, ffprobe_duration_sec(branding.intro))
        except Exception:
            intro_dur = 0.0
        try:
            if branding and branding.outro:
                outro_dur = max(0.0, ffprobe_duration_sec(branding.outro))
        except Exception:
            outro_dur = 0.0
        final_len = float(intro_dur) + float(total) + float(outro_dur)
        filters.append(f"[vpre]trim=end={_fmt(final_len)},setpts=PTS-STARTPTS[vout]")
        filters.append(f"[apre]atrim=end={_fmt(final_len)},asetpts=PTS-STARTPTS[aout]")
    else:
        filters.append("[vmain][amain]concat=n=1:v=1:a=1[vout][aout]")

    filter_complex = ";".join(filters)

    cmd = [ffmpeg, "-y", "-i", str(video_path)]
    for p in extra_inputs:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        q.video_codec,
        "-preset",
        q.preset,
        "-crf",
        str(int(q.crf)),
        "-pix_fmt",
        q.pix_fmt,
        "-color_primaries",
        q.color_primaries,
        "-color_trc",
        q.color_trc,
        "-colorspace",
        q.colorspace,
        "-maxrate",
        q.maxrate,
        "-bufsize",
        q.bufsize,
        "-c:a",
        q.audio_codec,
        "-b:a",
        q.audio_bitrate,
        "-movflags",
        q.movflags,
        str(out_path),
    ]
    logger.info("Using %s quality render: preset=%s crf=%s", "final" if q.crf <= 16 and q.preset == "medium" else "custom", q.preset, q.crf)
    logger.info("Render vertical highlight: %s", " ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)
        # Duration assertion: output must not collapse below the requested 30s budget.
        try:
            out_dur = float(ffprobe_duration_sec(out_path))
        except Exception:
            out_dur = 0.0
        logger.info("Exported highlights30 %s duration=%.2fs (target_content+transition=%.2fs)", str(out_path.name), out_dur, float(total))
        expected_min = float(total) - 2.0
        if out_dur < expected_min:
            raise RuntimeError(f"highlights30 output too short ({out_dur:.1f}s < {expected_min:.1f}s). Check speed budgeting/cleaning.")
    if debug:
        debug.scoring.append(
            {
                "output_type": "highlights30",
                "clip_name": str(Path(out_path).name),
                "start_time": float(clip_start),
                "end_time": float(clip_end),
                "label/type": str(event.get("primary_family", "") or "event"),
                "score": float(event.get("family_score", 0.0) or 0.0),
                "reason_selected": "ranked_event",
                "source_event_id": event.get("event_id"),
                "contains_goal": str(event.get("primary_family", "")) in {"goal", "penalty_scored"},
                "contains_penalty": "penalty" in str(event.get("primary_family", "")),
                "contains_reaction": False,
                "contains_crowd_or_coach": False,
                "contains_source_transition_removed": bool(clip_start != original_start or clip_end != original_end),
            }
        )
    return str(out_path)


def build_vertical_goal_compilation_30s_from_full_match(
    *,
    video_path: str | Path,
    analysis_json_path: str | Path,
    out_path: str | Path,
    cfg: AppConfig,
    branding: BrandingAssets | None = None,
    branding_preset: str = "none",
    debug: DebugArtifacts | None = None,
    target_total_sec: float = 30.0,
    dry_run: bool = False,
) -> RenderResult:
    """
    Output C: 9:16 30s goal compilation from the original full match video.
    """
    video_path = Path(video_path)
    analysis_json_path = Path(analysis_json_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(analysis_json_path.read_text(encoding="utf-8"))
    events = data.get("events") or []
    goals = [e for e in events if isinstance(e, dict) and str(e.get("primary_family", "")) in {"goal", "penalty_scored"}]
    goals_sorted = sorted(goals, key=lambda e: (e.get("rank") is None, e.get("rank", 999999), float(e.get("peak_time", 0.0))))

    have_branding = bool(branding and branding.enabled)
    q = quality_from_env()
    # target_total_sec counts: (goal content + between-goal branded transitions if present).
    # Intro/outro are added outside this budget and kept full-length.
    intro_dur = 0.0
    outro_dur = 0.0
    if have_branding and branding and branding.intro:
        try:
            intro_dur = max(0.2, ffprobe_duration_sec(branding.intro))
        except Exception:
            intro_dur = 0.0
    if have_branding and branding and branding.outro:
        try:
            outro_dur = max(0.2, ffprobe_duration_sec(branding.outro))
        except Exception:
            outro_dur = 0.0

    open_sec = 0.0
    close_sec = 0.0
    trans_between = 0.35 if have_branding and branding and branding.transitions else 0.0
    content_budget = max(5.0, float(target_total_sec))

    # Choose up to 5 goals, fit budget.
    picked: list[dict] = []
    for g in goals_sorted:
        if len(picked) >= 5:
            break
        picked.append(g)
    exported = len(picked)

    if not picked:
        # Fallback: create a fast-flow clip around the highest-ranked event.
        fallback = next((e for e in events if isinstance(e, dict)), None)
        if not fallback:
            raise RuntimeError("No events available to build goal compilation.")
        picked = [fallback]
        exported = 0

    # per-goal budget in OUTPUT seconds (after speed changes).
    per_goal_out = max(3.0, (content_budget - trans_between * max(0, len(picked) - 1)) / len(picked))

    ffmpeg = require_tool("ffmpeg")
    use_audio = bool(has_audio_stream(video_path))
    dur = ffprobe_duration_sec(video_path)
    vf = _vf_vertical_9x16() + ",fps=25,setsar=1"
    filters: list[str] = []
    try:
        cleaned_hint = str(data.get("cleaned_video_path") or "")
        is_cleaned_source = bool(cleaned_hint and (Path(cleaned_hint).name == Path(video_path).name)) or str(Path(video_path).name).endswith(".cleaned.mp4")
    except Exception:
        is_cleaned_source = False

    # Prefer cleaner intervals captured during full-video cleaning (skip if we're already on cleaned source).
    if is_cleaned_source:
        interval_dicts = []
    elif isinstance(data.get("cleaner_removed_intervals"), list) and data.get("cleaner_removed_intervals"):
        interval_dicts = list(data.get("cleaner_removed_intervals") or [])
    else:
        interval_dicts = detect_source_transitions_with_frames(video_path=video_path, scenes=data.get("scenes") or []) if isinstance(data.get("scenes"), list) else []
    suspected_transitions = _interval_dicts_to_tuples(interval_dicts)
    if debug:
        for it in interval_dicts:
            debug.transition_intervals.append({**it, "applied_to": "goal_compilation30"})
        debug.quality_report.setdefault("render_sources", {})["goal_compilation30"] = str(video_path)
    if interval_dicts:
        logger.info("Detected %d suspected source transition intervals (goal_compilation30).", len(interval_dicts))

    extra_inputs: list[Path] = []
    enable_deband, enable_dither = branding_fx_from_env()
    norm_cache = Path(analysis_json_path).parent / "_branding_norm"
    if have_branding and branding and branding.intro:
        p, c = normalize_branding_asset(
                src_path=branding.intro,
                cache_dir=norm_cache,
                target_w=1080,
                target_h=1920,
                kind="intro",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        extra_inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)
    if have_branding and branding and branding.transitions:
        p, c = normalize_branding_asset(
                src_path=branding.transitions[0],
                cache_dir=norm_cache,
                target_w=1080,
                target_h=1920,
                kind="transition",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        extra_inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)
    if have_branding and branding and branding.outro:
        p, c = normalize_branding_asset(
                src_path=branding.outro,
                cache_dir=norm_cache,
                target_w=1080,
                target_h=1920,
                kind="outro",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        extra_inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)

    # branding segments labels
    seg_vs: list[str] = []
    seg_as: list[str] = []

    input_offset = 1
    if have_branding and branding and branding.intro and intro_dur > 0:
        filters.append(f"[{input_offset+0}:v]setpts=PTS-STARTPTS,{_vf_fit(1080,1920)},fps=25,setsar=1[introv]")
        if asset_has_audio(extra_inputs[0]):
            filters.append(f"[{input_offset+0}:a]asetpts=PTS-STARTPTS,aresample=48000[introa]")
        else:
            filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(intro_dur)}[introa]")
        seg_vs.append("[introv]")
        seg_as.append("[introa]")

    # Build goal segments: per-goal 4-part ramp, then optional short transitions between goals.
    goal_seg_idx = 0
    goal_units_v: list[str] = []
    goal_units_a: list[str] = []

    trans_input_idx = None
    if have_branding and branding and branding.transitions:
        # extra_inputs = [intro?][transition][outro?]
        trans_input_idx = input_offset + (1 if (branding.intro and intro_dur > 0) else 0)

    for gi, g in enumerate(picked):
        local_start_idx = goal_seg_idx
        peak = float(g.get("peak_time", 0.0) or 0.0)
        if peak <= 0:
            peak = float(g.get("start_sec", 0.0))
        # Plan SOURCE window so that after speed ramps we get ~per_goal_out seconds.
        # Much slower, more readable goal-compilation pacing.
        buildup_out = _clamp(per_goal_out * 0.44, 1.2, 6.0)
        shot_out = _clamp(per_goal_out * 0.22, 1.0, 3.2)
        impact_out = _clamp(per_goal_out * 0.20, 1.0, 3.0)
        react_out = max(0.6, per_goal_out - buildup_out - shot_out - impact_out)

        buildup_src = buildup_out * 1.25
        shot_src = shot_out * 1.00
        impact_src = impact_out * 0.96
        react_src = react_out * 1.00

        start = _clamp(peak - (buildup_src + shot_src + impact_src * 0.55), 0.0, max(0.0, dur - 0.2))
        end = _clamp(start + (buildup_src + shot_src + impact_src + react_src), 0.0, dur)
        orig_a, orig_b = start, end
        start, end = _trim_bounds_away_from_intervals(start, end, suspected_transitions, min_len_sec=1.0, pad_sec=0.25)
        if debug and (start != orig_a or end != orig_b):
            removed = []
            for a, b in suspected_transitions:
                if (orig_a < b) and (orig_b > a):
                    removed.append({"start_time": a, "end_time": b})
            debug.removed_segments.append(
                {
                    "output_type": "goal_compilation30",
                    "clip_name": str(Path(out_path).name),
                    "original_start": float(orig_a),
                    "original_end": float(orig_b),
                    "trimmed_start": float(start),
                    "trimmed_end": float(end),
                    "removed_intervals": removed,
                    "reason": "trim_goal_bounds_away_from_source_transitions",
                }
            )
            logger.info("Removed %d source transition intervals from a goal segment (goal_compilation30).", len(removed))
        if end - start < 1.5:
            end = min(dur, start + 1.5)

        impact_a = _clamp(peak - impact_src * 0.55, start, end)
        impact_b = _clamp(impact_a + impact_src, start, end)
        shot_a = _clamp(impact_a - shot_src, start, end)
        shot_b = _clamp(shot_a + shot_src, start, end)

        def add_part(a: float, b: float, sp: float, vol: float = 1.0) -> None:
            nonlocal goal_seg_idx
            if b - a <= 0.15:
                return
            filters.append(f"[0:v]trim=start={_fmt(a)}:end={_fmt(b)},setpts=(PTS-STARTPTS)/{sp:.4f},{vf}[gv{goal_seg_idx}]")
            if use_audio:
                a_chain = f"atrim=start={_fmt(a)}:end={_fmt(b)},asetpts=PTS-STARTPTS,{_atempo_chain(sp)},aresample=48000"
                if vol != 1.0:
                    a_chain += f",volume={vol:.3f}"
                filters.append(f"[0:a]{a_chain}[ga{goal_seg_idx}]")
            else:
                filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt((b-a)/sp)}[ga{goal_seg_idx}]")
            goal_seg_idx += 1

        # Much faster pacing for goal blast.
        add_part(start, shot_a, 2.85)
        add_part(shot_a, shot_b, 1.10)
        add_part(impact_a, impact_b, 0.82, 1.14)
        add_part(impact_b, end, 1.10)

        local_end_idx = goal_seg_idx
        if local_end_idx <= local_start_idx:
            continue
        concat_inputs = "".join(f"[gv{i}][ga{i}]" for i in range(local_start_idx, local_end_idx))
        filters.append(concat_inputs + f"concat=n={local_end_idx-local_start_idx}:v=1:a=1[g{gi}v][g{gi}a]")
        goal_units_v.append(f"[g{gi}v]")
        goal_units_a.append(f"[g{gi}a]")

        if trans_input_idx is not None and trans_between > 0 and gi < (len(picked) - 1):
            filters.append(
                f"[{trans_input_idx}:v]trim=end={_fmt(trans_between)},setpts=PTS-STARTPTS,{_vf_fit(1080,1920)},fps=25,setsar=1[trv{gi}]"
            )
            if asset_has_audio(extra_inputs[trans_input_idx - input_offset]):
                filters.append(f"[{trans_input_idx}:a]atrim=end={_fmt(trans_between)},asetpts=PTS-STARTPTS,aresample=48000[tra{gi}]")
            else:
                filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(trans_between)}[tra{gi}]")
            goal_units_v.append(f"[trv{gi}]")
            goal_units_a.append(f"[tra{gi}]")
            if debug and branding and branding.transitions:
                debug.transition_usage.append(
                    {
                        "output_type": "goal_compilation30",
                        "transition_preset": str(branding_preset),
                        "transition_asset_used": str(branding.transitions[0]),
                        "insert_position": f"between_goal_{gi+1}_and_{gi+2}",
                        "before_segment_label": f"goal_{gi+1}",
                        "after_segment_label": f"goal_{gi+2}",
                        "duration": float(trans_between),
                    }
                )

    if not goal_units_v:
        raise RuntimeError("No goal segments could be built.")

    concat_inputs2 = "".join([f"{v}{a}" for v, a in zip(goal_units_v, goal_units_a, strict=False)])
    filters.append(concat_inputs2 + f"concat=n={len(goal_units_v)}:v=1:a=1[vg][ag]")

    # Trim to content budget (after speed changes).
    filters.append(f"[vg]trim=end={_fmt(content_budget)},setpts=PTS-STARTPTS[vcontent]")
    filters.append(f"[ag]atrim=end={_fmt(content_budget)},asetpts=PTS-STARTPTS[acontent]")

    seg_vs.append("[vcontent]")
    seg_as.append("[acontent]")

    if have_branding and branding and branding.outro and outro_dur > 0:
        idx = len(extra_inputs) - 1
        # Determine input index of outro
        outro_input_idx = input_offset + idx
        filters.append(f"[{outro_input_idx}:v]setpts=PTS-STARTPTS,{_vf_fit(1080,1920)},fps=25,setsar=1[outrov]")
        if asset_has_audio(extra_inputs[idx]):
            filters.append(f"[{outro_input_idx}:a]asetpts=PTS-STARTPTS,aresample=48000[outroa]")
        else:
            filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(outro_dur)}[outroa]")
        seg_vs.append("[outrov]")
        seg_as.append("[outroa]")

    concat_inputs2 = "".join([f"{v}{a}" for v, a in zip(seg_vs, seg_as, strict=False)])
    filters.append(concat_inputs2 + f"concat=n={len(seg_vs)}:v=1:a=1[vpre][apre]")
    final_len = float(intro_dur) + float(content_budget) + float(outro_dur)
    filters.append(f"[vpre]trim=end={_fmt(final_len)},setpts=PTS-STARTPTS[vout]")
    filters.append(f"[apre]atrim=end={_fmt(final_len)},asetpts=PTS-STARTPTS[aout]")

    filter_complex = ";".join(filters)
    cmd = [ffmpeg, "-y", "-i", str(video_path)]
    for p in extra_inputs:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        q.video_codec,
        "-preset",
        q.preset,
        "-crf",
        str(int(q.crf)),
        "-pix_fmt",
        q.pix_fmt,
        "-color_primaries",
        q.color_primaries,
        "-color_trc",
        q.color_trc,
        "-colorspace",
        q.colorspace,
        "-maxrate",
        q.maxrate,
        "-bufsize",
        q.bufsize,
        "-c:a",
        q.audio_codec,
        "-b:a",
        q.audio_bitrate,
        "-movflags",
        q.movflags,
        str(out_path),
    ]
    logger.info("Using %s quality render: preset=%s crf=%s", "final" if q.crf <= 16 and q.preset == "medium" else "custom", q.preset, q.crf)
    logger.info("Render goal compilation: %s", " ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)
        # Duration assertion (content budget excludes intro/outro, but final file must at least include that budget).
        try:
            out_dur = float(ffprobe_duration_sec(out_path))
        except Exception:
            out_dur = 0.0
        logger.info("Exported goal_compilation30 %s duration=%.2fs (content_budget=%.2fs)", str(Path(out_path).name), out_dur, float(content_budget))
        if out_dur < float(content_budget) - 2.0:
            raise RuntimeError(f"goal_compilation30 output too short ({out_dur:.1f}s < {float(content_budget)-2.0:.1f}s).")
    if debug:
        for i, g in enumerate(picked):
            try:
                t = float(g.get("peak_time", 0.0) or 0.0)
            except Exception:
                t = 0.0
            debug.scoring.append(
                {
                    "output_type": "goal_compilation30",
                    "clip_name": str(Path(out_path).name),
                    "start_time": None,
                    "end_time": None,
                    "label/type": f"goal_{i+1}",
                    "score": float(g.get("family_score", 0.0) or 0.0),
                    "reason_selected": "primary_family_goal",
                    "source_event_id": g.get("event_id"),
                    "contains_goal": True,
                    "contains_penalty": str(g.get("primary_family", "")) == "penalty_scored",
                    "contains_reaction": True,
                    "contains_crowd_or_coach": True,
                    "contains_source_transition_removed": False,
                    "t": t,
                }
            )
    return RenderResult(out_path=str(out_path), exported=exported)


def generate_recap60_with_branding(
    *,
    video_path: str | Path,
    analysis_json_path: str | Path,
    out_path: str | Path,
    cfg: AppConfig,
    branding: BrandingAssets | None,
    branding_preset: str = "none",
    debug: DebugArtifacts | None = None,
    recap_mode: str = "full",
    target_total_sec: float = 60.0,
    max_transitions: int = 3,
    dry_run: bool = False,
) -> str:
    """
    Output A: 16:9 60s recap from the original full match video.
    If branding is enabled, reserves time for intro/outro and inserts 1s transitions between recap beats.
    """
    video_path = Path(video_path)
    analysis_json_path = Path(analysis_json_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    have_branding = bool(branding and branding.enabled)
    q = quality_from_env()
    # Keep intro/outro full-length (no trimming).
    intro_sec = 0.0
    if have_branding and branding and branding.intro:
        try:
            intro_sec = max(0.2, ffprobe_duration_sec(branding.intro))
        except Exception:
            intro_sec = 0.0
    outro_sec = 0.0
    if have_branding and branding and branding.outro:
        try:
            outro_sec = max(0.2, ffprobe_duration_sec(branding.outro))
        except Exception:
            outro_sec = 0.0
    # Transitions are eye breaks; keep at normal speed and keep them short.
    trans_asset_sec = 0.0
    if have_branding and branding and branding.transitions:
        try:
            trans_asset_sec = max(0.2, ffprobe_duration_sec(branding.transitions[0]))
        except Exception:
            trans_asset_sec = 0.0
    trans_sec = min(1.0, trans_asset_sec) if trans_asset_sec else 1.0
    # Budget assuming up to 4 transitions; full branded recap must still stay within 60s total.
    budget_trans = int(max(0, max_transitions)) if have_branding and branding and branding.transitions else 0
    content_budget = max(10.0, float(target_total_sec) - intro_sec - outro_sec - float(budget_trans) * trans_sec)

    try:
        data = json.loads(Path(analysis_json_path).read_text(encoding="utf-8"))
        events = data.get("events") or []
        scenes = data.get("scenes") or []
    except Exception:
        events = []
        scenes = []
    # If we're rendering from a cleaned intermediate video, do not run additional
    # scene-cut/short-scene transition detection or trimming (it can shrink duration).
    # Only rely on the cleaner step, plus (optionally) very small boundary scan.
    try:
        cleaned_hint = str(data.get("cleaned_video_path") or "")
        is_cleaned_source = bool(cleaned_hint and (Path(cleaned_hint).name == Path(video_path).name)) or str(Path(video_path).name).endswith(".cleaned.mp4")
    except Exception:
        is_cleaned_source = False

    # After we generate a cleaned intermediate video, we should NOT apply scene-cut-based
    # "source transition" detection again (it is too noisy). Instead, rely on cleaner intervals.
    interval_dicts: list[dict] = []
    try:
        if is_cleaned_source:
            interval_dicts = []
        elif isinstance(data.get("cleaner_removed_intervals"), list) and data.get("cleaner_removed_intervals"):
            interval_dicts = list(data.get("cleaner_removed_intervals") or [])
        else:
            interval_dicts = detect_source_transitions_with_frames(video_path=video_path, scenes=scenes) if isinstance(scenes, list) else []
    except Exception:
        interval_dicts = []
    suspected_transitions = _interval_dicts_to_tuples(interval_dicts)
    if debug:
        for it in interval_dicts:
            debug.transition_intervals.append({**it, "applied_to": "recap60"})
        debug.quality_report.setdefault("render_sources", {})["recap60"] = str(video_path)
    if interval_dicts:
        logger.info("Detected %d suspected source transition intervals (recap60).", len(interval_dicts))
    goal_peaks: list[float] = []
    for e in events:
        if not isinstance(e, dict):
            continue
        if str(e.get("primary_family", "")) not in {"goal", "penalty_scored"}:
            continue
        try:
            goal_peaks.append(float(e.get("peak_time", 0.0)))
        except Exception:
            continue
    goal_peaks = [t for t in goal_peaks if t > 0]

    ffmpeg = require_tool("ffmpeg")
    duration_sec = ffprobe_duration_sec(video_path)
    use_audio = bool(has_audio_stream(video_path))

    def beat_speed(seg: RecapSegment) -> float:
        # Much slower recap pacing so moments read clearly.
        if seg.label in {"opening_atmosphere", "final_whistle"}:
            return 1.0
        if seg.label in {"goal_moment", "penalty_moment", "big_chance_or_drama", "first_danger_or_drama"}:
            return 1.08
        if "reaction" in str(seg.label):
            return 1.0
        if seg.label in {"early_pressure", "late_pressure"}:
            return 1.18
        return 1.30

    def estimate_content_out_sec(segs: list[RecapSegment]) -> float:
        # Estimate output duration after speed ramps (content only, no branding).
        total = 0.0
        for seg in segs:
            st = float(seg.start)
            en = float(seg.end)
            if en <= st:
                continue
            center = (st + en) / 2.0
            nearest_goal = None
            if goal_peaks:
                for t in goal_peaks:
                    dt = abs(float(t) - center)
                    if nearest_goal is None or dt < nearest_goal[0]:
                        nearest_goal = (dt, float(t))
            contains_goal_local = bool(nearest_goal is not None and nearest_goal[0] <= 18.0)
            if contains_goal_local:
                peak = _clamp(nearest_goal[1], st + 0.8, en - 0.8)
                impact_a = _clamp(peak - 0.7, st, en)
                impact_b = _clamp(peak + 0.4, st, en)
                pre = max(0.0, impact_a - st)
                impact = max(0.0, impact_b - impact_a)
                post = max(0.0, en - impact_b)
                total += pre / 1.15
                total += impact / 0.95
                total += post / 1.00
            else:
                sp = float(beat_speed(seg))
                sp = _clamp(sp, 0.65, 3.5)
                total += (en - st) / max(0.05, sp)
        return float(total)

    # IMPORTANT: planner budget is in source-time, but target is output-time.
    # With speed-ups, output becomes shorter, so increase source budget until estimated output meets target.
    raw_budget = float(content_budget) * 4.0
    raw_budget = min(raw_budget, max(10.0, float(duration_sec) * 0.95))
    segments: list[RecapSegment] = []
    for _ in range(8):
        segments = select_recap_segments_from_analysis(analysis_json_path, target_total_sec=float(raw_budget), mode=str(recap_mode or "full"))
        est = estimate_content_out_sec(segments)
        if est >= float(content_budget) * 0.98:
            break
        raw_budget = min(max(raw_budget * 1.28, raw_budget + 12.0), max(10.0, float(duration_sec) * 0.95))

    if debug:
        debug.quality_report["recap60_content_budget_sec"] = float(content_budget)
        debug.quality_report["recap60_source_budget_sec"] = float(raw_budget)
        debug.quality_report["recap60_estimated_content_out_sec"] = float(estimate_content_out_sec(segments))

    if not segments:
        raise RuntimeError("No recap segments selected.")

    inputs: list[Path] = [video_path]
    enable_deband, enable_dither = branding_fx_from_env()
    norm_cache = out_path.parent / "_branding_norm"
    if have_branding and branding and branding.intro:
        p, c = normalize_branding_asset(
                src_path=branding.intro,
                cache_dir=norm_cache,
                target_w=1920,
                target_h=1080,
                kind="intro",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)
    if have_branding and branding and branding.transitions:
        p, c = normalize_branding_asset(
                src_path=branding.transitions[0],
                cache_dir=norm_cache,
                target_w=1920,
                target_h=1080,
                kind="transition",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)
    if have_branding and branding and branding.outro:
        p, c = normalize_branding_asset(
                src_path=branding.outro,
                cache_dir=norm_cache,
                target_w=1920,
                target_h=1080,
                kind="outro",
                enable_deband=enable_deband,
                enable_dither=enable_dither,
        )
        inputs.append(p)
        if debug:
            debug.quality_report["branding_reencodes"] = int(debug.quality_report.get("branding_reencodes", 0)) + int(c)

    # Input indices:
    # 0 = match, 1=intro (optional), 2=transition (optional), 3=outro (optional)
    idx_intro = 1 if have_branding and branding and branding.intro else None
    idx_trans = 2 if have_branding and branding and branding.transitions else None
    idx_outro = (3 if idx_intro is not None and idx_trans is not None and branding and branding.outro else (2 if idx_intro is not None and idx_trans is None and branding and branding.outro else (2 if idx_intro is None and idx_trans is not None and branding and branding.outro else None)))

    vf = _vf_fit(1920, 1080)
    filters: list[str] = []
    final_vs: list[str] = []
    final_as: list[str] = []
    core_vs: list[str] = []
    core_as: list[str] = []

    def add_silent_audio(label: str, dur: float) -> None:
        filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{_fmt(dur)}[{label}]")

    # Intro
    if idx_intro is not None and intro_sec > 0:
        filters.append(f"[{idx_intro}:v]setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[v_intro]")
        if asset_has_audio(inputs[idx_intro]):
            filters.append(f"[{idx_intro}:a]asetpts=PTS-STARTPTS,aresample=48000[a_intro]")
        else:
            add_silent_audio("a_intro", intro_sec)
        final_vs.append("[v_intro]")
        final_as.append("[a_intro]")

    # Match beats with transitions between major story sections (max 4).
    # NOTE: recap60 planner labels are things like opening_context/early_pressure/goal_moment/reaction_shot/late_pressure/final_emotion.
    # Insert branded transitions only as eye breaks; do not add after every cut.
    max_recap_transitions = int(max(0, max_transitions))
    used_recap_transitions = 0
    last_transition_i: int | None = None

    def _pick_transition_boundaries(segs: list[RecapSegment]) -> set[int]:
        """
        Pick at most max_recap_transitions indices i where we insert a branded transition AFTER segs[i].
        We avoid back-to-back transitions and avoid inserting between goal->reaction or goal->goal.
        """
        if not segs or idx_trans is None or trans_sec <= 0 or max_recap_transitions <= 0:
            return set()
        candidates: list[int] = []
        for i in range(len(segs) - 1):
            cur = str(segs[i].label)
            nxt = str(segs[i + 1].label)
            if "reaction" in cur:
                continue
            if "reaction" in nxt:
                continue
            if cur in {"opening_context"}:
                continue
            # Never between goal->reaction or goal->goal/penalty (keeps momentum).
            if cur in {"goal_moment", "penalty_moment"} and nxt in {"reaction_shot", "goal_moment", "penalty_moment"}:
                continue
            if cur in {"early_pressure", "first_danger_or_drama", "big_chance_or_drama", "penalty_moment", "late_pressure"}:
                candidates.append(i)
            elif cur in {"goal_moment"} and nxt not in {"reaction_shot"}:
                candidates.append(i)
        if not candidates:
            return set()
        # Spread transitions across the match using segment midpoints.
        mids = [((segs[i].start + segs[i].end) / 2.0) for i in candidates]
        want = min(int(max_recap_transitions), max(1, len(candidates)))
        # Target quantiles (avoid clustering at the start).
        targets = [0.18, 0.42, 0.63, 0.80, 0.92][:want]
        tmin = float(min(mids))
        tmax = float(max(mids))
        span = max(1.0, (tmax - tmin))
        picked: list[int] = []
        for q in targets:
            tt = tmin + q * span
            # choose the closest unused candidate
            best = None
            for idx, i in enumerate(candidates):
                if i in picked:
                    continue
                d = abs(mids[idx] - tt)
                best = (d, i) if best is None or d < best[0] else best
            if best is not None:
                picked.append(best[1])
        # Enforce minimum spacing by index.
        picked = sorted(picked)
        spaced: list[int] = []
        for i in picked:
            if spaced and (i - spaced[-1]) < 2:
                continue
            spaced.append(i)
        return set(spaced[:want])

    transition_after_idx = _pick_transition_boundaries(segments)

    part_idx = 0
    for i, seg in enumerate(segments):
        st = _clamp(seg.start, 0.0, max(0.0, duration_sec - 0.2))
        en = _clamp(seg.end, 0.0, duration_sec)
        if en - st < 0.2:
            continue
        # Remove/avoid original source transitions before inserting branded transitions.
        orig_a, orig_b = st, en
        if not is_cleaned_source:
            # Extra boundary scan: catches long single-scene wipes/graphics not found via scene-cut heuristics.
            # Only scan small windows near the selected segment bounds to keep runtime acceptable.
            boundary_windows = [(max(0.0, st - 0.8), min(duration_sec, st + 1.2)), (max(0.0, en - 1.2), min(duration_sec, en + 0.8))]
            bscan = detect_source_transitions_boundary_scan(video_path=video_path, windows=boundary_windows)
            if bscan:
                interval_dicts.extend(bscan)
                suspected_transitions = _interval_dicts_to_tuples(interval_dicts)
                if debug:
                    for it in bscan:
                        debug.transition_intervals.append({**it, "applied_to": "recap60"})
        st, en = _trim_bounds_away_from_intervals(st, en, suspected_transitions, min_len_sec=0.8, pad_sec=0.25)
        if en - st < 0.2:
            continue
        kept_chunks, removed_inside = _split_around_intervals(st, en, suspected_transitions, max_remove_len_sec=3.5, min_chunk_sec=0.4) if not is_cleaned_source else ([(st, en)], [])
        if not kept_chunks:
            kept_chunks = [(st, en)]
        if debug and removed_inside:
            debug.removed_segments.append(
                {
                    "output_type": "recap60",
                    "clip_name": str(Path(out_path).name),
                    "original_start": float(orig_a),
                    "original_end": float(orig_b),
                    "trimmed_start": float(st),
                    "trimmed_end": float(en),
                    "removed_intervals": [{"start_time": a, "end_time": b} for a, b in removed_inside],
                    "reason": "split_around_source_transitions",
                }
            )
        if debug and (st != orig_a or en != orig_b):
            removed = []
            for a, b in suspected_transitions:
                if (orig_a < b) and (orig_b > a):
                    removed.append({"start_time": a, "end_time": b})
            debug.removed_segments.append(
                {
                    "output_type": "recap60",
                    "clip_name": str(Path(out_path).name),
                    "original_start": float(orig_a),
                    "original_end": float(orig_b),
                    "trimmed_start": float(st),
                    "trimmed_end": float(en),
                    "removed_intervals": removed,
                    "reason": "trim_recap_bounds_away_from_source_transitions",
                }
            )
            logger.info("Removed %d source transition intervals from a recap beat (recap60).", len(removed))
        center = (st + en) / 2.0
        nearest_goal = None
        if goal_peaks:
            for t in goal_peaks:
                dt = abs(float(t) - center)
                if nearest_goal is None or dt < nearest_goal[0]:
                    nearest_goal = (dt, float(t))

        def add_match_part(a: float, b: float, sp: float, vol: float = 1.0) -> tuple[str, str]:
            nonlocal part_idx
            sp = _clamp(float(sp), 0.65, 3.50)
            vlab = f"rv{part_idx}"
            alab = f"ra{part_idx}"
            filters.append(f"[0:v]trim=start={_fmt(a)}:end={_fmt(b)},setpts=(PTS-STARTPTS)/{sp:.4f},{vf},fps=25,setsar=1[{vlab}]")
            if use_audio:
                a_chain = f"atrim=start={_fmt(a)}:end={_fmt(b)},asetpts=PTS-STARTPTS,{_atempo_chain(sp)},aresample=48000"
                if vol != 1.0:
                    a_chain += f",volume={vol:.3f}"
                filters.append(f"[0:a]{a_chain}[{alab}]")
            else:
                add_silent_audio(alab, max(0.2, (b - a) / sp))
            part_idx += 1
            return f"[{vlab}]", f"[{alab}]"

        contains_goal = bool(nearest_goal is not None and nearest_goal[0] <= 18.0)
        contains_penalty = False
        if contains_goal:
            # best-effort: if any nearby goal peak came from penalty_scored, mark it
            try:
                for e in events:
                    if not isinstance(e, dict):
                        continue
                    if str(e.get("primary_family", "")) != "penalty_scored":
                        continue
                    pt = float(e.get("peak_time", 0.0) or 0.0)
                    if abs(pt - nearest_goal[1]) <= 6.0:
                        contains_penalty = True
                        break
            except Exception:
                contains_penalty = False

        # Build beat content from kept_chunks only (guarantees no source transition interval remains inside).
        if contains_goal:
            peak = _clamp(nearest_goal[1], st + 0.8, en - 0.8)
            impact_a = _clamp(peak - 0.7, st, en)
            impact_b = _clamp(peak + 0.4, st, en)
            parts: list[tuple[str, str]] = []
            for (a, b) in kept_chunks:
                # Split each chunk around impact window for speed ramp.
                if b <= a:
                    continue
                # pre
                pa, pb = a, min(b, impact_a)
                if pb - pa > 0.15:
                    parts.append(add_match_part(pa, pb, 1.15))
                # impact
                ia, ib = max(a, impact_a), min(b, impact_b)
                if ib - ia > 0.15:
                    parts.append(add_match_part(ia, ib, 0.95, 1.03))
                # post
                qa, qb = max(a, impact_b), b
                if qb - qa > 0.15:
                    parts.append(add_match_part(qa, qb, 1.00))
        else:
            sp = _clamp(beat_speed(seg), 0.75, 3.2)
            parts = [add_match_part(a, b, sp) for (a, b) in kept_chunks if (b - a) > 0.15]

        if parts:
            cin = "".join([f"{v}{a}" for v, a in parts])
            filters.append(cin + f"concat=n={len(parts)}:v=1:a=1[vb{i}][ab{i}]")
            core_vs.append(f"[vb{i}]")
            core_as.append(f"[ab{i}]")
        else:
            # fallback
            v, a = add_match_part(st, en, 1.2 if not contains_goal else 1.05)
            core_vs.append(v)
            core_as.append(a)

        if (
            idx_trans is not None
            and trans_sec > 0
            and used_recap_transitions < int(max_recap_transitions)
            and (i + 1) < len(segments)
            and i in transition_after_idx
        ):
            filters.append(f"[{idx_trans}:v]trim=end={_fmt(trans_sec)},setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[vt{i}]")
            if asset_has_audio(inputs[idx_trans]):
                filters.append(f"[{idx_trans}:a]atrim=end={_fmt(trans_sec)},asetpts=PTS-STARTPTS,aresample=48000[at{i}]")
            else:
                add_silent_audio(f"at{i}", trans_sec)
            core_vs.append(f"[vt{i}]")
            core_as.append(f"[at{i}]")
            used_recap_transitions += 1
            last_transition_i = i
            if debug and branding and branding.transitions:
                after_label = segments[i + 1].label if (i + 1) < len(segments) else ""
                debug.transition_usage.append(
                    {
                        "output_type": "recap60",
                        "recap_mode": str(recap_mode),
                        "transition_preset": str(branding_preset),
                        "transition_asset_used": str(branding.transitions[0]),
                        "insert_position": "between_sections",
                        "before_segment_label": str(seg.label),
                        "after_segment_label": str(after_label),
                        "duration": float(trans_sec),
                    }
                )

    outro_v = None
    outro_a = None
    # Outro
    if idx_outro is not None and outro_sec > 0:
        filters.append(f"[{idx_outro}:v]setpts=PTS-STARTPTS,{vf},fps=25,setsar=1[v_outro]")
        if asset_has_audio(inputs[idx_outro]):
            filters.append(f"[{idx_outro}:a]asetpts=PTS-STARTPTS,aresample=48000[a_outro]")
        else:
            add_silent_audio("a_outro", outro_sec)
        outro_v = "[v_outro]"
        outro_a = "[a_outro]"

    if not core_vs:
        raise RuntimeError("No recap core segments available after cleanup.")

    core_concat_inputs = "".join([f"{v}{a}" for v, a in zip(core_vs, core_as, strict=False)])
    filters.append(core_concat_inputs + f"concat=n={len(core_vs)}:v=1:a=1[vcore_pre][acore_pre]")
    filters.append(f"[vcore_pre]trim=end={_fmt(content_budget)},setpts=PTS-STARTPTS[vcore]")
    filters.append(f"[acore_pre]atrim=end={_fmt(content_budget)},asetpts=PTS-STARTPTS[acore]")
    final_vs.append("[vcore]")
    final_as.append("[acore]")
    if outro_v and outro_a:
        final_vs.append(outro_v)
        final_as.append(outro_a)

    final_concat_inputs = "".join([f"{v}{a}" for v, a in zip(final_vs, final_as, strict=False)])
    filters.append(final_concat_inputs + f"concat=n={len(final_vs)}:v=1:a=1[vout][aout]")
    filter_complex = ";".join(filters)

    cmd = [ffmpeg, "-y"]
    for p in inputs:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        q.video_codec,
        "-preset",
        q.preset,
        "-crf",
        str(int(q.crf)),
        "-pix_fmt",
        q.pix_fmt,
        "-color_primaries",
        q.color_primaries,
        "-color_trc",
        q.color_trc,
        "-colorspace",
        q.colorspace,
        "-maxrate",
        q.maxrate,
        "-bufsize",
        q.bufsize,
        "-c:a",
        q.audio_codec,
        "-b:a",
        q.audio_bitrate,
        "-movflags",
        q.movflags,
        str(out_path),
    ]
    logger.info("Using %s quality render: preset=%s crf=%s", "final" if q.crf <= 16 and q.preset == "medium" else "custom", q.preset, q.crf)
    logger.info("Scaling branding asset with lanczos; deband=%s dither=%s", enable_deband, enable_dither)
    logger.info("Render recap60 with branding: %s", " ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)
        # Hard rule: 60s output must not collapse (e.g., to ~30s) due to removal/speed-ups.
        try:
            out_dur = float(ffprobe_duration_sec(out_path))
        except Exception:
            out_dur = 0.0
        logger.info("Exported recap60 %s duration=%.2fs (target_total=%.2fs, content_budget=%.2fs, mode=%s)", str(Path(out_path).name), out_dur, float(target_total_sec), float(content_budget), str(recap_mode))
        if debug:
            debug.quality_report["recap60_final_duration_sec"] = float(out_dur)
        min_ok = max(1.0, float(target_total_sec) - 2.0)
        max_ok = float(target_total_sec) + 0.5
        if out_dur < min_ok:
            logger.warning("recap60 output still short after fill stage: %.1fs", out_dur)
            if debug:
                debug.quality_report.setdefault("warnings", []).append(
                    f"recap60 shorter than target after fill stage ({out_dur:.1f}s)"
                )
        if out_dur > max_ok:
            logger.warning("recap60 output slightly over target: %.1fs", out_dur)
            if debug:
                debug.quality_report.setdefault("warnings", []).append(
                    f"recap60 longer than target ({out_dur:.1f}s)"
                )
    if debug:
        for s in segments:
            center = (float(s.start) + float(s.end)) / 2.0
            contains_goal = False
            contains_penalty = False
            if goal_peaks:
                try:
                    nearest = min(goal_peaks, key=lambda x: abs(float(x) - float(center)))
                    if abs(float(nearest) - float(center)) <= 18.0:
                        contains_goal = True
                        for e in events:
                            if not isinstance(e, dict):
                                continue
                            if str(e.get("primary_family", "")) != "penalty_scored":
                                continue
                            pt = float(e.get("peak_time", 0.0) or 0.0)
                            if abs(pt - nearest) <= 6.0:
                                contains_penalty = True
                                break
                except Exception:
                    contains_goal = False
                    contains_penalty = False
            debug.scoring.append(
                {
                    "output_type": "recap60",
                    "recap_mode": str(recap_mode),
                    "clip_name": str(Path(out_path).name),
                    "start_time": float(s.start),
                    "end_time": float(s.end),
                    "label/type": str(s.label),
                    "score": float(getattr(s, "score", 0.0) or 0.0),
                    "reason_selected": "select_recap_segments_from_analysis",
                    "source_event_id": None,
                    "contains_goal": bool(contains_goal),
                    "contains_penalty": bool(contains_penalty),
                    "contains_reaction": "reaction" in str(s.label),
                    "contains_crowd_or_coach": "reaction" in str(s.label) or "atmosphere" in str(s.label),
                    "contains_source_transition_removed": False,
                    "t": center,
                }
            )
    return str(out_path)
