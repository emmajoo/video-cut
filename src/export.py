from __future__ import annotations

import logging
from pathlib import Path

from .config import AppConfig
from .event_classification import family_clip_config
from .models import CategoryRule, FootballEvent, HighlightEvent
from .utils.ffmpeg import export_clip, ffprobe_duration_sec
from .utils.io import ensure_dir

logger = logging.getLogger(__name__)


def compute_clip_bounds(
    event: FootballEvent | HighlightEvent,
    *,
    pre_roll_sec: float,
    post_roll_sec: float,
    target_clip_sec: float,
    video_duration_sec: float,
    default_target_clip_sec: float = 30.0,
) -> tuple[float, float]:
    target = float(target_clip_sec) if float(target_clip_sec) > 0 else float(default_target_clip_sec)
    pre = float(pre_roll_sec)
    post = float(post_roll_sec)

    # Default: center around event interval, but respect pre/post when possible.
    clip_start = max(0.0, event.start_sec - pre)
    clip_end = min(video_duration_sec, event.end_sec + post)

    # Enforce roughly target length by expanding or trimming.
    length = clip_end - clip_start
    if length < target:
        pad = target - length
        clip_start = max(0.0, clip_start - pad * 0.5)
        clip_end = min(video_duration_sec, clip_end + pad * 0.5)
    elif length > target:
        # Trim equally around center.
        center = (clip_start + clip_end) / 2.0
        clip_start = max(0.0, center - target / 2.0)
        clip_end = min(video_duration_sec, clip_start + target)
    return float(clip_start), float(clip_end)


def export_top_clips(
    video_path: str | Path,
    out_dir: str | Path,
    events_ranked: list[FootballEvent],
    rules_by_id: dict[str, CategoryRule],
    cfg: AppConfig,
    *,
    dry_run: bool,
) -> list[FootballEvent]:
    out_dir = Path(out_dir)
    clips_dir = ensure_dir(out_dir / "clips")
    duration = ffprobe_duration_sec(video_path)

    updated: list[FootballEvent] = []
    for e in events_ranked[: int(cfg.export.top_n)]:
        rule = rules_by_id.get(str(e.primary_family))
        clip_cfg = family_clip_config(cfg, str(e.primary_family))
        pre = float(rule.pre_roll_sec) if rule and float(rule.pre_roll_sec) > 0 else float(clip_cfg.pre_roll_sec)
        post = float(rule.post_roll_sec) if rule and float(rule.post_roll_sec) > 0 else float(clip_cfg.post_roll_sec)
        target = float(rule.target_clip_sec) if rule and float(rule.target_clip_sec) > 0 else float(clip_cfg.target_clip_sec)
        cs, ce = compute_clip_bounds(
            e,
            pre_roll_sec=pre,
            post_roll_sec=post,
            target_clip_sec=target,
            video_duration_sec=duration,
            default_target_clip_sec=float(cfg.export.default_clip_sec),
        )
        out_name = f"{e.rank:03d}_{e.primary_family}_{cs:.0f}-{ce:.0f}.mp4" if e.rank else f"{e.primary_family}_{cs:.0f}-{ce:.0f}.mp4"
        out_path = clips_dir / out_name
        if not dry_run and cfg.export.enabled:
            export_clip(
                video_path,
                out_path,
                cs,
                ce,
                video_codec=cfg.export.video_codec,
                audio_codec=cfg.export.audio_codec,
                crf=int(cfg.export.crf),
                preset=cfg.export.preset,
            )
        updated.append(FootballEvent(**{**e.__dict__, "clip_start_sec": cs, "clip_end_sec": ce}))  # type: ignore[arg-type]
    logger.info("Prepared clips=%d (dry_run=%s).", len(updated), dry_run)
    return updated


def export_clips_from_analysis_json(
    analysis_json_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    top_n: int | None = None,
    dry_run: bool = False,
) -> str:
    """
    Export clips based on a previously generated analysis.json (no re-analysis).
    Returns the clips directory.
    """
    import json

    analysis_json_path = Path(analysis_json_path)
    data = json.loads(analysis_json_path.read_text(encoding="utf-8"))

    video_path = Path(data["video_path"])
    config_d = data.get("config", {}) or {}
    export_d = (config_d.get("export") or {}) if isinstance(config_d, dict) else {}
    video_codec = str(export_d.get("video_codec", "libx264"))
    audio_codec = str(export_d.get("audio_codec", "aac"))
    crf = int(export_d.get("crf", 20))
    preset = str(export_d.get("preset", "veryfast"))
    enabled = bool(export_d.get("enabled", True))
    if top_n is None:
        top_n = int(export_d.get("top_n", 10))

    if out_dir is None:
        out_dir = analysis_json_path.parent
    out_dir = Path(out_dir)
    clips_dir = ensure_dir(out_dir / "clips")

    events = data.get("events", []) or []
    # Prefer ranked ordering if present.
    events_sorted = sorted(events, key=lambda e: (e.get("rank") is None, e.get("rank", 999999), -float(e.get("confidence", 0.0))))
    # Only export events marked exportable (new pipeline separates analysis candidates from export selection).
    events_sorted = [e for e in events_sorted if bool(e.get("exportable", True)) and str(e.get("status", "accepted")) in {"accepted", "uncertain"}]

    exported = 0
    for e in events_sorted:
        if exported >= int(top_n):
            break
        clip_start = float(e.get("clip_start_sec", e.get("start_sec", 0.0)))
        clip_end = float(e.get("clip_end_sec", e.get("end_sec", clip_start + 30.0)))
        category_id = str(e.get("primary_family", e.get("category_id", "event")))
        rank = e.get("rank")
        out_name = f"{int(rank):03d}_{category_id}_{clip_start:.0f}-{clip_end:.0f}.mp4" if rank else f"{category_id}_{clip_start:.0f}-{clip_end:.0f}.mp4"
        out_path = clips_dir / out_name
        if enabled and not dry_run:
            export_clip(
                video_path,
                out_path,
                clip_start,
                clip_end,
                video_codec=video_codec,
                audio_codec=audio_codec,
                crf=crf,
                preset=preset,
            )
        exported += 1

    logger.info("Exported clips=%d (dry_run=%s) to %s", exported, dry_run, clips_dir)
    return str(clips_dir)


def export_recap_montage(
    analysis_json_path: str | Path,
    *,
    out_path: str | Path,
    category_id: str,
    top_n: int = 9999,
    dry_run: bool = False,
) -> str:
    """
    Concatenate exported clips for a given category into a single recap video.
    Requires that clips have already been exported to the same output folder.
    """
    import json
    import subprocess

    analysis_json_path = Path(analysis_json_path)
    data = json.loads(analysis_json_path.read_text(encoding="utf-8"))
    out_dir = analysis_json_path.parent
    clips_dir = out_dir / "clips"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    events = data.get("events", []) or []
    # Back-compat: accept primary_family (new) or category_id (old).
    events = [e for e in events if str(e.get("primary_family", e.get("category_id", ""))) == category_id]
    events_sorted = sorted(events, key=lambda e: (e.get("rank") is None, e.get("rank", 999999)))
    events_sorted = events_sorted[: int(top_n)]

    clip_paths: list[Path] = []
    for e in events_sorted:
        rank = e.get("rank")
        clip_start = float(e.get("clip_start_sec", e.get("start_sec", 0.0)))
        clip_end = float(e.get("clip_end_sec", e.get("end_sec", clip_start + 30.0)))
        name = f"{int(rank):03d}_{category_id}_{clip_start:.0f}-{clip_end:.0f}.mp4" if rank else f"{category_id}_{clip_start:.0f}-{clip_end:.0f}.mp4"
        p = clips_dir / name
        if p.exists():
            clip_paths.append(p)

    if not clip_paths:
        raise FileNotFoundError(f"No clips found for category '{category_id}' in {clips_dir}")

    list_file = out_dir / f"concat_{category_id}.txt"
    lines = [f"file '{p.as_posix()}'" for p in clip_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    from .utils.ffmpeg import require_tool

    ffmpeg = require_tool("ffmpeg")
    cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_path)]
    logger.info("Export recap montage: %s", " ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)
    return str(out_path)
