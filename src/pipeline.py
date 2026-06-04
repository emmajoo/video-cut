from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from .config import AppConfig
from .event_classification import build_football_event, dedup_events, rank_events
from .event_peak_detection import detect_event_candidates
from .export import export_top_clips
from .frame_features import ReplayHeuristicConfig
from .models import OCRSample, RunArtifacts
from .ocr import OCRConfigRuntime, export_ocr_debug_gallery, extract_ocr_samples
from .report import write_html_report
from .scene_detection import detect_scenes
from .scoring import taxonomy_debug_dump
from .transcription import load_transcript_json, transcribe_audio
from .utils.ffmpeg import extract_audio_wav, ffprobe_duration_sec, has_audio_stream
from .utils.io import ensure_dir, write_json, write_csv
from .utils.taxonomy import load_primary_families, load_secondary_tags
from .utils.windows import make_windows, nearest_ocr_sample

logger = logging.getLogger(__name__)


def _scoreboard_changed_at(t: float, samples: list[OCRSample], lookback_sec: float = 90.0) -> bool:
    if not samples:
        return False
    cur = nearest_ocr_sample(t, samples)
    if cur is None or cur.home_score is None or cur.away_score is None:
        return False
    prev_candidates = [
        s
        for s in samples
        if (t - lookback_sec) <= s.t < t and s.home_score is not None and s.away_score is not None
    ]
    if prev_candidates:
        prev = prev_candidates[-1]
        return (prev.home_score, prev.away_score) != (cur.home_score, cur.away_score)
    # Fallback: if sampling is sparse, compare against the most recent earlier parsed score.
    earlier = [s for s in samples if s.t < t and s.home_score is not None and s.away_score is not None]
    if not earlier:
        return False
    prev = earlier[-1]
    return (prev.home_score, prev.away_score) != (cur.home_score, cur.away_score)


def run_pipeline(
    *,
    video_path: str | Path,
    primary_taxonomy: str | Path,
    secondary_taxonomy: str | Path,
    cfg: AppConfig,
    out_dir: str | Path,
    dry_run: bool,
    top_n: int | None = None,
) -> RunArtifacts:
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    if top_n is not None:
        cfg = AppConfig(**{**cfg.__dict__, "export": cfg.export.__class__(**{**cfg.export.__dict__, "top_n": int(top_n)})})  # type: ignore[arg-type]

    duration = ffprobe_duration_sec(video_path)
    windows = make_windows(duration, cfg.window_sec)

    tmp_dir = ensure_dir(out_dir / "tmp")
    audio_wav = tmp_dir / "audio.wav"
    audio_present = True
    if audio_wav.exists() and audio_wav.stat().st_size > 1024:
        logger.info("Using cached audio wav: %s", audio_wav)
        try:
            audio_present = bool(has_audio_stream(video_path))
        except Exception:
            audio_present = True
    else:
        audio_present = bool(extract_audio_wav(video_path, audio_wav, sample_rate=int(cfg.audio.sample_rate)))
        if not audio_present:
            logger.warning("Input video appears to be video-only (no audio). Disabling transcription for this run.")

    transcript_json = out_dir / "transcript.json"
    try:
        if transcript_json.exists() and transcript_json.stat().st_size > 100:
            logger.info("Using cached transcript: %s", transcript_json)
            segments = load_transcript_json(transcript_json)
        else:
            segments = transcribe_audio(
                audio_wav,
                enabled=bool(cfg.transcription.enabled) and bool(audio_present) and bool(cfg.audio.enabled),
                backend=str(cfg.transcription.backend),
                language=str(cfg.transcription.language),
                whispercpp_bin=str(cfg.transcription.whispercpp_bin),
                whispercpp_model=str(cfg.transcription.whispercpp_model),
                out_json_path=transcript_json,
                whispercpp_no_gpu=bool(getattr(cfg.transcription, "whispercpp_no_gpu", False)),
            )
    except Exception as e:
        if bool(getattr(cfg.transcription, "strict", False)):
            raise
        logger.warning("Transcription failed (continuing without transcript): %s", e)
        segments = []
    segments = sorted(segments, key=lambda s: s.start)

    try:
        scenes = detect_scenes(video_path, enabled=bool(cfg.scene_detection.enabled), threshold=float(cfg.scene_detection.threshold))
    except Exception as e:
        logger.warning("Scene detection failed (continuing without scenes): %s", e)
        scenes = []

    primary_rules = load_primary_families(primary_taxonomy)
    secondary_rules = load_secondary_tags(secondary_taxonomy)
    primary_by_id = {r.category_id: r for r in primary_rules}

    ocr_samples: list[OCRSample] = []
    if cfg.ocr.enabled:
        times = [w.center for w in windows[:: max(1, int(round(cfg.ocr.sample_every_sec / cfg.window_sec)))]]
        try:
            ocr_samples = extract_ocr_samples(
                video_path,
                times,
                OCRConfigRuntime(
                    roi=tuple(int(x) for x in cfg.ocr.roi),
                    psm=int(cfg.ocr.psm),
                    upscale=float(getattr(cfg.ocr, "upscale", 2.0)),
                    whitelist=str(getattr(cfg.ocr, "whitelist", "")) or None,
                    tesseract_cmd=cfg.ocr.tesseract_cmd,
                ),
            )
        except Exception as e:
            logger.warning("OCR failed (continuing without OCR): %s", e)
            ocr_samples = []
    ocr_score_samples = sum(1 for s in ocr_samples if s.home_score is not None and s.away_score is not None)
    ocr_clock_samples = sum(1 for s in ocr_samples if s.match_minute is not None and s.match_second is not None)
    ocr_conf_samples = [float(s.confidence) for s in ocr_samples if s.confidence is not None]
    ocr_avg_conf = float(sum(ocr_conf_samples) / len(ocr_conf_samples)) if ocr_conf_samples else None
    ocr_conf_score = [float(s.confidence) for s in ocr_samples if s.confidence is not None and s.home_score is not None and s.away_score is not None]
    ocr_conf_clock = [float(s.confidence) for s in ocr_samples if s.confidence is not None and s.match_minute is not None and s.match_second is not None]
    ocr_avg_conf_score = float(sum(ocr_conf_score) / len(ocr_conf_score)) if ocr_conf_score else None
    ocr_avg_conf_clock = float(sum(ocr_conf_clock) / len(ocr_conf_clock)) if ocr_conf_clock else None

    # Optional OCR debug export to inspect ROI/preprocessing quality.
    if cfg.ocr.enabled and bool(getattr(cfg.ocr, "debug_export", False)):
        debug_every = float(getattr(cfg.ocr, "debug_every_sec", 600.0) or 600.0)
        debug_max = int(getattr(cfg.ocr, "debug_max_samples", 30) or 30)
        times_dbg: list[float] = []
        t = 60.0
        while t < float(duration) and len(times_dbg) < debug_max:
            times_dbg.append(float(t))
            t += debug_every
        try:
            export_ocr_debug_gallery(
                video_path,
                times_sec=times_dbg,
                cfg=OCRConfigRuntime(
                    roi=tuple(int(x) for x in cfg.ocr.roi),
                    psm=int(cfg.ocr.psm),
                    upscale=float(getattr(cfg.ocr, "upscale", 2.0)),
                    whitelist=str(getattr(cfg.ocr, "whitelist", "")) or None,
                    tesseract_cmd=cfg.ocr.tesseract_cmd,
                ),
                out_dir=str(out_dir / "ocr_debug"),
            )
            logger.info("OCR debug gallery: %s", str(out_dir / "ocr_debug" / "index.html"))
        except Exception as e:
            logger.warning("OCR debug export failed: %s", e)

    replay_cfg = ReplayHeuristicConfig(
        lookahead_sec=float(cfg.features.replay_lookahead_sec),
        short_scene_sec=float(cfg.features.replay_short_scene_sec),
        min_short_scenes=int(cfg.features.replay_min_short_scenes),
    )

    # Detect unique football events first (peaks -> clusters -> segmentation), then classify.
    lookback = max(float(cfg.ocr.score_change_lookback_sec), float(cfg.ocr.sample_every_sec) * 3.0)
    candidates, timeline = detect_event_candidates(
        duration_sec=float(duration),
        audio_wav_path=str(audio_wav),
        segments=segments,
        scenes=scenes,
        ocr_samples=ocr_samples,
        cfg=cfg.event_detection,
        audio_spike_z_threshold=float(cfg.audio.spike_zscore_threshold),
        scoreboard_lookback_sec=float(lookback),
        scene_cut_near_sec=float(cfg.features.scene_cut_near_sec),
        replay_cfg=replay_cfg,
    )

    classified: list = []
    for cand in candidates:
        ev = build_football_event(
            cand=cand,
            timeline=timeline,
            segments=segments,
            scenes=scenes,
            ocr_samples=ocr_samples,
            primary_rules=primary_rules,
            secondary_rules=secondary_rules,
            cfg=cfg,
        )
        if ev is not None:
            classified.append(ev)

    accepted = [e for e in classified if str(getattr(e, "status", "accepted")) in {"accepted", "uncertain"}]
    deduped = dedup_events(accepted, iou_threshold=float(cfg.classification.dedup_iou))
    ranked = rank_events(deduped)

    # Export clips only for exportable events. Keep analysis/report richer than export selection.
    exportable_ranked = [e for e in ranked if bool(getattr(e, "exportable", True))]
    exported = export_top_clips(video_path, out_dir, exportable_ranked, primary_by_id, cfg, dry_run=dry_run)

    # Merge clip bounds back into ranked list for reporting.
    by_id = {e.event_id: e for e in exported}
    ranked_with_clips = []
    for e in ranked:
        upd = by_id.get(e.event_id)
        if upd:
            ranked_with_clips.append(upd)
        else:
            ranked_with_clips.append(e)

    # Keep a limited number of non-accepted candidates for debugging in the report.
    max_dbg = int(getattr(cfg.classification, "max_debug_candidates", 200) or 200)
    others = [e for e in classified if str(getattr(e, "status", "accepted")) not in {"accepted", "uncertain"}]
    others.sort(key=lambda e: -float((e.debug.get("peak_eventness") or {}).get("score", 0.0)) if isinstance(e.debug, dict) else 0.0)  # type: ignore[union-attr]
    others = others[:max_dbg]
    updated = ranked_with_clips + others

    # Write artifacts
    analysis_json = out_dir / "analysis.json"
    events_csv = out_dir / "events.csv"
    clips_dir = str(out_dir / "clips")

    analysis = {
        "video_path": str(video_path),
        "duration_sec": duration,
        "config": json.loads(json.dumps(asdict(cfg))),
        "primary_families": taxonomy_debug_dump(primary_rules),
        "secondary_tags": taxonomy_debug_dump(secondary_rules),
        "transcript_segments": [asdict(s) for s in segments],
        "scenes": [asdict(s) for s in scenes],
        "ocr_summary": {
            "samples_total": len(ocr_samples),
            "clock_parsed": int(ocr_clock_samples),
            "score_parsed": int(ocr_score_samples),
            "avg_confidence": ocr_avg_conf,
            "avg_confidence_clock": ocr_avg_conf_clock,
            "avg_confidence_score": ocr_avg_conf_score,
        },
        "ocr_samples": [asdict(s) for s in ocr_samples],
        "eventness": {
            "resolution_sec": float(cfg.event_detection.resolution_sec),
            "samples": [{"t": s.t, "score": s.score} for s in timeline],
        },
        "event_candidates": [asdict(c) for c in candidates],
        "events": [asdict(e) for e in updated],
    }
    write_json(analysis_json, analysis)

    rows = []
    for e in updated:
        rows.append(
            {
                "event_id": e.event_id,
                "rank": e.rank,
                "status": getattr(e, "status", "accepted"),
                "exportable": str(bool(getattr(e, "exportable", True))).lower(),
                "rejection_reason": getattr(e, "rejection_reason", ""),
                "primary_family": e.primary_family,
                "secondary_tags": "|".join(e.secondary_tags),
                "family_score": f"{e.family_score:.3f}",
                "top_alternative_families": json.dumps(e.top_alternative_families, ensure_ascii=False),
                "tag_scores": json.dumps(e.tag_scores, ensure_ascii=False),
                "start_sec": f"{e.start_sec:.3f}",
                "end_sec": f"{e.end_sec:.3f}",
                "peak_time": f"{e.peak_time:.3f}",
                "confidence": f"{e.confidence:.4f}",
                "clip_start_sec": f"{e.clip_start_sec:.3f}",
                "clip_end_sec": f"{e.clip_end_sec:.3f}",
                "matched_keywords": "|".join(e.matched_keywords),
                "why_selected": e.why_selected,
                "scoreboard_changed_flag": "true" if e.scoreboard_changed_flag else "false",
                "score_home_before": "" if e.scoreboard_before[0] is None else str(e.scoreboard_before[0]),
                "score_away_before": "" if e.scoreboard_before[1] is None else str(e.scoreboard_before[1]),
                "score_home_after": "" if e.scoreboard_after[0] is None else str(e.scoreboard_after[0]),
                "score_away_after": "" if e.scoreboard_after[1] is None else str(e.scoreboard_after[1]),
                "penalty_context_flag": str(bool((e.debug.get("primary_decision") or {}).get("penalty_context_flag", False))).lower() if isinstance(e.debug, dict) else "false",
                "matched_goal_phrases": "|".join((e.debug.get("primary_decision") or {}).get("matched_goal_phrases", [])) if isinstance(e.debug, dict) else "",
                "matched_save_phrases": "|".join((e.debug.get("primary_decision") or {}).get("matched_save_phrases", [])) if isinstance(e.debug, dict) else "",
                "matched_miss_phrases": "|".join((e.debug.get("primary_decision") or {}).get("matched_miss_phrases", [])) if isinstance(e.debug, dict) else "",
                "matched_penalty_phrases": "|".join((e.debug.get("primary_decision") or {}).get("matched_penalty_phrases", [])) if isinstance(e.debug, dict) else "",
            }
        )
    write_csv(
        events_csv,
        rows,
        fieldnames=[
            "event_id",
            "rank",
            "status",
            "exportable",
            "rejection_reason",
            "primary_family",
            "secondary_tags",
            "family_score",
            "top_alternative_families",
            "tag_scores",
            "start_sec",
            "end_sec",
            "peak_time",
            "confidence",
            "clip_start_sec",
            "clip_end_sec",
            "matched_keywords",
            "why_selected",
            "scoreboard_changed_flag",
            "score_home_before",
            "score_away_before",
            "score_home_after",
            "score_away_after",
            "penalty_context_flag",
            "matched_goal_phrases",
            "matched_save_phrases",
            "matched_miss_phrases",
            "matched_penalty_phrases",
        ],
    )

    timeline_png = None
    try:
        timeline_png = _maybe_write_timeline_png(out_dir, updated, duration)
    except Exception:
        timeline_png = None

    try:
        write_html_report(out_dir, events=updated, summary={"ocr_summary": analysis.get("ocr_summary")})
    except Exception as e:
        logger.warning("Failed to write report.html: %s", e)

    return RunArtifacts(
        out_dir=str(out_dir),
        analysis_json=str(analysis_json),
        events_csv=str(events_csv),
        clips_dir=str(clips_dir),
        timeline_png=timeline_png,
    )


def _maybe_write_timeline_png(out_dir: Path, events: list, duration_sec: float) -> str | None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None

    if not events:
        return None

    xs = [e.start_sec for e in events]
    ys = [float(getattr(e, "confidence", 0.0)) for e in events]
    labels = [str(getattr(e, "primary_family", "")) for e in events]

    plt.figure(figsize=(12, 3))
    plt.scatter(xs, ys, s=30)
    for x, y, lab in zip(xs, ys, labels, strict=False):
        plt.text(x, y, lab, fontsize=7, rotation=30, ha="left", va="bottom")
    plt.xlim(0, max(duration_sec, 1.0))
    plt.xlabel("time (sec)")
    plt.ylabel("confidence")
    plt.tight_layout()

    path = out_dir / "timeline.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)
