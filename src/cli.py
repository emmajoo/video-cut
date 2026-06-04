from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import load_config
from .export import export_clips_from_analysis_json
from .pipeline import run_pipeline
from .ocr import OCRConfigRuntime, export_ocr_debug_gallery, save_roi_previews, suggest_roi
from .recap60 import generate_60s_match_recap_from_full_match
from .utils.logging import setup_logging


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="football-highlights", description="Football highlight detection + clip export (MVP).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(r: argparse.ArgumentParser) -> None:
        r.add_argument("--video", required=True, help="Path to full match video file.")
        r.add_argument(
            "--primary-taxonomy",
            default="taxonomy/primary_families.csv",
            help="Path to primary family taxonomy CSV/Excel (default: taxonomy/primary_families.csv).",
        )
        r.add_argument(
            "--secondary-taxonomy",
            default="taxonomy/secondary_tags.csv",
            help="Path to secondary tags taxonomy CSV/Excel (default: taxonomy/secondary_tags.csv).",
        )
        # Back-compat (old single taxonomy file). If provided, it overrides --secondary-taxonomy.
        r.add_argument("--taxonomy", required=False, default=None, help="(Deprecated) Old single taxonomy CSV/Excel; treated as secondary tags.")
        r.add_argument("--config", required=False, default=None, help="Path to YAML config (optional).")
        r.add_argument("--out", required=True, help="Output directory for artifacts.")
        r.add_argument("--top-n", type=int, default=None, help="Override top N clips to export.")
        r.add_argument(
            "--profile",
            choices=["accurate", "balanced", "fast"],
            default="accurate",
            help="Speed/quality preset. fast skips transcription/OCR/scene detection.",
        )
        r.add_argument("--log-level", default=None, help="Override logging level (INFO/DEBUG).")

    analyze = sub.add_parser("analyze", help="Run analysis and write JSON/CSV without exporting clips.")
    add_common(analyze)

    run = sub.add_parser("run", help="Run full pipeline end-to-end (analysis + export).")
    add_common(run)

    run_recap = sub.add_parser(
        "run-recap60",
        help="Run highlights (analysis + export) and also generate a 60-second match recap from the original full match video.",
    )
    add_common(run_recap)
    run_recap.add_argument(
        "--recap-out",
        required=False,
        default=None,
        help="Output .mp4 path for the 60s recap (default: <out>/recap60.mp4).",
    )
    run_recap.add_argument("--recap-duration", type=float, default=60.0, help="Target recap duration in seconds (default: 60).")
    run_recap.add_argument("--dry-run", action="store_true", help="Do not run ffmpeg; only write analysis + print planned work.")

    export = sub.add_parser("export", help="Export clips from an existing analysis.json (no re-analysis).")
    export.add_argument("--analysis", required=True, help="Path to analysis.json produced by analyze/run.")
    export.add_argument("--out", required=False, default=None, help="Output directory for clips (defaults to analysis folder).")
    export.add_argument("--top-n", type=int, default=None, help="Override top N clips to export.")
    export.add_argument("--dry-run", action="store_true", help="Do not run ffmpeg, just report.")
    export.add_argument("--log-level", default="INFO", help="Logging level (INFO/DEBUG).")

    roi = sub.add_parser("roi-preview", help="Save cropped scoreboard ROI images to help tune OCR.")
    roi.add_argument("--video", required=True, help="Path to full match video file.")
    roi.add_argument("--config", required=False, default=None, help="Path to YAML config (optional).")
    roi.add_argument("--out", required=True, help="Output directory for ROI preview PNGs.")
    roi.add_argument("--times", default="60,600,3600", help="Comma-separated seconds to sample (default: 60,600,3600).")
    roi.add_argument("--no-ocr", action="store_true", help="Only save images, do not run Tesseract.")
    roi.add_argument("--log-level", default="INFO", help="Logging level (INFO/DEBUG).")

    roi_auto = sub.add_parser("roi-auto", help="Try common ROI candidates and suggest the best one for OCR.")
    roi_auto.add_argument("--video", required=True, help="Path to full match video file.")
    roi_auto.add_argument("--config", required=False, default=None, help="Path to YAML config (optional).")
    roi_auto.add_argument("--times", default="60,600,1200,3000,5000", help="Comma-separated seconds to test.")
    roi_auto.add_argument("--log-level", default="INFO", help="Logging level (INFO/DEBUG).")

    ocr_dbg = sub.add_parser("ocr-debug", help="Export OCR crops + preprocessing stages to inspect ROI/OCR quality.")
    ocr_dbg.add_argument("--video", required=True, help="Path to full match video file.")
    ocr_dbg.add_argument("--config", required=False, default=None, help="Path to YAML config (optional).")
    ocr_dbg.add_argument("--out", required=True, help="Output directory for OCR debug gallery.")
    ocr_dbg.add_argument("--times", default="", help="Comma-separated seconds to sample. If empty, uses --every/--count.")
    ocr_dbg.add_argument("--every", type=float, default=600.0, help="Sample interval in seconds (default: 600).")
    ocr_dbg.add_argument("--count", type=int, default=30, help="Maximum samples (default: 30).")
    ocr_dbg.add_argument("--log-level", default="INFO", help="Logging level (INFO/DEBUG).")

    recap = sub.add_parser("recap60", help="Generate a 60-second match recap from the original full match video (not from clips).")
    recap.add_argument("--analysis", required=True, help="Path to analysis.json produced by analyze/run.")
    recap.add_argument("--out", required=True, help="Output .mp4 path for the 60s recap.")
    recap.add_argument("--config", required=False, default=None, help="Path to YAML config (optional).")
    recap.add_argument("--duration", type=float, default=60.0, help="Target recap duration in seconds (default: 60).")
    recap.add_argument("--dry-run", action="store_true", help="Do not run ffmpeg, just print selected segments.")
    recap.add_argument("--log-level", default="INFO", help="Logging level (INFO/DEBUG).")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.cmd in {"run", "analyze", "run-recap60"}:
        cfg = load_config(args.config)
        # Apply speed/quality profile overrides.
        if args.profile != "accurate":
            from .config import (
                AppConfig,
                ClassificationConfig,
                FeatureConfig,
                EventPeakDetectionConfig,
                EventnessWeights,
                OCRConfig,
                SceneDetectConfig,
                ScoringConfig,
                ScoringWeights,
                TranscriptionConfig,
            )

            if args.profile == "balanced":
                from dataclasses import replace
                cfg = AppConfig(
                    **{
                        **cfg.__dict__,
                        "window_sec": 4.0,
                        "scene_detection": SceneDetectConfig(enabled=True, threshold=cfg.scene_detection.threshold),
                        "ocr": replace(cfg.ocr, sample_every_sec=10.0),
                        "features": FeatureConfig(**{**cfg.features.__dict__, "frame_sample_every_sec": 4.0}),
                        "event_detection": EventPeakDetectionConfig(
                            **{
                                **cfg.event_detection.__dict__,
                                "resolution_sec": 0.75,
                                "peak_threshold": float(cfg.event_detection.peak_threshold),
                                "weights": cfg.event_detection.weights,
                            }
                        ),
                    }
                )
            elif args.profile == "fast":
                # Fast mode focuses on cheap signals: audio spikes + scene transitions + sparse OCR.
                # Transcription is the slowest step, so it's disabled here.
                from dataclasses import replace
                cfg = AppConfig(
                    **{
                        **cfg.__dict__,
                        "window_sec": 6.0,
                        "scene_detection": SceneDetectConfig(enabled=True, threshold=cfg.scene_detection.threshold),
                        "ocr": replace(cfg.ocr, sample_every_sec=15.0),
                        "transcription": TranscriptionConfig(
                            enabled=False,
                            backend=cfg.transcription.backend,
                            whispercpp_bin=cfg.transcription.whispercpp_bin,
                            whispercpp_model=cfg.transcription.whispercpp_model,
                            language=cfg.transcription.language,
                            strict=cfg.transcription.strict,
                            whispercpp_no_gpu=cfg.transcription.whispercpp_no_gpu,
                        ),
                        "classification": ClassificationConfig(**{**cfg.classification.__dict__, "candidate_threshold": 40.0, "export_threshold": 45.0}),
                        "features": FeatureConfig(**{**cfg.features.__dict__, "frame_sample_every_sec": 6.0}),
                        "event_detection": EventPeakDetectionConfig(
                            **{
                                **cfg.event_detection.__dict__,
                                "resolution_sec": 1.0,
                                "peak_threshold": float(cfg.event_detection.peak_threshold),
                                "weights": EventnessWeights(**{**cfg.event_detection.weights.__dict__, "transcript_hit": 0.0}),
                            }
                        ),
                        # Boost weights since transcript hits are unavailable.
                        "scoring": ScoringConfig(
                            weights=ScoringWeights(
                                transcript_hit=cfg.scoring.weights.transcript_hit,
                                negative_hit=cfg.scoring.weights.negative_hit,
                                audio_cue=24.0,
                                audio_z_per_unit=7.0,
                                visual_cue=12.0,
                                scoreboard_change_bonus=30.0,
                                replay_bonus=15.0,
                                late_minute_bonus=12.0,
                            )
                        ),
                    }
                )
        level = args.log_level or cfg.logging.level
        setup_logging(level)
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

        dry_run = bool(args.cmd == "analyze") or bool(getattr(args, "dry_run", False))
        artifacts = run_pipeline(
            video_path=Path(args.video),
            primary_taxonomy=Path(args.primary_taxonomy),
            secondary_taxonomy=Path(args.taxonomy) if args.taxonomy else Path(args.secondary_taxonomy),
            cfg=cfg,
            out_dir=Path(args.out),
            dry_run=dry_run,
            top_n=args.top_n,
        )
        logging.getLogger(__name__).info("Done. events=%s clips_dir=%s", artifacts.events_csv, artifacts.clips_dir)

        if args.cmd == "run-recap60":
            recap_out = Path(args.recap_out) if args.recap_out else (Path(artifacts.out_dir) / "recap60.mp4")
            generate_60s_match_recap_from_full_match(
                video_path=Path(args.video),
                analysis_json_path=Path(artifacts.analysis_json),
                out_path=recap_out,
                cfg=cfg,
                target_total_sec=float(args.recap_duration),
                dry_run=dry_run,
            )
            logging.getLogger(__name__).info("Done. recap=%s", recap_out)
        return

    if args.cmd == "export":
        setup_logging(args.log_level)
        clips_dir = export_clips_from_analysis_json(
            Path(args.analysis),
            out_dir=Path(args.out) if args.out else None,
            top_n=args.top_n,
            dry_run=bool(args.dry_run),
        )
        logging.getLogger(__name__).info("Done. clips_dir=%s", clips_dir)
        return

    if args.cmd == "recap60":
        setup_logging(args.log_level)
        cfg = load_config(args.config)
        analysis_path = Path(args.analysis)
        import json

        data = json.loads(analysis_path.read_text(encoding="utf-8"))
        video_path = Path(str(data.get("video_path", "")))
        if not video_path.exists():
            raise FileNotFoundError(f"video_path not found from analysis.json: {video_path}")
        generate_60s_match_recap_from_full_match(
            video_path=video_path,
            analysis_json_path=analysis_path,
            out_path=Path(args.out),
            cfg=cfg,
            target_total_sec=float(args.duration),
            dry_run=bool(args.dry_run),
        )
        logging.getLogger(__name__).info("Done. recap=%s", args.out)
        return

    if args.cmd == "roi-preview":
        setup_logging(args.log_level)
        cfg = load_config(args.config)
        times = []
        for part in str(args.times).split(","):
            part = part.strip()
            if not part:
                continue
            times.append(float(part))
        results = save_roi_previews(
            args.video,
            times_sec=times,
            cfg=OCRConfigRuntime(
                roi=tuple(int(x) for x in cfg.ocr.roi),
                psm=int(cfg.ocr.psm),
                upscale=float(getattr(cfg.ocr, "upscale", 2.0)),
                whitelist=str(getattr(cfg.ocr, "whitelist", "")) or None,
                tesseract_cmd=cfg.ocr.tesseract_cmd,
            ),
            out_dir=args.out,
            run_ocr=not bool(args.no_ocr),
        )
        for r in results:
            logging.getLogger(__name__).info("t=%.0fs path=%s ocr=%s", r["t"], r["path"], r.get("ocr_text", ""))
        return

    if args.cmd == "roi-auto":
        setup_logging(args.log_level)
        cfg = load_config(args.config)
        times = []
        for part in str(args.times).split(","):
            part = part.strip()
            if not part:
                continue
            times.append(float(part))

        # Common candidates for 1920x1080 and 1280x720 broadcasts.
        candidates = [
            (0, 0, 900, 200),
            (0, 0, 780, 160),
            (0, 0, 600, 120),
            (0, 0, 520, 160),
            (0, 0, 500, 140),
            (1100, 0, 820, 200),  # top-right
            (1140, 0, 780, 160),
        ]
        best = suggest_roi(
            args.video,
            times_sec=times,
            candidates=candidates,
            psm=int(cfg.ocr.psm),
            upscale=float(getattr(cfg.ocr, "upscale", 2.0)),
            whitelist=str(getattr(cfg.ocr, "whitelist", "")) or None,
            tesseract_cmd=cfg.ocr.tesseract_cmd,
        )
        logging.getLogger(__name__).info("Suggested roi=%s clock_hits=%s score_hits=%s avg_conf=%.2f", best["roi"], best["clock_hits"], best["score_hits"], best["avg_conf"])
        return

    if args.cmd == "ocr-debug":
        setup_logging(args.log_level)
        cfg = load_config(args.config)
        times: list[float] = []
        if str(args.times).strip():
            for part in str(args.times).split(","):
                part = part.strip()
                if not part:
                    continue
                times.append(float(part))
        else:
            # Spread samples through the match; caller can also pass explicit times.
            # We avoid ffprobe here to keep this command lightweight; assume user knows rough length.
            # If you want more control, pass `--times`.
            t = float(args.every)
            for i in range(int(args.count)):
                times.append(t * float(i + 1))

        meta = export_ocr_debug_gallery(
            args.video,
            times_sec=times,
            cfg=OCRConfigRuntime(
                roi=tuple(int(x) for x in cfg.ocr.roi),
                psm=int(cfg.ocr.psm),
                upscale=float(getattr(cfg.ocr, "upscale", 2.0)),
                whitelist=str(getattr(cfg.ocr, "whitelist", "")) or None,
                tesseract_cmd=cfg.ocr.tesseract_cmd,
            ),
            out_dir=args.out,
        )
        logging.getLogger(__name__).info("Wrote OCR debug gallery: %s (items=%d)", str(args.out), len(meta.get("items") or []))
        return


if __name__ == "__main__":
    main()
