from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import logging
import yaml

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ExportConfig:
    enabled: bool = True
    top_n: int = 10
    default_clip_sec: float = 30.0
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    crf: int = 20
    preset: str = "veryfast"


@dataclass(frozen=True)
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 16000
    spike_zscore_threshold: float = 1.5


@dataclass(frozen=True)
class TranscriptionConfig:
    enabled: bool = True
    backend: str = "whispercpp"  # whispercpp | whisper
    whispercpp_bin: str = "whisper-cli"
    whispercpp_model: str = "models/ggml-base.en.bin"
    language: str = "en"
    strict: bool = False
    whispercpp_no_gpu: bool = False


@dataclass(frozen=True)
class SceneDetectConfig:
    enabled: bool = True
    threshold: float = 27.0


@dataclass(frozen=True)
class OCRConfig:
    enabled: bool = True
    roi: list[int] = None  # type: ignore[assignment]
    sample_every_sec: float = 2.0
    score_change_lookback_sec: float = 90.0
    # Minimum OCR confidence (0-1) to treat scoreboard samples as reliable for score-change logic.
    min_scoreboard_confidence: float = 0.3
    # If OCR confidence is low/uncertain, allow transcript+replay evidence to classify goal-like events,
    # but mark them as uncertain.
    allow_low_confidence_scoreboard_fallback: bool = True
    # Export debug crops/preprocessing images for OCR ROI tuning.
    debug_export: bool = False
    debug_every_sec: float = 600.0
    debug_max_samples: int = 30
    psm: int = 7
    upscale: float = 2.0
    whitelist: str = "0123456789:-–. "
    tesseract_cmd: str | None = None


@dataclass(frozen=True)
class FeatureConfig:
    scene_cut_near_sec: float = 2.0
    replay_lookahead_sec: float = 20.0
    replay_short_scene_sec: float = 3.0
    replay_min_short_scenes: int = 3
    late_game_minute: int = 80
    frame_sample_every_sec: float = 2.0


@dataclass(frozen=True)
class EventnessWeights:
    audio_z: float = 8.0
    crowd_spike: float = 15.0
    commentator_spike: float = 12.0
    transcript_hit: float = 10.0
    replay_like: float = 6.0
    scoreboard_changed: float = 20.0
    scene_near: float = 3.0
    silence_to_spike: float = 10.0
    spike_to_replay: float = 8.0
    gasp_to_replay: float = 10.0


@dataclass(frozen=True)
class EventPeakDetectionConfig:
    resolution_sec: float = 0.5
    peak_threshold: float = 25.0
    min_peak_distance_sec: float = 3.0
    cluster_gap_sec: float = 6.0
    boundary_floor: float = 10.0
    boundary_sustain_sec: float = 2.0
    max_expand_pre_sec: float = 18.0
    max_expand_post_sec: float = 26.0
    weights: EventnessWeights = EventnessWeights()
    # Audio shape params (in z-score space)
    silence_z_threshold: float = -0.4
    gasp_min_z: float = 0.6
    gasp_max_z: float = 1.6
    shape_lookback_sec: float = 2.0
    shape_lookahead_sec: float = 3.0


@dataclass(frozen=True)
class FamilyClipConfig:
    pre_roll_sec: float = 8.0
    post_roll_sec: float = 18.0
    target_clip_sec: float = 30.0


@dataclass(frozen=True)
class ClassificationConfig:
    # Minimum primary-family confidence (0-1) for emitting an event.
    min_primary_confidence: float = 0.15
    # Candidate threshold (0-100) for "accepted" analysis rows (export uses `export_threshold`).
    candidate_threshold: float = 50.0
    # Export threshold (0-100) required for clip export.
    export_threshold: float = 60.0
    # If true, keep "review_candidate" events when no family passes thresholds (for debugging).
    allow_unknown_events: bool = True
    # Maximum number of candidate/rejected events to keep in report when debugging.
    max_debug_candidates: int = 200
    # Phrase matching window around peak (seconds). Larger improves recall but can increase false positives.
    phrase_match_window_sec: float = 10.0
    # Remove near-duplicate events by IoU overlap.
    dedup_iou: float = 0.75


@dataclass(frozen=True)
class ScoringWeights:
    transcript_hit: float = 12.0
    negative_hit: float = 20.0
    audio_cue: float = 12.0
    audio_z_per_unit: float = 4.0
    visual_cue: float = 8.0
    scene_change_bonus: float = 6.0
    scoreboard_change_bonus: float = 20.0
    replay_bonus: float = 10.0
    late_minute_bonus: float = 10.0


@dataclass(frozen=True)
class ScoringConfig:
    weights: ScoringWeights = ScoringWeights()
    # How to treat `scoreboard_change_required` when OCR is unreliable.
    # - strict: required means hard-gate (no scoreboard change => no candidate)
    # - soft: required becomes a strong bonus, not a gate
    # - auto: strict only if OCR finds enough parseable score samples, else soft
    scoreboard_required_mode: str = "auto"  # strict | soft | auto
    ocr_min_score_samples_for_strict: int = 6
    scoreboard_relax_threshold_delta: float = 15.0
    # Which score to compare against `rule.threshold`.
    # - normalized: compare unweighted 0-100 score
    # - weighted: compare after applying `rule.score_weight`
    threshold_basis: str = "normalized"  # normalized | weighted


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"


@dataclass(frozen=True)
class AppConfig:
    version: int = 1
    window_sec: float = 2.0
    merge_gap_sec: float = 6.0
    export: ExportConfig = ExportConfig()
    audio: AudioConfig = AudioConfig()
    transcription: TranscriptionConfig = TranscriptionConfig()
    scene_detection: SceneDetectConfig = SceneDetectConfig()
    ocr: OCRConfig = OCRConfig(roi=[0, 0, 600, 120])
    features: FeatureConfig = FeatureConfig()
    event_detection: EventPeakDetectionConfig = EventPeakDetectionConfig()
    classification: ClassificationConfig = ClassificationConfig()
    # Primary-family clip defaults (can be overridden in YAML under `family_clips:`)
    family_clips: dict[str, FamilyClipConfig] = field(default_factory=dict)
    scoring: ScoringConfig = ScoringConfig()
    logging: LoggingConfig = LoggingConfig()


def _as_dict(data: Any) -> dict[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping/dict.")
    return data


def _filter_kwargs(cls: type, raw: dict[str, Any], *, path: str) -> dict[str, Any]:
    """
    Drop unknown keys when instantiating dataclass config objects.
    This prevents runtime errors when users have extra fields in YAML (forward-compat).
    """
    allowed = {f.name for f in dataclass_fields(cls)}
    out: dict[str, Any] = {}
    unknown: list[str] = []
    for k, v in (raw or {}).items():
        if k in allowed:
            out[k] = v
        else:
            unknown.append(str(k))
    if unknown:
        logger.warning("Ignoring unknown config keys at %s: %s", path, ", ".join(sorted(unknown)))
    return out


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        return AppConfig()
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    d = _as_dict(raw)

    export = ExportConfig(**_filter_kwargs(ExportConfig, _as_dict(d.get("export")), path="export"))
    audio = AudioConfig(**_filter_kwargs(AudioConfig, _as_dict(d.get("audio")), path="audio"))
    transcription = TranscriptionConfig(**_filter_kwargs(TranscriptionConfig, _as_dict(d.get("transcription")), path="transcription"))
    scene_detection = SceneDetectConfig(**_filter_kwargs(SceneDetectConfig, _as_dict(d.get("scene_detection")), path="scene_detection"))
    ocr = OCRConfig(**_filter_kwargs(OCRConfig, _as_dict(d.get("ocr")), path="ocr"))
    features = FeatureConfig(**_filter_kwargs(FeatureConfig, _as_dict(d.get("features")), path="features"))
    event_detection_d = _as_dict(d.get("event_detection"))
    event_detection = EventPeakDetectionConfig(
        **{
            **_filter_kwargs(EventPeakDetectionConfig, event_detection_d, path="event_detection"),
            "weights": EventnessWeights(**_filter_kwargs(EventnessWeights, _as_dict(event_detection_d.get("weights")), path="event_detection.weights")),
        }
    )
    classification = ClassificationConfig(**_filter_kwargs(ClassificationConfig, _as_dict(d.get("classification")), path="classification"))
    family_clips_raw = _as_dict(d.get("family_clips"))
    family_clips: dict[str, FamilyClipConfig] = {}
    for k, v in family_clips_raw.items():
        if isinstance(v, dict):
            family_clips[str(k)] = FamilyClipConfig(**_filter_kwargs(FamilyClipConfig, _as_dict(v), path=f"family_clips.{k}"))
    scoring_d = _as_dict(d.get("scoring"))
    scoring = ScoringConfig(
        weights=ScoringWeights(**_filter_kwargs(ScoringWeights, _as_dict(scoring_d.get("weights")), path="scoring.weights")),
        scoreboard_required_mode=str(scoring_d.get("scoreboard_required_mode", "auto")),
        ocr_min_score_samples_for_strict=int(scoring_d.get("ocr_min_score_samples_for_strict", 6)),
        scoreboard_relax_threshold_delta=float(scoring_d.get("scoreboard_relax_threshold_delta", 15.0)),
        threshold_basis=str(scoring_d.get("threshold_basis", "normalized")),
    )
    logging_cfg = LoggingConfig(**_filter_kwargs(LoggingConfig, _as_dict(d.get("logging")), path="logging"))

    return AppConfig(
        version=int(d.get("version", 1)),
        window_sec=float(d.get("window_sec", 2.0)),
        merge_gap_sec=float(d.get("merge_gap_sec", 6.0)),
        export=export,
        audio=audio,
        transcription=transcription,
        scene_detection=scene_detection,
        ocr=ocr,
        features=features,
        event_detection=event_detection,
        classification=classification,
        family_clips=family_clips,
        scoring=scoring,
        logging=logging_cfg,
    )
