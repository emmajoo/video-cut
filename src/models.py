from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Scene:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class OCRSample:
    t: float
    raw_text: str
    match_minute: int | None = None
    match_second: int | None = None
    home_score: int | None = None
    away_score: int | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class Window:
    start: float
    end: float

    @property
    def center(self) -> float:
        return (self.start + self.end) / 2.0


@dataclass(frozen=True)
class CategoryRule:
    category_id: str
    category_name: str
    transcript_keywords: list[str] = field(default_factory=list)
    negative_keywords: list[str] = field(default_factory=list)
    audio_cues: list[str] = field(default_factory=list)
    visual_cues: list[str] = field(default_factory=list)
    scoreboard_change_required: bool = False
    scoreboard_change_bonus: float | None = None
    replay_bonus: bool = False
    replay_bonus_points: float | None = None
    late_minute_bonus: bool = False
    late_minute_bonus_points: float | None = None
    min_match_minute: int | None = None
    max_match_minute: int | None = None
    score_weight: float = 100.0  # 0-100; applied as score *= (score_weight/100)
    threshold: float = 60.0  # 0-100
    pre_roll_sec: float = 10.0
    post_roll_sec: float = 20.0
    target_clip_sec: float = 30.0
    enabled: bool = True


@dataclass(frozen=True)
class WindowFeatures:
    window: Window
    transcript_text: str = ""
    transcript_keyword_hits: dict[str, int] = field(default_factory=dict)
    transcript_negative_hits: dict[str, int] = field(default_factory=dict)
    audio_loudness_zscore: float | None = None
    crowd_spike_flag: bool = False
    commentator_spike_flag: bool = False
    scene_change_nearby: bool = False
    replay_like_flag: bool = False
    scoreboard_changed_flag: bool = False
    current_match_minute: int | None = None
    late_game_flag: bool = False
    ocr_confidence: float | None = None
    visual_tag_hits: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WindowScore:
    window: Window
    category_id: str
    score: float
    normalized: float  # 0-100
    matched_keywords: list[str]
    why: list[str]


@dataclass(frozen=True)
class HighlightEvent:
    event_id: str
    category_id: str
    category_name: str
    start_sec: float
    end_sec: float
    peak_score: float
    normalized: float
    matched_keywords: list[str]
    why_selected: str
    clip_start_sec: float
    clip_end_sec: float
    rank: int | None = None


PrimaryFamily = Literal[
    "goal",
    "missed_goal",
    "penalty_awarded",
    "penalty_scored",
    "penalty_missed",
    "penalty_saved",
    "red_card",
    "yellow_card",
    "fighting_scene",
    "big_save",
    "review_candidate",
]


@dataclass(frozen=True)
class AudioSummary:
    max_z: float | None = None
    mean_z: float | None = None
    spike_count: int = 0


@dataclass(frozen=True)
class FootballEvent:
    """
    Unique event detected from footage (segmentation first, classification second).
    """

    event_id: str
    peak_time: float
    start_sec: float
    end_sec: float
    primary_family: PrimaryFamily
    status: str = "accepted"  # accepted | rejected | uncertain | review_candidate
    exportable: bool = True
    rejection_reason: str = ""
    secondary_tags: list[str] = field(default_factory=list)
    family_score: float = 0.0  # 0-100 (normalized basis)
    top_alternative_families: list[dict[str, float]] = field(default_factory=list)  # [{"family": str, "score": float}]
    tag_scores: list[dict[str, float]] = field(default_factory=list)  # [{"tag": str, "score": float}]
    confidence: float = 0.0  # 0-1
    why_selected: str = ""
    matched_keywords: list[str] = field(default_factory=list)
    transcript_hits: dict[str, int] = field(default_factory=dict)
    audio_summary: AudioSummary = AudioSummary()
    scoreboard_before: tuple[int | None, int | None] = (None, None)
    scoreboard_after: tuple[int | None, int | None] = (None, None)
    scoreboard_changed_flag: bool = False
    replay_flag: bool = False
    scene_density: float | None = None  # cuts per second
    visual_tag_hits: dict[str, int] = field(default_factory=dict)
    debug: dict[str, Any] = field(default_factory=dict)
    rank: int | None = None
    clip_start_sec: float = 0.0
    clip_end_sec: float = 0.0


ExportMode = Literal["dry_run", "export"]


@dataclass(frozen=True)
class RunArtifacts:
    out_dir: str
    analysis_json: str
    events_csv: str
    clips_dir: str
    timeline_png: str | None


JsonDict = dict[str, Any]
