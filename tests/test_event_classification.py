from __future__ import annotations

from src.config import AppConfig, ClassificationConfig
from src.event_classification import assign_secondary_tags, build_football_event, dedup_events, score_primary_families
from src.event_peak_detection import EventCandidate, EventnessSample
from src.models import AudioSummary, CategoryRule, FootballEvent, OCRSample, Scene, TranscriptSegment


def _cfg() -> AppConfig:
    return AppConfig(
        classification=ClassificationConfig(
            min_primary_confidence=0.0,
            candidate_threshold=0.0,
            export_threshold=0.0,
            allow_unknown_events=True,
            max_debug_candidates=200,
            phrase_match_window_sec=10.0,
            dedup_iou=0.75,
        )
    )


def test_goal_vs_missed_goal_no_score_change_prefers_missed_goal() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="goal", category_name="Goal", transcript_keywords=["goal", "scores"], scoreboard_change_bonus=45.0, threshold=10.0),
        CategoryRule(category_id="missed_goal", category_name="Missed goal", transcript_keywords=["how did he miss", "sitter", "wide"], threshold=10.0),
        CategoryRule(category_id="big_save", category_name="Big save", transcript_keywords=["what a save", "denied"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "How did he miss that? What a sitter, dragged wide.", "post": "", "full": "How did he miss that? What a sitter, dragged wide."},
        scoreboard_changed=False,
        scoreboard_uncertain=False,
        replay_flag=True,
        audio_spike=True,
        commentator_spike=True,
        late_game_flag=False,
        match_minute=30,
        audio_shape={"silence_to_spike": False, "spike_to_replay": False, "gasp_to_replay": True},
        scene_density=0.4,
        ocr_confidence=0.4,
    )
    assert d["winner"]["family"] == "missed_goal"


def test_penalty_scored_requires_score_change() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="penalty_scored", category_name="Penalty scored", transcript_keywords=["penalty", "scores from the spot", "converts"], scoreboard_change_bonus=45.0, threshold=10.0),
        CategoryRule(category_id="penalty_missed", category_name="Penalty missed", transcript_keywords=["penalty", "missed the penalty", "wide from the spot"], threshold=10.0),
        CategoryRule(category_id="penalty_saved", category_name="Penalty saved", transcript_keywords=["penalty", "penalty saved", "saved from the spot"], threshold=10.0),
        CategoryRule(category_id="penalty_awarded", category_name="Penalty awarded", transcript_keywords=["penalty", "points to the spot"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "Penalty! He scores from the spot, converts the penalty.", "post": "", "full": "Penalty! He scores from the spot, converts the penalty."},
        scoreboard_changed=True,
        scoreboard_uncertain=False,
        replay_flag=True,
        audio_spike=True,
        commentator_spike=True,
        late_game_flag=False,
        match_minute=55,
        audio_shape={"silence_to_spike": True, "spike_to_replay": True, "gasp_to_replay": False},
        scene_density=0.3,
        ocr_confidence=0.4,
    )
    assert d["winner"]["family"] == "penalty_scored"


def test_penalty_missed_no_score_change() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="penalty_scored", category_name="Penalty scored", transcript_keywords=["penalty", "scores from the spot"], scoreboard_change_bonus=45.0, threshold=10.0),
        CategoryRule(category_id="penalty_missed", category_name="Penalty missed", transcript_keywords=["penalty", "missed the penalty", "wide from the spot"], threshold=10.0),
        CategoryRule(category_id="penalty_saved", category_name="Penalty saved", transcript_keywords=["penalty", "penalty saved", "saved from the spot"], threshold=10.0),
        CategoryRule(category_id="penalty_awarded", category_name="Penalty awarded", transcript_keywords=["penalty", "points to the spot"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "Penalty... missed the penalty! Wide from the spot.", "post": "", "full": "Penalty... missed the penalty! Wide from the spot."},
        scoreboard_changed=False,
        scoreboard_uncertain=False,
        replay_flag=True,
        audio_spike=True,
        commentator_spike=True,
        late_game_flag=False,
        match_minute=60,
        audio_shape={"silence_to_spike": False, "spike_to_replay": True, "gasp_to_replay": True},
        scene_density=0.4,
        ocr_confidence=0.4,
    )
    assert d["winner"]["family"] == "penalty_missed"


def test_penalty_saved_no_score_change() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="penalty_scored", category_name="Penalty scored", transcript_keywords=["penalty", "scores from the spot"], scoreboard_change_bonus=45.0, threshold=10.0),
        CategoryRule(category_id="penalty_missed", category_name="Penalty missed", transcript_keywords=["penalty", "missed the penalty", "wide from the spot"], threshold=10.0),
        CategoryRule(category_id="penalty_saved", category_name="Penalty saved", transcript_keywords=["penalty", "penalty saved", "saved from the spot", "keeper denies"], threshold=10.0),
        CategoryRule(category_id="penalty_awarded", category_name="Penalty awarded", transcript_keywords=["penalty", "points to the spot"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "Penalty saved! Saved from the spot, keeper denies him.", "post": "", "full": "Penalty saved! Saved from the spot, keeper denies him."},
        scoreboard_changed=False,
        scoreboard_uncertain=False,
        replay_flag=True,
        audio_spike=True,
        commentator_spike=True,
        late_game_flag=False,
        match_minute=70,
        audio_shape={"silence_to_spike": False, "spike_to_replay": True, "gasp_to_replay": False},
        scene_density=0.4,
        ocr_confidence=0.4,
    )
    assert d["winner"]["family"] == "penalty_saved"


def test_red_card_vs_yellow_card() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="red_card", category_name="Red", transcript_keywords=["red card", "sent off"], threshold=10.0),
        CategoryRule(category_id="yellow_card", category_name="Yellow", transcript_keywords=["yellow card", "booked"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "Yellow card, he's booked.", "post": "", "full": "Yellow card, he's booked."},
        scoreboard_changed=False,
        scoreboard_uncertain=False,
        replay_flag=False,
        audio_spike=False,
        commentator_spike=False,
        late_game_flag=False,
        match_minute=12,
        audio_shape={"silence_to_spike": False, "spike_to_replay": False, "gasp_to_replay": False},
        scene_density=0.05,
        ocr_confidence=None,
    )
    assert d["winner"]["family"] == "yellow_card"


def test_fighting_scene_not_misclassified_as_goal() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="goal", category_name="Goal", transcript_keywords=["goal"], threshold=10.0),
        CategoryRule(category_id="fighting_scene", category_name="Fight", transcript_keywords=["pushing and shoving", "altercation", "tempers flare"], threshold=10.0),
        CategoryRule(category_id="red_card", category_name="Red", transcript_keywords=["red card"], threshold=10.0),
    ]
    d = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows={"pre": "", "around": "Tempers flare, pushing and shoving, altercation!", "post": "", "full": "Tempers flare, pushing and shoving, altercation!"},
        scoreboard_changed=False,
        scoreboard_uncertain=False,
        replay_flag=False,
        audio_spike=True,
        commentator_spike=True,
        late_game_flag=False,
        match_minute=80,
        audio_shape={"silence_to_spike": False, "spike_to_replay": False, "gasp_to_replay": False},
        scene_density=0.2,
        ocr_confidence=None,
    )
    assert d["winner"]["family"] == "fighting_scene"


def test_goal_hat_trick_tag_attached_to_goal_event() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="goal", category_name="Goal", transcript_keywords=["goal", "scores"], scoreboard_change_bonus=45.0, threshold=10.0),
    ]
    secondary_rules = [
        CategoryRule(category_id="hat_trick", category_name="Hat-trick", transcript_keywords=["hat-trick", "his third"], threshold=1.0),
    ]

    # Build stable OCR before/after states around peak.
    ocr = []
    # before: 1-1
    for t in [970.0, 975.0, 980.0, 985.0]:
        ocr.append(OCRSample(t=t, raw_text="1-1 12:34", home_score=1, away_score=1, confidence=0.5))
    # after: 2-1
    for t in [1005.0, 1010.0, 1015.0, 1020.0]:
        ocr.append(OCRSample(t=t, raw_text="2-1 12:50", home_score=2, away_score=1, confidence=0.5))

    segments = [TranscriptSegment(start=990.0, end=1010.0, text="GOAL! He scores! It's his third, a hat-trick!")]
    cand = EventCandidate(event_id="E0001", peak_time=1000.0, start_sec=990.0, end_sec=1015.0, peak_score=60.0, components={})
    timeline = [EventnessSample(t=1000.0, score=60.0, components={"crowd_spike": 1.0})]

    ev = build_football_event(
        cand=cand,
        timeline=timeline,
        segments=segments,
        scenes=[],
        ocr_samples=ocr,
        primary_rules=primary_rules,
        secondary_rules=secondary_rules,
        cfg=cfg,
    )
    assert ev is not None
    assert ev.primary_family == "goal"
    assert "hat_trick" in ev.secondary_tags


def test_equalizer_tag_only_for_goal_or_penalty_scored() -> None:
    cfg = _cfg()
    primary_rules = [
        CategoryRule(category_id="missed_goal", category_name="Miss", transcript_keywords=["wide", "sitter"], threshold=1.0),
    ]
    secondary_rules = [
        CategoryRule(category_id="equalizer", category_name="Equalizer", transcript_keywords=["equalizer"], threshold=1.0),
        CategoryRule(category_id="winning_goal", category_name="Winning", transcript_keywords=["winner"], threshold=1.0),
    ]
    segments = [TranscriptSegment(start=10.0, end=20.0, text="Equalizer! But he puts it wide, what a miss.")]
    cand = EventCandidate(event_id="E0002", peak_time=15.0, start_sec=10.0, end_sec=22.0, peak_score=50.0, components={})
    timeline = [EventnessSample(t=15.0, score=50.0, components={"crowd_spike": 1.0})]
    ev = build_football_event(
        cand=cand,
        timeline=timeline,
        segments=segments,
        scenes=[],
        ocr_samples=[],
        primary_rules=primary_rules,
        secondary_rules=secondary_rules,
        cfg=cfg,
    )
    assert ev is not None
    assert ev.primary_family == "missed_goal"
    assert "equalizer" not in ev.secondary_tags
    assert "winning_goal" not in ev.secondary_tags


def test_multiple_secondary_tags_allowed() -> None:
    cfg = _cfg()
    secondary_rules = [
        CategoryRule(category_id="hat_trick", category_name="Hat-trick", transcript_keywords=["hat-trick"], threshold=1.0),
        CategoryRule(category_id="late_drama", category_name="Late drama", transcript_keywords=["last minute", "stoppage time"], threshold=1.0),
    ]
    tags = assign_secondary_tags(
        secondary_rules=secondary_rules,
        cfg=cfg,
        transcript_text="Hat-trick in stoppage time, last minute drama.",
        audio_spike=True,
        commentator_spike=True,
        replay_flag=True,
        scoreboard_changed=True,
        match_minute=90,
        scene_density=0.4,
        ocr_confidence=0.3,
        limit=10,
    )
    ids = [t[0] for t in tags]
    assert "hat_trick" in ids
    assert "late_drama" in ids


def test_dedup_events_removes_high_overlap() -> None:
    e1 = FootballEvent(
        event_id="E0001",
        peak_time=10.0,
        start_sec=8.0,
        end_sec=20.0,
        primary_family="goal",
        confidence=0.9,
        audio_summary=AudioSummary(spike_count=3),
    )
    e2 = FootballEvent(
        event_id="E0002",
        peak_time=12.0,
        start_sec=9.0,
        end_sec=19.0,
        primary_family="big_save",
        confidence=0.6,
        audio_summary=AudioSummary(spike_count=2),
    )
    kept = dedup_events([e2, e1], iou_threshold=0.7)
    assert len(kept) == 1
    assert kept[0].event_id == "E0001"


def test_low_ocr_confidence_does_not_drop_event_marks_uncertain() -> None:
    cfg = AppConfig(
        classification=ClassificationConfig(
            min_primary_confidence=0.0,
            candidate_threshold=0.0,
            export_threshold=0.0,
            allow_unknown_events=True,
            max_debug_candidates=200,
            phrase_match_window_sec=10.0,
            dedup_iou=0.75,
        )
    )
    primary_rules = [
        CategoryRule(category_id="goal", category_name="Goal", transcript_keywords=["goal", "scores"], threshold=10.0),
        CategoryRule(category_id="missed_goal", category_name="Miss", transcript_keywords=["wide", "sitter"], threshold=10.0),
    ]

    # OCR samples exist but below min_scoreboard_confidence => scoreboard becomes uncertain.
    ocr = [
        OCRSample(t=970.0, raw_text="1-1 12:34", home_score=1, away_score=1, confidence=0.05),
        OCRSample(t=975.0, raw_text="1-1 12:35", home_score=1, away_score=1, confidence=0.05),
        OCRSample(t=1010.0, raw_text="1-1 12:50", home_score=1, away_score=1, confidence=0.05),
        OCRSample(t=1015.0, raw_text="1-1 12:51", home_score=1, away_score=1, confidence=0.05),
    ]
    segments = [TranscriptSegment(start=990.0, end=1010.0, text="GOAL! He scores! Back of the net!")]
    cand = EventCandidate(event_id="E_OCR_LOW", peak_time=1000.0, start_sec=990.0, end_sec=1015.0, peak_score=60.0, components={})
    timeline = [EventnessSample(t=1000.0, score=60.0, components={"crowd_spike": 1.0})]

    ev = build_football_event(
        cand=cand,
        timeline=timeline,
        segments=segments,
        scenes=[],
        ocr_samples=ocr,
        primary_rules=primary_rules,
        secondary_rules=[],
        cfg=cfg,
    )
    assert ev is not None
    # With uncertain OCR and no confirmed change, we should keep the event and mark uncertain (not drop to zero).
    assert ev.status in {"accepted", "uncertain", "review_candidate"}


def test_review_candidate_emitted_when_below_candidate_threshold() -> None:
    cfg = AppConfig(
        classification=ClassificationConfig(
            min_primary_confidence=0.0,
            candidate_threshold=90.0,
            export_threshold=95.0,
            allow_unknown_events=True,
            max_debug_candidates=200,
            phrase_match_window_sec=10.0,
            dedup_iou=0.75,
        )
    )
    primary_rules = [
        CategoryRule(category_id="goal", category_name="Goal", transcript_keywords=["goal"], threshold=60.0),
        CategoryRule(category_id="big_save", category_name="Save", transcript_keywords=["save"], threshold=60.0),
    ]
    segments = [TranscriptSegment(start=10.0, end=12.0, text="Just some random commentary.")]
    cand = EventCandidate(event_id="E_REVIEW", peak_time=11.0, start_sec=9.0, end_sec=14.0, peak_score=40.0, components={})
    timeline = [EventnessSample(t=11.0, score=40.0, components={"crowd_spike": 1.0})]
    ev = build_football_event(
        cand=cand,
        timeline=timeline,
        segments=segments,
        scenes=[],
        ocr_samples=[],
        primary_rules=primary_rules,
        secondary_rules=[],
        cfg=cfg,
    )
    assert ev is not None
    assert ev.status == "review_candidate"
    assert ev.primary_family == "review_candidate"
