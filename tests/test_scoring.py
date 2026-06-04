from __future__ import annotations

from src.config import ScoringConfig, ScoringWeights
from src.models import CategoryRule, Window, WindowFeatures
from src.scoring import score_window


def test_score_window_keywords_and_negative_keywords() -> None:
    rule = CategoryRule(
        category_id="winning_goal",
        category_name="Winning goal",
        transcript_keywords=["goal", "wins it"],
        negative_keywords=["offside"],
        threshold=3.0,
        score_weight=100.0,
    )

    w = Window(start=10.0, end=12.0)
    feats = WindowFeatures(
        window=w,
        transcript_text="What a GOAL! He wins it... but it's not offside.",
        transcript_keyword_hits={"goal": 1, "wins it": 1},
        transcript_negative_hits={"offside": 1},
        audio_loudness_zscore=0.0,
        crowd_spike_flag=False,
        commentator_spike_flag=False,
        scene_change_nearby=False,
        replay_like_flag=False,
        scoreboard_changed_flag=True,
        current_match_minute=85,
        late_game_flag=True,
        ocr_confidence=None,
        visual_tag_hits={},
    )

    scored = score_window(feats, rule, scoring=ScoringConfig(weights=ScoringWeights(), scoreboard_required_mode="strict"))
    assert scored is not None
    assert scored.category_id == "winning_goal"
    assert scored.normalized >= rule.threshold
    assert "goal" in [k.lower() for k in scored.matched_keywords]


def test_scoreboard_change_required_filters() -> None:
    rule = CategoryRule(
        category_id="winning_goal",
        category_name="Winning goal",
        transcript_keywords=["goal"],
        scoreboard_change_required=True,
        threshold=1.0,
        score_weight=100.0,
    )
    w = Window(start=10.0, end=12.0)
    feats = WindowFeatures(window=w, transcript_text="goal", transcript_keyword_hits={"goal": 1}, scoreboard_changed_flag=False)
    assert score_window(feats, rule, scoring=ScoringConfig(weights=ScoringWeights(), scoreboard_required_mode="strict")) is None


def test_min_max_match_minute_gating() -> None:
    rule = CategoryRule(
        category_id="late_drama",
        category_name="Late drama",
        transcript_keywords=["goal"],
        min_match_minute=80,
        max_match_minute=95,
        threshold=1.0,
        score_weight=100.0,
    )
    w = Window(start=10.0, end=12.0)
    feats = WindowFeatures(window=w, transcript_text="goal", transcript_keyword_hits={"goal": 1}, current_match_minute=70, scoreboard_changed_flag=True)
    assert score_window(feats, rule, scoring=ScoringConfig(weights=ScoringWeights(), scoreboard_required_mode="strict")) is None
