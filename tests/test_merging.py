from __future__ import annotations

from src.merging import MergeConfig, merge_window_scores, rank_events
from src.models import CategoryRule, Window, WindowScore


def test_merge_nearby_windows_into_event() -> None:
    rule = CategoryRule(category_id="big_save", category_name="Big save", threshold=1.0)
    rules = {"big_save": rule}

    scores = [
        WindowScore(window=Window(10.0, 12.0), category_id="big_save", score=2.0, normalized=1.0, matched_keywords=["save"], why=["kw"]),
        WindowScore(window=Window(12.0, 14.0), category_id="big_save", score=1.9, normalized=1.0, matched_keywords=["save"], why=["kw"]),
        WindowScore(window=Window(25.0, 27.0), category_id="big_save", score=2.1, normalized=1.0, matched_keywords=["save"], why=["kw"]),
    ]

    events = merge_window_scores(scores, rules, MergeConfig(merge_gap_sec=3.0))
    assert len(events) == 2
    assert events[0].start_sec == 10.0
    assert events[0].end_sec == 14.0


def test_rank_events_orders_by_peak_score() -> None:
    rule = CategoryRule(category_id="a", category_name="A", threshold=1.0)
    rules = {"a": rule}
    scores = [
        WindowScore(window=Window(10.0, 12.0), category_id="a", score=2.0, normalized=1.0, matched_keywords=[], why=[]),
        WindowScore(window=Window(20.0, 22.0), category_id="a", score=3.0, normalized=1.0, matched_keywords=[], why=[]),
    ]
    events = merge_window_scores(scores, rules, MergeConfig(merge_gap_sec=0.5))
    ranked = rank_events(events)
    assert ranked[0].rank == 1
    assert ranked[0].peak_score >= ranked[1].peak_score
