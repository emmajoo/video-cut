from __future__ import annotations

import itertools
from dataclasses import dataclass

from .models import CategoryRule, HighlightEvent, Window, WindowScore


@dataclass(frozen=True)
class MergeConfig:
    merge_gap_sec: float = 6.0
    min_event_sec: float = 2.0
    overlap_iou_threshold: float = 0.85


def _window_to_interval(w: Window) -> tuple[float, float]:
    return float(w.start), float(w.end)


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    a0, a1 = a
    b0, b1 = b
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return 0.0 if union <= 0 else inter / union


def merge_window_scores(scores: list[WindowScore], rules_by_id: dict[str, CategoryRule], cfg: MergeConfig) -> list[HighlightEvent]:
    # Group by category, then merge contiguous/nearby windows.
    scores = sorted(scores, key=lambda s: (s.category_id, s.window.start))
    events: list[HighlightEvent] = []

    for category_id, group in itertools.groupby(scores, key=lambda s: s.category_id):
        rule = rules_by_id.get(category_id)
        if rule is None:
            continue
        g = list(group)
        if not g:
            continue
        cur_start, cur_end = _window_to_interval(g[0].window)
        peak = g[0]
        matched_kw: set[str] = set(peak.matched_keywords)
        why: set[str] = set(peak.why)

        def flush(idx: int) -> None:
            nonlocal cur_start, cur_end, peak, matched_kw, why
            if (cur_end - cur_start) < cfg.min_event_sec:
                return
            event_id = f"{category_id}_{idx:04d}"
            events.append(
                HighlightEvent(
                    event_id=event_id,
                    category_id=category_id,
                    category_name=rule.category_name,
                    start_sec=float(cur_start),
                    end_sec=float(cur_end),
                    peak_score=float(peak.score),
                    normalized=float(peak.normalized),
                    matched_keywords=sorted(matched_kw),
                    why_selected="; ".join(sorted(why)),
                    clip_start_sec=0.0,  # filled in later
                    clip_end_sec=0.0,  # filled in later
                    rank=None,
                )
            )

        idx = 0
        for s in g[1:]:
            s0, s1 = _window_to_interval(s.window)
            if s0 <= cur_end + cfg.merge_gap_sec:
                cur_end = max(cur_end, s1)
                if s.score >= peak.score:
                    peak = s
                matched_kw.update(s.matched_keywords)
                why.update(s.why)
            else:
                flush(idx)
                idx += 1
                cur_start, cur_end = s0, s1
                peak = s
                matched_kw = set(s.matched_keywords)
                why = set(s.why)
        flush(idx)

    # De-dupe near-identical overlapping events across categories (same moment, different labels) is allowed,
    # but we remove near-perfect overlaps with lower score to avoid duplicates.
    events = sorted(events, key=lambda e: (-e.peak_score, e.start_sec))
    kept: list[HighlightEvent] = []
    for e in events:
        interval_e = (e.start_sec, e.end_sec)
        duplicate = False
        for k in kept:
            if _iou(interval_e, (k.start_sec, k.end_sec)) >= cfg.overlap_iou_threshold and e.category_id == k.category_id:
                duplicate = True
                break
        if not duplicate:
            kept.append(e)
    kept = sorted(kept, key=lambda e: e.start_sec)
    return kept


def rank_events(events: list[HighlightEvent]) -> list[HighlightEvent]:
    ranked = sorted(events, key=lambda e: (-e.peak_score, e.start_sec))
    out: list[HighlightEvent] = []
    for i, e in enumerate(ranked, start=1):
        out.append(
            HighlightEvent(
                **{  # type: ignore[arg-type]
                    **e.__dict__,
                    "rank": i,
                }
            )
        )
    return out
