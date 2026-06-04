from __future__ import annotations

import json
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .utils.ffmpeg import ffprobe_duration_sec, has_audio_stream, require_tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecapSegment:
    start: float
    end: float
    label: str
    score: float

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end - self.start))


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(lo if x < lo else hi if x > hi else x)


def _nearest_eventness_score(samples: list[dict], t: float) -> float:
    if not samples:
        return 0.0
    # samples are [{"t":..., "score":...}] at a fixed resolution.
    # Binary-ish search by rounding to 0.5s to avoid O(N) scans.
    # Fallback to linear scan for small lists.
    if len(samples) < 5000:
        best = None
        for s in samples:
            dt = abs(float(s.get("t", 0.0)) - float(t))
            if best is None or dt < best[0]:
                best = (dt, float(s.get("score", 0.0)))
        return float(best[1]) if best else 0.0
    # Large list: use dict by rounded timestamp.
    idx = int(round(float(t) * 2.0))  # 0.5s ticks
    # Build a tiny local window lookup without caching (OK for MVP).
    best_score = 0.0
    for k in range(idx - 2, idx + 3):
        tt = k / 2.0
        # approximate index in array
        i = int(round(tt / max(0.1, float(samples[1]["t"]) - float(samples[0]["t"]) if len(samples) > 1 else 0.5)))
        if 0 <= i < len(samples):
            best_score = max(best_score, float(samples[i].get("score", 0.0)))
    return float(best_score)


def _scene_cut_distance_sec(t: float, scenes: list[dict]) -> float | None:
    if not scenes:
        return None
    tt = float(t)
    best = None
    for s in scenes:
        a = float(s.get("start", 0.0))
        b = float(s.get("end", 0.0))
        for x in (a, b):
            d = abs(tt - x)
            best = d if best is None else min(best, d)
    return best


def _pick_best_center(
    *,
    t0: float,
    t1: float,
    step: float,
    duration_sec: float,
    key_moments: list[float],
    eventness_samples: list[dict],
    scenes: list[dict],
    avoid: list[tuple[float, float]],
) -> tuple[float, float]:
    """
    Return (best_t, best_score) within [t0,t1], avoiding overlaps with already chosen segments.
    """
    if t1 <= t0:
        mid = (t0 + t1) / 2.0
        return float(_clamp(mid, 0.0, duration_sec)), 0.0

    best_t = (t0 + t1) / 2.0
    best_score = -1e9

    t = float(t0)
    while t <= float(t1) + 1e-6:
        # penalize if too close to already-chosen segments
        penalty = 0.0
        for a, b in avoid:
            if a - 0.5 <= t <= b + 0.5:
                penalty += 50.0

        s = _nearest_eventness_score(eventness_samples, t)

        # Prefer being near key events, but don't force it.
        if key_moments:
            d = min(abs(float(t) - float(k)) for k in key_moments)
            if d <= 12.0:
                s += 8.0
            elif d <= 30.0:
                s += 4.0

        # Prefer around scene cuts (broadcast tends to cut on action).
        cd = _scene_cut_distance_sec(t, scenes)
        if cd is not None and cd <= 1.2:
            s += 3.0

        # Small preference to avoid dead-start and dead-end.
        if t < 15.0 or (duration_sec - t) < 15.0:
            s -= 2.0

        s -= penalty

        if s > best_score:
            best_score = s
            best_t = t
        t += float(step)
    return float(best_t), float(best_score)


def select_recap_segments_from_analysis(
    analysis_json_path: str | Path,
    *,
    target_total_sec: float = 60.0,
    mode: str = "full",
) -> list[RecapSegment]:
    """
    Build a chronological recap plan from analysis.json metadata.
    Uses full match timeline (not highlight clips) and a story-beat planner:
    opening -> early pressure -> big moments -> reactions -> late pressure -> final emotion.
    """
    analysis_json_path = Path(analysis_json_path)
    data = json.loads(analysis_json_path.read_text(encoding="utf-8"))
    analysis_video_path = str(data.get("video_path", "") or "")
    cleaned_video_path = str(data.get("cleaned_video_path", "") or "")
    duration_sec = float(data.get("duration_sec") or 0.0) or ffprobe_duration_sec(analysis_video_path)

    # Guidance signals
    eventness_samples = ((data.get("eventness") or {}).get("samples")) or []
    scenes = data.get("scenes") or []
    events = data.get("events") or []

    # Best-effort: avoid likely broadcast wipes/graphics transitions.
    # IMPORTANT:
    # - When analysis already ran on the cleaned intermediate video, do not rebuild
    #   transition-avoid regions from scene cuts. Those cuts are now normal football edits,
    #   and over-avoiding them starves the recap planner and collapses the final duration.
    # - Only use raw-source transition intervals on raw-source analyses.
    transition_avoid: list[tuple[float, float]] = []
    try:
        is_cleaned_analysis_source = False
        if cleaned_video_path and analysis_video_path:
            try:
                is_cleaned_analysis_source = Path(cleaned_video_path).resolve() == Path(analysis_video_path).resolve()
            except Exception:
                is_cleaned_analysis_source = cleaned_video_path == analysis_video_path
        if not is_cleaned_analysis_source and str(analysis_video_path).endswith(".cleaned.mp4"):
            is_cleaned_analysis_source = True

        if not is_cleaned_analysis_source:
            suspects = data.get("debug_source_transitions") or data.get("source_transitions") or []
            if isinstance(suspects, list) and suspects:
                for it in suspects:
                    if not isinstance(it, dict):
                        continue
                    a = float(it.get("start_time", 0.0))
                    b = float(it.get("end_time", 0.0))
                    if b > a:
                        transition_avoid.append((max(0.0, a), b))
        if not transition_avoid and not is_cleaned_analysis_source:
            short_scene_sec = 0.85
            pad = 0.35
            cuts: list[float] = []
            for s in scenes:
                if not isinstance(s, dict):
                    continue
                a = float(s.get("start", 0.0))
                b = float(s.get("end", 0.0))
                if b <= a:
                    continue
                cuts.append(a)
                cuts.append(b)
                if (b - a) <= short_scene_sec:
                    transition_avoid.append((max(0.0, a - pad), b + pad))
            cuts = sorted({round(float(c), 3) for c in cuts if c >= 0})
            win = 2.0
            for i in range(len(cuts)):
                j = i
                while j < len(cuts) and (cuts[j] - cuts[i]) <= win:
                    j += 1
                if (j - i) >= 4:
                    transition_avoid.append((max(0.0, cuts[i] - pad), cuts[j - 1] + pad))
        transition_avoid.sort()
        merged: list[tuple[float, float]] = []
        if transition_avoid:
            a0, b0 = transition_avoid[0]
            for a, b in transition_avoid[1:]:
                if a <= b0 + 0.01:
                    b0 = max(b0, b)
                else:
                    merged.append((a0, b0))
                    a0, b0 = a, b
            merged.append((a0, b0))
            transition_avoid = merged
    except Exception:
        transition_avoid = []

    mode = str(mode or "full").strip().lower()

    mode_aliases = {
        "goals_missed": "goals_attempts",
        "goals_only": "goals_attempts",
        "penalties_only": "penalties_var_referee",
        "drama_reactions": "drama_emotion",
    }
    mode = mode_aliases.get(mode, mode)

    mode_families: dict[str, set[str] | None] = {
        "full": None,
        "goals_attempts": {"goal", "missed_goal", "big_save", "penalty_scored", "penalty_missed", "penalty_saved"},
        "penalties_var_referee": {"penalty_scored", "penalty_missed", "penalty_saved", "penalty_awarded", "red_card", "yellow_card", "fighting_scene"},
        "best_attacks": {"goal", "missed_goal", "big_save", "penalty_scored", "penalty_missed", "penalty_saved"},
        "drama_emotion": {"missed_goal", "big_save", "red_card", "yellow_card", "fighting_scene", "goal", "penalty_scored"},
        "viral": None,
    }
    allowed_families = mode_families.get(mode, None)

    def _event_text(e: dict) -> str:
        debug = e.get("debug") if isinstance(e, dict) else {}
        tw = (debug or {}).get("transcript_windows") if isinstance(debug, dict) else {}
        parts = []
        if isinstance(tw, dict):
            for key in ("around", "pre", "post", "full"):
                txt = str(tw.get(key, "") or "").strip()
                if txt:
                    parts.append(txt)
        return " ".join(parts).lower()

    def _event_allowed(e: dict) -> bool:
        fam = str(e.get("primary_family", "") or "")
        txt = _event_text(e)
        if mode == "full":
            return True
        if mode == "goals_attempts":
            if fam in (allowed_families or set()):
                return True
            return any(k in txt for k in ["save", "shot", "header", "crossbar", "post", "miss", "attempt"])
        if mode == "penalties_var_referee":
            if fam in (allowed_families or set()):
                return True
            return any(k in txt for k in ["penalty", "var", "referee", "foul", "free kick", "corner", "set piece", "card", "protest"])
        if mode == "best_attacks":
            if fam in (allowed_families or set()):
                return True
            return any(k in txt for k in ["attack", "counter", "cross", "dribble", "through", "chance", "box", "save", "header", "shot"])
        if mode == "drama_emotion":
            if fam in (allowed_families or set()):
                return True
            return any(k in txt for k in ["fight", "foul", "argue", "protest", "celebr", "disappoint", "crowd", "coach", "referee", "boo"])
        if mode == "viral":
            return True
        return allowed_families is None or fam in allowed_families

    # Key moments = accepted/uncertain main events (peak_time)
    key_moments: list[float] = []
    reaction_moments: list[float] = []
    for e in events:
        if not isinstance(e, dict):
            continue
        st = str(e.get("status", "accepted"))
        if st not in {"accepted", "uncertain"}:
            continue
        try:
            fam = str(e.get("primary_family", "") or "")
            if not _event_allowed(e):
                continue
            pt = float(e.get("peak_time", 0.0))
            key_moments.append(pt)
            # Approximate emotional cutaways: after big moments, reactions often appear 1-6s after peak.
            if fam in {"goal", "penalty_scored", "missed_goal", "penalty_missed", "penalty_saved", "red_card", "yellow_card", "fighting_scene", "big_save"}:
                reaction_moments.append(float(pt + 2.4))
        except Exception:
            continue
    key_moments = sorted({round(float(t), 2) for t in key_moments if t > 0})
    reaction_moments = sorted({round(float(t), 2) for t in reaction_moments if t > 0})

    def overlaps_transition(a: float, b: float) -> bool:
        for x, y in transition_avoid:
            if a < y and b > x:
                return True
        return False

    def event_weight(e: dict) -> float:
        fam = str(e.get("primary_family", "") or "")
        base = 0.0
        if fam == "goal":
            base = 100.0
        elif fam in {"penalty_scored", "penalty_missed", "penalty_saved"}:
            base = 95.0
        elif fam == "missed_goal":
            base = 85.0
        elif fam == "big_save":
            base = 80.0
        elif fam in {"red_card", "yellow_card", "fighting_scene"}:
            base = 75.0
        elif fam == "review_candidate":
            base = 20.0
        # Boost by model score/confidence if present.
        try:
            base += float(e.get("family_score", 0.0) or 0.0) * 0.15
        except Exception:
            pass
        try:
            base += float(e.get("confidence", 0.0) or 0.0) * 10.0
        except Exception:
            pass
        # Replay-like segments often include broadcast graphics; de-prioritize.
        if bool(e.get("replay_flag", False)):
            base -= 15.0
        return float(base)

    def seg_from_event(e: dict, *, label: str, pre: float, post: float) -> RecapSegment | None:
        try:
            peak = float(e.get("peak_time", 0.0) or 0.0)
            st = float(e.get("clip_start_sec", e.get("start_sec", peak - pre)))
            en = float(e.get("clip_end_sec", e.get("end_sec", peak + post)))
        except Exception:
            return None
        # Center around peak with requested window.
        st = _clamp(peak - float(pre), 0.0, duration_sec)
        en = _clamp(peak + float(post), 0.0, duration_sec)
        if en - st < 0.6:
            return None
        if overlaps_transition(st, en):
            # Reject completely for recap planner; render stage will also split/trim, but planner should avoid.
            return None
        return RecapSegment(start=st, end=en, label=label, score=event_weight(e))

    # Candidate pools
    accepted = [
        e
        for e in events
        if isinstance(e, dict)
        and str(e.get("status", "accepted")) in {"accepted", "uncertain"}
        and bool(e.get("exportable", True))
        and _event_allowed(e)
    ]
    accepted.sort(key=lambda e: float(e.get("peak_time", 0.0) or 0.0))

    goals = [e for e in accepted if str(e.get("primary_family", "")) in {"goal"}]
    def _penalty_ref_text(e: dict) -> bool:
        txt = _event_text(e)
        return any(k in txt for k in ["penalty", "var", "referee", "foul", "corner", "free kick", "set piece", "card", "protest"])

    penalties = [
        e for e in accepted
        if str(e.get("primary_family", "")) in {"penalty_scored", "penalty_missed", "penalty_saved", "penalty_awarded"}
        or (mode == "penalties_var_referee" and _penalty_ref_text(e))
    ]
    drama = [e for e in accepted if str(e.get("primary_family", "")) in {"missed_goal", "big_save", "red_card", "yellow_card", "fighting_scene"}]
    drama_sorted = sorted(drama, key=lambda e: -event_weight(e))
    physical_drama = [e for e in accepted if str(e.get("primary_family", "")) in {"red_card", "yellow_card", "fighting_scene"}]
    physical_drama_sorted = sorted(physical_drama, key=lambda e: -event_weight(e))

    def pick_goals_for_recap(max_goals: int = 3) -> list[dict]:
        """
        Best-effort: include all goals when few; when many, pick a representative set:
        first + last + best-scored mids.
        """
        if len(goals) <= max_goals:
            return list(goals)
        g_sorted = sorted(goals, key=lambda e: float(e.get("peak_time", 0.0) or 0.0))
        first = g_sorted[0]
        last = g_sorted[-1]
        mids = g_sorted[1:-1]
        mids = sorted(mids, key=lambda e: -event_weight(e))
        picked = [first]
        for m in mids:
            if len(picked) >= (max_goals - 1):
                break
            picked.append(m)
        picked.append(last)
        # de-dupe + chronological
        uniq = {id(x): x for x in picked}.values()
        out = sorted(list(uniq), key=lambda e: float(e.get("peak_time", 0.0) or 0.0))
        return out[:max_goals]

    # Opening context: early segment with low suspicion, modest eventness.
    def pick_flow_window(t0: float, t1: float, length: float, label: str) -> RecapSegment | None:
        best_t, best_score = _pick_best_center(
            t0=t0,
            t1=t1,
            step=1.0,
            duration_sec=duration_sec,
            key_moments=key_moments,
            eventness_samples=eventness_samples,
            scenes=scenes,
            avoid=transition_avoid,
        )
        st = _clamp(best_t - length * 0.5, 0.0, max(0.0, duration_sec - length))
        en = _clamp(st + length, 0.0, duration_sec)
        if overlaps_transition(st, en):
            return None
        return RecapSegment(start=st, end=en, label=label, score=float(best_score))

    opening = pick_flow_window(0.0, min(duration_sec * 0.08, 240.0), 2.2, "opening_context")
    early_pressure = pick_flow_window(duration_sec * 0.05, duration_sec * 0.20, 2.8, "early_pressure")
    late_pressure = pick_flow_window(duration_sec * 0.75, duration_sec * 0.95, 2.8, "late_pressure")
    final_emotion = pick_flow_window(max(0.0, duration_sec - 120.0), duration_sec, 2.2, "final_emotion")

    # Build story beats.
    planned: list[RecapSegment] = []
    if opening and mode in {"full", "drama_emotion"}:
        planned.append(opening)
    if early_pressure and mode in {"full", "drama_emotion"}:
        planned.append(early_pressure)

    # Ensure we include at least one "first danger" moment early if any drama exists in first half.
    early_drama = [e for e in accepted if float(e.get("peak_time", 0.0) or 0.0) <= (duration_sec * 0.55) and str(e.get("primary_family", "")) in {"missed_goal", "big_save", "red_card", "yellow_card", "fighting_scene"}]
    early_drama_sorted = sorted(early_drama, key=lambda e: -event_weight(e))
    for d in early_drama_sorted[:1]:
        seg = seg_from_event(d, label="first_danger_or_drama", pre=3.6, post=2.4)
        if seg:
            planned.append(seg)
            try:
                rt = float(d.get("peak_time", 0.0) or 0.0) + 2.2
                rs = _clamp(rt - 0.7, 0.0, duration_sec)
                re = _clamp(rs + 1.6, 0.0, duration_sec)
                if not overlaps_transition(rs, re):
                    planned.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=58.0))
            except Exception:
                pass
        break

    # Include goals (keep short but clear). If there are many, pick a representative subset.
    goals_limit = 4 if mode == "full" else 12 if mode == "goals_attempts" else 6 if mode == "best_attacks" else 5 if mode == "viral" else 0
    for g in pick_goals_for_recap(max_goals=goals_limit):
        seg = seg_from_event(g, label="goal_moment", pre=4.8, post=3.2)
        if seg:
            planned.append(seg)
            # Reaction immediately after goal.
            try:
                rt = float(g.get("peak_time", 0.0) or 0.0) + 3.0
                rs = _clamp(rt - 0.9, 0.0, duration_sec)
                re = _clamp(rs + 1.8, 0.0, duration_sec)
                if not overlaps_transition(rs, re):
                    planned.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=60.0))
            except Exception:
                pass

    # Penalty moments (if any) - include top 1-2.
    penalty_limit = 1 if mode == "full" else 8 if mode == "penalties_var_referee" else 3 if mode == "viral" else 0
    def _penalty_priority(e: dict) -> tuple[float, float]:
        peak = float(e.get("peak_time", 0.0) or 0.0)
        late_bonus = 1.0 if peak >= 5400.0 else 0.0
        return (late_bonus, event_weight(e))

    for p in sorted(penalties, key=_penalty_priority, reverse=True)[:penalty_limit]:
        # Longer penalty window so the kick + net impact are visible.
        seg = seg_from_event(p, label="penalty_moment", pre=5.5, post=3.8)
        if seg:
            planned.append(seg)
            try:
                rt = float(p.get("peak_time", 0.0) or 0.0) + 2.5
                rs = _clamp(rt - 0.8, 0.0, duration_sec)
                re = _clamp(rs + 1.6, 0.0, duration_sec)
                if not overlaps_transition(rs, re):
                    planned.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=58.0))
            except Exception:
                pass

    # Add at least one drama/chance/save if available (prefer non-goal moments for variety).
    drama_limit = 3 if mode in {"full", "drama_emotion"} else 8 if mode == "goals_attempts" else 8 if mode == "best_attacks" else 10 if mode == "viral" else 4 if mode == "penalties_var_referee" else 0
    for d in drama_sorted[:drama_limit]:
        fam = str(d.get("primary_family", "") or "")
        if fam in {"goal", "penalty_scored"}:
            continue
        seg = seg_from_event(d, label="big_chance_or_drama", pre=3.6, post=2.4)
        if seg:
            planned.append(seg)
            try:
                rt = float(d.get("peak_time", 0.0) or 0.0) + 2.0
                rs = _clamp(rt - 0.7, 0.0, duration_sec)
                re = _clamp(rs + 1.6, 0.0, duration_sec)
                if not overlaps_transition(rs, re):
                    planned.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=56.0))
            except Exception:
                pass
            if mode not in {"drama_emotion", "viral", "best_attacks"}:
                break

    # Add one physical/referee/fall-down style drama beat if available.
    for d in physical_drama_sorted[: (3 if mode in {"full", "drama_emotion", "penalties_var_referee", "viral"} else 1 if mode == "best_attacks" else 0)]:
        seg = seg_from_event(d, label="big_chance_or_drama", pre=3.2, post=2.6)
        if seg and all(abs(float(seg.start) - float(x.start)) > 1.0 or abs(float(seg.end) - float(x.end)) > 1.0 for x in planned):
            planned.append(seg)
            try:
                rt = float(d.get("peak_time", 0.0) or 0.0) + 1.8
                rs = _clamp(rt - 0.7, 0.0, duration_sec)
                re = _clamp(rs + 1.8, 0.0, duration_sec)
                if not overlaps_transition(rs, re):
                    planned.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=57.0))
            except Exception:
                pass
            if mode not in {"drama_emotion", "viral"}:
                break

    if late_pressure and mode in {"full", "drama_emotion", "best_attacks", "viral"}:
        planned.append(late_pressure)
    if final_emotion and mode in {"full", "drama_emotion"}:
        planned.append(final_emotion)

    # If we still have a lot of budget left, add extra fast-flow montage beats to build momentum.
    # These are short context windows picked by eventness/scenes (but still avoid transition_avoid).
    try:
        budget = float(target_total_sec)
        cur_total = float(sum(s.duration for s in planned))
        if cur_total < budget * 0.92:
            # Pick extra flow windows spread across the match until we approach the budget.
            avoid = [(float(s.start), float(s.end)) for s in planned]

            def overlaps_any(a: float, b: float) -> bool:
                return any((a < y and b > x) for x, y in avoid) or overlaps_transition(a, b)

            # Sweep through the match in windows, picking a 6s montage per region.
            step = max(140.0, duration_sec / 22.0)
            win = 28.0
            t = max(0.0, duration_sec * 0.08)
            added = 0
            while t < duration_sec and cur_total < budget * 0.98 and added < 40:
                t0 = max(0.0, t - win * 0.5)
                t1 = min(duration_sec, t + win * 0.5)
                seg = pick_flow_window(t0, t1, 4.5, "fast_flow_montage")
                if not seg:
                    t += step
                    continue
                if overlaps_any(seg.start, seg.end):
                    t += step
                    continue
                if mode in {"full", "drama_emotion", "best_attacks", "viral"}:
                    planned.append(seg)
                    avoid.append((seg.start, seg.end))
                    cur_total += float(seg.duration)
                    added += 1
                t += step

        # Hard-fill remaining source budget with clean timeline gaps so recap60 does not collapse
        # to ~30s after speed ramps. These become fast montage/context beats in the renderer.
        if cur_total < budget * 0.95:
            ordered = sorted(planned, key=lambda s: s.start)
            gaps: list[tuple[float, float]] = []
            cursor = 0.0
            for seg in ordered:
                if float(seg.start) - cursor >= 4.5:
                    gaps.append((cursor, float(seg.start)))
                cursor = max(cursor, float(seg.end))
            if duration_sec - cursor >= 4.5:
                gaps.append((cursor, duration_sec))

            for gap_start, gap_end in gaps:
                gap_len = float(gap_end - gap_start)
                if gap_len < 4.5 or cur_total >= budget * 0.98:
                    continue
                slots = max(1, int(gap_len // 18.0))
                for idx in range(slots):
                    if cur_total >= budget * 0.98:
                        break
                    remaining = max(0.0, budget - cur_total)
                    seg_len = min(6.0, max(3.6, min(remaining, gap_len / max(1, slots))))
                    if seg_len > gap_len - 0.2:
                        seg_len = max(3.6, gap_len - 0.2)
                    if seg_len < 3.6:
                        continue
                    frac = float(idx + 1) / float(slots + 1)
                    center = gap_start + gap_len * frac
                    st = _clamp(center - seg_len * 0.5, gap_start, max(gap_start, gap_end - seg_len))
                    en = _clamp(st + seg_len, gap_start, gap_end)
                    if en - st < 4.0 or overlaps_transition(st, en):
                        continue
                    planned.append(RecapSegment(start=st, end=en, label="fast_flow_montage", score=20.0))
                    cur_total += float(en - st)
    except Exception:
        pass

    # Sort chronologically.
    planned = sorted(planned, key=lambda s: s.start)

    # Hard diversity pass before overlap/budget enforcement.
    try:
        quota_order_by_mode = {
            "full": [
                ("opening_context", 1),
                ("early_pressure", 1),
                ("first_danger_or_drama", 1),
                ("big_chance_or_drama", 6),
                ("goal_moment", 6),
                ("penalty_moment", 1),
                ("reaction_shot", 6),
                ("late_pressure", 1),
                ("final_emotion", 1),
                ("fast_flow_montage", 3),
            ],
            "goals_attempts": [
                ("goal_moment", 12),
                ("big_chance_or_drama", 10),
                ("reaction_shot", 6),
            ],
            "penalties_var_referee": [
                ("penalty_moment", 12),
                ("big_chance_or_drama", 6),
                ("reaction_shot", 6),
            ],
            "best_attacks": [
                ("opening_context", 1),
                ("early_pressure", 1),
                ("goal_moment", 8),
                ("big_chance_or_drama", 10),
                ("reaction_shot", 5),
                ("late_pressure", 1),
                ("final_emotion", 1),
                ("fast_flow_montage", 2),
            ],
            "drama_emotion": [
                ("opening_context", 1),
                ("early_pressure", 1),
                ("first_danger_or_drama", 1),
                ("big_chance_or_drama", 12),
                ("reaction_shot", 8),
                ("late_pressure", 1),
                ("final_emotion", 1),
                ("fast_flow_montage", 1),
            ],
            "viral": [
                ("opening_context", 1),
                ("goal_moment", 8),
                ("penalty_moment", 4),
                ("big_chance_or_drama", 10),
                ("reaction_shot", 8),
                ("final_emotion", 1),
                ("fast_flow_montage", 2),
            ],
        }
        quota_order = quota_order_by_mode.get(mode, quota_order_by_mode["full"])
        by_label: dict[str, list[RecapSegment]] = {}
        for seg in planned:
            by_label.setdefault(str(seg.label), []).append(seg)
        trimmed_planned: list[RecapSegment] = []
        for label, limit in quota_order:
            pool = sorted(by_label.get(label, []), key=lambda s: (-(float(s.score)), float(s.start)))
            kept_for_label: list[RecapSegment] = []
            for seg in pool:
                if len(kept_for_label) >= limit:
                    break
                # avoid taking multiple clips from almost the same time window
                if any(abs(((seg.start + seg.end) * 0.5) - ((x.start + x.end) * 0.5)) < 8.0 for x in kept_for_label):
                    continue
                kept_for_label.append(seg)
            trimmed_planned.extend(kept_for_label)
        planned = sorted(trimmed_planned, key=lambda s: s.start)
    except Exception:
        pass

    def impact_trim(seg: RecapSegment) -> RecapSegment:
        label = str(seg.label)
        duration = float(seg.end) - float(seg.start)
        if duration <= 0.0:
            return seg
        if mode == "drama_emotion":
            if label in {"opening_context", "final_emotion"}:
                max_len = 2.4
            elif label in {"big_chance_or_drama", "first_danger_or_drama"}:
                max_len = 4.0
            elif label in {"reaction_shot"}:
                max_len = 2.4
            elif label in {"early_pressure", "late_pressure"}:
                max_len = 2.6
            elif label in {"fast_flow_montage"}:
                max_len = 1.4
            else:
                max_len = 2.8
        elif mode == "penalties_var_referee":
            if label == "penalty_moment":
                max_len = 5.0
            elif label == "reaction_shot":
                max_len = 2.4
            else:
                max_len = 2.0
        elif mode == "best_attacks":
            if label == "goal_moment":
                max_len = 3.2
            elif label in {"big_chance_or_drama", "first_danger_or_drama"}:
                max_len = 3.0
            elif label == "reaction_shot":
                max_len = 1.6
            else:
                max_len = 1.8
        elif mode == "viral":
            if label in {"goal_moment", "penalty_moment"}:
                max_len = 3.2
            elif label in {"big_chance_or_drama", "first_danger_or_drama"}:
                max_len = 2.8
            elif label == "reaction_shot":
                max_len = 1.8
            else:
                max_len = 1.6
        else:
            max_len = 2.0
            if label in {"opening_context", "final_emotion"}:
                max_len = 2.2
            elif label in {"goal_moment"}:
                max_len = 3.6
            elif label in {"penalty_moment"}:
                max_len = 4.0
            elif label in {"big_chance_or_drama", "first_danger_or_drama"}:
                max_len = 2.6
            elif label in {"reaction_shot"}:
                max_len = 2.0
            elif label in {"early_pressure", "late_pressure"}:
                max_len = 2.2
            elif label in {"fast_flow_montage"}:
                max_len = 1.25
        if duration <= max_len:
            return seg
        center = (float(seg.start) + float(seg.end)) * 0.5
        st = _clamp(center - max_len * 0.5, 0.0, duration_sec)
        en = _clamp(st + max_len, 0.0, duration_sec)
        return RecapSegment(start=st, end=en, label=seg.label, score=seg.score)

    # De-overlap and fit into target_total_sec by dropping lowest-score non-required beats.
    def total_len(segs: list[RecapSegment]) -> float:
        return float(sum(s.duration for s in segs))

    # First, trim overlaps.
    fixed: list[RecapSegment] = []
    last_end = 0.0
    for s in planned:
        st = max(float(s.start), float(last_end))
        en = max(st, float(s.end))
        if en - st < 0.6:
            continue
        trimmed = impact_trim(RecapSegment(start=st, end=en, label=s.label, score=s.score))
        st = max(float(trimmed.start), float(last_end))
        en = max(st, float(trimmed.end))
        if en - st < 0.45:
            continue
        fixed.append(RecapSegment(start=st, end=en, label=trimmed.label, score=trimmed.score))
        last_end = en

    # Enforce budget.
    budget = float(target_total_sec)
    if total_len(fixed) > budget + 0.1:
        # Required: opening/final + goals + penalty + at least 2 reactions if present.
        required_labels = {"opening_context", "final_emotion", "goal_moment", "penalty_moment"}
        required = [s for s in fixed if s.label in required_labels]
        optional = [s for s in fixed if s.label not in required_labels]
        optional_sorted = sorted(optional, key=lambda s: (s.label != "reaction_shot", s.score))  # drop lowest first, keep reactions longer
        kept = list(required)
        # Keep best optional until budget.
        for s in sorted(optional_sorted, key=lambda s: -s.score):
            kept.append(s)
            kept = sorted(kept, key=lambda x: x.start)
            # recompute overlap-trim
            tmp: list[RecapSegment] = []
            le = 0.0
            for x in kept:
                st = max(float(x.start), float(le))
                en = max(st, float(x.end))
                if en - st < 0.6:
                    continue
                tmp.append(RecapSegment(start=st, end=en, label=x.label, score=x.score))
                le = en
            kept = tmp
            if total_len(kept) >= budget:
                break
        # Final trim to exact-ish budget by trimming the last segment end.
        if total_len(kept) > budget and kept:
            over = total_len(kept) - budget
            last = kept[-1]
            new_end = max(last.start + 0.6, last.end - over)
            kept[-1] = RecapSegment(start=last.start, end=new_end, label=last.label, score=last.score)
        fixed = kept

    # Post-process: cap reaction shots and avoid repetitive generic play.
    try:
        # Keep a mode-specific reaction cap, biased to later in the match.
        reactions = [s for s in fixed if "reaction" in str(s.label)]
        non_reactions = [s for s in fixed if "reaction" not in str(s.label)]
        reaction_cap_soft = 3 if mode == "full" else 4 if mode in {"goals_attempts", "best_attacks", "viral"} else 5
        if len(reactions) > reaction_cap_soft:
            reactions_sorted = sorted(reactions, key=lambda s: (-(s.start / max(1.0, duration_sec)), -s.score))
            reactions = sorted(reactions_sorted[:reaction_cap_soft], key=lambda s: s.start)
        fixed = sorted(non_reactions + reactions, key=lambda s: s.start)

        # Drop repetitive generic movement if 3 similar low-story beats stack together.
        generic_labels = {"early_pressure", "late_pressure", "fast_flow_montage"}
        deduped: list[RecapSegment] = []
        for seg in fixed:
            deduped.append(seg)
            if len(deduped) < 3:
                continue
            last3 = deduped[-3:]
            if all(str(x.label) in generic_labels for x in last3):
                middle = last3[1]
                deduped.pop(-2)
                # keep a small time gap by not re-expanding neighbors
        fixed = deduped

        # Merge adjacent segments if gap is tiny, to reduce cut-count.
        merged: list[RecapSegment] = []
        for s in fixed:
            if not merged:
                merged.append(s)
                continue
            prev = merged[-1]
            gap = float(s.start) - float(prev.end)
            # Only merge within the same general category, and never merge across transition-avoid overlaps.
            sameish = (prev.label == s.label) or ("reaction" in prev.label and "reaction" in s.label)
            if gap >= 0 and gap <= 0.20 and sameish:
                merged[-1] = RecapSegment(start=prev.start, end=s.end, label=prev.label, score=max(prev.score, s.score))
            else:
                merged.append(s)
        fixed = merged
    except Exception:
        pass

    # Ensure we have at least two reaction shots if available.
    try:
        reaction_count = len([s for s in fixed if "reaction" in str(s.label)])
        if reaction_count < 2 and reaction_moments:
            # Add extra short reaction shots near high-value events.
            avoid = [(float(s.start), float(s.end)) for s in fixed]
            added = 0
            for t in reaction_moments:
                if added >= (2 - reaction_count):
                    break
                rs = _clamp(float(t) - 0.75, 0.0, duration_sec)
                re = _clamp(rs + 1.7, 0.0, duration_sec)
                if overlaps_transition(rs, re):
                    continue
                if any((rs < b and re > a) for a, b in avoid):
                    continue
                fixed.append(RecapSegment(start=rs, end=re, label="reaction_shot", score=55.0))
                avoid.append((rs, re))
                added += 1
            fixed = sorted(fixed, key=lambda s: s.start)
    except Exception:
        pass

    # Final safety fill: if the recap plan is still too short after impact-trimming,
    # add backup clean moments instead of leaving the recap under-filled.
    try:
        def overlaps_fixed(a: float, b: float) -> bool:
            return any((a < float(s.end) and b > float(s.start)) for s in fixed)

        def add_backup(start: float, end: float, label: str, score: float) -> bool:
            st = _clamp(float(start), 0.0, duration_sec)
            en = _clamp(float(end), 0.0, duration_sec)
            if en - st < 0.45 or overlaps_transition(st, en) or overlaps_fixed(st, en):
                return False
            fixed.append(RecapSegment(start=st, end=en, label=label, score=score))
            return True

        if total_len(fixed) < budget * 0.96:
            # 1) add backup event impacts first
            backup_events = sorted(accepted, key=lambda e: (-event_weight(e), float(e.get("peak_time", 0.0) or 0.0)))
            for event in backup_events:
                if total_len(fixed) >= budget * 0.98:
                    break
                family = str(event.get("primary_family", "") or "")
                try:
                    peak = float(event.get("peak_time", 0.0) or 0.0)
                except Exception:
                    continue
                if peak <= 0:
                    continue
                if family in {"goal", "penalty_scored"}:
                    half = 1.15
                    label = "goal_moment"
                    score = 94.0
                elif family in {"penalty_saved", "penalty_missed"}:
                    half = 1.25
                    label = "penalty_moment"
                    score = 88.0
                elif family in {"missed_goal", "big_save"}:
                    half = 0.95
                    label = "big_chance_or_drama"
                    score = 82.0
                elif family in {"red_card", "yellow_card", "fighting_scene"}:
                    half = 0.95
                    label = "big_chance_or_drama"
                    score = 78.0
                else:
                    half = 0.75
                    label = "fast_flow_montage"
                    score = 32.0
                # Avoid overfilling with the same label/family in nearby windows.
                if any(abs((((float(s.start)+float(s.end))*0.5) - peak)) < 10.0 for s in fixed):
                    continue
                existing_same = len([s for s in fixed if str(s.label) == label])
                max_same = 3 if label == "goal_moment" else 4 if label == "big_chance_or_drama" else 4
                if existing_same >= max_same:
                    continue
                add_backup(peak - half, peak + half, label, score)

            fixed = sorted(fixed, key=lambda s: s.start)

        if total_len(fixed) < budget * 0.96:
            # 2) add short human/crowd reaction backups
            for t in reaction_moments:
                if total_len(fixed) >= budget * 0.98:
                    break
                if len([s for s in fixed if str(s.label) == "reaction_shot"]) >= 4:
                    break
                add_backup(float(t) - 0.55, float(t) + 0.55, "reaction_shot", 54.0)

            fixed = sorted(fixed, key=lambda s: s.start)

        if total_len(fixed) < budget * 0.96 and mode in {"full", "penalties_var_referee", "best_attacks", "drama_emotion", "viral"}:
            # 3) add tiny clean filler windows from empty gaps as a last resort
            cursor = 0.0
            gaps: list[tuple[float, float]] = []
            for seg in sorted(fixed, key=lambda s: s.start):
                if float(seg.start) - cursor >= 1.2:
                    gaps.append((cursor, float(seg.start)))
                cursor = max(cursor, float(seg.end))
            if duration_sec - cursor >= 1.2:
                gaps.append((cursor, duration_sec))
            for gap_start, gap_end in gaps:
                if total_len(fixed) >= budget * 0.98:
                    break
                center = (float(gap_start) + float(gap_end)) * 0.5
                seg_len = min(0.9, max(0.55, float(gap_end - gap_start) - 0.1))
                add_backup(center - seg_len * 0.5, center + seg_len * 0.5, "fast_flow_montage", 18.0)

            fixed = sorted(fixed, key=lambda s: s.start)
    except Exception:
        pass
    # Final recap polish: cap repetitive reactions/goals and avoid same-type runs.
    try:
        polished: list[RecapSegment] = []
        reaction_cap = 6 if mode == "full" else 6 if mode in {"goals_attempts", "penalties_var_referee", "best_attacks"} else 8
        goal_cap = 6 if mode == "full" else 12 if mode == "goals_attempts" else 8 if mode in {"best_attacks", "viral"} else 0
        flow_cap = 3 if mode == "full" else 1 if mode == "drama_emotion" else 2 if mode in {"best_attacks", "viral"} else 0
        for seg in sorted(fixed, key=lambda s: s.start):
            label = str(seg.label)
            if label == "reaction_shot":
                if len([x for x in polished if str(x.label) == "reaction_shot"]) >= reaction_cap:
                    continue
                if polished and str(polished[-1].label) == "reaction_shot":
                    continue
            if label == "goal_moment":
                if goal_cap <= 0 or len([x for x in polished if str(x.label) == "goal_moment"]) >= goal_cap:
                    continue
            if label == "fast_flow_montage":
                if flow_cap <= 0 or len([x for x in polished if str(x.label) == "fast_flow_montage"]) >= flow_cap:
                    continue
            if len(polished) >= 2:
                last3 = [str(x.label) for x in polished[-2:]] + [label]
                generic = {"fast_flow_montage", "early_pressure", "late_pressure", "goal_moment"}
                if all(x in generic for x in last3):
                    if label in {"fast_flow_montage", "early_pressure", "late_pressure"}:
                        continue
            polished.append(seg)
        fixed = polished
    except Exception:
        pass
    return fixed


def _segment_speed_factor(
    *,
    seg: RecapSegment,
    events: list[dict],
    context_speed: float = 1.25,
    key_speed: float = 1.0,
    goal_speed: float = 0.9,
) -> tuple[float, bool]:
    """
    Return (speed, boost_audio) for a recap segment.
    - Context beats: slightly sped up.
    - Goal/penalty-scored beats: slight slow-mo to preserve the "success" moment.
    """
    try:
        center = (float(seg.start) + float(seg.end)) / 2.0
    except Exception:
        center = float(seg.start)

    important = {
        "goal",
        "missed_goal",
        "penalty_awarded",
        "penalty_scored",
        "penalty_missed",
        "penalty_saved",
        "red_card",
        "yellow_card",
    }
    goal_like = {"goal", "penalty_scored"}

    best_family = None
    best_dt = None
    for e in events:
        if not isinstance(e, dict):
            continue
        fam = str(e.get("primary_family", "") or "")
        if fam not in important:
            continue
        try:
            t = float(e.get("peak_time", (float(e.get("start_sec", 0.0)) + float(e.get("end_sec", 0.0))) / 2.0))
        except Exception:
            continue
        dt = abs(center - t)
        if best_dt is None or dt < best_dt:
            best_dt = dt
            best_family = fam

    # Near an important moment? Keep speed closer to normal / slight slow-mo.
    if best_dt is not None and best_dt <= 18.0:
        if best_family in goal_like:
            return float(goal_speed), True
        return float(key_speed), False
    return float(context_speed), False


def generate_60s_match_recap_from_full_match(
    *,
    video_path: str | Path,
    analysis_json_path: str | Path,
    out_path: str | Path,
    cfg: AppConfig,
    target_total_sec: float = 60.0,
    dry_run: bool = False,
) -> str:
    """
    Pipeline B: build a 60s chronological recap from the *original full match video*.
    Does NOT reuse 30-second event clips.
    """
    video_path = Path(video_path)
    analysis_json_path = Path(analysis_json_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    segments = select_recap_segments_from_analysis(analysis_json_path, target_total_sec=float(target_total_sec))
    if not segments:
        raise RuntimeError("No recap segments selected.")

    try:
        analysis_data = json.loads(Path(analysis_json_path).read_text(encoding="utf-8"))
        events = analysis_data.get("events") or []
    except Exception:
        events = []

    # Build ffmpeg filter_complex concat from a single input.
    ffmpeg = require_tool("ffmpeg")
    duration_sec = ffprobe_duration_sec(video_path)
    use_audio = bool(has_audio_stream(video_path))

    # Clamp and sanitize segments.
    segs: list[RecapSegment] = []
    for s in segments:
        st = _clamp(s.start, 0.0, max(0.0, duration_sec - 0.1))
        en = _clamp(s.end, 0.0, duration_sec)
        if en - st < 0.2:
            continue
        segs.append(RecapSegment(start=st, end=en, label=s.label, score=s.score))
    if not segs:
        raise RuntimeError("All recap segments were invalid after clamping.")

    filters = []
    for i, s in enumerate(segs):
        speed, boost_audio = _segment_speed_factor(seg=s, events=events)
        speed = _clamp(float(speed), 0.5, 2.0)
        filters.append(f"[0:v]trim=start={s.start:.3f}:end={s.end:.3f},setpts=(PTS-STARTPTS)/{speed:.4f}[v{i}]")
        if use_audio:
            a_chain = f"atrim=start={s.start:.3f}:end={s.end:.3f},asetpts=PTS-STARTPTS,atempo={speed:.4f}"
            if boost_audio:
                a_chain += ",volume=1.12"
            filters.append(f"[0:a]{a_chain}[a{i}]")

    n = len(segs)
    if use_audio:
        concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(n))
        filters.append(concat_inputs + f"concat=n={n}:v=1:a=1[vout][aout]")
    else:
        concat_inputs = "".join(f"[v{i}]" for i in range(n))
        filters.append(concat_inputs + f"concat=n={n}:v=1:a=0[vout]")
    filter_complex = ";".join(filters)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
    ]
    if use_audio:
        cmd += ["-map", "[aout]", "-c:a", cfg.export.audio_codec]
    cmd += ["-c:v", cfg.export.video_codec, "-preset", cfg.export.preset, "-crf", str(int(cfg.export.crf)), str(out_path)]

    logger.info("Recap60 segments=%d total=%.1fs audio=%s", n, sum(s.duration for s in segs), use_audio)
    logger.info("Export 60s recap: %s", " ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)
    return str(out_path)
