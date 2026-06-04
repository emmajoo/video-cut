from __future__ import annotations

import logging

from .config import AppConfig, FamilyClipConfig
from .event_peak_detection import EventCandidate, EventnessSample
from .frame_features import ReplayHeuristicConfig, replay_like_at
from .models import AudioSummary, CategoryRule, FootballEvent, OCRSample, PrimaryFamily, Scene, TranscriptSegment, Window, WindowFeatures
from .scoreboard import compare_before_after, stable_score_state
from .scoring import score_window, score_window_raw
from .utils.phrases import count_phrase_hits
from .utils.windows import transcript_text_for_window

logger = logging.getLogger(__name__)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)


def _term_hits_over_windows(*, transcript_windows: dict[str, str], terms: list[str]) -> dict[str, int]:
    """
    Count phrase hits across transcript windows. Weight the "around" window higher
    by adding extra integer count (keeps compatibility with the scoring engine).
    """
    if not terms:
        return {}
    out: dict[str, int] = {}
    for win, txt in transcript_windows.items():
        if win not in {"pre", "around", "post", "full"}:
            continue
        mult = 2 if win == "around" else 1
        hits = count_phrase_hits(txt, terms)
        for k, v in hits.items():
            out[k] = out.get(k, 0) + int(v) * mult
    return out


def _scoreboard_before_after(ocr: list[OCRSample], start: float, end: float) -> tuple[tuple[int | None, int | None], tuple[int | None, int | None], bool]:
    if not ocr:
        return (None, None), (None, None), False
    before = [s for s in ocr if s.t <= start and s.home_score is not None and s.away_score is not None]
    after = [s for s in ocr if s.t >= end and s.home_score is not None and s.away_score is not None]
    b = before[-1] if before else None
    a = after[0] if after else None
    sb_b = (b.home_score, b.away_score) if b else (None, None)
    sb_a = (a.home_score, a.away_score) if a else (None, None)
    changed = (sb_b != (None, None) and sb_a != (None, None) and sb_b != sb_a)
    return sb_b, sb_a, bool(changed)


def _scene_density(scenes: list[Scene], start: float, end: float) -> float | None:
    if not scenes:
        return None
    dur = max(0.001, end - start)
    boundaries = 0
    for s in scenes:
        if start <= s.start <= end:
            boundaries += 1
        if start <= s.end <= end:
            boundaries += 1
    return float(boundaries / dur)


def _audio_summary(timeline: list[EventnessSample], start: float, end: float) -> AudioSummary:
    seg = [s for s in timeline if start <= s.t <= end]
    if not seg:
        return AudioSummary()
    zs = []
    spikes = 0
    for s in seg:
        # eventness timeline doesn't store z directly; we infer spikes from components.
        if "audio_z" in s.components:
            zs.append(float(s.components["audio_z"]))
        if "crowd_spike" in s.components:
            spikes += 1
    mean = sum(zs) / len(zs) if zs else None
    mx = max(zs) if zs else None
    return AudioSummary(max_z=mx, mean_z=mean, spike_count=int(spikes))


def score_primary_families(
    *,
    primary_rules: list[CategoryRule],
    cfg: AppConfig,
    transcript_windows: dict[str, str],
    scoreboard_changed: bool,
    scoreboard_uncertain: bool,
    replay_flag: bool,
    audio_spike: bool,
    commentator_spike: bool,
    late_game_flag: bool,
    match_minute: int | None,
    audio_shape: dict[str, bool],
    scene_density: float | None,
    ocr_confidence: float | None,
    ocr_score_samples_total: int = 0,
) -> dict:
    """
    Score all primary families at the event level and return a decision object.
    """
    scene_near = bool(scene_density is not None and scene_density >= 0.20)
    visual_tags = {"replay": 1} if replay_flag else {}

    candidates: list[dict] = []
    for r in primary_rules:
        if not r.enabled:
            continue
        wf = WindowFeatures(
            window=Window(start=0.0, end=0.0),
            transcript_text=transcript_windows.get("full", ""),
            transcript_keyword_hits=_term_hits_over_windows(transcript_windows=transcript_windows, terms=r.transcript_keywords),
            transcript_negative_hits=_term_hits_over_windows(transcript_windows=transcript_windows, terms=r.negative_keywords),
            audio_loudness_zscore=None,
            crowd_spike_flag=bool(audio_spike),
            commentator_spike_flag=bool(commentator_spike),
            scene_change_nearby=scene_near,
            replay_like_flag=bool(replay_flag),
            scoreboard_changed_flag=bool(scoreboard_changed),
            current_match_minute=match_minute,
            late_game_flag=bool(late_game_flag),
            ocr_confidence=ocr_confidence,
            visual_tag_hits=visual_tags,
        )
        ws, passed, eff_th = score_window_raw(wf, r, scoring=cfg.scoring, ocr_score_samples=int(ocr_score_samples_total))

        # Audio-shape bonus helps miss/save separation and goal patterns.
        bonus = 0.0
        if audio_shape.get("silence_to_spike"):
            bonus += 6.0
        if audio_shape.get("spike_to_replay") and r.category_id in {"goal", "save"}:
            bonus += 6.0
        if audio_shape.get("gasp_to_replay") and r.category_id in {"miss", "save"}:
            bonus += 8.0 if r.category_id == "miss" else 4.0

        score = max(0.0, min(100.0, float(ws.normalized + bonus)))
        candidates.append(
            {
                "family": r.category_id,
                "family_name": r.category_name,
                "score": float(score),
                "score_weighted": float(ws.score),
                "passed_rule_threshold": bool(passed),
                "rule_threshold": float(eff_th),
                "matched_keywords": list(ws.matched_keywords),
                "why": list(ws.why) + ([f"shape+{bonus:.1f}"] if bonus else []),
            }
        )

    def recalc() -> tuple[list[dict], dict | None, dict | None]:
        cs = sorted(candidates, key=lambda x: (-float(x["score"]), str(x["family"])))
        w = cs[0] if cs else None
        ru = cs[1] if len(cs) > 1 else None
        return cs, w, ru

    candidates, winner, runner_up = recalc()

    # Football-specific constraints/tie-break rules for the refined family set.
    # Goal must be driven by scoreboard or strong goal phrases; audio alone isn't enough.
    goal_phrases = ["goal", "scores", "finds the net", "back of the net", "equaliser", "equalizer", "winner", "it's in", "it is in"]
    save_phrases = ["what a save", "saved", "denied", "kept it out", "brilliant stop", "fingertips"]
    miss_phrases = ["how did he miss", "should have scored", "sitter", "wide", "over the bar", "side netting", "dragged wide"]
    wood_phrases = ["off the post", "off the bar", "hits the woodwork", "woodwork"]
    pen_phrases = ["penalty", "spot kick", "points to the spot", "from the spot"]

    around = transcript_windows.get("around", "")
    full = transcript_windows.get("full", "")
    goal_hits = count_phrase_hits(full, goal_phrases)
    save_hits = count_phrase_hits(full, save_phrases)
    miss_hits = count_phrase_hits(full, miss_phrases)
    wood_hits = count_phrase_hits(full, wood_phrases)
    pen_hits = count_phrase_hits(full, pen_phrases)
    penalty_context = bool(pen_hits)

    # Penalize goal when scoreboard didn't change and there is contradiction.
    goal_c = next((c for c in candidates if c["family"] == "goal"), None)
    if goal_c:
        if not scoreboard_changed:
            # Strong contradiction: save/miss/woodwork wording.
            if save_hits or miss_hits or wood_hits:
                goal_c["score"] = max(0.0, float(goal_c["score"]) - 35.0)
                goal_c["why"].append("penalty_goal_contradiction-35")
            # If OCR is reasonably confident about no-change, require stronger goal phrases.
            # If OCR is uncertain/low-confidence, we allow transcript+replay evidence to carry more weight.
            if (not scoreboard_uncertain) and sum(goal_hits.values()) < 2:
                goal_c["score"] = max(0.0, float(goal_c["score"]) - 25.0)
                goal_c["why"].append("no_score_change_goal_penalty-25")
            # Low-confidence OCR fallback: allow a goal-like decision if transcript is strong and replay exists.
            if scoreboard_uncertain and bool(getattr(cfg.ocr, "allow_low_confidence_scoreboard_fallback", True)):
                strong_goal = sum(goal_hits.values()) >= 2 or ("goal" in around and sum(goal_hits.values()) >= 1)
                if strong_goal and replay_flag:
                    goal_c["score"] = min(100.0, float(goal_c["score"]) + 10.0)
                    goal_c["why"].append("ocr_uncertain_goal_fallback+10")
        else:
            # With scoreboard change, prefer goal strongly.
            goal_c["score"] = min(100.0, float(goal_c["score"]) + 20.0)
            goal_c["why"].append("score_change_goal_boost+20")
        candidates, winner, runner_up = recalc()

    # Penalty outcome tie-breaks.
    if penalty_context:
        # Awarded vs result: if around mentions "points to the spot" and no score change -> awarded.
        awarded_c = next((c for c in candidates if c["family"] == "penalty_awarded"), None)
        scored_c = next((c for c in candidates if c["family"] == "penalty_scored"), None)
        missed_c = next((c for c in candidates if c["family"] == "penalty_missed"), None)
        saved_c = next((c for c in candidates if c["family"] == "penalty_saved"), None)

        points_hits = count_phrase_hits(around, ["points to the spot", "penalty awarded"])
        saved_hits = count_phrase_hits(full, ["penalty saved", "saved from the spot", "keeper denies him"])
        missed_hits = count_phrase_hits(full, ["missed the penalty", "wide from the spot", "puts it over", "off the post"])
        scored_hits = count_phrase_hits(full, ["scores from the spot", "converts the penalty", "penalty converted"])

        if scoreboard_changed and scored_c:
            scored_c["score"] = min(100.0, float(scored_c["score"]) + 20.0)
            scored_c["why"].append("penalty_scored_scorechange+20")
        if (not scoreboard_changed) and saved_c and saved_hits:
            saved_c["score"] = min(100.0, float(saved_c["score"]) + 15.0)
            saved_c["why"].append("penalty_saved_phrase+15")
        if (not scoreboard_changed) and missed_c and missed_hits:
            missed_c["score"] = min(100.0, float(missed_c["score"]) + 15.0)
            missed_c["why"].append("penalty_missed_phrase+15")
        if (not scoreboard_changed) and awarded_c and points_hits:
            awarded_c["score"] = min(100.0, float(awarded_c["score"]) + 15.0)
            awarded_c["why"].append("penalty_awarded_points+15")
        candidates, winner, runner_up = recalc()

        # Choose the most consistent penalty family.
        if scoreboard_changed and scored_c:
            winner = scored_c
        elif (not scoreboard_changed) and saved_hits and saved_c:
            winner = saved_c
        elif (not scoreboard_changed) and missed_hits and missed_c:
            winner = missed_c
        elif (not scoreboard_changed) and points_hits and awarded_c:
            winner = awarded_c

    # Big save vs missed goal disambiguation (no score change)
    if not scoreboard_changed and candidates:
        save_c = next((c for c in candidates if c["family"] == "big_save"), None)
        miss_c = next((c for c in candidates if c["family"] == "missed_goal"), None)
        if save_c and save_hits and (not miss_hits or float(save_c["score"]) >= float(miss_c["score"]) + 2.0 if miss_c else True):
            winner = save_c
        if miss_c and miss_hits and (not save_hits or float(miss_c["score"]) >= float(save_c["score"]) + 2.0 if save_c else True):
            winner = miss_c

    # Cards disambiguation.
    red_c = next((c for c in candidates if c["family"] == "red_card"), None)
    yellow_c = next((c for c in candidates if c["family"] == "yellow_card"), None)
    if red_c or yellow_c:
        red_hits = count_phrase_hits(around, ["red card", "sent off"])
        yel_hits = count_phrase_hits(around, ["yellow card", "booked"])
        if red_hits and red_c:
            winner = red_c
        elif yel_hits and yellow_c:
            winner = yellow_c

    # Fighting scenes should win over generic loud moments when explicit phrases appear.
    fight_c = next((c for c in candidates if c["family"] == "fighting_scene"), None)
    if fight_c and count_phrase_hits(full, ["pushing and shoving", "altercation", "tempers flare", "melee", "squaring up"]):
        winner = fight_c

    # Final scoreboard-driven preference:
    # If the scoreboard changed and we're not in a penalty outcome/card/fight moment, prefer goal.
    if scoreboard_changed and not penalty_context:
        if winner and str(winner.get("family")) not in {"red_card", "yellow_card", "fighting_scene"}:
            if goal_c:
                winner = goal_c

    debug = {
        "top_candidates": candidates[:5],
        "winner": winner,
        "runner_up": runner_up,
        "margin": float(winner["score"] - runner_up["score"]) if winner and runner_up else None,
        "matched_goal_phrases": list(goal_hits.keys()),
        "matched_save_phrases": list(save_hits.keys()),
        "matched_miss_phrases": list(miss_hits.keys()),
        "matched_penalty_phrases": list(pen_hits.keys()),
        "penalty_context_flag": bool(penalty_context),
    }
    return {"winner": winner, "candidates": candidates, "debug": debug}


def assign_secondary_tags(
    *,
    secondary_rules: list[CategoryRule],
    cfg: AppConfig,
    transcript_text: str,
    audio_spike: bool,
    commentator_spike: bool,
    replay_flag: bool,
    scoreboard_changed: bool,
    match_minute: int | None,
    scene_density: float | None,
    ocr_confidence: float | None,
    limit: int = 5,
) -> list[tuple[str, float, list[str]]]:
    """
    Secondary tags/categories are scored at the *event level* using the existing rules table.
    Returns list of (category_id, weighted_score, why).
    """
    all_kw_terms = sorted({t for r in secondary_rules if r.enabled for t in (r.transcript_keywords or []) if t})
    all_neg_terms = sorted({t for r in secondary_rules if r.enabled for t in (r.negative_keywords or []) if t})

    def count_terms(text: str, terms: list[str]) -> dict[str, int]:
        t = (text or "").lower()
        hits: dict[str, int] = {}
        for term in terms:
            tl = (term or "").lower().strip()
            if tl and tl in t:
                hits[term] = hits.get(term, 0) + 1
        return hits

    late = bool(match_minute is not None and match_minute >= int(cfg.features.late_game_minute))
    scene_near = bool(scene_density is not None and scene_density >= 0.20)  # heuristic: many cuts => replay/celebration

    wf = WindowFeatures(
        window=Window(start=0.0, end=0.0),
        transcript_text=transcript_text,
        transcript_keyword_hits=count_terms(transcript_text, all_kw_terms),
        transcript_negative_hits=count_terms(transcript_text, all_neg_terms),
        audio_loudness_zscore=None,
        crowd_spike_flag=bool(audio_spike),
        commentator_spike_flag=bool(commentator_spike),
        scene_change_nearby=scene_near,
        replay_like_flag=bool(replay_flag),
        scoreboard_changed_flag=bool(scoreboard_changed),
        current_match_minute=match_minute,
        late_game_flag=late,
        ocr_confidence=ocr_confidence,
        visual_tag_hits={"replay": 1} if replay_flag else {},
    )

    scored: list[tuple[str, float, list[str]]] = []
    # Use event-level scoring by reusing `score_window` against the pseudo event window.
    for rule in secondary_rules:
        ws = score_window(wf, rule, scoring=cfg.scoring, ocr_score_samples=9999)
        if ws is None:
            continue
        scored.append((rule.category_id, float(ws.score), list(ws.why)))
    scored.sort(key=lambda x: -x[1])
    return scored[: int(limit)]


def build_football_event(
    *,
    cand: EventCandidate,
    timeline: list[EventnessSample],
    segments: list[TranscriptSegment],
    scenes: list[Scene],
    ocr_samples: list[OCRSample],
    primary_rules: list[CategoryRule],
    secondary_rules: list[CategoryRule],
    cfg: AppConfig,
) -> FootballEvent | None:
    start = float(cand.start_sec)
    end = float(cand.end_sec)
    peak = float(cand.peak_time)
    w = Window(start=start, end=end)
    text_full = transcript_text_for_window(w, segments)
    phrase_win = float(getattr(cfg.classification, "phrase_match_window_sec", 10.0) or 10.0)
    around_half = max(2.0, phrase_win / 2.0)
    around_w = Window(start=max(0.0, peak - around_half), end=min(end, peak + around_half))
    pre_w = Window(start=max(0.0, peak - 12.0), end=min(end, peak - 2.0))
    post_w = Window(start=max(start, peak + 2.0), end=min(end, peak + 14.0))
    transcript_windows = {
        "pre": transcript_text_for_window(pre_w, segments),
        "around": transcript_text_for_window(around_w, segments),
        "post": transcript_text_for_window(post_w, segments),
        "full": text_full,
    }

    # Stable scoreboard summary (majority vote) around peak.
    # Use windows around the peak to avoid pre-event graphics and early replays.
    before_state = stable_score_state(
        ocr_samples,
        t0=max(0.0, peak - 22.0),
        t1=max(0.0, peak - 3.0),
        min_samples=3,
        majority_ratio=0.7,
        min_conf=float(getattr(cfg.ocr, "min_scoreboard_confidence", 0.3)),
    )
    after_state = stable_score_state(
        ocr_samples,
        t0=peak + 3.0,
        t1=peak + 28.0,
        min_samples=3,
        majority_ratio=0.7,
        min_conf=float(getattr(cfg.ocr, "min_scoreboard_confidence", 0.3)),
    )
    delta = compare_before_after(before_state, after_state)
    sb_before = (before_state.home, before_state.away)
    sb_after = (after_state.home, after_state.away)
    sb_changed = bool(delta.changed)
    ocr_uncertain = bool(before_state.uncertain or after_state.uncertain)
    # Total parseable score samples above confidence threshold (used by scoring.auto strictness).
    min_conf = float(getattr(cfg.ocr, "min_scoreboard_confidence", 0.3))
    ocr_score_samples_total = sum(
        1
        for s in ocr_samples
        if s.home_score is not None and s.away_score is not None and s.confidence is not None and float(s.confidence) >= min_conf
    )
    minute = None
    ocr_conf = None
    # nearest OCR around peak for minute/conf
    if ocr_samples:
        near = min(ocr_samples, key=lambda s: abs(s.t - peak))
        minute = near.match_minute
        ocr_conf = near.confidence

    # replay flag around peak
    replay_flag = replay_like_at(peak, scenes, ReplayHeuristicConfig(lookahead_sec=cfg.features.replay_lookahead_sec, short_scene_sec=cfg.features.replay_short_scene_sec, min_short_scenes=cfg.features.replay_min_short_scenes)) if scenes else False

    dens = _scene_density(scenes, start, end)
    aud = _audio_summary(timeline, start, end)
    audio_shape = {
        "silence_to_spike": bool(any("silence_to_spike" in s.components for s in timeline if abs(s.t - peak) <= 1.0)),
        "spike_to_replay": bool(any("spike_to_replay" in s.components for s in timeline if abs(s.t - peak) <= 1.0)),
        "gasp_to_replay": bool(any("gasp_to_replay" in s.components for s in timeline if abs(s.t - peak) <= 1.0)),
    }

    audio_spike_count = int(aud.spike_count)
    audio_spike = bool(audio_spike_count > 0)
    commentator_spike = audio_spike and ("!" in (transcript_windows.get("around", "") or "") or bool(transcript_windows.get("around", "").strip()))
    late_game = bool(minute is not None and minute >= int(cfg.features.late_game_minute))

    decision = score_primary_families(
        primary_rules=primary_rules,
        cfg=cfg,
        transcript_windows=transcript_windows,
        scoreboard_changed=sb_changed,
        scoreboard_uncertain=ocr_uncertain,
        replay_flag=replay_flag,
        audio_spike=audio_spike,
        commentator_spike=commentator_spike,
        late_game_flag=late_game,
        match_minute=minute,
        audio_shape=audio_shape,
        scene_density=dens,
        ocr_confidence=ocr_conf,
        ocr_score_samples_total=int(ocr_score_samples_total),
    )
    winner = decision.get("winner")
    candidate_threshold = float(getattr(cfg.classification, "candidate_threshold", 50.0))
    export_threshold = float(getattr(cfg.classification, "export_threshold", 60.0))
    allow_unknown = bool(getattr(cfg.classification, "allow_unknown_events", True))

    if not winner:
        # Keep a review candidate so segmentation can be inspected in the report.
        return FootballEvent(
            event_id=cand.event_id,
            peak_time=peak,
            start_sec=start,
            end_sec=end,
            primary_family="review_candidate",  # type: ignore[arg-type]
            status="review_candidate",
            exportable=False,
            rejection_reason="no_primary_candidates",
            secondary_tags=[],
            family_score=0.0,
            top_alternative_families=[],
            tag_scores=[],
            confidence=0.0,
            why_selected="no_primary_candidates",
            matched_keywords=[],
            transcript_hits={},
            audio_summary=aud,
            scoreboard_before=sb_before,
            scoreboard_after=sb_after,
            scoreboard_changed_flag=bool(sb_changed),
            replay_flag=bool(replay_flag),
            scene_density=dens,
            visual_tag_hits={},
            debug={
                "peak_eventness": {"score": float(cand.peak_score), "components": dict(cand.components)},
                "transcript_windows": transcript_windows,
                "scoreboard": {
                    "before": sb_before,
                    "after": sb_after,
                    "changed": bool(sb_changed),
                    "uncertain": bool(ocr_uncertain),
                },
                "family_candidates": decision.get("candidates", [])[:10],
            },
            rank=None,
            clip_start_sec=0.0,
            clip_end_sec=0.0,
        )

    primary = str(winner["family"])
    family_score = float(winner["score"])
    conf = _clamp01(family_score / 100.0)
    why_parts = list(winner.get("why", []))
    matched_kw = sorted(set(winner.get("matched_keywords", [])))

    tag_scores = assign_secondary_tags(
        secondary_rules=secondary_rules,
        cfg=cfg,
        transcript_text=text_full,
        audio_spike=audio_spike,
        commentator_spike=commentator_spike,
        replay_flag=replay_flag,
        scoreboard_changed=sb_changed,
        match_minute=minute,
        scene_density=dens,
        ocr_confidence=ocr_conf,
        limit=6,
    )
    secondary = [cid for cid, _, _ in tag_scores]
    # Enforce goal-only tags.
    goal_only = {"hat_trick"}
    if primary != "goal":
        secondary = [t for t in secondary if t not in goal_only]

    # equalizer + winning_goal normally only attach to goal or penalty_scored.
    goal_or_pen_scored_only = {"equalizer", "winning_goal"}
    if primary not in {"goal", "penalty_scored"}:
        secondary = [t for t in secondary if t not in goal_or_pen_scored_only]

    why = "; ".join(why_parts) if why_parts else "primary_selected"
    top_alts = []
    for c in decision.get("candidates", [])[1:4]:
        top_alts.append({"family": str(c["family"]), "score": float(c["score"])})
    tag_score_rows = [{"tag": cid, "score": float(sc)} for cid, sc, _ in tag_scores]

    # Status / export gating.
    status = "accepted" if family_score >= candidate_threshold else "rejected"
    rejection_reason = ""
    if family_score < candidate_threshold:
        rejection_reason = f"below_candidate_threshold<{candidate_threshold:.1f}"
        if allow_unknown:
            status = "review_candidate"
            primary = "review_candidate"
            secondary = []

    # If OCR is uncertain, don't silently drop: mark uncertain for goal-like families without a confirmed score change.
    if status == "accepted" and ocr_uncertain and (primary in {"goal", "penalty_scored"} or str(winner.get("family")) in {"goal", "penalty_scored"}):
        if not sb_changed:
            status = "uncertain"
            if not rejection_reason:
                rejection_reason = "scoreboard_uncertain"

    exportable = bool(
        status in {"accepted", "uncertain"}
        and family_score >= export_threshold
        and conf >= float(getattr(cfg.classification, "min_primary_confidence", 0.0))
        and primary != "review_candidate"
    )
    if not exportable and status in {"accepted", "uncertain"} and family_score < export_threshold:
        rejection_reason = f"below_export_threshold<{export_threshold:.1f}"

    return FootballEvent(
        event_id=cand.event_id,
        peak_time=peak,
        start_sec=start,
        end_sec=end,
        primary_family=primary,  # type: ignore[arg-type]
        status=status,
        exportable=bool(exportable),
        rejection_reason=rejection_reason,
        secondary_tags=secondary,
        family_score=family_score,
        top_alternative_families=top_alts,
        tag_scores=tag_score_rows,
        confidence=float(conf),
        why_selected=why,
        matched_keywords=matched_kw,
        transcript_hits=_term_hits_over_windows(transcript_windows=transcript_windows, terms=matched_kw),
        audio_summary=aud,
        scoreboard_before=sb_before,
        scoreboard_after=sb_after,
        scoreboard_changed_flag=bool(sb_changed),
        replay_flag=bool(replay_flag),
        scene_density=dens,
        visual_tag_hits={},
        debug={
            "peak_eventness": {"score": float(cand.peak_score), "components": dict(cand.components)},
            "transcript_windows": transcript_windows,
            "audio_shape": audio_shape,
            "audio_summary": {"max_z": aud.max_z, "mean_z": aud.mean_z, "spike_count": aud.spike_count},
            "scoreboard": {
                "before": sb_before,
                "after": sb_after,
                "delta_home": delta.delta_home,
                "delta_away": delta.delta_away,
                "changed": bool(sb_changed),
                "uncertain": bool(ocr_uncertain),
                "conf_before": before_state.confidence,
                "conf_after": after_state.confidence,
                "samples_before": before_state.samples_used,
                "samples_after": after_state.samples_used,
                "ocr_conf_near_peak": ocr_conf,
                "minute": minute,
            },
            "primary_decision": decision.get("debug"),
            "family_candidates": decision.get("candidates", [])[:8],
            "secondary_tag_scores": [{"tag_id": cid, "score": sc, "why": wh} for cid, sc, wh in tag_scores],
        },
        rank=None,
        clip_start_sec=0.0,
        clip_end_sec=0.0,
    )


def family_clip_config(cfg: AppConfig, family: str) -> FamilyClipConfig:
    if cfg.family_clips and family in cfg.family_clips:
        return cfg.family_clips[family]
    return FamilyClipConfig()


def rank_events(events: list[FootballEvent]) -> list[FootballEvent]:
    ranked = sorted(events, key=lambda e: (-float(e.confidence), -float(e.audio_summary.spike_count), e.start_sec))
    out: list[FootballEvent] = []
    for i, e in enumerate(ranked, start=1):
        out.append(FootballEvent(**{**e.__dict__, "rank": i}))  # type: ignore[arg-type]
    return out


def dedup_events(events: list[FootballEvent], *, iou_threshold: float) -> list[FootballEvent]:
    def iou(a0: float, a1: float, b0: float, b1: float) -> float:
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        union = max(a1, b1) - min(a0, b0)
        return 0.0 if union <= 0 else inter / union

    kept: list[FootballEvent] = []
    for e in sorted(events, key=lambda x: (-x.confidence, x.start_sec)):
        dup = False
        for k in kept:
            if iou(e.start_sec, e.end_sec, k.start_sec, k.end_sec) >= float(iou_threshold):
                dup = True
                break
        if not dup:
            kept.append(e)
    return sorted(kept, key=lambda x: x.start_sec)
