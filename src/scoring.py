from __future__ import annotations

import logging
from dataclasses import asdict

from .config import ScoringConfig, ScoringWeights
from .models import CategoryRule, WindowFeatures, WindowScore

logger = logging.getLogger(__name__)


def _count_hits(text: str, terms: list[str]) -> dict[str, int]:
    if not text:
        return {}
    t = text.lower()
    hits: dict[str, int] = {}
    for term in terms:
        term_l = term.lower()
        if not term_l:
            continue
        # simple substring match for MVP; can be upgraded to token matching later
        if term_l in t:
            hits[term] = hits.get(term, 0) + 1
    return hits


def score_window(
    feats: WindowFeatures,
    rule: CategoryRule,
    *,
    scoring: ScoringConfig,
    ocr_score_samples: int = 0,
) -> WindowScore | None:
    if not rule.enabled:
        return None

    weights: ScoringWeights = scoring.weights

    minute = feats.current_match_minute
    if rule.min_match_minute is not None and minute is not None and minute < rule.min_match_minute:
        return None
    if rule.max_match_minute is not None and minute is not None and minute > rule.max_match_minute:
        return None

    # Handle scoreboard-change-required in strict/soft/auto mode.
    effective_threshold = float(rule.threshold)
    if rule.scoreboard_change_required:
        mode = str(getattr(scoring, "scoreboard_required_mode", "auto")).lower().strip() or "auto"
        if mode == "auto":
            mode = "strict" if int(ocr_score_samples) >= int(getattr(scoring, "ocr_min_score_samples_for_strict", 6)) else "soft"
        if mode == "strict":
            if not feats.scoreboard_changed_flag:
                return None
        elif mode == "soft":
            delta = float(getattr(scoring, "scoreboard_relax_threshold_delta", 15.0))
            effective_threshold = max(0.0, effective_threshold - delta)
        else:
            logger.warning("Unknown scoring.scoreboard_required_mode=%s; falling back to strict.", mode)
            if not feats.scoreboard_changed_flag:
                return None

    hit_terms = [t for t in rule.transcript_keywords if feats.transcript_keyword_hits.get(t, 0) > 0]
    neg_terms = [t for t in rule.negative_keywords if feats.transcript_negative_hits.get(t, 0) > 0]
    hit_count = int(sum(feats.transcript_keyword_hits.get(t, 0) for t in rule.transcript_keywords))
    neg_count = int(sum(feats.transcript_negative_hits.get(t, 0) for t in rule.negative_keywords))

    score = 0.0  # normalized to 0-100
    why: list[str] = []
    matched: list[str] = []

    if hit_count:
        contrib = float(weights.transcript_hit) * float(hit_count)
        score += contrib
        matched.extend(sorted(hit_terms))
        why.append(f"transcript+{contrib:.1f} (hits={hit_count})")

    if neg_count:
        penalty = float(weights.negative_hit) * float(neg_count)
        score -= penalty
        why.append(f"negative-{penalty:.1f} (hits={neg_count})")

    # Audio cue contribution
    audio_contrib = 0.0
    audio_cues = {c.lower() for c in rule.audio_cues}
    if audio_cues:
        crowd_like = bool(feats.crowd_spike_flag) and any(c in audio_cues for c in {"crowd_spike", "crowd_reaction", "crowd_gasp"})
        comm_like = bool(feats.commentator_spike_flag) and ("commentator_spike" in audio_cues)
        whistle_like = bool(feats.crowd_spike_flag) and ("whistle" in audio_cues)
        if crowd_like:
            audio_contrib += float(weights.audio_cue)
            why.append(f"audio_cue+{weights.audio_cue:.1f} (crowd)")
        if comm_like:
            audio_contrib += float(weights.audio_cue)
            why.append(f"audio_cue+{weights.audio_cue:.1f} (commentator)")
        if whistle_like:
            audio_contrib += float(weights.audio_cue) * 0.5
            why.append(f"audio_cue+{weights.audio_cue * 0.5:.1f} (whistle)")
        if feats.audio_loudness_zscore is not None and feats.audio_loudness_zscore > 0:
            zc = min(5.0, float(feats.audio_loudness_zscore)) * float(weights.audio_z_per_unit)
            audio_contrib += zc
            why.append(f"audio_z+{zc:.1f} (z={feats.audio_loudness_zscore:.2f})")
    score += audio_contrib

    # Visual cue contribution (tags are heuristic in MVP).
    visual_contrib = 0.0
    for tag in rule.visual_cues:
        if feats.visual_tag_hits.get(tag, 0) > 0:
            visual_contrib += float(weights.visual_cue)
    if visual_contrib:
        score += visual_contrib
        why.append(f"visual+{visual_contrib:.1f}")

    if feats.scene_change_nearby:
        score += float(getattr(weights, "scene_change_bonus", 0.0))
        if float(getattr(weights, "scene_change_bonus", 0.0)) != 0.0:
            why.append(f"scene+{float(getattr(weights, 'scene_change_bonus', 0.0)):.1f}")

    # Scoreboard change bonus (separate from tag matching).
    if feats.scoreboard_changed_flag:
        sb_bonus = float(rule.scoreboard_change_bonus) if rule.scoreboard_change_bonus is not None else float(weights.scoreboard_change_bonus)
        score += sb_bonus
        why.append(f"scoreboard+{sb_bonus:.1f}")

    if rule.replay_bonus and feats.replay_like_flag:
        rb = float(rule.replay_bonus_points) if rule.replay_bonus_points is not None else float(weights.replay_bonus)
        score += rb
        why.append(f"replay+{rb:.1f}")

    if rule.late_minute_bonus and feats.late_game_flag:
        lb = float(rule.late_minute_bonus_points) if rule.late_minute_bonus_points is not None else float(weights.late_minute_bonus)
        score += lb
        why.append(f"late+{lb:.1f}")

    base = max(0.0, min(100.0, float(score)))
    weighted = base * (max(0.0, float(rule.score_weight)) / 100.0)
    weighted = max(0.0, min(100.0, float(weighted)))
    normalized = float(base)

    basis = str(getattr(scoring, "threshold_basis", "normalized")).lower().strip() or "normalized"
    threshold_val = float(weighted if basis == "weighted" else normalized)

    if threshold_val < float(effective_threshold):
        return None

    return WindowScore(
        window=feats.window,
        category_id=rule.category_id,
        score=float(weighted),
        normalized=float(normalized),
        matched_keywords=matched,
        why=why or ["threshold_met"],
    )


def score_window_raw(
    feats: WindowFeatures,
    rule: CategoryRule,
    *,
    scoring: ScoringConfig,
    ocr_score_samples: int = 0,
) -> tuple[WindowScore, bool, float]:
    """
    Score a rule but do NOT filter on `rule.threshold`.
    Returns: (WindowScore, passed_threshold, effective_threshold_used).
    This is used for event-level classification/debug so the report doesn't collapse to zero events.
    """
    if not rule.enabled:
        raise ValueError("score_window_raw called with disabled rule.")

    weights: ScoringWeights = scoring.weights

    minute = feats.current_match_minute
    if rule.min_match_minute is not None and minute is not None and minute < rule.min_match_minute:
        # Out-of-scope for this rule; treat as hard-zero.
        ws = WindowScore(window=feats.window, category_id=rule.category_id, score=0.0, normalized=0.0, matched_keywords=[], why=["minute_out_of_range"])
        return ws, False, float(rule.threshold)
    if rule.max_match_minute is not None and minute is not None and minute > rule.max_match_minute:
        ws = WindowScore(window=feats.window, category_id=rule.category_id, score=0.0, normalized=0.0, matched_keywords=[], why=["minute_out_of_range"])
        return ws, False, float(rule.threshold)

    effective_threshold = float(rule.threshold)
    strict_missing_penalty = 0.0
    if rule.scoreboard_change_required:
        mode = str(getattr(scoring, "scoreboard_required_mode", "auto")).lower().strip() or "auto"
        if mode == "auto":
            mode = "strict" if int(ocr_score_samples) >= int(getattr(scoring, "ocr_min_score_samples_for_strict", 6)) else "soft"
        if mode == "strict" and not feats.scoreboard_changed_flag:
            # Don't hard-drop; keep score for debug but penalize heavily.
            strict_missing_penalty = 40.0
        elif mode == "soft":
            delta = float(getattr(scoring, "scoreboard_relax_threshold_delta", 15.0))
            effective_threshold = max(0.0, effective_threshold - delta)

    hit_terms = [t for t in rule.transcript_keywords if feats.transcript_keyword_hits.get(t, 0) > 0]
    neg_terms = [t for t in rule.negative_keywords if feats.transcript_negative_hits.get(t, 0) > 0]
    hit_count = int(sum(feats.transcript_keyword_hits.get(t, 0) for t in rule.transcript_keywords))
    neg_count = int(sum(feats.transcript_negative_hits.get(t, 0) for t in rule.negative_keywords))

    score = 0.0
    why: list[str] = []
    matched: list[str] = []

    if hit_count:
        contrib = float(weights.transcript_hit) * float(hit_count)
        score += contrib
        matched.extend(sorted(hit_terms))
        why.append(f"transcript+{contrib:.1f} (hits={hit_count})")

    if neg_count:
        penalty = float(weights.negative_hit) * float(neg_count)
        score -= penalty
        why.append(f"negative-{penalty:.1f} (hits={neg_count})")

    # Audio cue contribution
    audio_contrib = 0.0
    audio_cues = {c.lower() for c in rule.audio_cues}
    if audio_cues:
        crowd_like = bool(feats.crowd_spike_flag) and any(c in audio_cues for c in {"crowd_spike", "crowd_reaction", "crowd_gasp"})
        comm_like = bool(feats.commentator_spike_flag) and ("commentator_spike" in audio_cues)
        whistle_like = bool(feats.crowd_spike_flag) and ("whistle" in audio_cues)
        if crowd_like:
            audio_contrib += float(weights.audio_cue)
            why.append(f"audio_cue+{weights.audio_cue:.1f} (crowd)")
        if comm_like:
            audio_contrib += float(weights.audio_cue)
            why.append(f"audio_cue+{weights.audio_cue:.1f} (commentator)")
        if whistle_like:
            audio_contrib += float(weights.audio_cue) * 0.5
            why.append(f"audio_cue+{weights.audio_cue * 0.5:.1f} (whistle)")
        if feats.audio_loudness_zscore is not None and feats.audio_loudness_zscore > 0:
            zc = min(5.0, float(feats.audio_loudness_zscore)) * float(weights.audio_z_per_unit)
            audio_contrib += zc
            why.append(f"audio_z+{zc:.1f} (z={feats.audio_loudness_zscore:.2f})")
    score += audio_contrib

    # Visual cue contribution
    visual_contrib = 0.0
    for tag in rule.visual_cues:
        if feats.visual_tag_hits.get(tag, 0) > 0:
            visual_contrib += float(weights.visual_cue)
    if visual_contrib:
        score += visual_contrib
        why.append(f"visual+{visual_contrib:.1f}")

    if feats.scene_change_nearby:
        score += float(getattr(weights, "scene_change_bonus", 0.0))
        if float(getattr(weights, "scene_change_bonus", 0.0)) != 0.0:
            why.append(f"scene+{float(getattr(weights, 'scene_change_bonus', 0.0)):.1f}")

    if feats.scoreboard_changed_flag:
        sb_bonus = float(rule.scoreboard_change_bonus) if rule.scoreboard_change_bonus is not None else float(weights.scoreboard_change_bonus)
        score += sb_bonus
        why.append(f"scoreboard+{sb_bonus:.1f}")

    if rule.replay_bonus and feats.replay_like_flag:
        rb = float(rule.replay_bonus_points) if rule.replay_bonus_points is not None else float(weights.replay_bonus)
        score += rb
        why.append(f"replay+{rb:.1f}")

    if rule.late_minute_bonus and feats.late_game_flag:
        lb = float(rule.late_minute_bonus_points) if rule.late_minute_bonus_points is not None else float(weights.late_minute_bonus)
        score += lb
        why.append(f"late+{lb:.1f}")

    if strict_missing_penalty:
        score -= float(strict_missing_penalty)
        why.append(f"score_required_missing-{strict_missing_penalty:.1f}")

    base = max(0.0, min(100.0, float(score)))
    weighted = base * (max(0.0, float(rule.score_weight)) / 100.0)
    weighted = max(0.0, min(100.0, float(weighted)))
    normalized = float(base)

    basis = str(getattr(scoring, "threshold_basis", "normalized")).lower().strip() or "normalized"
    threshold_val = float(weighted if basis == "weighted" else normalized)
    passed = bool(threshold_val >= float(effective_threshold))

    return (
        WindowScore(window=feats.window, category_id=rule.category_id, score=float(weighted), normalized=float(normalized), matched_keywords=matched, why=why or ["scored"]),
        passed,
        float(effective_threshold),
    )


def score_all_windows(
    windows: list[WindowFeatures],
    rules: list[CategoryRule],
    *,
    scoring: ScoringConfig,
    ocr_score_samples: int = 0,
) -> list[WindowScore]:
    out: list[WindowScore] = []
    for wf in windows:
        for rule in rules:
            s = score_window(wf, rule, scoring=scoring, ocr_score_samples=ocr_score_samples)
            if s is not None:
                out.append(s)
    logger.info("Scored window hits=%d across windows=%d", len(out), len(windows))
    return out


def taxonomy_debug_dump(rules: list[CategoryRule]) -> list[dict]:
    return [asdict(r) for r in rules]
