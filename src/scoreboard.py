from __future__ import annotations

from dataclasses import dataclass

from .models import OCRSample


@dataclass(frozen=True)
class ScoreState:
    home: int | None
    away: int | None
    confidence: float | None
    samples_used: int
    uncertain: bool


def _valid_score_sample(s: OCRSample, *, min_conf: float | None) -> bool:
    if s.home_score is None or s.away_score is None:
        return False
    if min_conf is None:
        return True
    if s.confidence is None:
        return False
    return float(s.confidence) >= float(min_conf)


def stable_score_state(
    ocr_samples: list[OCRSample],
    *,
    t0: float,
    t1: float,
    min_samples: int = 3,
    majority_ratio: float = 0.7,
    min_conf: float | None = 0.15,
) -> ScoreState:
    """
    Aggregate scoreboard samples between [t0,t1] into a stable score state using majority vote.
    If not enough stable samples, returns uncertain=True.
    """
    if not ocr_samples:
        return ScoreState(home=None, away=None, confidence=None, samples_used=0, uncertain=True)

    t0f, t1f = float(min(t0, t1)), float(max(t0, t1))
    window = [s for s in ocr_samples if t0f <= float(s.t) <= t1f and _valid_score_sample(s, min_conf=min_conf)]
    if len(window) < int(min_samples):
        return ScoreState(home=None, away=None, confidence=None, samples_used=len(window), uncertain=True)

    # Majority vote over (home,away).
    counts: dict[tuple[int, int], int] = {}
    confs: dict[tuple[int, int], list[float]] = {}
    for s in window:
        key = (int(s.home_score), int(s.away_score))
        counts[key] = counts.get(key, 0) + 1
        if s.confidence is not None:
            confs.setdefault(key, []).append(float(s.confidence))

    best = max(counts.items(), key=lambda kv: kv[1])[0]
    best_n = counts[best]
    ratio = best_n / max(1, len(window))
    if ratio < float(majority_ratio):
        return ScoreState(home=None, away=None, confidence=None, samples_used=len(window), uncertain=True)

    avg_conf = None
    if confs.get(best):
        avg_conf = sum(confs[best]) / len(confs[best])
    return ScoreState(home=best[0], away=best[1], confidence=avg_conf, samples_used=len(window), uncertain=False)


@dataclass(frozen=True)
class ScoreDelta:
    before: ScoreState
    after: ScoreState
    changed: bool
    delta_home: int | None
    delta_away: int | None


def compare_before_after(before: ScoreState, after: ScoreState) -> ScoreDelta:
    if before.uncertain or after.uncertain:
        return ScoreDelta(before=before, after=after, changed=False, delta_home=None, delta_away=None)
    if before.home is None or before.away is None or after.home is None or after.away is None:
        return ScoreDelta(before=before, after=after, changed=False, delta_home=None, delta_away=None)
    changed = (before.home, before.away) != (after.home, after.away)
    return ScoreDelta(
        before=before,
        after=after,
        changed=bool(changed),
        delta_home=int(after.home - before.home),
        delta_away=int(after.away - before.away),
    )

