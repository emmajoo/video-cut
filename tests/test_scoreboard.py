from __future__ import annotations

from src.models import OCRSample
from src.scoreboard import compare_before_after, stable_score_state


def test_stable_score_state_majority_vote_and_uncertain() -> None:
    ocr = [
        OCRSample(t=1.0, raw_text="", home_score=1, away_score=0, confidence=0.5),
        OCRSample(t=2.0, raw_text="", home_score=1, away_score=0, confidence=0.5),
        OCRSample(t=3.0, raw_text="", home_score=2, away_score=0, confidence=0.5),
    ]
    st = stable_score_state(ocr, t0=0.0, t1=4.0, min_samples=3, majority_ratio=0.7, min_conf=0.2)
    assert st.uncertain is True  # only 2/3 majority = 0.66 < 0.7

    ocr2 = ocr + [OCRSample(t=4.0, raw_text="", home_score=1, away_score=0, confidence=0.5)]
    st2 = stable_score_state(ocr2, t0=0.0, t1=5.0, min_samples=3, majority_ratio=0.7, min_conf=0.2)
    assert st2.uncertain is False
    assert (st2.home, st2.away) == (1, 0)


def test_compare_before_after_delta() -> None:
    before = stable_score_state(
        [
            OCRSample(t=1.0, raw_text="", home_score=1, away_score=1, confidence=0.5),
            OCRSample(t=2.0, raw_text="", home_score=1, away_score=1, confidence=0.5),
            OCRSample(t=3.0, raw_text="", home_score=1, away_score=1, confidence=0.5),
        ],
        t0=0.0,
        t1=4.0,
        min_samples=3,
        majority_ratio=0.7,
        min_conf=0.2,
    )
    after = stable_score_state(
        [
            OCRSample(t=10.0, raw_text="", home_score=2, away_score=1, confidence=0.5),
            OCRSample(t=11.0, raw_text="", home_score=2, away_score=1, confidence=0.5),
            OCRSample(t=12.0, raw_text="", home_score=2, away_score=1, confidence=0.5),
        ],
        t0=9.0,
        t1=13.0,
        min_samples=3,
        majority_ratio=0.7,
        min_conf=0.2,
    )
    d = compare_before_after(before, after)
    assert d.changed is True
    assert d.delta_home == 1
    assert d.delta_away == 0

