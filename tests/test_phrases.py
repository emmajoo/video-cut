from __future__ import annotations

from src.utils.phrases import count_phrase_hits


def test_phrase_hits_allow_punctuation_and_spacing() -> None:
    text = "What a... STRIKE!!! Absolutely unbelievable."
    hits = count_phrase_hits(text, ["what a strike", "unbelievable"])
    assert hits.get("what a strike", 0) >= 1
    assert hits.get("unbelievable", 0) >= 1

