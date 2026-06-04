from __future__ import annotations

import re
from dataclasses import dataclass


def _normalize(s: str) -> str:
    s = (s or "").lower()
    # Keep alnum + basic punctuation used in clocks/scores; collapse whitespace.
    s = re.sub(r"[^a-z0-9\s\-\!\?']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compile_phrase_pattern(phrase: str) -> re.Pattern[str]:
    """
    Compile a multi-word phrase into a tolerant regex:
    - case-insensitive
    - word boundaries
    - allows variable whitespace/punctuation between words
    """
    p = _normalize(phrase)
    if not p:
        return re.compile(r"(?!x)x")
    words = [re.escape(w) for w in p.split(" ") if w]
    if not words:
        return re.compile(r"(?!x)x")
    # allow up to a few non-word chars between words (handles "what a... strike", etc.)
    join = r"(?:[\s\W]{0,6})"
    rx = r"\b" + join.join(words) + r"\b"
    return re.compile(rx, flags=re.IGNORECASE)


@dataclass(frozen=True)
class PhraseHit:
    phrase: str
    count: int


def count_phrase_hits(text: str, phrases: list[str]) -> dict[str, int]:
    t = _normalize(text)
    if not t:
        return {}
    hits: dict[str, int] = {}
    for ph in phrases:
        ph_n = (ph or "").strip()
        if not ph_n:
            continue
        pat = compile_phrase_pattern(ph_n)
        n = len(pat.findall(t))
        if n:
            hits[ph_n] = int(n)
    return hits

