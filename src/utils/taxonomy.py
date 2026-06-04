from __future__ import annotations

import logging
from pathlib import Path

from ..models import CategoryRule

logger = logging.getLogger(__name__)


def _split_terms(s: object) -> list[str]:
    if s is None:
        return []
    s = str(s).strip()
    if not s or s.lower() in {"nan", "none"}:
        return []
    parts = [p.strip() for p in s.replace(";", "|").replace(",", "|").split("|")]
    return [p for p in parts if p]


def _to_bool(x: object) -> bool:
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in {"1", "true", "yes", "y"}


def _to_float(x: object, default: float) -> float:
    if x is None:
        return default
    try:
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none"}:
            return default
        return float(s)
    except Exception:
        return default


def _to_optional_float(x: object) -> float | None:
    if x is None:
        return None
    try:
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none"}:
            return None
        return float(s)
    except Exception:
        return None


def _to_optional_bool(x: object) -> bool | None:
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if not s or s in {"nan", "none"}:
        return None
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return None


def _bool_or_points(x: object) -> tuple[bool, float | None]:
    """
    Interpret a cell that might be:
      - boolean-ish: true/false/1/0
      - numeric-ish: 6, 10.0 (meaning explicit points)
    Returns (enabled, points_override).
    """
    b = _to_optional_bool(x)
    if b is not None:
        return bool(b), None
    f = _to_optional_float(x)
    if f is not None:
        return True, float(f)
    return False, None


def load_taxonomy(path: str | Path) -> list[CategoryRule]:
    """
    Load a taxonomy rules table from CSV (default) or Excel (.xlsx/.xls).

    Excel requires: `pip install -e '.[excel]'` (openpyxl).
    """
    path = Path(path)
    suffix = path.suffix.lower()

    import pandas as pd  # type: ignore

    try:
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
    except ImportError as e:  # pragma: no cover
        if suffix in {".xlsx", ".xls"}:
            raise ImportError("Excel taxonomy requires openpyxl. Install: pip install -r requirements.txt (or pip install openpyxl).") from e
        raise

    rules: list[CategoryRule] = []
    for _, r in df.iterrows():
        rule = CategoryRule(
            category_id=str(r["category_id"]).strip(),
            category_name=str(r.get("category_name", r["category_id"])).strip(),
            transcript_keywords=_split_terms(r.get("transcript_keywords")),
            negative_keywords=_split_terms(r.get("negative_keywords")),
            audio_cues=_split_terms(r.get("audio_cues")),
            visual_cues=_split_terms(r.get("visual_cues")),
            scoreboard_change_required=_to_bool(r.get("scoreboard_change_required", False)),
            replay_bonus=_to_bool(r.get("replay_bonus", False)),
            late_minute_bonus=_to_bool(r.get("late_minute_bonus", False)),
            min_match_minute=int(r.get("min_match_minute")) if pd.notna(r.get("min_match_minute")) else None,
            max_match_minute=int(r.get("max_match_minute")) if pd.notna(r.get("max_match_minute")) else None,
            score_weight=_to_float(r.get("score_weight", 100.0), 100.0),
            threshold=_to_float(r.get("threshold", 60.0), 60.0),
            pre_roll_sec=float(r.get("pre_roll_sec", 10.0) or 10.0),
            post_roll_sec=float(r.get("post_roll_sec", 20.0) or 20.0),
            target_clip_sec=float(r.get("target_clip_sec", 30.0) or 30.0),
            enabled=_to_bool(r.get("enabled", True)),
        )
        if rule.category_id:
            rules.append(rule)

    logger.info("Loaded taxonomy rules=%d from %s", len(rules), path)
    return rules


def load_primary_families(path: str | Path) -> list[CategoryRule]:
    """
    Load primary-family rules from CSV/Excel.

    Expected columns:
      family_id,family_name,transcript_keywords,negative_keywords,audio_cues,visual_cues,
      scoreboard_change_required,scoreboard_change_bonus,replay_bonus,late_minute_bonus,
      min_match_minute,max_match_minute,score_weight,threshold,pre_roll_sec,post_roll_sec,
      target_clip_sec,enabled

    Note: In v1, we map these onto CategoryRule so we can reuse the scoring engine.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    import pandas as pd  # type: ignore

    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    rules: list[CategoryRule] = []
    for _, r in df.iterrows():
        family_id = str(r.get("family_id", "")).strip()
        if not family_id:
            continue
        replay_enabled, replay_points = _bool_or_points(r.get("replay_bonus", False))
        late_enabled, late_points = _bool_or_points(r.get("late_minute_bonus", False))
        rule = CategoryRule(
            category_id=family_id,
            category_name=str(r.get("family_name", family_id)).strip(),
            transcript_keywords=_split_terms(r.get("transcript_keywords")),
            negative_keywords=_split_terms(r.get("negative_keywords")),
            audio_cues=_split_terms(r.get("audio_cues")),
            visual_cues=_split_terms(r.get("visual_cues")),
            scoreboard_change_required=_to_bool(r.get("scoreboard_change_required", False)),
            scoreboard_change_bonus=_to_optional_float(r.get("scoreboard_change_bonus", None)),
            replay_bonus=bool(replay_enabled),
            replay_bonus_points=replay_points,
            late_minute_bonus=bool(late_enabled),
            late_minute_bonus_points=late_points,
            min_match_minute=int(r.get("min_match_minute")) if pd.notna(r.get("min_match_minute")) else None,
            max_match_minute=int(r.get("max_match_minute")) if pd.notna(r.get("max_match_minute")) else None,
            score_weight=_to_float(r.get("score_weight", 100.0), 100.0),
            threshold=_to_float(r.get("threshold", 60.0), 60.0),
            pre_roll_sec=float(r.get("pre_roll_sec", 10.0) or 10.0),
            post_roll_sec=float(r.get("post_roll_sec", 20.0) or 20.0),
            target_clip_sec=float(r.get("target_clip_sec", 30.0) or 30.0),
            enabled=_to_bool(r.get("enabled", True)),
        )
        rules.append(rule)

    logger.info("Loaded primary families=%d from %s", len(rules), path)
    return rules


def load_secondary_tags(path: str | Path) -> list[CategoryRule]:
    """
    Load secondary tag rules from CSV/Excel.

    Expected columns:
      tag_id,tag_name,transcript_keywords,negative_keywords,audio_cues,visual_cues,
      late_minute_bonus,score_weight,threshold,enabled
    """
    path = Path(path)
    suffix = path.suffix.lower()

    import pandas as pd  # type: ignore

    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    rules: list[CategoryRule] = []
    for _, r in df.iterrows():
        tag_id = str(r.get("tag_id", "")).strip()
        if not tag_id:
            continue
        late_enabled, late_points = _bool_or_points(r.get("late_minute_bonus", False))
        rule = CategoryRule(
            category_id=tag_id,
            category_name=str(r.get("tag_name", tag_id)).strip(),
            transcript_keywords=_split_terms(r.get("transcript_keywords")),
            negative_keywords=_split_terms(r.get("negative_keywords")),
            audio_cues=_split_terms(r.get("audio_cues")),
            visual_cues=_split_terms(r.get("visual_cues")),
            scoreboard_change_required=False,
            replay_bonus=_to_bool(r.get("replay_bonus", False)),
            late_minute_bonus=bool(late_enabled),
            late_minute_bonus_points=late_points,
            min_match_minute=None,
            max_match_minute=None,
            score_weight=_to_float(r.get("score_weight", 100.0), 100.0),
            threshold=_to_float(r.get("threshold", 60.0), 60.0),
            pre_roll_sec=0.0,
            post_roll_sec=0.0,
            target_clip_sec=0.0,
            enabled=_to_bool(r.get("enabled", True)),
        )
        rules.append(rule)

    logger.info("Loaded secondary tags=%d from %s", len(rules), path)
    return rules


def dump_taxonomy_csv(path: str | Path, rules: list[CategoryRule]) -> str:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "category_id",
        "category_name",
        "transcript_keywords",
        "negative_keywords",
        "audio_cues",
        "visual_cues",
        "scoreboard_change_required",
        "replay_bonus",
        "late_minute_bonus",
        "min_match_minute",
        "max_match_minute",
        "score_weight",
        "threshold",
        "pre_roll_sec",
        "post_roll_sec",
        "target_clip_sec",
        "enabled",
    ]

    def join_terms(terms: list[str]) -> str:
        return "|".join([t for t in terms if t])

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rules:
            w.writerow(
                {
                    "category_id": r.category_id,
                    "category_name": r.category_name,
                    "transcript_keywords": join_terms(r.transcript_keywords),
                    "negative_keywords": join_terms(r.negative_keywords),
                    "audio_cues": join_terms(r.audio_cues),
                    "visual_cues": join_terms(r.visual_cues),
                    "scoreboard_change_required": "true" if r.scoreboard_change_required else "false",
                    "replay_bonus": "true" if r.replay_bonus else "false",
                    "late_minute_bonus": "true" if r.late_minute_bonus else "false",
                    "min_match_minute": "" if r.min_match_minute is None else str(r.min_match_minute),
                    "max_match_minute": "" if r.max_match_minute is None else str(r.max_match_minute),
                    "score_weight": str(r.score_weight),
                    "threshold": str(r.threshold),
                    "pre_roll_sec": str(r.pre_roll_sec),
                    "post_roll_sec": str(r.post_roll_sec),
                    "target_clip_sec": str(r.target_clip_sec),
                    "enabled": "true" if r.enabled else "false",
                }
            )

    return str(path)


def dump_primary_families_csv(path: str | Path, rules: list[CategoryRule]) -> str:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "family_id",
        "family_name",
        "transcript_keywords",
        "negative_keywords",
        "audio_cues",
        "visual_cues",
        "scoreboard_change_required",
        "scoreboard_change_bonus",
        "replay_bonus",
        "late_minute_bonus",
        "min_match_minute",
        "max_match_minute",
        "score_weight",
        "threshold",
        "pre_roll_sec",
        "post_roll_sec",
        "target_clip_sec",
        "enabled",
    ]

    def join_terms(terms: list[str]) -> str:
        return "|".join([t for t in terms if t])

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rules:
            w.writerow(
                {
                    "family_id": r.category_id,
                    "family_name": r.category_name,
                    "transcript_keywords": join_terms(r.transcript_keywords),
                    "negative_keywords": join_terms(r.negative_keywords),
                    "audio_cues": join_terms(r.audio_cues),
                    "visual_cues": join_terms(r.visual_cues),
                    "scoreboard_change_required": "true" if r.scoreboard_change_required else "false",
                    "scoreboard_change_bonus": "" if r.scoreboard_change_bonus is None else str(r.scoreboard_change_bonus),
                    "replay_bonus": "true" if r.replay_bonus else "false",
                    "late_minute_bonus": "true" if r.late_minute_bonus else "false",
                    "min_match_minute": "" if r.min_match_minute is None else str(r.min_match_minute),
                    "max_match_minute": "" if r.max_match_minute is None else str(r.max_match_minute),
                    "score_weight": str(r.score_weight),
                    "threshold": str(r.threshold),
                    "pre_roll_sec": str(r.pre_roll_sec),
                    "post_roll_sec": str(r.post_roll_sec),
                    "target_clip_sec": str(r.target_clip_sec),
                    "enabled": "true" if r.enabled else "false",
                }
            )
    return str(path)


def dump_secondary_tags_csv(path: str | Path, rules: list[CategoryRule]) -> str:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "tag_id",
        "tag_name",
        "transcript_keywords",
        "negative_keywords",
        "audio_cues",
        "visual_cues",
        "late_minute_bonus",
        "score_weight",
        "threshold",
        "enabled",
    ]

    def join_terms(terms: list[str]) -> str:
        return "|".join([t for t in terms if t])

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rules:
            w.writerow(
                {
                    "tag_id": r.category_id,
                    "tag_name": r.category_name,
                    "transcript_keywords": join_terms(r.transcript_keywords),
                    "negative_keywords": join_terms(r.negative_keywords),
                    "audio_cues": join_terms(r.audio_cues),
                    "visual_cues": join_terms(r.visual_cues),
                    "late_minute_bonus": "true" if r.late_minute_bonus else "false",
                    "score_weight": str(r.score_weight),
                    "threshold": str(r.threshold),
                    "enabled": "true" if r.enabled else "false",
                }
            )
    return str(path)
