from __future__ import annotations

from dataclasses import dataclass

from .models import Scene


@dataclass(frozen=True)
class ReplayHeuristicConfig:
    lookahead_sec: float = 20.0
    short_scene_sec: float = 3.0
    min_short_scenes: int = 3


def scene_cut_distance_sec(t: float, scenes: list[Scene]) -> float | None:
    if not scenes:
        return None
    # Scene boundaries are the start of each scene (except 0) and the end of each scene.
    boundaries: list[float] = []
    for s in scenes:
        boundaries.append(s.start)
        boundaries.append(s.end)
    return min(abs(t - b) for b in boundaries)


def replay_like_at(t: float, scenes: list[Scene], cfg: ReplayHeuristicConfig) -> bool:
    if not scenes:
        return False
    end_t = t + cfg.lookahead_sec
    short = 0
    for s in scenes:
        if s.start < t:
            continue
        if s.start > end_t:
            break
        if s.duration <= cfg.short_scene_sec:
            short += 1
            if short >= cfg.min_short_scenes:
                return True
    return False
