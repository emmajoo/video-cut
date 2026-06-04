from __future__ import annotations

import logging

from .audio_features import AudioWindowFeatures, compute_audio_window_features
from .config import EventPeakDetectionConfig
from .frame_features import ReplayHeuristicConfig, replay_like_at, scene_cut_distance_sec
from .models import OCRSample, Scene, TranscriptSegment
from .models import Window
from .utils.windows import nearest_ocr_sample, transcript_text_for_window

logger = logging.getLogger(__name__)


from dataclasses import dataclass


@dataclass(frozen=True)
class EventnessSample:
    t: float
    score: float
    components: dict[str, float]


@dataclass(frozen=True)
class EventPeak:
    t: float
    score: float
    components: dict[str, float]


@dataclass(frozen=True)
class PeakCluster:
    peak_time: float
    peak_score: float
    peaks: list[EventPeak]


@dataclass(frozen=True)
class EventCandidate:
    event_id: str
    peak_time: float
    start_sec: float
    end_sec: float
    peak_score: float
    components: dict[str, float]


_COMMENTATOR_SPIKE_NEEDLES = [
    "unbelievable",
    "what a",
    "amazing",
    "brilliant",
    "stunning",
    "dramatic",
    "the winner",
    "goal",
    "scores",
    "equaliser",
    "equalizer",
    "red card",
    "sent off",
    "var",
    "checking",
    "review",
    "what a save",
    "saved",
    "denied",
    "how did he miss",
    "sitter",
    "should have scored",
    "mistake",
    "error",
]


def _commentator_spike_proxy(text: str) -> bool:
    t = (text or "").lower()
    if not t:
        return False
    if "!" in text:
        return True
    return any(n in t for n in _COMMENTATOR_SPIKE_NEEDLES)


def _count_any_hits(text: str, needles: list[str]) -> int:
    t = (text or "").lower()
    if not t:
        return 0
    hits = 0
    for n in needles:
        nn = (n or "").strip().lower()
        if nn and nn in t:
            hits += 1
    return hits


def _scoreboard_changed_at(t: float, samples: list[OCRSample], lookback_sec: float) -> bool:
    if not samples:
        return False
    cur = nearest_ocr_sample(t, samples)
    if cur is None or cur.home_score is None or cur.away_score is None:
        return False
    prev_candidates = [s for s in samples if (t - lookback_sec) <= s.t < t and s.home_score is not None and s.away_score is not None]
    if prev_candidates:
        prev = prev_candidates[-1]
        return (prev.home_score, prev.away_score) != (cur.home_score, cur.away_score)
    earlier = [s for s in samples if s.t < t and s.home_score is not None and s.away_score is not None]
    if not earlier:
        return False
    prev = earlier[-1]
    return (prev.home_score, prev.away_score) != (cur.home_score, cur.away_score)


def compute_eventness_timeline(
    *,
    duration_sec: float,
    audio_wav_path: str,
    segments: list[TranscriptSegment],
    scenes: list[Scene],
    ocr_samples: list[OCRSample],
    cfg: EventPeakDetectionConfig,
    audio_spike_z_threshold: float,
    scoreboard_lookback_sec: float,
    scene_cut_near_sec: float,
    replay_cfg: ReplayHeuristicConfig,
) -> list[EventnessSample]:
    """
    Compute an "eventness" score at a fixed temporal resolution (default 0.5s).
    This is used to find unique event centers (local maxima), then later segment boundaries.
    """
    res = max(0.1, float(cfg.resolution_sec))
    audio: list[AudioWindowFeatures] = compute_audio_window_features(
        audio_wav_path,
        window_sec=res,
        spike_z_threshold=float(audio_spike_z_threshold),
    )
    audio_by_t = {round(a.t, 3): a for a in audio}
    audio_z = [float(a.z) for a in audio]
    audio_spike = [bool(a.is_spike) for a in audio]

    # Use a tiny window for transcript around each sample.
    txt_window = max(1.0, res * 4.0)
    samples: list[EventnessSample] = []
    t = 0.0
    n = len(audio)
    lookback_n = max(1, int(round(float(cfg.shape_lookback_sec) / res)))
    lookahead_n = max(1, int(round(float(cfg.shape_lookahead_sec) / res)))
    silence_thr = float(cfg.silence_z_threshold)
    gasp_min = float(cfg.gasp_min_z)
    gasp_max = float(cfg.gasp_max_z)
    while t < duration_sec:
        idx = min(int(round(t / res)), n - 1) if n else 0
        a = audio[idx] if n else audio_by_t.get(round(t, 3))
        # transcript
        tw = Window(start=max(0.0, t - txt_window * 0.5), end=min(duration_sec, t + txt_window * 0.5))
        text = transcript_text_for_window(tw, segments)
        tx_hits = _count_any_hits(text, _COMMENTATOR_SPIKE_NEEDLES)
        comm_spike = bool(a.is_spike) and _commentator_spike_proxy(text) if a else False

        # scene + replay
        cut_dist = scene_cut_distance_sec(t, scenes) if scenes else None
        scene_near = bool(cut_dist is not None and cut_dist <= float(scene_cut_near_sec))
        replay_like = replay_like_at(t, scenes, replay_cfg) if scenes else False

        # scoreboard
        sb_changed = _scoreboard_changed_at(t, ocr_samples, lookback_sec=float(scoreboard_lookback_sec)) if ocr_samples else False

        components: dict[str, float] = {}
        score = 0.0
        z = float(a.z) if a else 0.0
        if z > 0:
            c = min(5.0, z) * float(cfg.weights.audio_z)
            score += c
            components["audio_z"] = c
        if a and a.is_spike:
            score += float(cfg.weights.crowd_spike)
            components["crowd_spike"] = float(cfg.weights.crowd_spike)
        if comm_spike:
            score += float(cfg.weights.commentator_spike)
            components["commentator_spike"] = float(cfg.weights.commentator_spike)
        if tx_hits:
            c = float(cfg.weights.transcript_hit) * min(3.0, float(tx_hits))
            score += c
            components["transcript_hit"] = c
        if replay_like:
            score += float(cfg.weights.replay_like)
            components["replay_like"] = float(cfg.weights.replay_like)
        if sb_changed:
            score += float(cfg.weights.scoreboard_changed)
            components["scoreboard_changed"] = float(cfg.weights.scoreboard_changed)
        if scene_near:
            score += float(cfg.weights.scene_near)
            components["scene_near"] = float(cfg.weights.scene_near)

        # Audio-shape patterns (football-specific)
        if n:
            prev = audio_z[max(0, idx - lookback_n) : idx]
            nxt = audio_z[idx + 1 : min(n, idx + 1 + lookahead_n)]

            silence_before = bool(prev) and (sum(1 for v in prev if v <= silence_thr) >= max(1, int(0.6 * len(prev))))
            spike_now = bool(audio_spike[idx])
            if silence_before and spike_now:
                c = float(cfg.weights.silence_to_spike)
                score += c
                components["silence_to_spike"] = c

            if spike_now and replay_like:
                c = float(cfg.weights.spike_to_replay)
                score += c
                components["spike_to_replay"] = c

            # "gasp": moderate peak, then quick decay + replay soon.
            gasp_now = (gasp_min <= z <= gasp_max) and bool(nxt) and (min(nxt) < (z - 0.7))
            if gasp_now and replay_like:
                c = float(cfg.weights.gasp_to_replay)
                score += c
                components["gasp_to_replay"] = c

        samples.append(EventnessSample(t=float(t), score=float(score), components=components))
        t += res

    logger.info("Eventness timeline samples=%d (res=%.2fs).", len(samples), res)
    return samples


def detect_peaks(samples: list[EventnessSample], cfg: EventPeakDetectionConfig) -> list[EventPeak]:
    if not samples:
        return []
    thr = float(cfg.peak_threshold)
    peaks: list[EventPeak] = []
    for i in range(1, len(samples) - 1):
        s = samples[i]
        if s.score < thr:
            continue
        if s.score >= samples[i - 1].score and s.score >= samples[i + 1].score:
            peaks.append(EventPeak(t=s.t, score=s.score, components=s.components))

    # Non-maximum suppression by min distance.
    peaks = sorted(peaks, key=lambda p: (-p.score, p.t))
    kept: list[EventPeak] = []
    min_d = float(cfg.min_peak_distance_sec)
    for p in peaks:
        if any(abs(p.t - k.t) < min_d for k in kept):
            continue
        kept.append(p)
    kept = sorted(kept, key=lambda p: p.t)
    logger.info("Detected peaks=%d (thr=%.1f).", len(kept), thr)
    return kept


def cluster_peaks(peaks: list[EventPeak], cfg: EventPeakDetectionConfig) -> list[PeakCluster]:
    if not peaks:
        return []
    gap = float(cfg.cluster_gap_sec)
    clusters: list[list[EventPeak]] = []
    cur: list[EventPeak] = [peaks[0]]
    for p in peaks[1:]:
        if (p.t - cur[-1].t) <= gap:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)

    out: list[PeakCluster] = []
    for c in clusters:
        peak = max(c, key=lambda p: p.score)
        out.append(PeakCluster(peak_time=float(peak.t), peak_score=float(peak.score), peaks=c))
    return out


def expand_event_boundaries(samples: list[EventnessSample], peak_time: float, cfg: EventPeakDetectionConfig) -> tuple[float, float]:
    if not samples:
        return max(0.0, peak_time - 10.0), peak_time + 20.0
    res = max(0.1, float(cfg.resolution_sec))
    floor = float(cfg.boundary_floor)
    sustain = max(0.5, float(cfg.boundary_sustain_sec))
    max_pre = max(res, float(cfg.max_expand_pre_sec))
    max_post = max(res, float(cfg.max_expand_post_sec))

    # Find index closest to peak_time.
    idx = min(range(len(samples)), key=lambda i: abs(samples[i].t - peak_time))

    # Expand backward.
    sustain_n = int(round(sustain / res))
    start_idx = idx
    steps_pre = int(round(max_pre / res))
    for i in range(idx, max(-1, idx - steps_pre), -1):
        # stop when we have sustain_n consecutive samples below floor
        below = 0
        for j in range(i, max(-1, i - sustain_n), -1):
            if samples[j].score < floor:
                below += 1
        if below >= sustain_n:
            start_idx = i
            break
        start_idx = i

    # Expand forward.
    end_idx = idx
    steps_post = int(round(max_post / res))
    for i in range(idx, min(len(samples), idx + steps_post)):
        below = 0
        for j in range(i, min(len(samples), i + sustain_n)):
            if samples[j].score < floor:
                below += 1
        if below >= sustain_n:
            end_idx = i
            break
        end_idx = i

    start = max(0.0, float(samples[start_idx].t - res))
    end = float(samples[end_idx].t + res)
    if end <= start:
        end = start + max(res, 1.0)
    return float(start), float(end)


def detect_event_candidates(
    *,
    duration_sec: float,
    audio_wav_path: str,
    segments: list[TranscriptSegment],
    scenes: list[Scene],
    ocr_samples: list[OCRSample],
    cfg: EventPeakDetectionConfig,
    audio_spike_z_threshold: float,
    scoreboard_lookback_sec: float,
    scene_cut_near_sec: float,
    replay_cfg: ReplayHeuristicConfig,
) -> tuple[list[EventCandidate], list[EventnessSample]]:
    timeline = compute_eventness_timeline(
        duration_sec=duration_sec,
        audio_wav_path=audio_wav_path,
        segments=segments,
        scenes=scenes,
        ocr_samples=ocr_samples,
        cfg=cfg,
        audio_spike_z_threshold=audio_spike_z_threshold,
        scoreboard_lookback_sec=scoreboard_lookback_sec,
        scene_cut_near_sec=scene_cut_near_sec,
        replay_cfg=replay_cfg,
    )
    peaks = detect_peaks(timeline, cfg)
    clusters = cluster_peaks(peaks, cfg)

    candidates: list[EventCandidate] = []
    for i, cl in enumerate(clusters, start=1):
        start, end = expand_event_boundaries(timeline, cl.peak_time, cfg)
        event_id = f"E{i:04d}"
        # keep the strongest peak's components
        peak = max(cl.peaks, key=lambda p: p.score)
        candidates.append(
            EventCandidate(
                event_id=event_id,
                peak_time=float(cl.peak_time),
                start_sec=float(start),
                end_sec=float(end),
                peak_score=float(peak.score),
                components=dict(peak.components),
            )
        )
    logger.info("Event candidates=%d.", len(candidates))
    return candidates, timeline
