from __future__ import annotations

from src.config import EventPeakDetectionConfig
from src.event_peak_detection import EventPeak, EventnessSample, cluster_peaks, detect_peaks, expand_event_boundaries


def test_detect_peaks_finds_local_maxima_and_respects_min_distance() -> None:
    cfg = EventPeakDetectionConfig(resolution_sec=1.0, peak_threshold=5.0, min_peak_distance_sec=3.0)
    samples = [
        EventnessSample(t=0.0, score=0.0, components={}),
        EventnessSample(t=1.0, score=6.0, components={"a": 1.0}),
        EventnessSample(t=2.0, score=4.0, components={}),
        EventnessSample(t=3.0, score=7.0, components={"b": 1.0}),
        EventnessSample(t=4.0, score=6.5, components={}),
        EventnessSample(t=5.0, score=1.0, components={}),
    ]
    peaks = detect_peaks(samples, cfg)
    # Two peaks exist at t=1 and t=3, but min distance=3 suppresses one of them (keep highest, t=3).
    assert len(peaks) == 1
    assert abs(peaks[0].t - 3.0) < 1e-6


def test_cluster_peaks_merges_nearby_peaks() -> None:
    cfg = EventPeakDetectionConfig(cluster_gap_sec=6.0)
    peaks = [
        EventPeak(t=10.0, score=10.0, components={}),
        EventPeak(t=14.0, score=12.0, components={}),
        EventPeak(t=30.0, score=11.0, components={}),
    ]
    clusters = cluster_peaks(peaks, cfg)
    assert len(clusters) == 2
    assert abs(clusters[0].peak_time - 14.0) < 1e-6


def test_expand_event_boundaries_grows_around_peak_until_floor() -> None:
    cfg = EventPeakDetectionConfig(resolution_sec=1.0, boundary_floor=3.0, boundary_sustain_sec=2.0, max_expand_pre_sec=10.0, max_expand_post_sec=10.0)
    samples = [
        EventnessSample(t=0.0, score=0.0, components={}),
        EventnessSample(t=1.0, score=1.0, components={}),
        EventnessSample(t=2.0, score=4.0, components={}),
        EventnessSample(t=3.0, score=8.0, components={}),
        EventnessSample(t=4.0, score=4.0, components={}),
        EventnessSample(t=5.0, score=1.0, components={}),
        EventnessSample(t=6.0, score=0.0, components={}),
    ]
    start, end = expand_event_boundaries(samples, peak_time=3.0, cfg=cfg)
    assert start <= 2.0
    assert end >= 4.0
