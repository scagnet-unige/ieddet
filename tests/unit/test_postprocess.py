"""Tests of the event-time rule and the peak-aligned NMS of ieddet.utils.postprocess."""
import numpy as np
import pandas as pd
import pytest

from ieddet.utils.postprocess import DEFAULT_PEAK_SEARCH_S, aligned_peak_times, nms_aligned_peaks, window_search_radius


def test_nms_peaks_at_higher_threshold_are_a_filtered_prefix() -> None:
    """Checks that the peaks at a higher threshold are the lower-threshold peaks reaching it (nesting)."""
    rng = np.random.default_rng(0)
    fs, window_s = 250.0, 0.5
    centers = np.arange(0.25, 30.0, 0.1)
    df = pd.DataFrame({"center_sec": centers, "prob": rng.random(len(centers))})
    signal = rng.standard_normal(int(30.0 * fs))

    low = nms_aligned_peaks(df, signal, fs, window_s, 0.1)
    for threshold in (0.3, 0.6, 0.9):
        assert nms_aligned_peaks(df, signal, fs, window_s, threshold) == [p for p in low if p[1] >= threshold]


def test_nms_min_distance_controls_suppression() -> None:
    """Checks that min_distance_s decides whether two nearby peaks are both kept."""
    fs, window_s = 250.0, 0.2
    df = pd.DataFrame({"center_sec": [1.0, 1.3], "prob": [0.9, 0.8]})
    signal = np.zeros(int(3.0 * fs))
    signal[int(1.0 * fs)] = 1.0
    signal[int(1.3 * fs)] = 1.0

    assert len(nms_aligned_peaks(df, signal, fs, window_s, 0.5, min_distance_s=0.25)) == 2
    assert len(nms_aligned_peaks(df, signal, fs, window_s, 0.5, min_distance_s=0.5)) == 1


def test_nms_kept_peaks_respect_min_distance_in_aligned_time() -> None:
    """Checks that kept peaks are at least min_distance_s apart in aligned time."""
    rng = np.random.default_rng(1)
    fs, window_s, min_distance_s = 250.0, 0.5, 0.25
    centers = np.arange(0.25, 30.0, 0.05)
    df = pd.DataFrame({"center_sec": centers, "prob": rng.random(len(centers))})
    signal = rng.standard_normal(int(30.0 * fs))
    times = np.array([t for t, _ in nms_aligned_peaks(df, signal, fs, window_s, 0.0, min_distance_s)])
    assert times.size > 1 and np.all(np.diff(times) >= min_distance_s - 1e-12)


def test_nms_suppresses_windows_aligned_to_the_same_peak() -> None:
    """Checks that windows aligned to the same spike yield one peak at the spike."""
    # Centers 0.3 s apart pass a center-distance test, but both align to the spike at 1.15 s
    fs, window_s = 250.0, 0.5
    signal = np.zeros(int(3.0 * fs))
    signal[287] = 10.0
    df = pd.DataFrame({"center_sec": [1.05, 1.25], "prob": [0.9, 0.8]})
    peaks = nms_aligned_peaks(df, signal, fs, window_s, 0.5, min_distance_s=0.25)
    assert len(peaks) == 1 and peaks[0][0] == pytest.approx(287 / fs)


def test_alignment_stays_within_search_radius() -> None:
    """Checks that alignment stays within the search radius and ignores spikes outside it."""
    rng = np.random.default_rng(2)
    fs = 250.0
    signal = rng.standard_normal(int(20.0 * fs))
    centers = np.arange(0.5, 19.5, 0.37)
    aligned = aligned_peak_times(signal, fs, centers, DEFAULT_PEAK_SEARCH_S)
    assert np.all(np.abs(aligned - centers) <= DEFAULT_PEAK_SEARCH_S + 0.5 / fs)
    # A spike just outside the radius is ignored in favour of the largest sample inside it
    signal = np.zeros(1000)
    signal[int(1.0 * fs) + 30] = 10.0
    signal[int(1.0 * fs) + 5] = 1.0
    assert aligned_peak_times(signal, fs, np.array([1.0]), 0.1)[0] == pytest.approx(1.0 + 5 / fs)


def test_search_radius_is_capped_at_half_window() -> None:
    """Checks that the search radius is capped at half the window."""
    assert window_search_radius(0.5) == pytest.approx(DEFAULT_PEAK_SEARCH_S)
    assert window_search_radius(0.1) == pytest.approx(0.05)


def test_sample_offset_aligns_a_block_as_the_whole_signal() -> None:
    """Checks that a block with sample_offset aligns like the whole signal."""
    # A block starting at global sample 2500 gives the same global times as the whole signal
    rng = np.random.default_rng(4)
    fs, offset = 250.0, 2500
    signal = rng.standard_normal(int(60.0 * fs))
    block = signal[offset:offset + int(20.0 * fs)]
    centers = np.arange(int(11.0 * fs), int(29.0 * fs), 12) / fs + 0.125
    expected = aligned_peak_times(signal, fs, centers, 0.1)
    np.testing.assert_array_equal(aligned_peak_times(block, fs, centers, 0.1, sample_offset=offset), expected)


def test_nms_with_precomputed_aligned_times_equals_signal_alignment() -> None:
    """Checks that NMS with precomputed aligned times equals NMS on the signal."""
    rng = np.random.default_rng(5)
    fs, window_s = 250.0, 0.25
    signal = rng.standard_normal(int(30.0 * fs))
    centers = np.arange(0, int(29.0 * fs), 12) / fs + window_s / 2
    df = pd.DataFrame({"center_sec": centers, "prob": rng.random(centers.size)})
    aligned = aligned_peak_times(signal, fs, centers, window_search_radius(window_s))
    for threshold in (0.05, 0.5, 0.9):
        expected = nms_aligned_peaks(df, signal, fs, window_s, threshold)
        assert nms_aligned_peaks(df, None, fs, window_s, threshold, aligned_times=aligned) == expected
