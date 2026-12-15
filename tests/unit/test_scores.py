"""Tests of the epoch pooling of scores (ieddet.utils.scores) and the thresholding of scored events."""
import numpy as np
import pandas as pd
import pytest

from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.postprocess import SINGLE_PEAK_DURATION_S, nms_aligned_peaks, threshold_scored_events
from ieddet.utils.scores import ChannelScores, RecordingScores, detach_signal, n_epochs_for, pool_channel, pool_epoch_scores


def test_n_epochs_matches_epoch_mask_convention() -> None:
    """Checks the epoch count ceil(duration / epoch_s)."""
    assert n_epochs_for(1.0, 0.25) == 4
    assert n_epochs_for(1.1, 0.25) == 5
    assert n_epochs_for(181.0, 0.25) == 724


def test_window_pooling_takes_max_of_linear_interpolant() -> None:
    """Checks that window pooling takes the maximum of the piecewise-linear interpolant over each epoch."""
    # Centers every 0.1 s from 0.25 s; epoch 1 = [0.25, 0.5) holds centers 0.25, 0.35, 0.45
    times = np.round(np.arange(0.25, 1.0, 0.1), 6)
    probs = np.array([0.1, 0.2, 0.3, 0.9, 0.2, 0.1, 0.0, 0.0])[: times.size]
    cs = ChannelScores(kind="window", times=times, scores=probs, window_s=0.5)
    score, _ = pool_channel(cs, n_epochs=4, epoch_s=0.25)

    # Epoch 0 ends where the first center lies, so no part of it is scored
    assert np.isnan(score[0])
    # Epoch 1 also sees the interpolated value at its right edge 0.5 s, between 0.3 (0.45 s) and 0.9 (0.55 s)
    assert score[1] == pytest.approx(0.6)
    assert score[2] == pytest.approx(0.9)
    # Epoch 3 = [0.75, 1.0) holds centers 0.75, 0.85 and 0.95; its right edge lies beyond the last center
    assert score[3] == pytest.approx(0.1)


def test_window_pooling_is_unbiased_by_number_of_centers() -> None:
    """Checks that a constant probability gives the same score to every scored epoch."""
    # A constant probability gives the same score to every scored epoch, whatever the step
    times = np.arange(0.25, 10.0, 0.1)
    cs = ChannelScores(kind="window", times=times, scores=np.full(times.size, 0.4), window_s=0.5)
    score, _ = pool_channel(cs, n_epochs=40, epoch_s=0.25)
    assert np.allclose(score[~np.isnan(score)], 0.4)


def test_window_peak_time_uses_best_window_alignment() -> None:
    """Checks that the epoch peak time is the aligned peak of the best window."""
    fs = 100.0
    signal = np.zeros(200)
    signal[57] = -5.0                                # largest |x| near 0.57 s
    times = np.array([0.3, 0.5, 0.7])
    cs = ChannelScores(kind="window", times=times, scores=np.array([0.2, 0.8, 0.3]), window_s=0.2, signal=signal, fs=fs)
    _, peak_time = pool_channel(cs, n_epochs=8, epoch_s=0.25)
    # Epoch 2 = [0.5, 0.75) holds centers 0.5 (best) and 0.7; window of 0.5 spans [0.4, 0.6)
    assert peak_time[2] == pytest.approx(0.57)
    expected = nms_aligned_peaks(cs.frame().iloc[[1]], signal, fs, 0.2, 0.0)[0][0]
    assert peak_time[2] == pytest.approx(expected)
    assert np.isnan(peak_time[0])


def test_peak_search_s_sets_the_alignment_radius_of_pooling_and_candidates() -> None:
    """Checks that peak_search_s sets the alignment radius of both pooling and candidate events."""
    fs = 100.0
    signal = np.zeros(200)
    signal[57] = -5.0                                # 0.07 s from the 0.5 s center
    cs = ChannelScores(kind="window", times=np.array([0.5]), scores=np.array([0.8]), window_s=0.5, signal=signal, fs=fs)
    scores = RecordingScores(channels={"a": cs}, duration_s=2.0)
    for radius, expected in ((0.1, 0.57), (0.05, 0.45)):
        assert pool_channel(cs, n_epochs=8, epoch_s=0.25, peak_search_s=radius)[1][2] == pytest.approx(expected)
        detector = LGBMDetector(model_name="m", window_s=0.5, peak_search_s=radius)
        assert detector.candidate_events(scores, 0.5)[0]["onset"] == pytest.approx(expected)


def test_detached_scores_pool_and_extract_as_with_the_signal() -> None:
    """Checks that detached scores pool and extract as with the signal."""
    # Block runs keep the aligned time of every window instead of the signal
    rng = np.random.default_rng(6)
    fs, window_s = 250.0, 0.25
    signal = rng.standard_normal(int(20.0 * fs))
    times = np.arange(0, int(19.5 * fs), 12) / fs + window_s / 2
    cs = ChannelScores(kind="window", times=times, scores=rng.random(times.size), window_s=window_s, signal=signal, fs=fs)
    detached = detach_signal(cs)
    assert detached.signal is None and detached.aligned is not None and detached.aligned.shape == times.shape
    n_epochs = n_epochs_for(20.0)
    for expected, got in zip(pool_channel(cs, n_epochs), pool_channel(detached, n_epochs)):
        np.testing.assert_array_equal(got, expected)
    detector = LGBMDetector(model_name="m")
    for threshold in (0.05, 0.6):
        assert (detector.candidate_events(RecordingScores({"a": detached}, 20.0), threshold)
                == detector.candidate_events(RecordingScores({"a": cs}, 20.0), threshold))
    peak = ChannelScores(kind="peak", times=np.array([0.1]), scores=np.array([3.0]))
    assert detach_signal(peak) is peak


def test_peak_pooling_scores_every_epoch() -> None:
    """Checks that peak pooling scores every epoch, 0 without candidates."""
    cs = ChannelScores(kind="peak", times=np.array([0.1, 0.2, 0.6]), scores=np.array([2.0, 4.0, 3.0]))
    score, peak_time = pool_channel(cs, n_epochs=4, epoch_s=0.25)
    assert score.tolist() == [4.0, 0.0, 3.0, 0.0]
    assert peak_time[0] == pytest.approx(0.2) and np.isnan(peak_time[1])


def test_unscored_channel_is_nan() -> None:
    """Checks that a channel without scores gives NaN epochs and the long table layout."""
    scores = RecordingScores(
        channels={
            "a": ChannelScores(kind="window", times=np.array([0.5]), scores=np.array([0.7]), window_s=0.5),
            "b": ChannelScores(kind="window", times=np.empty(0), scores=np.empty(0), window_s=0.5),
        },
        duration_s=1.0,
    )
    epochs = pool_epoch_scores(scores, 0.25)
    assert epochs.channels == ["a", "b"]
    assert epochs.score.shape == (2, 4) and epochs.score.dtype == np.float32
    assert np.isnan(epochs.score[1]).all()
    frame = epochs.to_frame()
    assert len(frame) == 8 and frame["epoch_start_s"].iloc[1] == pytest.approx(0.25)


def scored_frame(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Builds scored candidates of single-peak duration.

    Args:
        rows: (channel, onset, prob) tuples.

    Returns:
        The scored event table.
    """
    return pd.DataFrame([{"channel": c, "onset": t, "duration": SINGLE_PEAK_DURATION_S, "prob": p} for c, t, p in rows])


def test_threshold_without_merge_filters() -> None:
    """Checks that thresholding without merging only filters the candidates."""
    df = scored_frame([("a", 1.0, 0.9), ("a", 2.0, 0.4), ("b", 1.0, 0.6)])
    out = threshold_scored_events(df, 0.5)
    assert out["onset"].tolist() == [1.0, 1.0] and out["channel"].tolist() == ["a", "b"]


def test_threshold_with_merge_builds_bursts() -> None:
    """Checks that merging builds bursts from the kept candidates at every threshold."""
    df = scored_frame([
        ("a", 1.00, 5.0), ("a", 1.10, 3.0), ("a", 1.22, 4.0), ("a", 1.40, 6.0),   # gaps 0.10, 0.12, 0.18
        ("b", 1.05, 4.0),
    ])
    out = threshold_scored_events(df, 3.5, merge_s=0.12)
    # At 3.5 the 1.10 candidate is dropped: gap 1.00 -> 1.22 is 0.22 > 0.12, so three bursts on 'a'
    assert out[out["channel"] == "a"]["onset"].tolist() == [1.0, 1.22, 1.4]
    out_low = threshold_scored_events(df, 2.0, merge_s=0.12)
    a = out_low[out_low["channel"] == "a"].reset_index(drop=True)
    assert a["onset"].tolist() == [1.0, 1.4]
    assert a["duration"].iloc[0] == pytest.approx(0.22) and a["prob"].iloc[0] == 5.0
    assert a["duration"].iloc[1] == SINGLE_PEAK_DURATION_S
    assert out_low[out_low["channel"] == "b"]["onset"].tolist() == [1.05]


def test_burst_is_reported_at_its_best_candidate() -> None:
    """Checks that a burst is reported at its best candidate, and same-onset candidates get the single-peak duration.
    """
    df = scored_frame([("a", 1.00, 3.0), ("a", 1.08, 6.0), ("a", 1.15, 4.0), ("a", 1.15, 2.5)])
    out = threshold_scored_events(df, 2.0, merge_s=0.12)
    assert len(out) == 1
    assert out["onset"].iloc[0] == 1.08 and out["prob"].iloc[0] == 6.0
    assert out["duration"].iloc[0] == pytest.approx(0.15)
    # Candidates sharing one onset form a burst of the single-peak duration
    same = threshold_scored_events(scored_frame([("a", 2.0, 3.0), ("a", 2.0, 4.0)]), 2.0, merge_s=0.12)
    assert len(same) == 1 and same["duration"].iloc[0] == SINGLE_PEAK_DURATION_S


def test_merge_never_crosses_recordings() -> None:
    """Checks that bursts never span two recordings."""
    df = scored_frame([("a", 1.0, 5.0), ("a", 1.05, 5.0)])
    df["recording"] = ["r1", "r2"]
    assert len(threshold_scored_events(df, 1.0, merge_s=0.12)) == 2
