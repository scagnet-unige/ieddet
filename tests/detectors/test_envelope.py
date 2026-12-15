"""Tests of EnvelopeDetector on the annotated subset.

The detector is compared with a reference implementation of the unscored thresholding plus the
event-time rule, and its scored run is checked to reproduce any k_val at or above the floor.
"""
import mne
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, find_peaks, hilbert

from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.utils.schemas import ScoredEventFrame
from tests.helpers import match_recall

# Floor set well below the recall measured on the subset (0.70 to 0.95), to catch regressions
MIN_RECALL = 0.6


def reference_envelope_events(raw: mne.io.BaseRaw, k_val: float, win_s: float = 5.0, overlap_pct: float = 0.8,
                              merge_ms: float = 120.0, search_s: float = 0.1) -> list[tuple[str, float, float]]:
    """Computes the events of the reference implementation of the Envelope detector.

    The reference is the thresholding of the unscored detector, threshold k * (mode + median) on the
    envelope, followed by the shared event-time rule. Every supra-threshold envelope peak is moved
    to the largest |x| of the band-passed signal within +/- search_s; aligned peaks closer than or
    at merge_ms form a burst, reported at the aligned time of its highest-ratio peak with a duration
    spanning first to last peak.

    Args:
        raw: Recording.
        k_val: Threshold multiplier.
        win_s: Baseline segment length in seconds.
        overlap_pct: Overlap fraction of the baseline segments.
        merge_ms: Burst merge distance in milliseconds.
        search_s: Peak search radius in seconds.

    Returns:
        Sorted (channel, onset, duration) tuples.
    """
    sfreq = raw.info["sfreq"]
    b, a = butter(4, [10.0 / (sfreq / 2), 60.0 / (sfreq / 2)], btype="bandpass")
    win = int(win_s * sfreq)
    step = int(win * (1.0 - overlap_pct))
    merge = merge_ms / 1000.0 * sfreq
    out = []
    for ch in raw.ch_names:
        x = raw.get_data(picks=ch)[0]
        n = len(x)
        env = np.abs(hilbert(filtfilt(b, a, x)))
        ths, ts = [], []
        for s in range(0, n - win + 1, step):
            log_x = np.log(env[s:s + win] + 1e-12)
            mu, sigma = log_x.mean(), log_x.std(ddof=1)
            ths.append(k_val * (np.exp(mu - sigma ** 2) + np.exp(mu)))
            ts.append((s + win / 2) / sfreq)
        if ts[0] > 0:
            ts.insert(0, 0.0)
            ths.insert(0, ths[0])
        if ts[-1] < n / sfreq:
            ts.append(n / sfreq)
            ths.append(ths[-1])
        threshold = uniform_filter1d(CubicSpline(ts, ths)(np.arange(n) / sfreq), size=win)
        peaks, _ = find_peaks(env, height=threshold)
        filt = np.abs(filtfilt(b, a, x))
        radius = int(round(search_s * sfreq))
        aligned = []
        for p in peaks:
            lo, hi = max(0, p - radius), min(n, p + radius + 1)
            aligned.append((lo + int(np.argmax(filt[lo:hi])), env[p] / threshold[p]))
        aligned.sort(key=lambda item: item[0])
        bursts: list[list[tuple[int, float]]] = []
        for sample, ratio in aligned:
            if bursts and sample - bursts[-1][-1][0] <= merge:
                bursts[-1].append((sample, ratio))
            else:
                bursts.append([(sample, ratio)])
        for bu in bursts:
            best = max(bu, key=lambda item: item[1])[0]
            span = (bu[-1][0] - bu[0][0]) / sfreq
            out.append((ch, round(best / sfreq, 4), round(span, 4) if span > 0 else 0.05))
    return sorted(out)


def as_tuples(events: list[dict]) -> list[tuple[str, float, float]]:
    """Converts events to sorted (channel, onset, duration) tuples, durations rounded to 4 decimals.

    Args:
        events: Event dictionaries.

    Returns:
        The sorted tuples.
    """
    return sorted((e["channel"], e["onset"], round(e["duration"], 4)) for e in events)


@pytest.mark.parametrize("k_val", [2.5, 3.65, 5.0])
def test_matches_reference_thresholding(subset_recordings, load_raw, k_val: float) -> None:
    """Checks that predict equals the reference thresholding at several k_val."""
    path = subset_recordings[0]
    raw = load_raw(path, tmax=30.0)
    detector = EnvelopeDetector(model_name="Env_test", k_val=k_val, apply_notch=False)
    assert as_tuples(detector.predict(raw.copy())) == reference_envelope_events(raw, k_val)


def test_onset_is_largest_bandpassed_sample_near_peak(subset_recordings, load_raw) -> None:
    """Checks that every candidate is timed at the largest band-passed sample near its envelope peak."""
    raw = load_raw(subset_recordings[0], tmax=30.0)
    sfreq = raw.info["sfreq"]
    detector = EnvelopeDetector(model_name="Env_test", apply_notch=False)
    b, a = butter(4, [10.0 / (sfreq / 2), 60.0 / (sfreq / 2)], btype="bandpass")
    radius = int(round(0.1 * sfreq))
    scores = detector.predict_scores(raw.copy())
    for ch, cs in scores.channels.items():
        filt = filtfilt(b, a, raw.get_data(picks=ch)[0])
        peaks, _ = find_peaks(np.abs(hilbert(filt)))
        expected = [max(0, p - radius) + int(np.argmax(np.abs(filt[max(0, p - radius):p + radius + 1]))) for p in peaks]
        assert np.allclose(cs.times, np.asarray(expected) / sfreq)


def test_one_scored_run_reproduces_k_grid(subset_recordings, load_raw) -> None:
    """Checks that one scored run reproduces the events of a grid of k_val exactly."""
    path = subset_recordings[0]
    raw = load_raw(path, tmax=30.0)
    detector = EnvelopeDetector(model_name="Env_test", apply_notch=False, score_floor=2.0)
    scores = detector.predict_scores(raw.copy())
    scored = ScoredEventFrame.build(detector.candidate_events(scores, detector.score_floor))
    for k_val in (2.0, 2.5, 3.65, 5.5):
        rebuilt = detector.events_at_threshold(scored, k_val)
        expected = EnvelopeDetector(model_name="Env_k", k_val=k_val, apply_notch=False).predict(raw.copy())
        assert as_tuples(rebuilt.to_dict("records")) == as_tuples(expected)


def test_k_val_is_the_threshold() -> None:
    """Checks that k_val aliases prob_threshold and that passing prob_threshold raises."""
    detector = EnvelopeDetector(model_name="Env_test", k_val=4.0)
    assert detector.prob_threshold == 4.0 and detector.get_params()["k_val"] == 4.0
    detector.k_val = 3.0
    assert detector.prob_threshold == 3.0
    with pytest.raises(ValueError):
        EnvelopeDetector(model_name="Env_test", prob_threshold=0.5)


def test_recall_on_annotated_subset(subset_recordings, subset_annotations, load_raw) -> None:
    """Checks that the recall on every subset recording stays above MIN_RECALL."""
    detector = EnvelopeDetector(model_name="Env_test")
    for path in subset_recordings:
        subject = path.name.split("_")[0]
        events = detector.predict(detector.preprocess(load_raw(path), file_path=path))
        recall = match_recall(events, subset_annotations[subject])
        assert recall >= MIN_RECALL, f"{subject}: recall {recall:.2f}"


def test_deterministic(subset_recordings, load_raw) -> None:
    """Checks that two predictions of the same recording are identical."""
    detector = EnvelopeDetector(model_name="Env_test")
    path = subset_recordings[0]
    first = detector.predict(detector.preprocess(load_raw(path, tmax=20.0), file_path=path))
    second = detector.predict(detector.preprocess(load_raw(path, tmax=20.0), file_path=path))
    assert first == second


@pytest.mark.parametrize("k_low, k_high", [(3.0, 5.0)])
def test_higher_threshold_detects_fewer_events(subset_recordings, load_raw, k_low: float, k_high: float) -> None:
    """Checks that a higher k_val gives fewer events."""
    path = subset_recordings[0]
    counts = []
    for k_val in (k_low, k_high):
        detector = EnvelopeDetector(model_name="Env_test", k_val=k_val)
        counts.append(len(detector.predict(detector.preprocess(load_raw(path), file_path=path))))
    assert counts[0] > counts[1]
