"""Event-time rule and thresholding shared by every detector.

aligned_peak_times places an event at the largest absolute sample of the detector's own signal
near the candidate time; nms_aligned_peaks keeps, among window scores above a threshold, the
highest-scoring aligned peaks at least min_distance_s apart (nested across thresholds, which
makes scored mode exact); threshold_scored_events keeps the scored candidates at a threshold
and, for Envelope, merges consecutive ones into bursts. EVENT_TIME_RULE names the current rule
and must be changed whenever the rule changes (it is stored in params.json and checked on
reruns).
"""
import bisect

import numpy as np
import pandas as pd


DEFAULT_NMS_MIN_DISTANCE_S: float = 0.25


# Radius (s) of the search for the largest absolute sample around a candidate event time
DEFAULT_PEAK_SEARCH_S: float = 0.1

# Identifier of the event-time rule implemented by aligned_peak_times and nms_aligned_peaks
# (largest absolute sample within the search radius; NMS distance tested on aligned times),
# recorded in the scoring block of params.json. Change it whenever the rule changes, so that
# outputs of the former rule are refused by BaseIEDDetector.check_run_compatible.
EVENT_TIME_RULE: str = "aligned_peak_v1"


def aligned_peak_times(
    signal: np.ndarray | None,
    fs: float,
    times: np.ndarray,
    radius_s: float = DEFAULT_PEAK_SEARCH_S,
    sample_offset: int = 0
) -> np.ndarray:
    """Finds the time of the largest absolute sample of a signal around every given time.

    The search covers samples round((t - radius_s) * fs) to round((t + radius_s) * fs), clipped to
    the signal; a time whose search range is empty keeps its value. Ties go to the earliest sample.
    With sample_offset, signal is a block of a longer recording: times and results stay seconds
    from the start of the full sample grid, and a block gives the same results as the whole signal
    where both hold the samples.

    Args:
        signal: One-dimensional trace; None returns a copy of times.
        fs: Sampling frequency of signal in Hz.
        times: Candidate times in seconds.
        radius_s: Search radius in seconds on each side of every time.
        sample_offset: Index of signal[0] in the sample grid of the times.

    Returns:
        Aligned times in seconds, one per entry of times.
    """
    times = np.asarray(times, dtype=float)
    if signal is None or times.size == 0:
        return times.copy()
    magnitude = np.abs(np.asarray(signal, dtype=float))
    n = magnitude.size
    starts = np.clip(np.round((times - radius_s) * fs).astype(int) - sample_offset, 0, n)
    ends = np.clip(np.round((times + radius_s) * fs).astype(int) + 1 - sample_offset, 0, n)
    width = max(1, int(np.max(ends - starts)))
    idx = starts[:, None] + np.arange(width)[None, :]
    inside = idx < ends[:, None]
    values = np.where(inside, magnitude[np.clip(idx, 0, max(n - 1, 0))], -np.inf)
    aligned = (starts + np.argmax(values, axis=1) + sample_offset) / fs
    empty = ends <= starts
    aligned[empty] = times[empty]
    return aligned


def window_search_radius(window_s: float, peak_search_s: float = DEFAULT_PEAK_SEARCH_S) -> float:
    """Returns the peak search radius of a sliding window.

    Args:
        window_s: Window length in seconds.
        peak_search_s: Requested search radius in seconds.

    Returns:
        peak_search_s, capped at half the window.
    """
    return min(peak_search_s, window_s / 2.0)


def nms_aligned_peaks(
    df_probs: pd.DataFrame,
    signal: np.ndarray | None,
    fs: float,
    window_s: float,
    prob_threshold: float,
    min_distance_s: float = DEFAULT_NMS_MIN_DISTANCE_S,
    peak_search_s: float = DEFAULT_PEAK_SEARCH_S,
    aligned_times: np.ndarray | None = None,
    sample_offset: int = 0
) -> list[tuple[float, float]]:
    """Applies greedy non-maximum suppression over window probabilities with peak alignment.

    Every window at or above prob_threshold is aligned to the largest absolute sample of the signal
    within window_search_radius(window_s, peak_search_s) of its center. Windows are visited in
    decreasing probability (ties in center order), and a window is kept when its aligned time is at
    least min_distance_s from the aligned time of every kept peak. Because each decision depends
    only on windows of higher probability, the peaks kept at a higher threshold are exactly the
    peaks kept at a lower threshold whose probability reaches it.

    Args:
        df_probs: Window probabilities with the columns center_sec and prob.
        signal: Alignment trace (unused when aligned_times is given).
        fs: Sampling frequency of signal in Hz.
        window_s: Window length in seconds.
        prob_threshold: Minimum probability of a kept window.
        min_distance_s: Minimum distance in seconds between the aligned times of two kept peaks.
        peak_search_s: Peak search radius in seconds (capped at half the window).
        aligned_times: Aligned time of every row of df_probs, computed beforehand with the same
            rule (ieddet.utils.scores.detach_signal); the signal is then unused.
        sample_offset: Index of signal[0] in the sample grid of the window centers.

    Returns:
        (aligned_time_s, probability) pairs of the kept peaks, sorted by time.
    """
    if aligned_times is not None:
        df_probs = df_probs.assign(aligned_sec=np.asarray(aligned_times, dtype=float))
    df_valid = df_probs[df_probs['prob'] >= prob_threshold]
    if df_valid.empty:
        return []

    df_sorted = df_valid.sort_values(by='prob', ascending=False, kind='stable')
    probs = df_sorted['prob'].to_numpy(dtype=float)
    if aligned_times is not None:
        aligned = df_sorted['aligned_sec'].to_numpy(dtype=float)
    else:
        aligned = aligned_peak_times(
            signal, fs, df_sorted['center_sec'].to_numpy(dtype=float), window_search_radius(window_s, peak_search_s), sample_offset
        )

    kept_times: list[float] = []
    detected_peaks: list[tuple[float, float]] = []
    for peak_time, prob in zip(aligned, probs):
        pos = bisect.bisect_left(kept_times, peak_time)
        if pos > 0 and peak_time - kept_times[pos - 1] < min_distance_s:
            continue
        if pos < len(kept_times) and kept_times[pos] - peak_time < min_distance_s:
            continue
        kept_times.insert(pos, float(peak_time))
        detected_peaks.append((float(peak_time), float(prob)))

    return sorted(detected_peaks)


# Slack of the burst-merging distance test, absorbing floating-point error of onsets in seconds
_MERGE_EPS_S: float = 1e-9

# Duration assigned to a burst made of a single candidate peak
SINGLE_PEAK_DURATION_S: float = 0.05


def threshold_scored_events(scored: pd.DataFrame, threshold: float, merge_s: float | None = None) -> pd.DataFrame:
    """Derives the events of a scored run at a threshold.

    The candidate events with prob >= threshold are kept and optionally merged into bursts. Without
    merge_s (LGBM, CNN), the kept candidates are the events, which is exact because their selection
    is nested in the threshold. With merge_s (Envelope), consecutive kept candidates of a channel
    closer than or at merge_s seconds form one burst, reported at its highest-scoring candidate:
    onset and prob are those of that candidate (the first one on ties), and the duration spans
    first to last candidate (SINGLE_PEAK_DURATION_S when all candidates share one onset). Merging
    depends only on the kept set, so it reproduces the detector at that threshold.

    Candidates are grouped by channel, and by recording when the column exists, so the same rule
    applies to the per-recording frames of the pipeline and to the long event tables of
    ieddet.evaluation.

    Args:
        scored: Candidate events with at least the columns onset, channel and prob.
        threshold: Score threshold.
        merge_s: Maximum gap in seconds between consecutive candidates of a burst; None disables
            merging.

    Returns:
        The events at the threshold with a fresh index. When merging, the other columns take the
        values of the highest-scoring candidate of each burst and rows are sorted by recording,
        channel and onset.
    """
    kept = scored[scored["prob"] >= threshold]
    if merge_s is None or kept.empty:
        return kept.reset_index(drop=True)

    keys = [col for col in ("recording", "channel") if col in kept.columns]
    kept = kept.sort_values(keys + ["onset"], kind="stable").reset_index(drop=True)
    onsets = kept["onset"].to_numpy(dtype=float)
    same_group = np.ones(len(kept), dtype=bool)
    for key in keys:
        values = kept[key].to_numpy()
        same_group[1:] &= values[1:] == values[:-1]
    same_group[0] = False
    gap_ok = np.r_[False, np.diff(onsets) <= merge_s + _MERGE_EPS_S]
    burst_id = np.cumsum(~(same_group & gap_ok))

    grouped = kept.groupby(burst_id, sort=False)
    # The highest-scoring candidate represents the burst; idxmax returns the first on ties
    bursts = kept.loc[grouped["prob"].idxmax().to_numpy()].reset_index(drop=True)
    span = grouped["onset"].last().to_numpy() - grouped["onset"].first().to_numpy()
    bursts["duration"] = np.where(span > _MERGE_EPS_S, np.round(span, 4), SINGLE_PEAK_DURATION_S)
    return bursts
