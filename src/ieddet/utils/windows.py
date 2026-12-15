"""Window sampling shared by the LGBM and CNN training data.

Positive windows are centred on annotated onsets (with optional uniform jitter); background
(negative) windows are drawn at random and kept at least a safety margin away from every
annotated onset of their channel. Every sampler takes an optional numpy Generator so that the
training sets are reproducible when it is seeded.
"""
import numpy as np


def extract_centered_windows(
    spec: np.ndarray,
    onsets_s: list[float],
    fs: float,
    window_len_s: float,
    jitter_max_s: float | None = None,
    rng: np.random.Generator | None = None
) -> list[tuple[np.ndarray, float, float]]:
    """Extracts windows centred on annotated onsets, with their exact time bounds.

    Each window spans half the window length on each side of the sample int(center * fs), where the
    center is the onset plus an optional jitter drawn uniformly from [-jitter_max_s, jitter_max_s].
    Windows that would extend beyond the signal are dropped.

    Args:
        spec: Array whose last axis is time (shape (n_rows, n_samples)), e.g. a signal or scalogram.
        onsets_s: Onsets in seconds from the start of spec.
        fs: Sampling frequency of the time axis in Hz.
        window_len_s: Window length in seconds.
        jitter_max_s: Maximum absolute jitter in seconds; None disables the jitter.
        rng: Generator of the jitter offsets; without it a non-deterministic generator is used.

    Returns:
        One (window, start_s, end_s) tuple per kept onset, in onset order, where window is the view
        spec[:, start:end] and start_s, end_s its bounds in seconds.
    """
    if rng is None:
        rng = np.random.default_rng()
    half_win_samples = int((window_len_s * fs) / 2.0)
    windows_with_meta = []

    for onset in onsets_s:
        jitter_offset = 0.0
        if jitter_max_s is not None:
            jitter_offset = rng.uniform(-jitter_max_s, jitter_max_s)

        center_time_s = onset + jitter_offset
        center_idx = int(center_time_s * fs)
        start_idx = center_idx - half_win_samples
        end_idx = center_idx + half_win_samples

        if start_idx >= 0 and end_idx <= spec.shape[1]:
            tstart = start_idx / fs
            tend = end_idx / fs
            windows_with_meta.append((spec[:, start_idx:end_idx], tstart, tend))

    return windows_with_meta


def _is_safe_background(candidate_time: float, onsets: list[float], safe_margin: float) -> bool:
    """Tests whether a candidate background time is far enough from every annotated onset.

    Args:
        candidate_time: Candidate window center in seconds.
        onsets: Annotated onsets of the channel in seconds.
        safe_margin: Minimum distance in seconds from every onset.

    Returns:
        True when the candidate lies at least safe_margin from every onset.
    """
    for onset in onsets:
        if abs(candidate_time - onset) < safe_margin:
            return False
    return True


def get_safe_negative_slices(
    spec: np.ndarray,
    onsets: list[float],
    fs: float,
    window_len_s: float,
    safe_margin_s: float,
    target_count: int,
    rng: np.random.Generator | None = None
) -> list[tuple[np.ndarray, float, float]]:
    """Samples random background windows away from the annotated onsets, with their exact time bounds.

    Window centers are drawn uniformly over the times where a whole window fits, and a center is
    accepted when it lies at least safe_margin_s from every onset. Sampling stops after
    target_count accepted windows or 15 * target_count attempts, so fewer windows may be returned
    on recordings dense in events.

    Args:
        spec: Array whose last axis is time (shape (n_rows, n_samples)).
        onsets: Annotated onsets of the channel in seconds.
        fs: Sampling frequency of the time axis in Hz.
        window_len_s: Window length in seconds.
        safe_margin_s: Minimum distance in seconds between a window center and every onset.
        target_count: Number of windows requested.
        rng: Generator of the window centers; without it a non-deterministic generator is used.

    Returns:
        Up to target_count (window, start_s, end_s) tuples in sampling order, where window is the
        view spec[:, start:end].
    """
    if rng is None:
        rng = np.random.default_rng()
    max_samples = spec.shape[1]
    max_time_s = max_samples / fs
    half_win_s = window_len_s / 2.0
    half_win_samples = int(half_win_s * fs)

    windows_with_meta = []
    attempts = 0
    max_attempts = target_count * 15

    while len(windows_with_meta) < target_count and attempts < max_attempts:
        attempts += 1
        random_center_s = float(rng.uniform(half_win_s, max_time_s - half_win_s))

        if _is_safe_background(random_center_s, onsets, safe_margin_s):
            center_idx = int(random_center_s * fs)
            start_idx = center_idx - half_win_samples
            end_idx = center_idx + half_win_samples

            if start_idx >= 0 and end_idx <= max_samples:
                tstart = start_idx / fs
                tend = end_idx / fs
                windows_with_meta.append((spec[:, start_idx:end_idx], tstart, tend))

    return windows_with_meta


def split_evenly(total: int, n_parts: int, rng: np.random.Generator) -> np.ndarray:
    """Splits an integer total into shares differing by at most one.

    Every part receives total // n_parts; the remainder is given, one unit each, to parts drawn
    from rng without replacement.

    Args:
        total: Total to split.
        n_parts: Number of parts.
        rng: Generator choosing the parts that receive the remainder.

    Returns:
        Integer array of length n_parts summing to total.
    """
    shares = np.full(n_parts, total // n_parts, dtype=int)
    remainder = total - int(shares.sum())
    if remainder:
        shares[rng.choice(n_parts, size=remainder, replace=False)] += 1
    return shares
