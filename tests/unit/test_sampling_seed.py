"""Tests of the seeding of the training window samplers (ieddet.utils.windows)."""
import numpy as np

from ieddet.utils.windows import extract_centered_windows, get_safe_negative_slices

FS = 250.0
WINDOW_S = 0.25
SAFE_MARGIN_S = 2.0
ONSETS = [20.0, 45.5]


def _spec() -> np.ndarray:
    """Returns one channel of Gaussian noise of 60 s at FS."""
    return np.random.default_rng(0).normal(size=(1, int(60 * FS)))


def _times(windows: list[tuple[np.ndarray, float, float]]) -> list[tuple[float, float]]:
    """Returns the (start, end) times of sampled windows.

    Args:
        windows: (window, start_s, end_s) tuples.

    Returns:
        The (start_s, end_s) pairs.
    """
    return [(tstart, tend) for _, tstart, tend in windows]


def test_negatives_are_reproducible_for_a_seed() -> None:
    """Checks that negative windows are reproducible for a seed and differ between seeds."""
    spec = _spec()
    first = get_safe_negative_slices(spec, ONSETS, FS, WINDOW_S, SAFE_MARGIN_S, 20, rng=np.random.default_rng(7))
    second = get_safe_negative_slices(spec, ONSETS, FS, WINDOW_S, SAFE_MARGIN_S, 20, rng=np.random.default_rng(7))
    other = get_safe_negative_slices(spec, ONSETS, FS, WINDOW_S, SAFE_MARGIN_S, 20, rng=np.random.default_rng(8))
    assert len(first) == 20
    assert _times(first) == _times(second)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(first, second))
    assert _times(first) != _times(other)


def test_negatives_keep_the_safe_margin() -> None:
    """Checks that negative window centers keep the safe margin from every onset."""
    windows = get_safe_negative_slices(_spec(), ONSETS, FS, WINDOW_S, SAFE_MARGIN_S, 50, rng=np.random.default_rng(1))
    assert windows
    for _, tstart, tend in windows:
        center = (tstart + tend) / 2.0
        assert all(abs(center - onset) >= SAFE_MARGIN_S - 1.0 / FS for onset in ONSETS)


def test_jitter_is_reproducible_for_a_seed() -> None:
    """Checks that jittered positive windows are reproducible for a seed and differ between seeds."""
    spec = _spec()
    args = (spec, ONSETS, FS, WINDOW_S)
    first = extract_centered_windows(*args, jitter_max_s=0.1, rng=np.random.default_rng(3))
    second = extract_centered_windows(*args, jitter_max_s=0.1, rng=np.random.default_rng(3))
    other = extract_centered_windows(*args, jitter_max_s=0.1, rng=np.random.default_rng(4))
    assert _times(first) == _times(second)
    assert _times(first) != _times(other)


def test_no_jitter_is_deterministic_without_rng() -> None:
    """Checks that positive windows without jitter are deterministic without a generator."""
    spec = _spec()
    assert _times(extract_centered_windows(spec, ONSETS, FS, WINDOW_S)) == _times(
        extract_centered_windows(spec, ONSETS, FS, WINDOW_S)
    )
