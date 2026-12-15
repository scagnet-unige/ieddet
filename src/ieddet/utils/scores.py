"""Continuous detector scores and their pooling onto a fixed epoch grid.

Every scoring detector returns a RecordingScores from BaseIEDDetector.predict_scores: one
ChannelScores per channel, holding either sliding-window scores (LGBM, CNN: one probability
per window center, plus the signal used to align events) or candidate-peak scores
(Envelope: one envelope ratio per local maximum of the envelope). Events at any threshold
are derived from these scores, and pool_epoch_scores reduces them to one score per
(channel, epoch), the common output written by scored runs as <prefix>_epochs.npz.

Epoch grid: epoch e covers [e * epoch_s, (e + 1) * epoch_s), with ceil(duration_s / epoch_s)
epochs, the same convention as ieddet.evaluation.matching.epoch_mask.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from ieddet.utils.postprocess import DEFAULT_PEAK_SEARCH_S, aligned_peak_times, window_search_radius


DEFAULT_EPOCH_S: float = 0.25

ScoreKind = Literal["window", "peak"]


@dataclass
class ChannelScores:
    """Scores of one channel.

    For kind "window", times are sliding-window centers and scores their probabilities; signal and
    fs give the trace used to align an event to the largest absolute sample within
    window_search_radius(window_s, peak_search_s) of its window center. For kind "peak", times are
    candidate event times and scores their detector score; no alignment is needed. Arrays are empty
    when the channel could not be scored (e.g. shorter than one window).

    Attributes:
        kind: "window" (sliding-window probabilities) or "peak" (candidate peaks).
        times: Window centers or candidate times in seconds from the recording start.
        scores: Score of every entry of times.
        window_s: Window length in seconds (window kind only).
        signal: Preprocessed trace used for peak alignment (window kind only), or None.
        fs: Sampling frequency of signal in Hz.
        signal_offset: Index of signal[0] in the sample grid of the recording (non-zero for a block
            of a long recording, see ieddet.utils.blocks).
        aligned: Aligned time of every window, computed beforehand by detach_signal; when set it
            replaces signal.
    """
    kind: ScoreKind
    times: np.ndarray
    scores: np.ndarray
    window_s: float | None = None
    signal: np.ndarray | None = None
    fs: float | None = None
    signal_offset: int = 0
    aligned: np.ndarray | None = None

    def frame(self) -> pd.DataFrame:
        """Returns the scores as a window-layout DataFrame.

        Returns:
            DataFrame with the float columns center_sec (times) and prob (scores).
        """
        return pd.DataFrame({"center_sec": np.asarray(self.times, dtype=float), "prob": np.asarray(self.scores, dtype=float)})


def detach_signal(cs: ChannelScores, peak_search_s: float = DEFAULT_PEAK_SEARCH_S) -> ChannelScores:
    """Replaces the alignment signal of window scores by the aligned time of every window.

    A block of a long recording thereby keeps only its scores; candidate events and epoch pooling
    give the same results as with the signal.

    Args:
        cs: Scores of one channel.
        peak_search_s: Peak search radius in seconds (capped at half the window).

    Returns:
        New window scores with aligned set and no signal; peak scores and channels without a
        signal are returned unchanged.
    """
    if cs.kind != "window" or cs.signal is None:
        return cs
    times = np.asarray(cs.times, dtype=float)
    aligned = aligned_peak_times(cs.signal, float(cs.fs), times, window_search_radius(cs.window_s, peak_search_s), cs.signal_offset)
    return ChannelScores(kind=cs.kind, times=times, scores=cs.scores, window_s=cs.window_s, fs=cs.fs, aligned=aligned)


@dataclass
class RecordingScores:
    """Scores of every channel of one recording.

    Attributes:
        channels: Mapping from channel name to its scores, in channel order. Any mapping is
            accepted, such as the MergedScores of a recording processed in blocks.
        duration_s: Duration of the recording in seconds.
    """
    channels: Mapping[str, ChannelScores]
    duration_s: float

    def window_frames(self) -> dict[str, pd.DataFrame]:
        """Returns the window probabilities of the window-kind channels.

        Returns:
            Mapping from channel to a DataFrame with the columns center_sec and prob; peak-kind
            channels are omitted.
        """
        return {ch: cs.frame() for ch, cs in self.channels.items() if cs.kind == "window"}


@dataclass
class EpochScores:
    """One score per (channel, epoch) of one recording.

    Attributes:
        channels: Channel names, in the row order of score and peak_time.
        epoch_s: Epoch length in seconds.
        duration_s: Duration of the scored recording in seconds.
        score: Float32 array (n_channels, n_epochs); NaN where the epoch is not scored.
        peak_time: Float64 array (n_channels, n_epochs): time in seconds of the strongest evidence
            in the epoch (aligned peak of the best window whose center lies in the epoch, or the
            best candidate peak); NaN when the epoch holds no window center or candidate peak.
        score_name: Name of the score ('probability' or 'envelope_ratio').
        metadata: Free-form run metadata.
    """
    channels: list[str]
    epoch_s: float
    duration_s: float
    score: np.ndarray
    peak_time: np.ndarray
    score_name: str = "probability"
    metadata: dict = field(default_factory=dict)

    @property
    def n_epochs(self) -> int:
        """Number of epochs of the grid."""
        return int(self.score.shape[1])

    def to_frame(self) -> pd.DataFrame:
        """Converts the scores to a long table.

        Returns:
            One row per (channel, epoch) with the columns channel, epoch, epoch_start_s, score
            (float64) and peak_time.
        """
        n_ch, n_ep = self.score.shape
        return pd.DataFrame({
            "channel": np.repeat(np.asarray(self.channels, dtype=object), n_ep),
            "epoch": np.tile(np.arange(n_ep), n_ch),
            "epoch_start_s": np.tile(np.arange(n_ep) * self.epoch_s, n_ch),
            "score": self.score.astype(np.float64).ravel(),
            "peak_time": self.peak_time.ravel(),
        })


def n_epochs_for(duration_s: float, epoch_s: float = DEFAULT_EPOCH_S) -> int:
    """Returns the number of epochs of a recording.

    Args:
        duration_s: Recording duration in seconds.
        epoch_s: Epoch length in seconds.

    Returns:
        ceil(duration_s / epoch_s), with the ratio rounded to 9 decimals so that floating-point
        error never adds an epoch.
    """
    return int(np.ceil(round(duration_s / epoch_s, 9)))


def _best_per_epoch(epoch_idx: np.ndarray, values: np.ndarray, n_epochs: int) -> tuple[np.ndarray, np.ndarray]:
    """Finds the maximum value per epoch and its position.

    Args:
        epoch_idx: Epoch index of every value; indices outside [0, n_epochs) are ignored.
        values: Values to pool; NaN values are ignored.
        n_epochs: Number of epochs of the grid.

    Returns:
        The maximum per epoch (NaN when empty) and the position in values of that maximum (-1 when
        empty).
    """
    best_val = np.full(n_epochs, np.nan)
    best_pos = np.full(n_epochs, -1, dtype=int)
    valid = (epoch_idx >= 0) & (epoch_idx < n_epochs) & ~np.isnan(values)
    if not valid.any():
        return best_val, best_pos
    pos = np.flatnonzero(valid)
    # Sorting by (epoch, value) puts the maximum of every epoch last within its run
    order = np.lexsort((values[pos], epoch_idx[pos]))
    pos = pos[order]
    ep = epoch_idx[pos]
    last = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])
    best_pos[ep[last]] = pos[last]
    best_val[ep[last]] = values[pos[last]]
    return best_val, best_pos


def _aligned_times(cs: ChannelScores, centers: np.ndarray, peak_search_s: float = DEFAULT_PEAK_SEARCH_S) -> np.ndarray:
    """Computes the aligned time of the window around every center.

    Uses the search radius of nms_aligned_peaks, so the times equal those of the events.

    Args:
        cs: Window scores of one channel, with its alignment signal.
        centers: Window centers in seconds.
        peak_search_s: Peak search radius in seconds (capped at half the window).

    Returns:
        Aligned times in seconds; the centers themselves when the channel has no signal.
    """
    if cs.signal is None or cs.fs is None or cs.window_s is None or centers.size == 0:
        return centers.astype(float)
    return aligned_peak_times(cs.signal, float(cs.fs), centers, window_search_radius(cs.window_s, peak_search_s), cs.signal_offset)


def pool_channel(
    cs: ChannelScores,
    n_epochs: int,
    epoch_s: float = DEFAULT_EPOCH_S,
    peak_search_s: float = DEFAULT_PEAK_SEARCH_S
) -> tuple[np.ndarray, np.ndarray]:
    """Pools the scores of one channel onto the epoch grid.

    For kind "window", the score of an epoch is the maximum, over the epoch, of the piecewise-linear
    interpolation of probability versus window center, i.e. the maximum of the window probabilities
    whose center lies in the epoch and of the interpolated values at both epoch edges. This removes
    the bias of epochs holding more window centers when the window step does not divide epoch_s. An
    epoch is scored when it holds a window center or its left edge lies within the span of the
    centers; other epochs are NaN.

    For kind "peak", the score of an epoch is the maximum score of the candidate peaks inside it,
    and 0 for epochs without candidates; every epoch of a non-empty channel is scored.

    Args:
        cs: Scores of one channel.
        n_epochs: Number of epochs of the grid.
        epoch_s: Epoch length in seconds.
        peak_search_s: Peak search radius in seconds used for the peak times of window scores.

    Returns:
        The epoch scores and the peak times (seconds, NaN when the epoch holds no window center or
        candidate), both of length n_epochs. An empty channel gives all-NaN arrays.
    """
    score = np.full(n_epochs, np.nan)
    peak_time = np.full(n_epochs, np.nan)
    times = np.asarray(cs.times, dtype=float)
    values = np.asarray(cs.scores, dtype=float)
    if times.size == 0 or n_epochs == 0:
        return score, peak_time

    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    epoch_idx = np.floor(times / epoch_s + 1e-9).astype(int)
    best_val, best_pos = _best_per_epoch(epoch_idx, values, n_epochs)

    has_best = best_pos >= 0
    if cs.kind == "window":
        edges = np.arange(n_epochs + 1) * epoch_s
        edge_vals = np.interp(edges, times, values, left=np.nan, right=np.nan)
        stacked = np.vstack([best_val, edge_vals[:-1], edge_vals[1:]])
        # Scored when the interpolant covers part of the epoch: a center inside it, or its left edge within the span
        scored = has_best | ~np.isnan(edge_vals[:-1])
        score[scored] = np.nanmax(stacked[:, scored], axis=0)
        if cs.aligned is not None:
            peak_time[has_best] = np.asarray(cs.aligned, dtype=float)[order][best_pos[has_best]]
        else:
            peak_time[has_best] = _aligned_times(cs, times[best_pos[has_best]], peak_search_s)
    else:
        score[:] = 0.0
        score[has_best] = best_val[has_best]
        peak_time[has_best] = times[best_pos[has_best]]
    return score, peak_time


def pool_epoch_scores(
    scores: RecordingScores,
    epoch_s: float = DEFAULT_EPOCH_S,
    score_name: str = "probability",
    metadata: dict | None = None,
    peak_search_s: float = DEFAULT_PEAK_SEARCH_S
) -> EpochScores:
    """Pools every channel of a recording onto the epoch grid (see pool_channel).

    Args:
        scores: Scores of the recording.
        epoch_s: Epoch length in seconds.
        score_name: Name of the score stored with the result.
        metadata: Free-form metadata stored with the result.
        peak_search_s: Peak search radius in seconds used for the peak times of window scores.

    Returns:
        The epoch scores of the recording, rows in channel order.
    """
    n_epochs = n_epochs_for(scores.duration_s, epoch_s)
    channels = list(scores.channels)
    score = np.full((len(channels), n_epochs), np.nan, dtype=np.float32)
    peak_time = np.full((len(channels), n_epochs), np.nan, dtype=np.float64)
    for row, ch in enumerate(channels):
        s, p = pool_channel(scores.channels[ch], n_epochs, epoch_s, peak_search_s)
        score[row] = s
        peak_time[row] = p
    return EpochScores(
        channels=channels, epoch_s=float(epoch_s), duration_s=float(scores.duration_s),
        score=score, peak_time=peak_time, score_name=score_name, metadata=dict(metadata or {})
    )
