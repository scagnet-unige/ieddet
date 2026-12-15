"""Epoch-level evaluation from the epoch scores of scored runs ('*_epochs.npz').

Every scored run stores one score per (channel, epoch) on a fixed grid of epoch_s seconds (see
ieddet.utils.scores and docs/OUTPUTS.md). Labelling every epoch with the reference events (an
epoch is positive when a reference onset falls in it, as in matching.epoch_mask) gives (score,
label) pairs over the whole channel universe of the inventory. Sorting them once yields the exact
epoch-level confusion counts at every distinct score, so the curves need no threshold grid and
every detector, including Envelope, lands on the same grid.

An epoch whose score is NaN (not scored: recording edges, channels too short, recordings or
channels missing from the run) is never predicted positive, so its positives count as false
negatives at every threshold.

The epoch curve is not the epoch count of the events at the same threshold: an epoch is positive
here when any window or candidate in it reaches the threshold, whereas the events of a run mark
only the epoch of each event onset after NMS or burst merging. Event-level tolerance metrics come
from the scored events (metrics.threshold_curve).

Under the tolerant epoch rule (matching.epoch_masks), a reference epoch is detected when its own
or an adjacent epoch reaches the threshold, so it takes the maximum score of the three; the guard
epochs adjacent to a reference epoch are dropped from the table. The curve then equals the
tolerant epoch counts of the epochs reaching each threshold.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ieddet.utils.bids import channel_universe
from ieddet.evaluation.matching import EPOCH_RULES, EpochRule, dilate_mask, epoch_mask
from ieddet.evaluation.metrics import check_channels, epoch_rates
from ieddet.utils.bids import parse_entities, recording_key
from ieddet.utils.io import load_epoch_scores_npz


EPOCH_SCORE_COLUMNS: list[str] = ["rater", "recording", "subject", "channel", "epoch", "score", "peak_time"]
EPOCH_TABLE_COLUMNS: list[str] = ["recording", "subject", "channel", "epoch", "score", "peak_time", "label"]
CURVE_COUNT_COLUMNS: list[str] = ["epoch_TP", "epoch_FP", "epoch_FN", "epoch_TN"]


def load_epoch_file(path: str | Path, rater: str) -> pd.DataFrame:
    """Loads one '*_epochs.npz' into a long table, one row per channel and epoch.

    Args:
        path: Epoch scores archive.
        rater: Name stored in the 'rater' column.

    Returns:
        Table with the columns of EPOCH_SCORE_COLUMNS; the epoch length is stored in
        attrs["epoch_s"].
    """
    path = Path(path)
    epochs = load_epoch_scores_npz(path)
    df = epochs.to_frame().drop(columns="epoch_start_s")
    df.insert(0, "subject", f"sub-{parse_entities(path.name)['sub']}")
    df.insert(0, "recording", recording_key(path.name))
    df.insert(0, "rater", rater)
    df.attrs["epoch_s"] = epochs.epoch_s
    return df[EPOCH_SCORE_COLUMNS]


def load_model_epochs(model_dir: str | Path, rater: str | None = None, subjects: list[str] | None = None) -> pd.DataFrame:
    """Loads every '*_epochs.npz' of a model folder into one long table.

    Args:
        model_dir: Detections folder of the model.
        rater: Name stored in the 'rater' column; defaults to the folder name.
        subjects: Optional subject filter ("XX" or "sub-XX").

    Returns:
        Table with the columns of EPOCH_SCORE_COLUMNS; the epoch length is stored in
        attrs["epoch_s"] (absent when no file is found).

    Raises:
        ValueError: If the files of the run mix epoch lengths.
    """
    model_dir = Path(model_dir)
    rater = rater or model_dir.name
    wanted = {s if s.startswith("sub-") else f"sub-{s}" for s in subjects} if subjects else None
    frames, epoch_lengths = [], set()
    for path in sorted(model_dir.glob("*_epochs.npz")):
        if wanted is not None and f"sub-{parse_entities(path.name)['sub']}" not in wanted:
            continue
        frame = load_epoch_file(path, rater)
        epoch_lengths.add(frame.attrs["epoch_s"])
        frames.append(frame)
    if len(epoch_lengths) > 1:
        raise ValueError(f"{model_dir} mixes epoch lengths {sorted(epoch_lengths)}.")
    if not frames:
        return pd.DataFrame(columns=EPOCH_SCORE_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df.attrs["epoch_s"] = epoch_lengths.pop()
    return df


def _neighbourhood_max(score: np.ndarray, peak_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes the maximum score over every epoch and its two neighbours.

    Args:
        score: Epoch scores of one channel (NaN ignored).
        peak_time: Peak time of every epoch.

    Returns:
        The neighbourhood maximum (NaN when all three are NaN) and the peak time of the maximizing
        epoch.
    """
    n = score.size
    stacked = np.full((3, n), -np.inf)
    times = np.full((3, n), np.nan)
    for row, shift in enumerate((-1, 0, 1)):
        lo, hi = max(0, -shift), min(n, n - shift)
        stacked[row, lo:hi] = np.where(np.isnan(score[lo + shift:hi + shift]), -np.inf, score[lo + shift:hi + shift])
        times[row, lo:hi] = peak_time[lo + shift:hi + shift]
    best = np.argmax(stacked, axis=0)
    columns = np.arange(n)
    value = stacked[best, columns]
    return np.where(np.isneginf(value), np.nan, value), times[best, columns]


def epoch_table(
    epoch_scores: pd.DataFrame,
    ref_df: pd.DataFrame,
    inventory: pd.DataFrame,
    epoch_s: float | None = None,
    epoch_rule: EpochRule = "strict",
    strict: bool = True
) -> pd.DataFrame:
    """Labels the epochs of one rater over the channel universe of the inventory.

    The epoch count of every channel follows matching.epoch_mask on the inventory duration; scores
    beyond it are dropped and missing scores are NaN. label is True when a reference onset of that
    recording and channel falls in the epoch.

    Args:
        epoch_scores: Long table of load_model_epochs (one rater).
        ref_df: Reference event table (e.g. ground truth).
        inventory: Recording inventory defining recordings, channels and durations.
        epoch_s: Epoch length in seconds; defaults to epoch_scores.attrs["epoch_s"] and must match
            it.
        epoch_rule: 'strict', or 'tolerant': reference epochs take the maximum score of themselves
            and their neighbours, and the guard epochs adjacent to a reference epoch are dropped
            (see the module docstring).
        strict: Whether to raise on reference events of an inventoried recording whose channel is
            not inventoried (metrics.check_channels); otherwise they are ignored.

    Returns:
        Table with the columns of EPOCH_TABLE_COLUMNS; attrs holds epoch_s and epoch_rule.

    Raises:
        ValueError: If epoch_rule is unknown, epoch_s is unknown or differs from the stored one,
            the scores hold several raters, or strict and reference events lie on uninventoried
            channels.
    """
    if epoch_rule not in EPOCH_RULES:
        raise ValueError(f"Unknown epoch_rule {epoch_rule!r}; expected one of {EPOCH_RULES}.")
    if strict:
        check_channels(ref_df[["recording", "channel"]], inventory)
    stored = epoch_scores.attrs.get("epoch_s")
    if epoch_s is None:
        if stored is None:
            raise ValueError("epoch_s is unknown: pass it or load the scores with load_model_epochs.")
        epoch_s = float(stored)
    elif stored is not None and not np.isclose(float(stored), epoch_s):
        raise ValueError(f"Epoch scores use epoch_s={stored}, requested {epoch_s}.")

    if epoch_scores["rater"].nunique() > 1:
        raise ValueError("epoch_table expects the epoch scores of a single rater.")

    score_groups = {k: g for k, g in epoch_scores.groupby(["recording", "channel"], sort=False)}
    ref_groups = {k: g["onset"].to_numpy() for k, g in ref_df.groupby(["recording", "channel"])}
    empty = np.array([], dtype=float)

    frames = []
    for rec, subj, ch, dur in channel_universe(inventory)[["recording", "subject", "channel", "duration_s"]].itertuples(index=False):
        label = epoch_mask(ref_groups.get((rec, ch), empty), float(dur), epoch_s)
        n = label.size
        score = np.full(n, np.nan)
        peak_time = np.full(n, np.nan)
        group = score_groups.get((rec, ch))
        if group is not None:
            idx = group["epoch"].to_numpy(dtype=int)
            inside = (idx >= 0) & (idx < n)
            score[idx[inside]] = group["score"].to_numpy(dtype=float)[inside]
            peak_time[idx[inside]] = group["peak_time"].to_numpy(dtype=float)[inside]
        epoch = np.arange(n)
        if epoch_rule == "tolerant":
            near_score, near_time = _neighbourhood_max(score, peak_time)
            score = np.where(label, near_score, score)
            peak_time = np.where(label, near_time, peak_time)
            keep = label | ~dilate_mask(label)
            epoch, score, peak_time, label = epoch[keep], score[keep], peak_time[keep], label[keep]
        frames.append(pd.DataFrame({
            "recording": rec, "subject": subj, "channel": ch, "epoch": epoch,
            "score": score, "peak_time": peak_time, "label": label,
        }))
    if not frames:
        return pd.DataFrame(columns=EPOCH_TABLE_COLUMNS)
    table = pd.concat(frames, ignore_index=True)
    table.attrs["epoch_s"] = epoch_s
    table.attrs["epoch_rule"] = epoch_rule
    return table


def _curve(score: np.ndarray, label: np.ndarray) -> pd.DataFrame:
    """Computes the exact epoch confusion counts and metrics at every distinct score.

    Args:
        score: Epoch scores (NaN never predicted positive).
        label: Epoch labels.

    Returns:
        One row per distinct score in decreasing order, with threshold, CURVE_COUNT_COLUMNS, n_pos,
        n_neg, epoch_fpr and the metrics of metrics.EPOCH_METRICS.
    """
    label = label.astype(bool)
    n_pos = int(label.sum())
    n_neg = int(label.size - n_pos)
    scored = ~np.isnan(score)
    order = np.argsort(-score[scored], kind="stable")
    s_sorted = score[scored][order]
    y_sorted = label[scored][order]
    if s_sorted.size == 0:
        return pd.DataFrame(columns=["threshold"] + CURVE_COUNT_COLUMNS + ["n_pos", "n_neg", "epoch_fpr"])

    last = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    tp = np.cumsum(y_sorted)[last]
    fp = np.cumsum(~y_sorted)[last]
    fn = n_pos - tp
    tn = n_neg - fp
    curve = pd.DataFrame({
        "threshold": s_sorted[last], "epoch_TP": tp, "epoch_FP": fp, "epoch_FN": fn, "epoch_TN": tn,
        "n_pos": n_pos, "n_neg": n_neg,
    })
    with np.errstate(divide="ignore", invalid="ignore"):
        curve["epoch_fpr"] = fp / n_neg if n_neg else np.nan
    for name, values in epoch_rates(tp, fp, fn, tn).items():
        curve[name] = values
    return curve


def epoch_curve(table: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Computes the exact epoch-level curve of a labelled epoch table.

    Every epoch whose score is >= threshold is predicted positive, at every distinct score.

    Args:
        table: Table of epoch_table.
        by: Grouping column(s) (e.g. "subject") for one curve per group, or None.

    Returns:
        One row per distinct score (per group), in decreasing order, with the epoch counts, the
        totals n_pos and n_neg, the false-positive rate and the metrics of metrics.EPOCH_METRICS.
    """
    if by is None:
        return _curve(table["score"].to_numpy(dtype=float), table["label"].to_numpy(dtype=bool))
    by = [by] if isinstance(by, str) else list(by)
    frames = []
    for key, group in table.groupby(by, sort=True):
        curve = _curve(group["score"].to_numpy(dtype=float), group["label"].to_numpy(dtype=bool))
        for col, value in zip(by, key if isinstance(key, tuple) else (key,)):
            curve.insert(0, col, value)
        frames.append(curve)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def epoch_curve_areas(curve: pd.DataFrame) -> dict[str, float]:
    """Computes the areas of one epoch_curve exactly from its points.

    epoch_ap is the average precision, the sum over decreasing thresholds of (recall increment) x
    precision; unscored epochs are never retrieved, so recall may stop below 1. epoch_roc_auc is
    the area under the ROC curve from (0, 0) through every point to (1, 1); the closing segment
    treats unscored epochs as tied at the lowest score.

    Args:
        curve: One curve of epoch_curve.

    Returns:
        Mapping with epoch_ap, epoch_roc_auc, epoch_max_sensitivity and positive_rate (NaN for an
        empty curve or a missing class).
    """
    if curve.empty:
        return {"epoch_ap": float("nan"), "epoch_roc_auc": float("nan"), "epoch_max_sensitivity": float("nan"), "positive_rate": float("nan")}
    n_pos = float(curve["n_pos"].iloc[0])
    n_neg = float(curve["n_neg"].iloc[0])
    tp = curve["epoch_TP"].to_numpy(dtype=float)
    fp = curve["epoch_FP"].to_numpy(dtype=float)
    recall = tp / n_pos if n_pos else np.full(tp.shape, np.nan)
    precision = tp / (tp + fp)
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision)) if n_pos else float("nan")
    if n_pos and n_neg:
        tpr = np.r_[0.0, recall, 1.0]
        fpr = np.r_[0.0, fp / n_neg, 1.0]
        roc_auc = float(np.trapezoid(tpr, fpr))
    else:
        roc_auc = float("nan")
    return {
        "epoch_ap": ap,
        "epoch_roc_auc": roc_auc,
        "epoch_max_sensitivity": float(recall[-1]) if n_pos else float("nan"),
        "positive_rate": n_pos / (n_pos + n_neg) if (n_pos + n_neg) else float("nan"),
    }

