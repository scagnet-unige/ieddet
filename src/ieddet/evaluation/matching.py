"""Event matching rules.

Two rules compare a reference event set with a predicted one on a single channel: tolerance
matching (primary), a greedy nearest-first one-to-one assignment of events closer than a
tolerance, and epoch matching (secondary), which binarizes both sets on a grid of fixed-length
epochs. Neither rule treats the reference as special, so any rater (ground truth or model) can
play either role.

Epoch matching has two variants (EPOCH_RULES). Under 'strict', an epoch is a TP when it holds
both a reference and a predicted onset. Under 'tolerant', a reference epoch is a TP when a
predicted onset falls in it or in an adjacent epoch, and a predicted epoch is an FP only when no
reference onset falls in it or in an adjacent epoch; the epochs adjacent to a reference epoch
that hold no reference onset form a guard band that is counted neither as FP nor as TN. The
tolerant rule removes the dependence on the grid phase: a reference onset at 10.249 s and a
prediction at 10.251 s fall in adjacent 0.25 s epochs and are an FP plus an FN under the strict
rule, but a TP under the tolerant rule.
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


# Absolute slack of the banded candidate search; the exact tolerance test is applied afterwards
_BAND_EPS: float = 1e-9

EVENT_KEYS: tuple[str, str] = ("recording", "channel")

EpochRule = Literal["strict", "tolerant"]
EPOCH_RULES: tuple[str, ...] = ("strict", "tolerant")


@dataclass(frozen=True)
class MatchResult:
    """Outcome of one-to-one tolerance matching.

    All indices refer to the positions of the input arrays as given (not sorted); ref_idx[k] is
    matched with pred_idx[k].

    Attributes:
        ref_idx: Positions of the matched reference onsets.
        pred_idx: Positions of the matched predicted onsets.
        ref_unmatched: Sorted positions of the unmatched reference onsets.
        pred_unmatched: Sorted positions of the unmatched predicted onsets.
    """
    ref_idx: np.ndarray
    pred_idx: np.ndarray
    ref_unmatched: np.ndarray
    pred_unmatched: np.ndarray

    @property
    def tp(self) -> int:
        """Matched pairs (true positives)."""
        return int(self.ref_idx.size)

    @property
    def fp(self) -> int:
        """Unmatched predictions (false positives)."""
        return int(self.pred_unmatched.size)

    @property
    def fn(self) -> int:
        """Unmatched reference events (false negatives)."""
        return int(self.ref_unmatched.size)


def match_events(ref_onsets: np.ndarray, pred_onsets: np.ndarray, tolerance_s: float = 0.25) -> MatchResult:
    """Matches predicted and reference onsets one to one, greedily and nearest first.

    Candidate pairs with |ref - pred| <= tolerance_s are matched in order of increasing distance
    (ties keep the order of increasing reference, then predicted onset); every onset is used at
    most once. Candidate pairs are generated with a sorted band search, so memory grows with the
    number of candidate pairs rather than with the product of the set sizes.

    Args:
        ref_onsets: Reference onsets in seconds.
        pred_onsets: Predicted onsets in seconds.
        tolerance_s: Maximum distance in seconds of a matched pair.

    Returns:
        The matched index pairs and the unmatched indices of both sets.
    """
    ref = np.asarray(ref_onsets, dtype=float).ravel()
    pred = np.asarray(pred_onsets, dtype=float).ravel()
    empty = np.array([], dtype=int)
    if ref.size == 0 or pred.size == 0:
        return MatchResult(empty, empty.copy(), np.arange(ref.size), np.arange(pred.size))

    ref_order = np.argsort(ref, kind="stable")
    pred_order = np.argsort(pred, kind="stable")
    ref_sorted, pred_sorted = ref[ref_order], pred[pred_order]

    # Banded Candidate Search
    lo = np.searchsorted(pred_sorted, ref_sorted - tolerance_s - _BAND_EPS, side="left")
    hi = np.searchsorted(pred_sorted, ref_sorted + tolerance_s + _BAND_EPS, side="right")
    counts = hi - lo
    cand_ref = np.repeat(np.arange(ref_sorted.size), counts)
    starts = np.repeat(lo - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    cand_pred = np.arange(cand_ref.size) + starts
    distances = np.abs(ref_sorted[cand_ref] - pred_sorted[cand_pred])
    keep = distances <= tolerance_s
    cand_ref, cand_pred, distances = cand_ref[keep], cand_pred[keep], distances[keep]

    # Greedy Nearest-First Assignment
    used_ref = np.zeros(ref_sorted.size, dtype=bool)
    used_pred = np.zeros(pred_sorted.size, dtype=bool)
    pairs_ref, pairs_pred = [], []
    for k in np.argsort(distances, kind="stable"):
        r, p = cand_ref[k], cand_pred[k]
        if not used_ref[r] and not used_pred[p]:
            used_ref[r] = used_pred[p] = True
            pairs_ref.append(r)
            pairs_pred.append(p)

    pairs_ref_arr = ref_order[np.asarray(pairs_ref, dtype=int)]
    pairs_pred_arr = pred_order[np.asarray(pairs_pred, dtype=int)]
    return MatchResult(
        ref_idx=pairs_ref_arr,
        pred_idx=pairs_pred_arr,
        ref_unmatched=np.sort(ref_order[~used_ref]),
        pred_unmatched=np.sort(pred_order[~used_pred]),
    )


def epoch_mask(onsets: np.ndarray, total_duration_s: float, epoch_s: float = 0.25) -> np.ndarray:
    """Builds the epoch mask of a set of onsets.

    Args:
        onsets: Onsets in seconds.
        total_duration_s: Duration of the recording in seconds.
        epoch_s: Epoch length in seconds.

    Returns:
        Boolean mask over ceil(total_duration_s / epoch_s) epochs, True where an onset falls;
        onsets outside the grid are ignored.
    """
    total_epochs = int(np.ceil(total_duration_s / epoch_s))
    mask = np.zeros(total_epochs, dtype=bool)
    onsets = np.asarray(onsets, dtype=float).ravel()
    if onsets.size:
        idx = np.floor(onsets / epoch_s).astype(int)
        mask[idx[(idx >= 0) & (idx < total_epochs)]] = True
    return mask


def dilate_mask(mask: np.ndarray) -> np.ndarray:
    """Extends a mask by one epoch on each side.

    Args:
        mask: Boolean epoch mask.

    Returns:
        Mask that is True where the epoch or an adjacent one is True.
    """
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    return out


def epoch_masks(
    ref_onsets: np.ndarray,
    pred_onsets: np.ndarray,
    total_duration_s: float,
    epoch_s: float = 0.25,
    epoch_rule: EpochRule = "strict"
) -> dict[str, np.ndarray]:
    """Computes the per-epoch TP, FP, FN and TN masks of one channel under an epoch rule.

        strict:   TP = ref & pred, FP = ~ref & pred, FN = ref & ~pred, TN = ~ref & ~pred.
        tolerant: TP = ref & dilate(pred), FN = ref & ~dilate(pred), FP = pred & ~dilate(ref),
                  TN = ~pred & ~dilate(ref); the guard epochs dilate(ref) & ~ref are in no
                  category.

    TP and FN are reference epochs, so the epoch sensitivity is a fraction of reference epochs.

    Args:
        ref_onsets: Reference onsets in seconds.
        pred_onsets: Predicted onsets in seconds.
        total_duration_s: Duration of the recording in seconds.
        epoch_s: Epoch length in seconds.
        epoch_rule: 'strict' or 'tolerant'.

    Returns:
        Mapping from 'TP', 'FP', 'FN' and 'TN' to boolean epoch masks.

    Raises:
        ValueError: If epoch_rule is unknown.
    """
    if epoch_rule not in EPOCH_RULES:
        raise ValueError(f"Unknown epoch_rule {epoch_rule!r}; expected one of {EPOCH_RULES}.")
    y_true = epoch_mask(ref_onsets, total_duration_s, epoch_s)
    y_pred = epoch_mask(pred_onsets, total_duration_s, epoch_s)
    if epoch_rule == "strict":
        return {"TP": y_true & y_pred, "FP": ~y_true & y_pred, "FN": y_true & ~y_pred, "TN": ~y_true & ~y_pred}
    near_true = dilate_mask(y_true)
    near_pred = dilate_mask(y_pred)
    return {"TP": y_true & near_pred, "FP": y_pred & ~near_true, "FN": y_true & ~near_pred, "TN": ~y_pred & ~near_true}


def epoch_counts(
    ref_onsets: np.ndarray,
    pred_onsets: np.ndarray,
    total_duration_s: float,
    epoch_s: float = 0.25,
    epoch_rule: EpochRule = "strict"
) -> dict[str, int]:
    """Counts the epoch-level TP, FP, FN and TN of one channel under an epoch rule (see epoch_masks).

    Args:
        ref_onsets: Reference onsets in seconds.
        pred_onsets: Predicted onsets in seconds.
        total_duration_s: Duration of the recording in seconds.
        epoch_s: Epoch length in seconds.
        epoch_rule: 'strict' or 'tolerant'.

    Returns:
        Mapping with the keys epoch_TP, epoch_FP, epoch_FN and epoch_TN.
    """
    masks = epoch_masks(ref_onsets, pred_onsets, total_duration_s, epoch_s, epoch_rule)
    return {f"epoch_{category}": int(masks[category].sum()) for category in ("TP", "FP", "FN", "TN")}


def label_events(
    ref_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    tolerance_s: float = 0.25,
    keys: tuple[str, ...] = EVENT_KEYS
) -> pd.DataFrame:
    """Labels every event of two event tables by tolerance matching within each group of keys.

    Args:
        ref_df: Reference events with an 'onset' column and the key columns.
        pred_df: Predicted events with an 'onset' column and the key columns.
        tolerance_s: Maximum distance in seconds of a matched pair.
        keys: Grouping columns (by default recording and channel).

    Returns:
        The predicted events with category TP or FP (source 'pred') stacked on the reference events
        with category TP or FN (source 'ref'), sorted by keys and onset. match_onset holds the onset
        of the matched partner and offset_s the signed difference pred - ref (NaN when unmatched).
        All input columns are preserved.
    """
    keys = list(keys)
    ref_groups = {k: g for k, g in ref_df.groupby(keys, sort=False)} if len(ref_df) else {}
    pred_groups = {k: g for k, g in pred_df.groupby(keys, sort=False)} if len(pred_df) else {}
    labelled: list[pd.DataFrame] = []

    for group_key in set(ref_groups) | set(pred_groups):
        ref_g = ref_groups.get(group_key, ref_df.iloc[0:0])
        pred_g = pred_groups.get(group_key, pred_df.iloc[0:0])
        result = match_events(ref_g["onset"].to_numpy(), pred_g["onset"].to_numpy(), tolerance_s)

        pred_out = pred_g.copy()
        pred_out["source"] = "pred"
        pred_out["category"] = "FP"
        pred_out["match_onset"] = np.nan
        ref_out = ref_g.copy()
        ref_out["source"] = "ref"
        ref_out["category"] = "FN"
        ref_out["match_onset"] = np.nan

        if result.tp:
            ref_onsets = ref_g["onset"].to_numpy()[result.ref_idx]
            pred_onsets = pred_g["onset"].to_numpy()[result.pred_idx]
            pred_pos = pred_out.columns.get_indexer(["category", "match_onset"])
            ref_pos = ref_out.columns.get_indexer(["category", "match_onset"])
            pred_out.iloc[result.pred_idx, pred_pos[0]] = "TP"
            pred_out.iloc[result.pred_idx, pred_pos[1]] = ref_onsets
            ref_out.iloc[result.ref_idx, ref_pos[0]] = "TP"
            ref_out.iloc[result.ref_idx, ref_pos[1]] = pred_onsets

        labelled.extend([pred_out, ref_out])

    if not labelled:
        out = pd.concat([pred_df.iloc[0:0], ref_df.iloc[0:0]], ignore_index=True)
        for col in ("source", "category"):
            out[col] = pd.Series(dtype="str")
        out["match_onset"] = pd.Series(dtype="float64")
        out["offset_s"] = pd.Series(dtype="float64")
        return out

    out = pd.concat(labelled, ignore_index=True)
    is_pred = out["source"] == "pred"
    out["offset_s"] = np.where(is_pred, out["onset"] - out["match_onset"], out["match_onset"] - out["onset"])
    return out.sort_values(keys + ["onset"], kind="stable").reset_index(drop=True)
