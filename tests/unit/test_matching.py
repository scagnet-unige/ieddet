"""Tests of the tolerance and epoch matching rules of ieddet.evaluation.matching."""
import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation.matching import epoch_counts, epoch_masks, label_events, match_events


def brute_force_pairs(ref: np.ndarray, pred: np.ndarray, tolerance_s: float) -> set[tuple[float, float]]:
    """Matches onsets with the original dense-matrix greedy matcher (reference implementation).

    Args:
        ref: Reference onsets.
        pred: Predicted onsets.
        tolerance_s: Matching tolerance in seconds.

    Returns:
        The matched (reference onset, predicted onset) pairs.
    """
    gt, pr = np.sort(ref), np.sort(pred)
    if gt.size == 0 or pr.size == 0:
        return set()
    distances = np.abs(gt[:, None] - pr[None, :])
    gt_idx, pred_idx = np.nonzero(distances <= tolerance_s)
    order = np.argsort(distances[gt_idx, pred_idx], kind="stable")
    used_gt, used_pred, pairs = set(), set(), set()
    for k in order:
        g, p = int(gt_idx[k]), int(pred_idx[k])
        if g not in used_gt and p not in used_pred:
            used_gt.add(g)
            used_pred.add(p)
            pairs.add((float(gt[g]), float(pr[p])))
    return pairs


@pytest.mark.parametrize("seed", range(20))
def test_banded_matching_equals_brute_force(seed: int) -> None:
    """Checks that the banded matcher equals the dense reference on random onsets."""
    rng = np.random.default_rng(seed)
    ref = np.round(rng.uniform(0, 30, rng.integers(0, 60)), 3)
    pred = np.round(rng.uniform(0, 30, rng.integers(0, 60)), 3)
    result = match_events(ref, pred, 0.25)
    pairs = {(float(ref[r]), float(pred[p])) for r, p in zip(result.ref_idx, result.pred_idx)}
    assert pairs == brute_force_pairs(ref, pred, 0.25)
    assert result.tp + result.fn == ref.size and result.tp + result.fp == pred.size


def test_indices_refer_to_unsorted_inputs_and_partition() -> None:
    """Checks that indices refer to the unsorted inputs and partition both sets."""
    ref = np.array([5.0, 1.0, 9.0])
    pred = np.array([9.1, 1.05, 20.0])
    result = match_events(ref, pred, 0.25)
    assert sorted(zip(result.ref_idx.tolist(), result.pred_idx.tolist())) == [(1, 1), (2, 0)]
    assert result.ref_unmatched.tolist() == [0]
    assert result.pred_unmatched.tolist() == [2]
    assert (result.tp, result.fp, result.fn) == (2, 1, 1)


def _outcome(ref: np.ndarray, pred: np.ndarray, tolerance_s: float = 0.25) -> tuple[int, int, int]:
    """Returns the (TP, FP, FN) counts of match_events.

    Args:
        ref: Reference onsets.
        pred: Predicted onsets.
        tolerance_s: Matching tolerance in seconds.

    Returns:
        The counts of the match.
    """
    result = match_events(ref, pred, tolerance_s)
    return result.tp, result.fp, result.fn


def test_tolerance_boundary_is_inclusive() -> None:
    """Checks that the tolerance boundary is inclusive."""
    assert _outcome(np.array([1.0]), np.array([1.25])) == (1, 0, 0)
    assert _outcome(np.array([1.0]), np.array([1.2501])) == (0, 1, 1)


def test_tolerance_matching_is_one_to_one() -> None:
    """Checks that tolerance matching is one to one."""
    # 1.0-1.05 and 1.3-1.1 match; 4.6 is 0.4 s from 5.0, outside the tolerance
    assert _outcome(np.array([1.0, 1.3, 5.0]), np.array([1.05, 1.1, 4.6, 8.0])) == (2, 2, 1)


def test_tolerance_matching_empty_inputs() -> None:
    """Checks tolerance matching with empty inputs."""
    assert _outcome(np.array([]), np.array([2.0])) == (0, 1, 0)
    assert _outcome(np.array([2.0]), np.array([])) == (0, 0, 1)


def test_epoch_masks_categories() -> None:
    """Checks that every onset falls in the epoch of index floor(onset / epoch_s) of its category."""
    masks = epoch_masks(np.array([1.0, 5.0, 9.0]), np.array([1.1, 7.0]), total_duration_s=10.0, epoch_s=0.25)
    assert np.flatnonzero(masks["TP"]).tolist() == [4]
    assert np.flatnonzero(masks["FP"]).tolist() == [28]
    assert np.flatnonzero(masks["FN"]).tolist() == [20, 36]


def test_epoch_masks_ignore_out_of_range_onsets() -> None:
    """Checks that onsets outside the recording mark no epoch."""
    masks = epoch_masks(np.array([20.0]), np.array([]), total_duration_s=10.0)
    assert not any(masks[category].any() for category in ("TP", "FP", "FN"))


def test_epoch_counts_cover_every_epoch() -> None:
    """Checks that the epoch counts cover every epoch of the recording."""
    counts = epoch_counts(np.array([1.0, 5.0]), np.array([1.1, 7.0]), total_duration_s=10.0, epoch_s=0.25)
    assert counts == {"epoch_TP": 1, "epoch_FP": 1, "epoch_FN": 1, "epoch_TN": 37}


def test_label_events_categories_and_offsets() -> None:
    """Checks the categories and signed offsets of label_events."""
    ref = pd.DataFrame({"recording": "r", "channel": ["a", "a", "b"], "onset": [1.0, 3.0, 2.0], "rater": "GT"})
    pred = pd.DataFrame({"recording": "r", "channel": ["a", "b", "c"], "onset": [1.1, 2.0, 4.0], "rater": "M"})
    out = label_events(ref, pred, 0.25)
    pred_cat = out[out["source"] == "pred"].set_index("channel")["category"].to_dict()
    ref_cat = out[out["source"] == "ref"].set_index("onset")["category"].to_dict()
    assert pred_cat == {"a": "TP", "b": "TP", "c": "FP"}
    assert ref_cat == {1.0: "TP", 3.0: "FN", 2.0: "TP"}
    tp_a = out[(out["source"] == "pred") & (out["channel"] == "a")].iloc[0]
    assert tp_a["offset_s"] == pytest.approx(0.1)
    assert out[out["category"] == "FP"]["match_onset"].isna().all()


def test_tolerant_epoch_rule_ignores_grid_phase() -> None:
    """Checks that the tolerant rule turns a phase-split pair into a TP and excludes the guard epochs."""
    ref, pred = np.array([10.249]), np.array([10.251])
    assert epoch_counts(ref, pred, 20.0, epoch_rule="strict") == {"epoch_TP": 0, "epoch_FP": 1, "epoch_FN": 1, "epoch_TN": 78}
    # The two epochs adjacent to the reference epoch form the guard band: neither FP nor TN
    assert epoch_counts(ref, pred, 20.0, epoch_rule="tolerant") == {"epoch_TP": 1, "epoch_FP": 0, "epoch_FN": 0, "epoch_TN": 77}
    masks = epoch_masks(ref, pred, 20.0, epoch_rule="tolerant")
    assert np.flatnonzero(masks["TP"]).tolist() == [40] and not masks["FP"].any() and not masks["FN"].any()


def test_tolerant_epoch_rule_keeps_distant_errors() -> None:
    """Checks that the tolerant rule keeps distant errors and refuses unknown rules."""
    counts = epoch_counts(np.array([1.0, 5.0]), np.array([1.3, 7.0]), 10.0, epoch_rule="tolerant")
    assert counts == {"epoch_TP": 1, "epoch_FP": 1, "epoch_FN": 1, "epoch_TN": 33}
    with pytest.raises(ValueError):
        epoch_counts(np.array([1.0]), np.array([1.0]), 10.0, epoch_rule="loose")
