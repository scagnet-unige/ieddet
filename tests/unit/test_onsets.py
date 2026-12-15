"""Tests of the channel-agnostic onset view of ieddet.evaluation.onsets."""
import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation.metrics import count_table, summarize_counts
from ieddet.evaluation.onsets import collapse_epoch_scores, collapse_reference, onset_inventory, onset_scores
from ieddet.utils.onsets import ONSET_CHANNEL, collapse_predictions
from ieddet.utils.postprocess import threshold_scored_events


def events(rows: list[tuple[str, float, float]], recording: str = "sub-01_task-x") -> pd.DataFrame:
    """Builds events of rater M on a recording.

    Args:
        rows: (channel, onset, prob) tuples.
        recording: Recording key.

    Returns:
        The event table.
    """
    df = pd.DataFrame(rows, columns=["channel", "onset", "prob"])
    return df.assign(rater="M", recording=recording, subject=recording.split("_")[0], duration=0.05, is_IED=True, is_HFO=False)


def test_anchoring_does_not_chain() -> None:
    """Checks that an anchor claims events within merge_s of itself only (no chaining)."""
    # 1.00 (0.9) claims 1.08 (0.5); 1.16 (0.4) is 0.16 s from the anchor and starts its own onset
    onsets = collapse_predictions(events([("a", 1.00, 0.9), ("b", 1.08, 0.5), ("c", 1.16, 0.4)]), merge_s=0.1)
    assert onsets["onset"].tolist() == [1.00, 1.16]
    assert onsets["n_channels"].tolist() == [2, 1]
    assert (onsets["channel"] == ONSET_CHANNEL).all()
    assert onsets["channels"].tolist() == ["a b", "c"]
    assert onsets["prob"].tolist() == [0.9, 0.4]


def test_highest_score_anchors_and_k_filter() -> None:
    """Checks that the highest score anchors and min_channels filters the onsets."""
    rows = [("a", 2.00, 0.3), ("b", 2.05, 0.8), ("a", 2.09, 0.6), ("c", 5.0, 0.7)]
    onsets = collapse_predictions(events(rows), merge_s=0.1)
    assert onsets["onset"].tolist() == [2.05, 5.0]
    assert onsets["n_channels"].tolist() == [2, 1]
    k2 = collapse_predictions(events(rows), merge_s=0.1, min_channels=2)
    assert k2["onset"].tolist() == [2.05]


def test_recordings_are_collapsed_separately() -> None:
    """Checks that recordings are collapsed separately."""
    both = pd.concat([events([("a", 1.0, 0.9)], "sub-01_task-x"), events([("a", 1.0, 0.8)], "sub-02_task-x")])
    assert len(collapse_predictions(both)) == 2


def test_reference_collapse_keeps_distinct_onsets() -> None:
    """Checks that the reference collapse keeps distinct rounded onsets with their channel counts."""
    gt = events([("a", 1.0, np.nan), ("b", 1.0, np.nan), ("a", 3.00004, np.nan), ("c", 3.0, np.nan)])
    ref = collapse_reference(gt)
    assert ref["onset"].round(4).tolist() == [1.0, 3.0]
    assert ref["n_channels"].tolist() == [2, 2]
    assert (ref["channel"] == ONSET_CHANNEL).all()


@pytest.mark.parametrize("k", [1, 2, 3])
def test_floor_scores_equal_collapse_at_every_threshold(k: int) -> None:
    """Checks that thresholding the floor onset scores equals collapsing the kept candidates at every threshold.
    """
    rng = np.random.default_rng(k)
    n = 400
    ev = events(list(zip(rng.choice(list("abcde"), n), np.round(rng.uniform(0, 30, n), 3), rng.uniform(0.05, 1.0, n))))
    floor = onset_scores(ev, merge_s=0.1, min_channels=k)
    for t in np.linspace(0.05, 0.95, 19):
        direct = collapse_predictions(ev[ev["prob"] >= t], merge_s=0.1, min_channels=k)
        via_floor = threshold_scored_events(floor, t)
        assert np.array_equal(np.sort(direct["onset"].to_numpy()), np.sort(via_floor["onset"].to_numpy())), t


def test_collapse_epoch_scores_takes_kth_largest_channel() -> None:
    """Checks that the onset epoch score is the k-th largest channel score, restricted to the inventory."""
    scores = pd.DataFrame({
        "rater": "M", "recording": "sub-01_task-x", "subject": "sub-01",
        "channel": ["a", "b", "c", "a", "b", "c", "x"],
        "epoch": [0, 0, 0, 1, 1, 1, 0],
        "score": [0.2, 0.9, 0.5, 0.1, np.nan, 0.3, 1.0],
        "peak_time": [0.1, 0.2, 0.05, 0.3, np.nan, 0.4, 0.0],
    })
    scores.attrs["epoch_s"] = 0.25
    inventory = pd.DataFrame([{"recording": "sub-01_task-x", "subject": "sub-01", "duration_s": 0.5, "channels": ["a", "b", "c"], "n_channels": 3}])
    k1 = collapse_epoch_scores(scores, 1, inventory)
    assert k1["score"].tolist() == [0.9, 0.3] and k1["peak_time"].tolist() == [0.2, 0.4]
    k2 = collapse_epoch_scores(scores, 2, inventory)
    assert k2["score"].tolist() == [0.5, 0.1] and (k2["channel"] == ONSET_CHANNEL).all()
    assert collapse_epoch_scores(scores, 3, inventory)["epoch"].tolist() == [0]
    assert k2.attrs["epoch_s"] == 0.25
    assert collapse_epoch_scores(scores, 1)["score"].tolist() == [1.0, 0.3]


def test_onset_inventory_rates_per_recording_minute() -> None:
    """Checks that the onset inventory makes fp_per_min equal fp_per_rec_min."""
    inventory = pd.DataFrame([{"recording": "sub-01_task-x", "subject": "sub-01", "duration_s": 60.0, "channels": ["a", "b", "c"], "n_channels": 3}])
    gt = events([("a", 10.0, np.nan), ("b", 10.0, np.nan), ("a", 30.0, np.nan)])
    pred = collapse_predictions(events([("a", 10.05, 0.9), ("c", 10.1, 0.5), ("b", 45.0, 0.7)]))
    s = summarize_counts(count_table(collapse_reference(gt), pred, onset_inventory(inventory)))
    assert (s["TP"], s["FP"], s["FN"]) == (1, 1, 1)
    assert s["fp_per_min"] == pytest.approx(s["fp_per_rec_min"]) == pytest.approx(1.0)
