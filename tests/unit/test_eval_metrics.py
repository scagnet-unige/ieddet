"""Tests of the count tables, metrics, threshold curves and threshold selection of ieddet.evaluation.metrics."""
import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation.metrics import (
    aggregate, count_table, curve_areas, nested_thresholds, paired_comparison, select_operating_point, select_threshold, summarize_counts,
    threshold_counts, threshold_curve
)


def events(rater: str, rows: list[tuple[str, float]], probs: list[float] | None = None) -> pd.DataFrame:
    """Builds an event table of one rater on recording sub-01_task-x.

    Args:
        rater: Rater name.
        rows: (channel, onset) pairs.
        probs: Score of every row, or None for NaN.

    Returns:
        The event table.
    """
    df = pd.DataFrame(rows, columns=["channel", "onset"])
    df.insert(0, "rater", rater)
    df.insert(1, "recording", "sub-01_task-x")
    df.insert(2, "subject", "sub-01")
    df["prob"] = probs if probs is not None else np.nan
    return df


@pytest.fixture
def inventory() -> pd.DataFrame:
    """Returns an inventory of one 60 s recording with the channels a, b and c."""
    return pd.DataFrame([{"recording": "sub-01_task-x", "subject": "sub-01", "duration_s": 60.0, "channels": ["a", "b", "c"]}])


def test_count_table_covers_channels_without_events(inventory: pd.DataFrame) -> None:
    """Checks that the count table covers channels without events and counts TP, FP, FN and TN epochs."""
    ref = events("GT", [("a", 1.0), ("a", 10.0)])
    pred = events("M", [("a", 1.1), ("b", 5.0)])
    counts = count_table(ref, pred, inventory)
    assert counts["channel"].tolist() == ["a", "b", "c"]
    assert counts[["TP", "FP", "FN"]].sum().tolist() == [1, 1, 1]
    assert counts["epoch_TN"].iloc[2] == 240


def test_summarize_counts_rates(inventory: pd.DataFrame) -> None:
    """Checks the pooled sensitivity, PPV and FP rates per channel-minute and recording-minute."""
    ref = events("GT", [("a", 1.0), ("a", 10.0)])
    pred = events("M", [("a", 1.1), ("b", 5.0)])
    s = summarize_counts(count_table(ref, pred, inventory))
    assert s["sensitivity"] == pytest.approx(0.5)
    assert s["ppv"] == pytest.approx(0.5)
    assert s["fp_per_min"] == pytest.approx(1 / 3.0)
    assert s["fp_per_rec_min"] == pytest.approx(1.0)


def test_identical_raters_agree_perfectly(inventory: pd.DataFrame) -> None:
    """Checks that a rater compared with itself gives F1 1, kappa 1 and no false positives."""
    ref = events("GT", [("a", 1.0), ("b", 3.0)])
    s = summarize_counts(count_table(ref, ref.assign(rater="M"), inventory))
    assert s["f1"] == 1.0 and s["epoch_kappa"] == pytest.approx(1.0) and s["fp_per_min"] == 0.0


def test_threshold_curve_is_monotone(inventory: pd.DataFrame) -> None:
    """Checks that sensitivity and FP rate decrease with the threshold and AP lies in [0, 1]."""
    rng = np.random.default_rng(0)
    ref = events("GT", [("a", float(t)) for t in np.arange(1, 50, 2.0)])
    onsets = np.concatenate([np.arange(1, 50, 2.0) + 0.05, rng.uniform(0, 60, 30)])
    pred = events("M", [("a", float(t)) for t in onsets], probs=rng.uniform(0, 1, onsets.size).tolist())
    curve = threshold_curve(ref, pred, np.linspace(0.0, 1.0, 11), inventory)
    assert (np.diff(curve["sensitivity"].to_numpy()) <= 1e-12).all()
    assert (np.diff(curve["fp_per_min"].to_numpy()) <= 1e-12).all()
    areas = curve_areas(curve, fp_limit_per_min=0.1)
    assert 0.0 <= areas["ap"] <= 1.0


def test_threshold_curve_merges_bursts(inventory: pd.DataFrame) -> None:
    """Checks that merge_s merges candidates into one burst before matching."""
    ref = events("GT", [("a", 1.0)])
    # Two candidates 0.1 s apart: one burst (one TP) with merging, one TP plus one FP without
    pred = events("M", [("a", 1.0), ("a", 1.1)], probs=[5.0, 4.0])
    merged = threshold_curve(ref, pred, [3.0], inventory, merge_s=0.12)
    plain = threshold_curve(ref, pred, [3.0], inventory)
    assert merged[["TP", "FP"]].iloc[0].tolist() == [1, 0]
    assert plain[["TP", "FP"]].iloc[0].tolist() == [1, 1]


def test_unknown_channel_not_added_to_universe_when_strict(inventory: pd.DataFrame) -> None:
    """Checks that unknown channels raise in strict mode and join the universe otherwise."""
    ref = events("GT", [("a", 1.0), ("x", 2.0)])
    pred = events("M", [("a", 1.0)])
    with pytest.raises(ValueError):
        count_table(ref, pred, inventory)
    lenient = count_table(ref, pred, inventory, strict=False)
    assert "x" in lenient["channel"].tolist()


def curve_of(thresholds: list[float], f1: list[float]) -> pd.DataFrame:
    """Builds a minimal F1 curve.

    Args:
        thresholds: Thresholds.
        f1: F1 at every threshold.

    Returns:
        Table with the columns threshold and f1.
    """
    return pd.DataFrame({"threshold": thresholds, "f1": f1})


def test_select_threshold_prefers_highest_on_ties() -> None:
    """Checks that ties go to the highest threshold."""
    assert select_threshold(curve_of([0.1, 0.2, 0.3, 0.4], [0.5, 0.7, 0.7, 0.6])) == (0.3, False)


def test_select_threshold_flags_top_of_grid() -> None:
    """Checks that an optimum at the top of the grid is flagged."""
    assert select_threshold(curve_of([0.1, 0.2, 0.3], [0.5, 0.6, 0.7])) == (0.3, True)


def test_select_threshold_ignores_nan_f1() -> None:
    """Checks that undefined metrics are ignored and an all-NaN curve raises."""
    assert select_threshold(curve_of([0.1, 0.2, 0.3], [0.4, 0.6, np.nan])) == (0.2, False)
    with pytest.raises(ValueError):
        select_threshold(curve_of([0.1, 0.2], [np.nan, np.nan]))


def multi_subject_data(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Builds annotations, scored predictions and an inventory of five subjects.

    Every subject has its own score scale, so the optimal threshold differs between subjects.

    Args:
        seed: Seed of the data.

    Returns:
        The reference events, the predicted events and the inventory.
    """
    rng = np.random.default_rng(seed)
    inv_rows, ref_rows, pred_rows = [], [], []
    for s in range(1, 6):
        rec, subj = f"sub-0{s}_task-x", f"sub-0{s}"
        inv_rows.append({"recording": rec, "subject": subj, "duration_s": 60.0 + 10 * s, "channels": ["a", "b"]})
        for ch in "ab":
            truth = rng.uniform(1, 59, 6)
            ref_rows += [(rec, subj, ch, t, np.nan) for t in truth]
            # Subject-specific score scale, so the optimal threshold differs between subjects
            hits = truth[rng.uniform(size=truth.size) < 0.8] + rng.normal(0, 0.05)
            noise = rng.uniform(1, 59, 8)
            pred_rows += [(rec, subj, ch, t, float(np.clip(rng.normal(0.4 + 0.08 * s, 0.15), 0, 1))) for t in hits]
            pred_rows += [(rec, subj, ch, t, float(rng.uniform(0, 0.6))) for t in noise]
    cols = ["recording", "subject", "channel", "onset", "prob"]
    ref = pd.DataFrame(ref_rows, columns=cols).assign(rater="GT")
    pred = pd.DataFrame(pred_rows, columns=cols).assign(rater="M", duration=0.05, is_IED=True, is_HFO=False)
    return ref, pred, pd.DataFrame(inv_rows)


def test_threshold_curve_equals_pooled_threshold_counts() -> None:
    """Checks that threshold_curve equals the pooled threshold_counts at every threshold."""
    ref, pred, inventory = multi_subject_data(0)
    grid = np.round(np.linspace(0.05, 0.95, 19), 2)
    counts = threshold_counts(ref, pred, grid, inventory)
    curve = threshold_curve(ref, pred, grid, inventory)
    assert curve["threshold"].tolist() == sorted(grid.tolist())
    for _, row in curve.iterrows():
        brute = summarize_counts(counts[counts["threshold"] == row["threshold"]])
        assert all(row[k] == pytest.approx(v, nan_ok=True) for k, v in brute.items())


def test_nested_thresholds_equal_brute_force_recomputation() -> None:
    """Checks that nested_thresholds equals a brute-force leave-one-subject-out selection."""
    ref, pred, inventory = multi_subject_data(1)
    grid = np.round(np.linspace(0.05, 0.95, 19), 2)
    counts = threshold_counts(ref, pred, grid, inventory).assign(rater="M")
    nested = nested_thresholds(counts, by="rater")
    assert nested["subject"].tolist() == sorted(inventory["subject"])
    for _, row in nested.iterrows():
        others = counts[counts["subject"] != row["subject"]]
        threshold, at_top = select_threshold(aggregate(others, "threshold"))
        assert (row["threshold"], row["at_top"]) == (threshold, at_top)
        own = summarize_counts(counts[(counts["subject"] == row["subject"]) & (counts["threshold"] == threshold)])
        assert all(row[k] == pytest.approx(v, nan_ok=True) for k, v in own.items())


def per_subject_table(values: dict[str, list[float]]) -> pd.DataFrame:
    """Builds a per-subject F1 table.

    Args:
        values: Mapping from rater to the F1 of subjects sub-01, sub-02, ...

    Returns:
        Table with the columns rater, subject and f1.
    """
    rows = [(rater, f"sub-{i:02d}", v) for rater, vals in values.items() for i, v in enumerate(vals, start=1)]
    return pd.DataFrame(rows, columns=["rater", "subject", "f1"])


def test_paired_comparison_wilcoxon_on_known_differences() -> None:
    """Checks the Wilcoxon statistic, p-value, mean difference and counts on known differences."""
    # Differences a - b = [1, 2, 3, -0.5, 4, 5]: ranks of |d| give W- = 1 and the exact p-value 4 / 64
    table = per_subject_table({"A": [1.0, 2.0, 3.0, 0.0, 4.0, 5.0], "B": [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]})
    result = paired_comparison(table, "A", "B")
    assert result["n_subjects"] == 6 and result["n_excluded"] == 0
    assert result["wilcoxon_statistic"] == 1.0
    assert result["p_value"] == pytest.approx(0.0625)
    assert result["mean_diff"] == pytest.approx(14.5 / 6)
    assert (result["n_a_better"], result["n_b_better"], result["n_ties"]) == (5, 1, 0)
    assert result["ci_lo"] <= result["mean_diff"] <= result["ci_hi"]


def test_paired_comparison_handles_ties_and_missing_subjects() -> None:
    """Checks that missing and undefined subjects are excluded and all-tied pairs give p = 1."""
    table = per_subject_table({"A": [0.5, 0.6, np.nan, 0.8], "B": [0.5, 0.6, 0.7]})
    result = paired_comparison(table, "A", "B")
    # sub-03 is undefined for A and sub-04 is missing for B; the remaining pairs are tied
    assert (result["n_subjects"], result["n_excluded"], result["n_ties"]) == (2, 2, 2)
    assert np.isnan(result["wilcoxon_statistic"]) and result["p_value"] == 1.0
    empty = paired_comparison(table, "A", "C")
    assert empty["n_subjects"] == 0 and np.isnan(empty["p_value"])


def test_select_operating_point_under_constraint() -> None:
    """Checks the upper-bound constraint, the floor flag and the infeasible fallback."""
    curve = pd.DataFrame({
        "threshold": [0.1, 0.2, 0.3, 0.4, 0.5],
        "sensitivity": [0.9, 0.8, 0.8, 0.6, 0.4],
        "fp_per_rec_min": [80.0, 45.0, 30.0, 20.0, 5.0],
    })
    # Highest sensitivity with FP < 40: 0.8 at 0.3 (0.2 has the same sensitivity but violates the limit)
    point = select_operating_point(curve, "sensitivity", "fp_per_rec_min", 40.0)
    assert point == {"threshold": 0.3, "at_top": False, "at_floor": False, "feasible": True}
    loose = select_operating_point(curve, "sensitivity", "fp_per_rec_min", 100.0)
    assert loose["threshold"] == 0.1 and loose["at_floor"]
    infeasible = select_operating_point(curve, "sensitivity", "fp_per_rec_min", 1.0)
    assert infeasible == {"threshold": 0.5, "at_top": True, "at_floor": False, "feasible": False}
    assert select_threshold(curve, "sensitivity", "fp_per_rec_min", 40.0) == (0.3, False)


def test_select_operating_point_under_lower_bound() -> None:
    """Checks the inclusive lower bound, the infeasible fallback and the refusal of an unknown bound."""
    curve = pd.DataFrame({
        "threshold": [0.1, 0.2, 0.3, 0.4, 0.5],
        "sensitivity": [0.9, 0.7, 0.5, 0.4, 0.2],
        "ppv": [0.2, 0.4, 0.5, 0.6, 0.9],
    })
    # Highest PPV with sensitivity >= 0.4: 0.6 at 0.4 (0.5 has a higher PPV but violates the bound; the bound is inclusive)
    point = select_operating_point(curve, "ppv", "sensitivity", 0.4, "lower")
    assert point == {"threshold": 0.4, "at_top": False, "at_floor": False, "feasible": True}
    assert select_threshold(curve, "ppv", "sensitivity", 0.4, "lower") == (0.4, False)
    # Infeasible lower bound: the lowest threshold, the closest to meeting it
    infeasible = select_operating_point(curve, "ppv", "sensitivity", 0.95, "lower")
    assert infeasible == {"threshold": 0.1, "at_top": False, "at_floor": True, "feasible": False}
    with pytest.raises(ValueError, match="bound"):
        select_operating_point(curve, "ppv", "sensitivity", 0.4, "between")


def test_infeasible_fallback_is_the_threshold_closest_to_the_constraint() -> None:
    """Checks the infeasible fallback for constraints that rise or fall with the threshold, plateaus and undefined values."""
    curve = pd.DataFrame({
        "threshold": [0.1, 0.2, 0.3, 0.4, 0.5],
        "sensitivity": [0.3, 0.3, 0.2, 0.1, 0.1],
        "fp_per_min": [9.0, 8.0, 8.0, 7.5, 7.5],
        "ppv": [0.2, 0.4, 0.5, 0.55, np.nan],
    })
    # PPV rises with the threshold: the highest defined PPV (0.55 at 0.4), not the lowest threshold
    point = select_operating_point(curve, "sensitivity", "ppv", 0.8, "lower")
    assert point == {"threshold": 0.4, "at_top": False, "at_floor": False, "feasible": False}
    # Falling constraints keep the ends of the grid, plateaus included: the lowest threshold for a lower bound on
    # sensitivity, the highest for an upper bound on false positives
    assert select_operating_point(curve, "ppv", "sensitivity", 0.4, "lower")["threshold"] == 0.1
    assert select_operating_point(curve, "sensitivity", "fp_per_min", 7.0)["threshold"] == 0.5
    # A constraint undefined everywhere falls back to the end of the grid
    undefined = curve.assign(ppv=np.nan)
    assert select_operating_point(undefined, "sensitivity", "ppv", 0.8, "lower")["threshold"] == 0.1


def test_nested_thresholds_with_lower_bound() -> None:
    """Checks nested selection under a lower-bound constraint."""
    ref, pred, inventory = multi_subject_data(4)
    grid = np.round(np.linspace(0.05, 0.95, 19), 2)
    counts = threshold_counts(ref, pred, grid, inventory)
    nested = nested_thresholds(counts, "ppv", constraint="sensitivity", limit=0.5, bound="lower")
    for _, row in nested.iterrows():
        others = aggregate(counts[counts["subject"] != row["subject"]], "threshold")
        point = select_operating_point(others, "ppv", "sensitivity", 0.5, "lower")
        assert row["threshold"] == point["threshold"] and row["feasible"] == point["feasible"]


def test_nested_thresholds_with_constraint_and_selection_groups() -> None:
    """Checks nested selection under a constraint restricted to selection groups."""
    ref, pred, inventory = multi_subject_data(2)
    grid = np.round(np.linspace(0.05, 0.95, 19), 2)
    counts = threshold_counts(ref, pred, grid, inventory)
    selecting = ["sub-01", "sub-02", "sub-03", "sub-04"]
    nested = nested_thresholds(counts, "sensitivity", constraint="fp_per_min", limit=0.3, selection_groups=selecting)
    for _, row in nested.iterrows():
        pool = [s for s in selecting if s != row["subject"]]
        point = select_operating_point(aggregate(counts[counts["subject"].isin(pool)], "threshold"), "sensitivity", "fp_per_min", 0.3)
        assert row["threshold"] == point["threshold"] and row["feasible"] == point["feasible"]
        assert row["nested"] == (row["subject"] in selecting)
    test_row = nested[nested["subject"] == "sub-05"].iloc[0]
    assert not test_row["nested"]


def test_threshold_counts_apply_event_transform() -> None:
    """Checks that event_transform applies at every threshold and its output is channel-checked."""
    ref, pred, inventory = multi_subject_data(3)
    grid = [0.2, 0.6]
    shifted = threshold_counts(ref, pred, grid, inventory, event_transform=lambda e: e.assign(onset=e["onset"] + 1.0))
    plain = threshold_counts(ref, pred, grid, inventory)
    assert shifted["n_pred"].sum() == plain["n_pred"].sum()
    assert shifted["TP"].sum() < plain["TP"].sum()
    with pytest.raises(ValueError, match="absent from the inventory"):
        threshold_counts(ref, pred, grid, inventory, event_transform=lambda e: e.assign(channel="zz"))
