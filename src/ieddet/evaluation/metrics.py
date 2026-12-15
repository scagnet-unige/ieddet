"""Performance metrics of a rater against a reference rater.

count_table compares two event tables channel by channel over a channel universe (normally the
recording inventory, so channels without events still count), with tolerance matching (TP, FP,
FN) and epoch matching (epoch_TP, epoch_FP, epoch_FN, epoch_TN). Every summary is computed from
these counts, pooled over any grouping.

Thresholds are selected on out-of-fold data only (select_threshold on the pooled curve of the
training or out-of-fold subjects). nested_thresholds reports every subject at the threshold
selected on the other subjects, from per-subject counts computed once at every threshold
(threshold_counts). paired_comparison compares two raters over the same subjects.
"""
from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ieddet.utils.bids import channel_universe, validate_raters
from ieddet.evaluation.matching import EpochRule, epoch_counts, match_events
from ieddet.utils.postprocess import threshold_scored_events


Bound = Literal["upper", "lower"]
BOUNDS: tuple[str, ...] = ("upper", "lower")

COUNT_COLUMNS: list[str] = ["TP", "FP", "FN", "epoch_TP", "epoch_FP", "epoch_FN", "epoch_TN", "n_ref", "n_pred"]


def _universe(ref_df: pd.DataFrame, pred_df: pd.DataFrame, inventory: pd.DataFrame | None) -> pd.DataFrame:
    """Builds the channel universe of a comparison.

    The universe holds every inventory channel plus any channel holding events (events of recordings
    outside a given inventory are ignored). Recordings absent from the inventory take the latest
    onset as their duration.

    Args:
        ref_df: Reference event table.
        pred_df: Predicted event table.
        inventory: Recording inventory, or None.

    Returns:
        Table with the columns recording, subject, channel and duration_s.
    """
    universe = channel_universe(inventory) if inventory is not None else pd.DataFrame(columns=["recording", "subject", "channel", "duration_s"])
    events = pd.concat([ref_df[["recording", "subject", "channel", "onset"]], pred_df[["recording", "subject", "channel", "onset"]]])
    if inventory is not None:
        events = events[events["recording"].isin(set(inventory["recording"]))]
    extra = events.groupby(["recording", "subject", "channel"], as_index=False)["onset"].max()
    if len(extra):
        durations = universe.groupby("recording")["duration_s"].first()
        extra["duration_s"] = extra["recording"].map(durations).fillna(extra["onset"])
        extra = extra.drop(columns="onset")
        universe = pd.concat([universe, extra], ignore_index=True).drop_duplicates(["recording", "channel"])
    return universe.reset_index(drop=True)


def check_channels(events: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Refuses events of an inventoried recording that lie on a channel the inventory does not list.

    Such a channel is misspelled or phantom. Events of recordings absent from the inventory are not
    checked: they are excluded from the comparison by design.

    Args:
        events: Events with the columns recording and channel.
        inventory: Recording inventory.

    Raises:
        ValueError: If such events exist (the message shows up to five channels).
    """
    issues = validate_raters(events, inventory)
    unknown = issues[issues["issue"] == "unknown_channel"]
    if len(unknown):
        pairs = unknown.groupby(["recording", "channel"]).size()
        shown = ", ".join(f"{rec}:{ch} ({n})" for (rec, ch), n in pairs.head(5).items())
        raise ValueError(
            f"{len(unknown)} events lie on {len(pairs)} channels absent from the inventory, e.g. {shown}. "
            "Fix the channel names, or pass strict=False to count them on extra channels."
        )


def count_table(
    ref_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    inventory: pd.DataFrame | None = None,
    tolerance_s: float = 0.25,
    epoch_s: float = 0.25,
    epoch_rule: EpochRule = "strict",
    strict: bool = True
) -> pd.DataFrame:
    """Computes the per-channel tolerance and epoch counts of pred_df against ref_df.

    With an inventory, the comparison covers every channel of its recordings (events of other
    recordings are ignored); without one, only channels holding events are compared.

    Args:
        ref_df: Reference event table.
        pred_df: Predicted event table.
        inventory: Recording inventory defining the channel universe.
        tolerance_s: Tolerance in seconds of the one-to-one event matching.
        epoch_s: Epoch length in seconds of the epoch counts.
        epoch_rule: 'strict' or 'tolerant' epoch matching (see matching.epoch_masks).
        strict: With an inventory, whether to raise on events of an inventoried recording whose
            channel is not inventoried (check_channels); otherwise such channels join the
            universe.

    Returns:
        One row per channel with the columns recording, subject, channel, duration_s and
        COUNT_COLUMNS.

    Raises:
        ValueError: If strict and events lie on channels absent from the inventory.
    """
    if strict and inventory is not None:
        check_channels(pd.concat([ref_df[["recording", "channel"]], pred_df[["recording", "channel"]]]), inventory)
    universe = _universe(ref_df, pred_df, inventory)
    ref_groups = {k: g["onset"].to_numpy() for k, g in ref_df.groupby(["recording", "channel"])}
    pred_groups = {k: g["onset"].to_numpy() for k, g in pred_df.groupby(["recording", "channel"])}
    empty = np.array([], dtype=float)

    rows = []
    for rec, subj, ch, dur in universe[["recording", "subject", "channel", "duration_s"]].itertuples(index=False):
        ref = ref_groups.get((rec, ch), empty)
        pred = pred_groups.get((rec, ch), empty)
        match = match_events(ref, pred, tolerance_s)
        rows.append({
            "recording": rec, "subject": subj, "channel": ch, "duration_s": float(dur),
            "TP": match.tp, "FP": match.fp, "FN": match.fn,
            **epoch_counts(ref, pred, float(dur), epoch_s, epoch_rule),
            "n_ref": int(ref.size), "n_pred": int(pred.size),
        })
    return pd.DataFrame(rows, columns=["recording", "subject", "channel", "duration_s"] + COUNT_COLUMNS)


EPOCH_METRICS: list[str] = ["epoch_sensitivity", "epoch_ppv", "epoch_specificity", "epoch_f1", "epoch_mcc", "epoch_kappa"]


def epoch_rates(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> dict[str, np.ndarray]:
    """Computes the epoch metrics (EPOCH_METRICS) from epoch counts.

    The computation is elementwise over arrays of counts, so a whole threshold curve is computed at
    once. Undefined ratios are NaN.

    Args:
        tp: Epoch true positives.
        fp: Epoch false positives.
        fn: Epoch false negatives.
        tn: Epoch true negatives.

    Returns:
        Mapping from every name of EPOCH_METRICS (sensitivity, PPV, specificity, F1, MCC, Cohen's
        kappa) to its array of values.
    """
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in (tp, fp, fn, tn))

    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        """Computes num / den elementwise, NaN where den is not positive.

        Args:
            num: Numerators.
            den: Denominators.

        Returns:
            The ratios.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    n = tp + fp + fn + tn
    p_o = ratio(tp + tn, n)
    p_e = ratio((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    return {
        "epoch_sensitivity": ratio(tp, tp + fn),
        "epoch_ppv": ratio(tp, tp + fp),
        "epoch_specificity": ratio(tn, tn + fp),
        "epoch_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "epoch_mcc": ratio(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
        "epoch_kappa": np.where(np.isnan(p_e), np.nan, ratio(p_o - p_e, 1.0 - p_e)),
    }


def count_sums(counts: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Sums the counts of a count table, overall or per group.

    The sums are additive over disjoint sets of recordings, so the sums of a subset equal the total
    minus the sums of its complement.

    Args:
        counts: Count table (count_table or threshold_counts).
        by: Grouping column(s); None gives one overall row.

    Returns:
        One row per group with COUNT_COLUMNS, n_channels, n_recordings, channel_min (summed channel
        duration in minutes) and recording_min (summed duration of the distinct recordings in
        minutes).
    """
    by = [] if by is None else ([by] if isinstance(by, str) else list(by))
    per_recording = counts.groupby(by + ["recording"], sort=True).agg(
        **{col: (col, "sum") for col in COUNT_COLUMNS},
        channel_s=("duration_s", "sum"), recording_s=("duration_s", "first"), n_channels=("channel", "size"),
    ).reset_index()
    per_recording["n_recordings"] = 1
    value_cols = COUNT_COLUMNS + ["n_channels", "n_recordings", "channel_s", "recording_s"]
    if by:
        sums = per_recording.groupby(by, sort=True)[value_cols].sum().reset_index()
    else:
        sums = per_recording[value_cols].sum().to_frame().T
    sums["channel_min"] = sums.pop("channel_s").astype(float) / 60.0
    sums["recording_min"] = sums.pop("recording_s").astype(float) / 60.0
    return sums.reset_index(drop=True)


def rates_from_sums(sums: pd.DataFrame) -> pd.DataFrame:
    """Computes the event and epoch metrics of every row of a count_sums table, vectorized.

    Args:
        sums: Table of count_sums.

    Returns:
        Table with the columns sensitivity, ppv, f1, fp_per_min (per channel minute),
        fp_per_rec_min (per recording minute) and EPOCH_METRICS, indexed like sums; undefined
        ratios are NaN.
    """
    tp, fp, fn = (sums[k].to_numpy(dtype=float) for k in ("TP", "FP", "FN"))

    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        """Computes num / den elementwise, NaN where den is not positive.

        Args:
            num: Numerators.
            den: Denominators.

        Returns:
            The ratios.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    rates = {
        "sensitivity": ratio(tp, tp + fn),
        "ppv": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "fp_per_min": ratio(fp, sums["channel_min"].to_numpy(dtype=float)),
        "fp_per_rec_min": ratio(fp, sums["recording_min"].to_numpy(dtype=float)),
        **epoch_rates(*(sums[k].to_numpy(dtype=float) for k in ("epoch_TP", "epoch_FP", "epoch_FN", "epoch_TN"))),
    }
    return pd.DataFrame(rates, index=sums.index)


def _summary_row(sums: pd.Series, rates: pd.Series) -> dict[str, float | int]:
    """Combines the metrics and counts of one count_sums row in the column order of summarize_counts.

    Args:
        sums: One row of count_sums.
        rates: The matching row of rates_from_sums.

    Returns:
        The metrics (floats) followed by SUMMARY_COUNT_COLUMNS (integers).
    """
    return {
        **{k: float(v) for k, v in rates.items()},
        "TP": int(sums["TP"]), "FP": int(sums["FP"]), "FN": int(sums["FN"]),
        "n_ref": int(sums["n_ref"]), "n_pred": int(sums["n_pred"]),
        "n_channels": int(sums["n_channels"]), "n_recordings": int(sums["n_recordings"]),
    }


def summarize_counts(counts: pd.DataFrame) -> dict[str, float]:
    """Computes the pooled (micro-averaged) metrics over the rows of a count table.

    fp_per_min divides the false positives by the summed channel duration; fp_per_rec_min divides
    them by the summed duration of the distinct recordings.

    Args:
        counts: Count table.

    Returns:
        The metrics of rates_from_sums and the counts of SUMMARY_COUNT_COLUMNS.
    """
    sums = count_sums(counts)
    return _summary_row(sums.iloc[0], rates_from_sums(sums).iloc[0])


SUMMARY_COUNT_COLUMNS: list[str] = ["TP", "FP", "FN", "n_ref", "n_pred", "n_channels", "n_recordings"]


def aggregate(counts: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Computes the pooled metrics of a count table, overall or per group.

    Args:
        counts: Count table.
        by: Grouping column(s); None gives one overall row.

    Returns:
        One row per group (sorted by the group columns) with the columns of summarize_counts,
        computed in one pass over the groups.
    """
    if by is None:
        return pd.DataFrame([summarize_counts(counts)])
    by = [by] if isinstance(by, str) else list(by)
    if counts.empty:
        return pd.DataFrame(columns=by)
    sums = count_sums(counts, by)
    table = pd.concat([sums[by], rates_from_sums(sums)], axis=1)
    for col in SUMMARY_COUNT_COLUMNS:
        table[col] = sums[col].astype(int).to_numpy()
    return table.reset_index(drop=True)


def evaluate_raters(
    ref_df: pd.DataFrame,
    raters_df: pd.DataFrame,
    inventory: pd.DataFrame | None = None,
    tolerance_s: float = 0.25,
    epoch_s: float = 0.25,
    epoch_rule: EpochRule = "strict",
    strict: bool = True
) -> pd.DataFrame:
    """Computes the count tables of every rater of an event table against a reference (see count_table).

    Args:
        ref_df: Reference event table.
        raters_df: Event table of one or more raters ('rater' column).
        inventory: Recording inventory defining the channel universe.
        tolerance_s: Tolerance in seconds of the event matching.
        epoch_s: Epoch length in seconds.
        epoch_rule: 'strict' or 'tolerant' epoch matching.
        strict: Whether events on uninventoried channels raise.

    Returns:
        The concatenated count tables with a leading 'rater' column.
    """
    frames = []
    for rater, pred in raters_df.groupby("rater", sort=True):
        table = count_table(ref_df, pred, inventory, tolerance_s, epoch_s, epoch_rule, strict)
        table.insert(0, "rater", rater)
        frames.append(table)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def macro_summary(
    per_subject: pd.DataFrame,
    metrics: list[str] = ("sensitivity", "ppv", "f1", "fp_per_min"),
    by: str | list[str] = "rater",
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0
) -> pd.DataFrame:
    """Computes the macro average over subjects with a percentile bootstrap confidence interval.

    Subjects are resampled with replacement. Subjects where a metric is undefined are skipped for
    it.

    Args:
        per_subject: Per-subject metrics (nested_thresholds).
        metrics: Metrics to summarize.
        by: Grouping column(s), e.g. the rater.
        n_boot: Number of bootstrap resamples.
        ci: Coverage of the confidence interval.
        seed: Seed of the bootstrap.

    Returns:
        One row per group with <metric>_mean, <metric>_lo, <metric>_hi (NaN with fewer than two
        subjects) and <metric>_n for every metric.
    """
    by = [by] if isinstance(by, str) else list(by)
    rng = np.random.default_rng(seed)
    alpha = (1.0 - ci) / 2.0
    rows = []
    for key, g in per_subject.groupby(by, sort=True):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for metric in metrics:
            values = g[metric].dropna().to_numpy()
            row[f"{metric}_mean"] = float(values.mean()) if values.size else float("nan")
            if values.size > 1:
                boot = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
                row[f"{metric}_lo"], row[f"{metric}_hi"] = (float(q) for q in np.quantile(boot, [alpha, 1.0 - alpha]))
            else:
                row[f"{metric}_lo"] = row[f"{metric}_hi"] = float("nan")
            row[f"{metric}_n"] = int(values.size)
        rows.append(row)
    return pd.DataFrame(rows)


def operating_points(
    ref_df: pd.DataFrame,
    raters_df: pd.DataFrame,
    models: pd.DataFrame | None = None,
    inventory: pd.DataFrame | None = None,
    tolerance_s: float = 0.25,
    epoch_s: float = 0.25,
    epoch_rule: EpochRule = "strict",
    strict: bool = True
) -> pd.DataFrame:
    """Computes one pooled operating point per rater (e.g. per grid configuration).

    Args:
        ref_df: Reference event table.
        raters_df: Event table of the raters.
        models: Table of discover_models joined to the result when given, so curves can be drawn
            along any parameter.
        inventory: Recording inventory defining the channel universe.
        tolerance_s: Tolerance in seconds of the event matching.
        epoch_s: Epoch length in seconds.
        epoch_rule: 'strict' or 'tolerant' epoch matching.
        strict: Whether events on uninventoried channels raise.

    Returns:
        One row per rater with its pooled metrics (and model parameters).
    """
    summary = aggregate(evaluate_raters(ref_df, raters_df, inventory, tolerance_s, epoch_s, epoch_rule, strict), "rater")
    if models is not None and len(models):
        summary = summary.merge(models.drop(columns=["path"], errors="ignore"), left_on="rater", right_on="model", how="left")
    return summary


def threshold_counts(
    ref_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    thresholds: np.ndarray | list[float],
    inventory: pd.DataFrame | None = None,
    tolerance_s: float = 0.25,
    epoch_s: float = 0.25,
    merge_s: float | None = None,
    epoch_rule: EpochRule = "strict",
    strict: bool = True,
    event_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None
) -> pd.DataFrame:
    """Computes the per-channel count tables of one scored rater at every threshold.

    The events at a threshold are threshold_scored_events(scored_df, threshold, merge_s): the
    candidates with prob >= threshold, merged into bursts when merge_s is given (the run's
    event_merge_s, see loading.scoring_params). This equals running the detector at that threshold,
    for every threshold at or above its score floor. event_transform, when given, is applied to the
    events at every threshold before counting (e.g. onsets.collapse_predictions for the onset view
    of a run with burst merging); the channel check then applies to its output. Pooled and
    per-subject curves follow from aggregate(counts, "threshold") and
    aggregate(counts, ["threshold", "subject"]).

    Args:
        ref_df: Reference event table.
        scored_df: Candidate events of the rater with their score in 'prob'.
        thresholds: Thresholds to evaluate.
        inventory: Recording inventory defining the channel universe.
        tolerance_s: Tolerance in seconds of the event matching.
        epoch_s: Epoch length in seconds.
        merge_s: Burst-merging distance of the run, or None.
        epoch_rule: 'strict' or 'tolerant' epoch matching.
        strict: Whether events on uninventoried channels raise.
        event_transform: Optional transform of the events at every threshold.

    Returns:
        The count tables stacked with a leading 'threshold' column, in ascending threshold order.

    Raises:
        ValueError: If strict and events lie on channels absent from the inventory.
    """
    if strict and inventory is not None:
        checked = scored_df if event_transform is None else event_transform(scored_df.iloc[:0])
        check_channels(pd.concat([ref_df[["recording", "channel"]], checked[["recording", "channel"]]]), inventory)
    frames = []
    for threshold in sorted(float(t) for t in thresholds):
        kept = threshold_scored_events(scored_df, threshold, merge_s)
        if event_transform is not None:
            kept = event_transform(kept)
            if strict and inventory is not None:
                check_channels(kept[["recording", "channel"]], inventory)
        table = count_table(ref_df, kept, inventory, tolerance_s, epoch_s, epoch_rule, strict=False)
        table.insert(0, "threshold", threshold)
        frames.append(table)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def threshold_curve(
    ref_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    thresholds: np.ndarray | list[float],
    inventory: pd.DataFrame | None = None,
    tolerance_s: float = 0.25,
    epoch_s: float = 0.25,
    merge_s: float | None = None,
    epoch_rule: EpochRule = "strict",
    strict: bool = True
) -> pd.DataFrame:
    """Computes the pooled event-level metrics of one scored rater at every threshold.

    threshold_counts defines the events at a threshold. For epoch-level curves without a threshold
    grid, use ieddet.evaluation.epochs.epoch_curve.

    Args:
        ref_df: Reference event table.
        scored_df: Candidate events of the rater with their score in 'prob'.
        thresholds: Thresholds to evaluate.
        inventory: Recording inventory defining the channel universe.
        tolerance_s: Tolerance in seconds of the event matching.
        epoch_s: Epoch length in seconds.
        merge_s: Burst-merging distance of the run, or None.
        epoch_rule: 'strict' or 'tolerant' epoch matching.
        strict: Whether events on uninventoried channels raise.

    Returns:
        One row per threshold (ascending) with the columns of summarize_counts.
    """
    counts = threshold_counts(ref_df, scored_df, thresholds, inventory, tolerance_s, epoch_s, merge_s, epoch_rule, strict)
    return aggregate(counts, "threshold") if len(counts) else pd.DataFrame()


def select_operating_point(
    curve: pd.DataFrame,
    metric: str = "f1",
    constraint: str | None = None,
    limit: float | None = None,
    bound: Bound = "upper"
) -> dict[str, float | bool]:
    """Selects the threshold maximizing a metric on a threshold curve.

    The selection optionally runs among the rows meeting a constraint: constraint < limit with
    bound 'upper' (e.g. the highest sensitivity with fp_per_rec_min < 40), constraint >= limit with
    bound 'lower' (e.g. the highest PPV with sensitivity >= 0.4). Rows where the metric is
    undefined are ignored; ties are resolved to the highest threshold.

    Args:
        curve: Threshold curve with a 'threshold' column and the metric columns.
        metric: Metric to maximize.
        constraint: Column of the constraint, or None.
        limit: Limit of the constraint.
        bound: 'upper' or 'lower' (see above).

    Returns:
        threshold; at_top (the highest threshold of the grid: the optimum may lie above it);
        at_floor (the lowest threshold of the grid: the optimum may lie below the score floor);
        feasible (False when no threshold satisfies the constraint, in which case the threshold
        closest to satisfying it is returned: the smallest constraint value for an upper bound, ties
        to the highest threshold, and the largest for a lower bound, ties to the lowest threshold;
        for a constraint that falls as the threshold rises, as sensitivity and false positives do,
        these are the highest and the lowest threshold of the grid, and for PPV, which rises with
        the threshold, the threshold of highest PPV).

    Raises:
        ValueError: If the metric is undefined at every (feasible) threshold, or bound is unknown.
    """
    if bound not in BOUNDS:
        raise ValueError(f"Unknown bound {bound!r}; expected one of {BOUNDS}.")
    values = curve[metric].to_numpy(dtype=float)
    thresholds = curve["threshold"].to_numpy(dtype=float)
    allowed = ~np.isnan(values)
    feasible = True
    if constraint is not None:
        constrained = curve[constraint].to_numpy(dtype=float)
        within = constrained < limit if bound == "upper" else constrained >= limit
        feasible = bool(within.any())
        if not feasible:
            defined = ~np.isnan(constrained)
            if defined.any():
                closest = constrained[defined].min() if bound == "upper" else constrained[defined].max()
                candidates = thresholds[defined & (constrained == closest)]
                fallback = float(candidates.max() if bound == "upper" else candidates.min())
            else:
                fallback = float(thresholds.max() if bound == "upper" else thresholds.min())
            return {"threshold": fallback, "at_top": bool(fallback >= thresholds.max()),
                    "at_floor": bool(fallback <= thresholds.min()), "feasible": False}
        allowed &= within
    if not allowed.any():
        raise ValueError(f"{metric} is undefined at every {'feasible ' if constraint else ''}threshold of the curve.")
    selected = float(thresholds[allowed & (values == values[allowed].max())].max())
    return {
        "threshold": selected, "at_top": bool(selected >= thresholds.max()),
        "at_floor": bool(selected <= thresholds.min()), "feasible": feasible,
    }


def select_threshold(
    curve: pd.DataFrame,
    metric: str = "f1",
    constraint: str | None = None,
    limit: float | None = None,
    bound: Bound = "upper"
) -> tuple[float, bool]:
    """Selects the threshold maximizing a metric on a threshold curve (see select_operating_point).

    Rows where the metric is undefined are ignored and ties are resolved to the highest threshold.

    Args:
        curve: Threshold curve.
        metric: Metric to maximize.
        constraint: Column of the constraint, or None.
        limit: Limit of the constraint.
        bound: 'upper' or 'lower'.

    Returns:
        The selected threshold, and True when it is the highest threshold of the curve (the optimum
        may then lie above the grid, which should be extended).

    Raises:
        ValueError: If the metric is undefined at every threshold.
    """
    point = select_operating_point(curve, metric, constraint, limit, bound)
    return float(point["threshold"]), bool(point["at_top"])


def _groups(table: pd.DataFrame, by: list[str]) -> list[tuple[tuple, pd.DataFrame]]:
    """Splits a table into groups.

    Args:
        table: Table to split.
        by: Grouping columns.

    Returns:
        (key tuple, group) pairs sorted by key; a single group with an empty key when by is empty.
    """
    if not by:
        return [((), table)]
    return [((key if isinstance(key, tuple) else (key,)), g) for key, g in table.groupby(by, sort=True)]


def nested_thresholds(
    counts: pd.DataFrame,
    metric: str = "f1",
    by: str | list[str] | None = None,
    group: str = "subject",
    constraint: str | None = None,
    limit: float | None = None,
    selection_groups: list[str] | None = None,
    bound: Bound = "upper"
) -> pd.DataFrame:
    """Selects thresholds leave-one-group-out on a threshold_counts table.

    Several raters may be stacked, distinguished by the columns of by. Every group (subject) is
    reported at the threshold that select_operating_point picks (metric, optionally under the
    constraint with limit and bound) on the pooled counts of the other selection groups, so no
    group is scored at a threshold chosen on its own data. With selection_groups, only those groups
    take part in the selection; every other group is reported at the threshold selected on all
    selection groups (e.g. held-out test subjects at the calibrated threshold). Counts are summed
    once per (threshold, group); the sums of the other groups are the total minus the group's own.

    Args:
        counts: Table of threshold_counts.
        metric: Metric to maximize.
        by: Column(s) distinguishing stacked raters, or None.
        group: Column of the left-out groups.
        constraint: Column of the constraint, or None.
        limit: Limit of the constraint.
        selection_groups: Groups taking part in the selection; None uses every group.
        bound: 'upper' or 'lower'.

    Returns:
        One row per (by, group) with the selected threshold, at_top, at_floor and feasible (see
        select_operating_point), nested (False for groups outside selection_groups),
        selection_<metric> (the pooled metric of the selecting groups at that threshold), and the
        metrics and counts of the group itself at that threshold in the columns of
        summarize_counts, so macro_summary and paired_comparison apply directly.
    """
    by = [] if by is None else ([by] if isinstance(by, str) else list(by))
    rows = []
    for key, rater_counts in _groups(counts, by):
        own_sums = count_sums(rater_counts, ["threshold", group])
        selecting = own_sums if selection_groups is None else own_sums[own_sums[group].isin(selection_groups)]
        total = selecting.drop(columns=group).groupby("threshold", sort=True).sum()
        selecting_names = set(selecting[group])
        for name, own in own_sums.groupby(group, sort=True):
            own = own.drop(columns=group).set_index("threshold").reindex(total.index, fill_value=0)
            nested = name in selecting_names
            others = (total - own if nested else total).reset_index()
            others_curve = pd.concat([others[["threshold"]], rates_from_sums(others)], axis=1)
            point = select_operating_point(others_curve, metric, constraint, limit, bound)
            threshold = float(point["threshold"])
            selection_value = float(others_curve.loc[others_curve["threshold"] == threshold, metric].iloc[0])
            own_row = own.loc[[threshold]].reset_index()
            rows.append({
                **dict(zip(by, key)), group: name, "threshold": threshold, "at_top": point["at_top"],
                "at_floor": point["at_floor"], "feasible": point["feasible"], "nested": nested,
                f"selection_{metric}": selection_value,
                **_summary_row(own_row.iloc[0], rates_from_sums(own_row).iloc[0]),
            })
    return pd.DataFrame(rows)


def subject_ap(counts: pd.DataFrame, group: str = "subject") -> pd.Series:
    """Computes the event-level average precision of every group from its own threshold curve.

    No threshold is selected and no score is compared across groups, so the value does not depend
    on whether the models that scored different groups (e.g. fold models) are calibrated alike.

    Args:
        counts: Threshold counts of one rater (threshold_counts), with a group column.
        group: Grouping column (subject).

    Returns:
        Average precision (curve_areas) indexed by group.
    """
    values = {}
    for name, group_counts in counts.groupby(group, sort=True):
        sums = count_sums(group_counts, "threshold")
        curve = pd.concat([sums[["threshold"]], rates_from_sums(sums)], axis=1)
        values[name] = curve_areas(curve)["ap"]
    return pd.Series(values, dtype=float, name="ap").rename_axis(group)


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Computes Holm step-down adjusted p-values.

    Args:
        p_values: Raw p-values; NaN entries stay NaN and are not counted.

    Returns:
        The adjusted p-values, in input order.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    defined = np.flatnonzero(~np.isnan(p))
    if defined.size == 0:
        return adjusted
    order = defined[np.argsort(p[defined], kind="stable")]
    m = order.size
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def paired_comparison(
    per_subject: pd.DataFrame,
    rater_a: str,
    rater_b: str,
    metric: str = "f1",
    by: str = "rater",
    group: str = "subject",
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0
) -> dict[str, float | int | str]:
    """Compares two raters over the groups (subjects) where a metric is defined for both.

    Differences are rater_a - rater_b.

    Args:
        per_subject: Per-subject metrics of both raters.
        rater_a: First rater.
        rater_b: Second rater.
        metric: Metric compared.
        by: Column holding the rater names.
        group: Column of the paired groups.
        n_boot: Number of bootstrap resamples.
        ci: Coverage of the confidence interval.
        seed: Seed of the bootstrap.

    Returns:
        rater_a, rater_b, metric, n_subjects (pairs used), n_excluded (groups missing or undefined
        for either rater), mean_a, mean_b, mean_diff, median_diff, the percentile bootstrap
        confidence interval of the mean difference over resampled pairs (ci_lo, ci_hi; NaN with
        fewer than two pairs), the number of groups where a is better, b is better or they tie, and
        the two-sided Wilcoxon signed-rank statistic and p-value (zero differences dropped;
        statistic NaN and p-value 1 when every difference is zero, both NaN without pairs).
    """
    subset = per_subject[per_subject[by].isin([rater_a, rater_b])]
    wide = subset.pivot_table(index=group, columns=by, values=metric, aggfunc="first", dropna=False)
    wide = wide.reindex(index=sorted(per_subject[group].unique()), columns=[rater_a, rater_b])
    paired = wide.dropna()
    a = paired[rater_a].to_numpy(dtype=float)
    b = paired[rater_b].to_numpy(dtype=float)
    diff = a - b
    result: dict[str, float | int | str] = {
        "rater_a": rater_a, "rater_b": rater_b, "metric": metric,
        "n_subjects": int(diff.size), "n_excluded": int(len(wide) - diff.size),
        "mean_a": float(a.mean()) if a.size else float("nan"),
        "mean_b": float(b.mean()) if b.size else float("nan"),
        "mean_diff": float(diff.mean()) if diff.size else float("nan"),
        "median_diff": float(np.median(diff)) if diff.size else float("nan"),
        "ci_lo": float("nan"), "ci_hi": float("nan"),
        "n_a_better": int((diff > 0).sum()), "n_b_better": int((diff < 0).sum()), "n_ties": int((diff == 0).sum()),
        "wilcoxon_statistic": float("nan"), "p_value": float("nan"),
    }
    if diff.size > 1:
        rng = np.random.default_rng(seed)
        alpha = (1.0 - ci) / 2.0
        boot = rng.choice(diff, size=(n_boot, diff.size), replace=True).mean(axis=1)
        result["ci_lo"], result["ci_hi"] = (float(q) for q in np.quantile(boot, [alpha, 1.0 - alpha]))
    if diff.size and np.all(diff == 0):
        result["p_value"] = 1.0
    elif diff.size:
        test = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        result["wilcoxon_statistic"], result["p_value"] = float(test.statistic), float(test.pvalue)
    return result


def curve_areas(curve: pd.DataFrame, fp_limit_per_min: float = 1.0, fp_col: str = "fp_per_min") -> dict[str, float]:
    """Computes the areas of a threshold curve.

    ap is the average precision, the sum over decreasing thresholds of (recall increment) x
    precision, restricted to the threshold range of the curve (scored events stop at score_floor).
    partial_auc is the area under sensitivity versus FP rate from 0 to fp_limit_per_min, with the
    curve anchored at the origin and interpolated linearly, divided by fp_limit_per_min (NaN when
    the curve does not reach the limit).

    Args:
        curve: Threshold curve with the columns threshold, sensitivity, ppv and fp_col.
        fp_limit_per_min: Upper FP rate of the partial area.
        fp_col: Column of the FP rate.

    Returns:
        Mapping with ap, partial_auc and max_sensitivity.
    """
    ordered = curve.sort_values("threshold", ascending=False)
    recall = ordered["sensitivity"].fillna(0.0).to_numpy()
    precision = ordered["ppv"].fillna(1.0).to_numpy()
    ap = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))

    fp = np.concatenate(([0.0], ordered[fp_col].to_numpy()))
    sens = np.concatenate(([0.0], recall))
    order = np.argsort(fp, kind="stable")
    fp, sens = fp[order], sens[order]
    grid = np.linspace(0.0, fp_limit_per_min, 501)
    sens_grid = np.interp(grid, fp, sens, right=sens[-1] if fp[-1] >= fp_limit_per_min else np.nan)
    partial = float(np.trapezoid(sens_grid, grid) / fp_limit_per_min) if not np.isnan(sens_grid).any() else float("nan")
    return {"ap": ap, "partial_auc": partial, "max_sensitivity": float(recall.max()) if recall.size else float("nan")}


