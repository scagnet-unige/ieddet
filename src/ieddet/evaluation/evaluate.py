"""Final evaluation protocol of scored detector runs against a reference rater.

The reference is normally the manual annotations, and one protocol is shared by every detector.
evaluate_runs loads the scored outputs of several model runs (detections/<model_name>/ with
'*_scores.parquet' and '*_epochs.npz', written in scored mode) and evaluate_models evaluates
them under several views and operating-point rules.

Views (View):
- channel: events are matched per channel over every inventoried channel (count tables of
  ieddet.evaluation.metrics); FP rates per channel-minute (fp_per_min) and per recording-minute
  (fp_per_rec_min).
- onset (min_channels = k): the detection channel is ignored (ieddet.evaluation.onsets). Predicted
  events of all channels within merge_s of each other form one onset, kept when seen on at
  least k channels; the reference is the set of distinct annotated onsets; every recording
  is one pseudo-channel, so fp_per_min equals fp_per_rec_min.

Rules (Rule): the threshold maximizes a pooled metric, optionally under a constraint with an
upper bound (e.g. the highest sensitivity with fp_per_min < 7) or a lower bound (e.g. the
highest PPV with sensitivity >= 0.4). Default rules of every view, from the precision end to
the sensitivity end: ppv_sens40 (highest PPV with sensitivity >= 0.4), f1 (the headline), and
sens_fpch7 (fp_per_min < 7) for the channel view or sens_fp10 (fp_per_min < 10) for the onset
views.

Threshold selection uses out-of-sample data only. Every model has a calibration set of
subjects: every evaluated subject except the test subjects listed in its params.json (subjects
held out of the training of every model of the run), unless overridden in
EvalConfig.selection_subjects. Every calibration subject is reported at the threshold selected
on the other calibration subjects (metrics.nested_thresholds); every other subject at the
threshold selected on the whole calibration set, which is also the global (deployment)
threshold of the model for that view and rule. Ties go to the highest threshold.

Also computed per model and view: pooled event curves and threshold-free areas (average
precision, partial AUC up to fp_limit_per_min), exact epoch curves and areas (average
precision, ROC AUC) under the tolerant (headline) and strict epoch rules, pooled and per
subject, and paired comparisons over subjects (Wilcoxon signed-rank test, paired bootstrap
interval, Holm-adjusted p-values over the compared pairs).

The oracle table (thresholds selected on every evaluated subject) is a diagnostic only: it is
selected on the data it is reported on.

Exclusion intervals (EvalConfig.exclusions, e.g. the continuous discharges of vEpiSet between a
'!start' and an '!end' mark): candidate and reference events with onset in
(start + tolerance_s, end] of their recording are dropped, so predictions there count neither
as TP nor as FP, while the start mark itself stays a reference onset; the epochs starting in the
same span are dropped from the epoch curves. The epoch counts of the count tables keep those
epochs as event-free. Exclusions, and references without channel (every event on
ONSET_CHANNEL), require onset views only.

Threshold grids (default_thresholds): CNN probabilities use PROBABILITY_GRID (the grid of
cnn_grid_analysis.ipynb, so the calibrated CNN thresholds are reproduced), LGBM probabilities
LGBM_GRID, envelope ratios envelope_thresholds; all start at the score floor of the run, below
which candidates are not stored. Scores on the detection-rate scale (RATE_SCORE_NAME: the
ensembles, and runs calibrated by ieddet.calibration) use ieddet.ensemble.transform.rate_thresholds,
a grid uniform in steps of RATE_STEP from the floor of the lowest candidate score up to the highest.
"""
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ieddet.evaluation import loading
from ieddet.evaluation.epochs import epoch_curve, epoch_curve_areas, epoch_table, load_model_epochs
from ieddet.evaluation.matching import EPOCH_RULES, EpochRule
from ieddet.evaluation.metrics import (
    Bound, aggregate, curve_areas, holm_adjust, macro_summary, nested_thresholds, paired_comparison, select_operating_point,
    summarize_counts, threshold_counts
)
from ieddet.evaluation.onsets import collapse_epoch_scores, collapse_reference, onset_inventory, onset_scores
from ieddet.ensemble.transform import RATE_SCORE_NAME, RATE_STEP, rate_thresholds
from ieddet.utils.bids import validate_raters
from ieddet.utils.io import _atomic_write, empty_events, load_scores_file, read_params, scores_files, write_json_atomic
from ieddet.utils.onsets import DEFAULT_ONSET_MERGE_S, ONSET_CHANNEL, collapse_predictions
from ieddet.utils.postprocess import EVENT_TIME_RULE, threshold_scored_events


# CNN probability thresholds: coarse where F1 is low, fine near 1, where float16 probabilities
# are quantized in steps of 2**-11; above 0.99 every float16 level up to 1.0 is a threshold
PROBABILITY_GRID: np.ndarray = np.unique(np.concatenate([
    np.round(np.arange(0.01, 0.50, 0.02), 4),
    np.round(np.arange(0.50, 0.90, 0.01), 4),
    np.round(np.arange(0.90, 0.99, 0.0025), 4),
    np.arange(2028, 2049) / 2048.0,
]))

# LGBM probability thresholds (float64 probabilities): steps of 0.01 up to 0.90, then finer up to 0.9999
LGBM_GRID: np.ndarray = np.unique(np.round(np.concatenate([
    np.arange(0.05, 0.90, 0.01),
    np.arange(0.90, 0.99, 0.0025),
    np.arange(0.99, 0.999, 0.0005),
    np.arange(0.999, 0.99991, 0.0001),
]), 5))

# Envelope ratio thresholds: linear steps up to ENVELOPE_LINEAR_MAX, logarithmic steps above
ENVELOPE_LINEAR_STEP: float = 0.05
ENVELOPE_LINEAR_MAX: float = 10.0
ENVELOPE_LOG_MAX: float = 50.0
ENVELOPE_LOG_STEPS: int = 20

# Resolution of the stored (thinned) epoch curves; areas are always computed exactly
EPOCH_CURVE_RECALL_STEP: float = 1e-3
EPOCH_CURVE_FPR_STEP: float = 1e-4

SUMMARY_METRICS: tuple[str, ...] = ("f1", "sensitivity", "ppv", "fp_per_min", "fp_per_rec_min")


@dataclass(frozen=True)
class Rule:
    """Operating-point rule of a view.

    The threshold maximizes metric, optionally among the thresholds with constraint < limit (bound
    'upper') or constraint >= limit (bound 'lower').

    Attributes:
        name: Rule name (e.g. 'f1', 'ppv_sens40', 'sens_fpch7').
        metric: Pooled metric to maximize.
        constraint: Column of the constraint, or None.
        limit: Limit of the constraint.
        bound: 'upper' or 'lower'.
    """
    name: str
    metric: str = "f1"
    constraint: str | None = None
    limit: float | None = None
    bound: Bound = "upper"


@dataclass(frozen=True)
class View:
    """Evaluation view with its operating-point rules.

    Attributes:
        name: View name (e.g. 'channel', 'onset_k2').
        level: 'channel' (per-channel matching) or 'onset' (channels ignored).
        min_channels: Onset views: minimum number of channels of a kept onset.
        merge_s: Onset views: grouping distance in seconds.
        rules: Operating-point rules; the first one is the headline of the view.
    """
    name: str
    level: Literal["channel", "onset"] = "channel"
    min_channels: int = 1
    merge_s: float = DEFAULT_ONSET_MERGE_S
    rules: tuple[Rule, ...] = (Rule("f1"),)


F1_RULE = Rule("f1")
PPV_SENS40_RULE = Rule("ppv_sens40", "ppv", "sensitivity", 0.4, "lower")
SENS_FPCH7_RULE = Rule("sens_fpch7", "sensitivity", "fp_per_min", 7.0)
SENS_FP10_RULE = Rule("sens_fp10", "sensitivity", "fp_per_min", 10.0)
DEFAULT_VIEWS: tuple[View, ...] = (
    View("channel", "channel", rules=(F1_RULE, PPV_SENS40_RULE, SENS_FPCH7_RULE)),
    View("onset_k1", "onset", 1, rules=(F1_RULE, PPV_SENS40_RULE, SENS_FP10_RULE)),
    View("onset_k2", "onset", 2, rules=(F1_RULE, PPV_SENS40_RULE, SENS_FP10_RULE)),
    View("onset_k3", "onset", 3, rules=(F1_RULE, PPV_SENS40_RULE, SENS_FP10_RULE)),
)
# High-certainty rules of the ensembles: the highest PPV at a low sensitivity floor, or the highest
# sensitivity at a high PPV floor
HIGH_CERTAINTY_RULES: tuple[Rule, ...] = (
    Rule("ppv_sens10", "ppv", "sensitivity", 0.1, "lower"),
    Rule("ppv_sens20", "ppv", "sensitivity", 0.2, "lower"),
    Rule("sens_ppv80", "sensitivity", "ppv", 0.8, "lower"),
    Rule("sens_ppv90", "sensitivity", "ppv", 0.9, "lower"),
)
HIGH_CERTAINTY_VIEWS: tuple[View, ...] = (
    View("channel", "channel", rules=(F1_RULE, PPV_SENS40_RULE, SENS_FPCH7_RULE, *HIGH_CERTAINTY_RULES)),
    View("onset_k1", "onset", 1, rules=(F1_RULE, PPV_SENS40_RULE, SENS_FP10_RULE, *HIGH_CERTAINTY_RULES)),
)


def probability_thresholds(floor: float = 0.01) -> np.ndarray:
    """Returns PROBABILITY_GRID (CNN) restricted to thresholds at or above a floor.

    Args:
        floor: Score floor of the run.

    Returns:
        The ascending thresholds.
    """
    return PROBABILITY_GRID[PROBABILITY_GRID >= floor - 1e-12]


def lgbm_thresholds(floor: float = 0.05) -> np.ndarray:
    """Returns LGBM_GRID restricted to thresholds at or above a floor.

    Args:
        floor: Score floor of the run.

    Returns:
        The ascending thresholds.
    """
    return LGBM_GRID[LGBM_GRID >= floor - 1e-12]


def envelope_thresholds(floor: float = 2.0) -> np.ndarray:
    """Builds the envelope ratio thresholds from a floor.

    Steps of 0.05 up to 10 are followed by 20 logarithmic steps up to 50.

    Args:
        floor: Score floor of the run.

    Returns:
        The ascending thresholds.
    """
    linear = np.round(np.arange(floor, ENVELOPE_LINEAR_MAX + 1e-9, ENVELOPE_LINEAR_STEP), 4)
    tail = np.round(np.geomspace(ENVELOPE_LINEAR_MAX, ENVELOPE_LOG_MAX, ENVELOPE_LOG_STEPS + 1)[1:], 4)
    grid = np.unique(np.concatenate([linear, tail]))
    return grid[grid >= floor - 1e-12]


def default_thresholds(score_name: str, score_floor: float, detector: str = "") -> np.ndarray:
    """Returns the threshold grid of a scored run.

    Args:
        score_name: Score name of the run ('probability' or 'envelope_ratio').
        score_floor: Score floor of the run.
        detector: Detector class name; 'LGBMDetector' selects LGBM_GRID for probabilities.

    Returns:
        The ascending thresholds.

    Raises:
        ValueError: For a score name without a default grid.
    """
    if score_name == "envelope_ratio":
        return envelope_thresholds(score_floor)
    if score_name == "probability":
        return lgbm_thresholds(score_floor) if detector == "LGBMDetector" else probability_thresholds(score_floor)
    raise ValueError(f"No default threshold grid for score '{score_name}'; pass the thresholds in EvalConfig.thresholds.")


@dataclass(frozen=True)
class EvalConfig:
    """Settings of the evaluation.

    Attributes:
        tolerance_s: Tolerance of the one-to-one event matching.
        epoch_s: Epoch length of the epoch counts and epoch scores.
        epoch_rule: Epoch rule of the epoch counts in the count tables ('tolerant' or 'strict').
        fp_limit_per_min: Upper FP rate (fp_per_min) of the partial area under the event curve.
        views: Evaluation views with their rules; the first rule of the first view is the headline.
        thresholds: Threshold grid per model name; models not listed use default_thresholds.
        selection_subjects: Calibration subjects per model name; models not listed use every
            evaluated subject except the test_subjects of their params.json.
        epoch_rules: Epoch rules of the epoch curves (the first one is the headline rule).
        n_boot: Bootstrap resamples of the confidence intervals.
        seed: Seed of the bootstrap.
        exclusions: Exclusion intervals (recording, start, end) in seconds (see the module
            docstring; exclusion_tuples builds them from a table); onset views only.
    """
    tolerance_s: float = 0.25
    epoch_s: float = 0.25
    epoch_rule: EpochRule = "tolerant"
    fp_limit_per_min: float = 1.0
    views: tuple[View, ...] = DEFAULT_VIEWS
    thresholds: Mapping[str, Sequence[float]] = field(default_factory=dict)
    selection_subjects: Mapping[str, Sequence[str]] = field(default_factory=dict)
    epoch_rules: tuple[EpochRule, ...] = ("tolerant", "strict")
    n_boot: int = 2000
    seed: int = 0
    exclusions: tuple[tuple[str, float, float], ...] = ()

    def view(self, name: str) -> View:
        """Returns the configured view of a name.

        Args:
            name: View name.

        Returns:
            The view.

        Raises:
            KeyError: If no view has that name.
        """
        for view in self.views:
            if view.name == name:
                return view
        raise KeyError(f"No view named {name!r}; configured: {[v.name for v in self.views]}.")

    def to_dict(self) -> dict:
        """Returns a JSON-serializable copy of the settings."""
        content = asdict(self)
        content["thresholds"] = {k: [float(t) for t in v] for k, v in self.thresholds.items()}
        content["selection_subjects"] = {k: list(v) for k, v in self.selection_subjects.items()}
        content["epoch_rules"] = list(self.epoch_rules)
        content["exclusions"] = [list(x) for x in self.exclusions]
        return content


def exclusion_tuples(table: pd.DataFrame) -> tuple[tuple[str, float, float], ...]:
    """Builds EvalConfig.exclusions from a table.

    Args:
        table: Table with the columns recording, start and end (e.g. vepiset.load_exclusions).

    Returns:
        Tuple of (recording, start, end) intervals.
    """
    return tuple((str(r), float(s), float(e)) for r, s, e in zip(table["recording"], table["start"], table["end"]))


def _excluded(recordings: np.ndarray, times: np.ndarray, exclusions: Sequence[tuple[str, float, float]], tolerance_s: float) -> np.ndarray:
    """Flags the (recording, time) pairs inside an exclusion interval of their recording.

    Args:
        recordings: Recording key of every pair.
        times: Time in seconds of every pair.
        exclusions: Exclusion intervals (recording, start, end).
        tolerance_s: Matching tolerance; the interval is (start + tolerance_s, end].

    Returns:
        Boolean mask, True for excluded pairs.
    """
    out = np.zeros(times.size, dtype=bool)
    for recording, start, end in exclusions:
        out |= (recordings == recording) & (times > start + tolerance_s) & (times <= end)
    return out


def apply_exclusions(events: pd.DataFrame, exclusions: Sequence[tuple[str, float, float]], tolerance_s: float) -> pd.DataFrame:
    """Drops the events whose onset lies in (start + tolerance_s, end] of an exclusion interval.

    Args:
        events: Event table with the columns recording and onset.
        exclusions: Exclusion intervals (recording, start, end).
        tolerance_s: Matching tolerance in seconds.

    Returns:
        The remaining events (the input itself when nothing is excluded).
    """
    if not len(exclusions) or events.empty:
        return events
    mask = _excluded(events["recording"].to_numpy(dtype=str), events["onset"].to_numpy(dtype=float), exclusions, tolerance_s)
    return events[~mask].reset_index(drop=True)


def drop_excluded_epochs(
    table: pd.DataFrame,
    exclusions: Sequence[tuple[str, float, float]],
    epoch_s: float,
    tolerance_s: float
) -> pd.DataFrame:
    """Drops the epochs whose start lies in (start + tolerance_s, end] of an exclusion interval.

    Args:
        table: Epoch table with the columns recording and epoch.
        exclusions: Exclusion intervals (recording, start, end).
        epoch_s: Epoch length in seconds (epoch start = epoch * epoch_s).
        tolerance_s: Matching tolerance in seconds.

    Returns:
        The remaining epochs, with the attrs of table.
    """
    if not len(exclusions) or table.empty:
        return table
    mask = _excluded(table["recording"].to_numpy(dtype=str), table["epoch"].to_numpy(dtype=float) * epoch_s, exclusions, tolerance_s)
    out = table[~mask].reset_index(drop=True)
    out.attrs = dict(table.attrs)
    return out


@dataclass
class ModelInput:
    """Scored outputs of one model run, ready for evaluate_models.

    Attributes:
        name: Rater name of the model.
        scored: Candidate events of the run (ieddet.utils.io.EVENT_COLUMNS, 'prob' = score), restricted to
            inventoried recordings and channels.
        thresholds: Ascending threshold grid, at or above the score floor of the run.
        merge_s: Burst merge distance of the run (scoring block event_merge_s), None without
            merging.
        test_subjects: Subjects outside the calibration set ("sub-XX").
        epoch_scores: Long table of epochs.load_model_epochs, None when the run has no epoch
            scores.
        params: Contents of the run's params.json.
    """
    name: str
    scored: pd.DataFrame
    thresholds: np.ndarray
    merge_s: float | None = None
    test_subjects: list[str] = field(default_factory=list)
    epoch_scores: pd.DataFrame | None = None
    params: dict = field(default_factory=dict)


def load_model_input(model_dir: str | Path, inventory: pd.DataFrame, config: EvalConfig) -> tuple[ModelInput, pd.DataFrame]:
    """Loads one scored run for evaluation.

    Candidate events outside the inventory (unknown recording or channel, see
    ieddet.utils.bids.validate_raters) are dropped and returned separately.

    Args:
        model_dir: Detections folder of the run.
        inventory: Recording inventory.
        config: Evaluation settings (threshold grids and calibration subjects).

    Returns:
        The model input, and the dropped events with their 'issue'.

    Raises:
        ValueError: If the run has no scored events, was written under another event-time rule
            than EVENT_TIME_RULE, or its threshold grid is empty or starts below its score floor.
    """
    model_dir = Path(model_dir)
    name = model_dir.name
    params = read_params(model_dir)
    scoring = loading.scoring_params(model_dir)
    files = scores_files(model_dir)
    if not files:
        raise ValueError(f"{model_dir} holds no scored events; run the detector with scored=True.")
    if scoring.get("event_time_rule") != EVENT_TIME_RULE:
        raise ValueError(
            f"{name} was written under event-time rule {scoring.get('event_time_rule')!r}, "
            f"not the current {EVENT_TIME_RULE!r}; rerun it before evaluating it."
        )
    parts = [load_scores_file(path, name) for path in files]
    scored = pd.concat([p for p in parts if len(p)] or [empty_events()], ignore_index=True)
    dropped = validate_raters(scored, inventory)
    scored = scored.drop(index=dropped.index).reset_index(drop=True)

    floor = float(scoring.get("score_floor", scoring.get("threshold", 0.0)))
    if name in config.thresholds:
        thresholds = np.unique(np.asarray(config.thresholds[name], dtype=float))
    elif scoring.get("score_name") == RATE_SCORE_NAME:
        step = float(params.get("calibration", {}).get("z_step", RATE_STEP))
        thresholds = rate_thresholds(scored["prob"].dropna().to_numpy(dtype=float), step)
    else:
        thresholds = default_thresholds(str(scoring.get("score_name")), floor, str(params.get("detector", "")))
    if thresholds.size == 0 or thresholds.min() < floor - 1e-12:
        raise ValueError(f"The threshold grid of {name} must be non-empty and start at or above its score floor {floor}.")

    test_subjects = params.get("test_subjects", [])
    if name in config.selection_subjects:
        test_subjects = sorted(set(inventory["subject"]) - set(config.selection_subjects[name]))
    has_epochs = any(model_dir.glob("*_epochs.npz"))
    model = ModelInput(
        name=name,
        scored=scored,
        thresholds=thresholds,
        merge_s=scoring.get("event_merge_s"),
        test_subjects=list(test_subjects),
        epoch_scores=load_model_epochs(model_dir, name) if has_epochs else None,
        params=params,
    )
    return model, dropped


def _fingerprint(events: pd.DataFrame) -> dict[str, float | int]:
    """Summarizes an event table to validate cached counts.

    Args:
        events: Event table.

    Returns:
        The number of events and the rounded sums of onsets and scores.
    """
    return {
        "n": int(len(events)),
        "onset_sum": round(float(events["onset"].sum()), 4) if len(events) else 0.0,
        "prob_sum": round(float(events["prob"].fillna(0.0).sum()), 4) if len(events) else 0.0,
    }


def _view_counts(ref_df: pd.DataFrame, model: ModelInput, inventory: pd.DataFrame, view: View, config: EvalConfig) -> pd.DataFrame:
    """Computes the metrics.threshold_counts of one model under one view.

    Onset views collapse the reference and use the onset inventory; runs without burst merging use
    onset_scores at the floor, runs with burst merging collapse the events at every threshold.

    Args:
        ref_df: Reference event table.
        model: Scored model.
        inventory: Recording inventory.
        view: Evaluation view.
        config: Evaluation settings.

    Returns:
        The per-channel counts at every threshold.
    """
    if view.level == "channel":
        return threshold_counts(
            ref_df, model.scored, model.thresholds, inventory, config.tolerance_s, config.epoch_s,
            merge_s=model.merge_s, epoch_rule=config.epoch_rule,
        )
    ref_onsets, inv = collapse_reference(ref_df), onset_inventory(inventory)
    if model.merge_s is None:
        scored = onset_scores(model.scored, view.merge_s, view.min_channels)
        return threshold_counts(ref_onsets, scored, model.thresholds, inv, config.tolerance_s, config.epoch_s, epoch_rule=config.epoch_rule)
    return threshold_counts(
        ref_onsets, model.scored, model.thresholds, inv, config.tolerance_s, config.epoch_s, merge_s=model.merge_s,
        epoch_rule=config.epoch_rule, event_transform=lambda kept: collapse_predictions(kept, view.merge_s, view.min_channels, with_channels=False),
    )


def _cached_counts(
    ref_df: pd.DataFrame,
    model: ModelInput,
    inventory: pd.DataFrame,
    view: View,
    config: EvalConfig,
    cache_dir: Path | None
) -> pd.DataFrame:
    """Returns the threshold counts of one model and view, cached on disk.

    The counts are read from cache_dir when its settings sidecar matches the current settings
    (view, thresholds, matching parameters, event-time rule, fingerprints of the events and the
    inventory); otherwise they are computed and cached.

    Args:
        ref_df: Reference event table.
        model: Scored model.
        inventory: Recording inventory.
        view: Evaluation view.
        config: Evaluation settings.
        cache_dir: Cache folder, or None to disable caching.

    Returns:
        The per-channel counts at every threshold.
    """
    settings = {
        "view": {"level": view.level, "min_channels": view.min_channels, "merge_s": view.merge_s},
        "thresholds": [float(t) for t in model.thresholds], "tolerance_s": config.tolerance_s, "epoch_s": config.epoch_s,
        "epoch_rule": config.epoch_rule, "merge_s": model.merge_s, "event_time_rule": EVENT_TIME_RULE,
        "scored": _fingerprint(model.scored), "reference": _fingerprint(ref_df),
        "recordings": sorted(inventory["recording"]), "n_channels": int(inventory["n_channels"].sum()),
    }
    if cache_dir is not None:
        path = Path(cache_dir) / f"{model.name}__{view.name}_counts.parquet"
        sidecar = path.with_suffix(".json")
        if path.exists() and sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) == settings:
            return pd.read_parquet(path)
    counts = _view_counts(ref_df, model, inventory, view, config)
    if cache_dir is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, lambda f: counts.to_parquet(f, index=False), mode="wb")
        write_json_atomic(sidecar, settings)
    return counts


def _thin_epoch_curve(curve: pd.DataFrame) -> pd.DataFrame:
    """Builds the plotting copy of an epoch curve.

    The copy keeps the first point of every cell of a (recall, FPR) grid of
    EPOCH_CURVE_RECALL_STEP x EPOCH_CURVE_FPR_STEP, plus the last point.

    Args:
        curve: Exact epoch curve.

    Returns:
        The thinned curve.
    """
    if len(curve) < 2:
        return curve.reset_index(drop=True)
    cells = pd.DataFrame({
        "r": np.floor(curve["epoch_sensitivity"].fillna(0.0).to_numpy() / EPOCH_CURVE_RECALL_STEP),
        "f": np.floor(curve["epoch_fpr"].fillna(0.0).to_numpy() / EPOCH_CURVE_FPR_STEP),
    })
    keep = ~cells.duplicated().to_numpy()
    keep[-1] = True
    return curve[keep].reset_index(drop=True)


def _filter(table: pd.DataFrame, **values: object) -> pd.DataFrame:
    """Selects the rows of a table whose columns equal the given values.

    Args:
        table: Table to filter.
        **values: Column values; None values are ignored.

    Returns:
        The matching rows.
    """
    mask = np.ones(len(table), dtype=bool)
    for col, value in values.items():
        if value is not None:
            mask &= (table[col] == value).to_numpy()
    return table[mask]


@dataclass
class EvalResults:
    """Results of evaluate_models.

    Tables carry 'rater' (model name), 'view' and, where an operating point is involved, 'rule'
    columns.

    Attributes:
        config: Settings of the evaluation.
        models: One row per model: detector, score name, threshold grid, merge distance and test
            subjects.
        dropped: Candidate events dropped as outside the inventory, counted per rater, recording,
            channel and issue.
        counts: Per-channel threshold counts per (rater, view) (metrics.threshold_counts).
        curves: Pooled event curve per rater and view over every evaluated subject.
        calibration_curves: Pooled event curve per rater and view over the calibration subjects.
        areas: Event-level average precision, partial AUC and maximal sensitivity per rater and
            view.
        operating: One row per rater, view and rule: global threshold (selected on the calibration
            set) with its flags and pooled calibration metrics (calibration_*), the spread of the
            per-subject thresholds, and pooled metrics at the per-subject thresholds (nested_*).
        per_subject: Every subject at its out-of-sample threshold per rater, view and rule: split
            ('calibration' or 'test'), threshold, at_top, at_floor, feasible, nested,
            selection_value and the columns of metrics.summarize_counts.
        nested_counts: Per-channel counts of every subject at its threshold in per_subject.
        oracle: Diagnostic: per rater, view and rule, the threshold selected on every subject and
            its optimism over the pooled metric at the per-subject thresholds.
        epoch_areas: Epoch AP and ROC AUC per rater, view and epoch rule over every subject.
        epoch_per_subject: Epoch AP and ROC AUC per rater, view, epoch rule and subject.
        epoch_curves: Thinned epoch curves per rater, view and epoch rule (for plotting).
        scored: Candidate events of every model (inventoried channels only).
        merge_s: Burst merge distance of every model.
        test_subjects: Subjects outside the calibration set of every model.
    """
    config: EvalConfig
    models: pd.DataFrame
    dropped: pd.DataFrame
    counts: dict[tuple[str, str], pd.DataFrame]
    curves: pd.DataFrame
    calibration_curves: pd.DataFrame
    areas: pd.DataFrame
    operating: pd.DataFrame
    per_subject: pd.DataFrame
    nested_counts: pd.DataFrame
    oracle: pd.DataFrame
    epoch_areas: pd.DataFrame
    epoch_per_subject: pd.DataFrame
    epoch_curves: pd.DataFrame
    scored: dict[str, pd.DataFrame]
    merge_s: dict[str, float | None]
    test_subjects: dict[str, list[str]]

    @property
    def raters(self) -> list[str]:
        """Evaluated model names, in evaluation order."""
        return list(self.scored)

    def operating_point(self, rater: str, view: str = "channel", rule: str = "f1") -> pd.Series:
        """Returns the operating row of one rater, view and rule.

        Args:
            rater: Model name.
            view: View name.
            rule: Rule name.

        Returns:
            The row of the operating table.

        Raises:
            KeyError: If no such operating point exists.
        """
        rows = _filter(self.operating, rater=rater, view=view, rule=rule)
        if rows.empty:
            raise KeyError(f"No operating point for {rater}, view {view!r}, rule {rule!r}.")
        return rows.iloc[0]

    def deployment_threshold(self, rater: str, view: str = "channel", rule: str = "f1") -> float:
        """Returns the global threshold (selected on the whole calibration set) of one rater, view and rule.

        Args:
            rater: Model name.
            view: View name.
            rule: Rule name.

        Returns:
            The threshold.

        Raises:
            KeyError: If no such operating point exists.
        """
        return float(self.operating_point(rater, view, rule)["threshold"])

    def curve(self, rater: str, view: str = "channel", calibration: bool = False) -> pd.DataFrame:
        """Returns the pooled event curve of one rater and view.

        Args:
            rater: Model name.
            view: View name.
            calibration: Whether the curve over the calibration subjects is returned instead of the
                curve over every subject.

        Returns:
            The curve, without the rater and view columns.
        """
        table = self.calibration_curves if calibration else self.curves
        return _filter(table, rater=rater, view=view).drop(columns=["rater", "view"]).reset_index(drop=True)

    def epoch_curve(self, rater: str, view: str = "channel", epoch_rule: EpochRule | None = None) -> pd.DataFrame:
        """Returns the thinned epoch curve of one rater and view under an epoch rule.

        Args:
            rater: Model name.
            view: View name.
            epoch_rule: Epoch rule; None uses the headline rule.

        Returns:
            The curve, without the rater, view and epoch_rule columns.
        """
        rule = epoch_rule or self.config.epoch_rules[0]
        table = _filter(self.epoch_curves, rater=rater, view=view, epoch_rule=rule)
        return table.drop(columns=["rater", "view", "epoch_rule"]).reset_index(drop=True)

    def subjects(self, view: str = "channel", rule: str = "f1", raters: Sequence[str] | None = None) -> pd.DataFrame:
        """Returns the per-subject table of one view and rule.

        Args:
            view: View name.
            rule: Rule name.
            raters: Raters to keep; None keeps every rater.

        Returns:
            The rows of per_subject.
        """
        table = _filter(self.per_subject, view=view, rule=rule)
        return table if raters is None else table[table["rater"].isin(raters)]

    def macro(
        self,
        raters: Sequence[str] | None = None,
        view: str = "channel",
        rule: str = "f1",
        metrics: Sequence[str] = SUMMARY_METRICS,
        subjects: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Computes the macro average over subjects at their out-of-sample thresholds.

        Args:
            raters: Raters to summarize; None uses every rater.
            view: View name.
            rule: Rule name.
            metrics: Metrics to summarize.
            subjects: Subjects to keep; None keeps every subject.

        Returns:
            The macro_summary table, with bootstrap confidence intervals.
        """
        table = self.subjects(view, rule, raters)
        if subjects is not None:
            table = table[table["subject"].isin(subjects)]
        return macro_summary(table, metrics=list(metrics), n_boot=self.config.n_boot, seed=self.config.seed)

    def paired(
        self,
        raters: Sequence[str] | None = None,
        metrics: str | Sequence[str] = "f1",
        view: str = "channel",
        rule: str = "f1",
        per_subject: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Compares every pair of raters over subjects (metrics.paired_comparison).

        Pairs follow the given rater order. p_holm holds the Holm-adjusted p-values over the pairs of
        each metric.

        Args:
            raters: Raters to compare; None uses every rater.
            metrics: Metric or metrics compared.
            view: View name.
            rule: Rule name.
            per_subject: Per-subject table to compare on; defaults to the table of the view and rule.

        Returns:
            One row per (metric, pair).
        """
        table = self.subjects(view, rule) if per_subject is None else per_subject
        raters = list(raters) if raters is not None else self.raters
        frames = []
        for metric in [metrics] if isinstance(metrics, str) else list(metrics):
            rows = [
                paired_comparison(table, a, b, metric, n_boot=self.config.n_boot, seed=self.config.seed)
                for a, b in combinations(raters, 2)
            ]
            frame = pd.DataFrame(rows)
            if len(frame):
                frame["p_holm"] = holm_adjust(frame["p_value"].to_numpy())
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def events_at_global(self, rater: str, view: str = "channel", rule: str = "f1") -> pd.DataFrame:
        """Returns the events of one rater at its global threshold of a view and rule.

        Args:
            rater: Model name.
            view: View name.
            rule: Rule name.

        Returns:
            Channel events, or for an onset view the onset events (onsets.collapse_predictions with the
            view's k).
        """
        threshold = self.deployment_threshold(rater, view, rule)
        events = threshold_scored_events(self.scored[rater], threshold, self.merge_s[rater])
        spec = self.config.view(view)
        if spec.level == "onset":
            events = collapse_predictions(events, spec.merge_s, spec.min_channels)
        return events

    def save(self, out_dir: str | Path) -> list[Path]:
        """Writes the result tables to a folder.

        Summary tables are written as CSV, the count tables, nested counts and epoch curves as Parquet,
        and the settings as config.json (with the event-time rule).

        Args:
            out_dir: Destination folder (created when missing).

        Returns:
            The written paths.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        macro = [
            self.macro(view=view.name, rule=rule.name).assign(view=view.name, rule=rule.name)
            for view in self.config.views for rule in view.rules
        ]
        paired = [
            self.paired(metrics=("f1", "sensitivity", "ppv", "fp_per_rec_min"), view=view.name, rule=rule.name).assign(view=view.name, rule=rule.name)
            for view in self.config.views for rule in view.rules
        ]
        tables = {
            "models": self.models.assign(test_subjects=self.models["test_subjects"].map(lambda s: " ".join(s))),
            "dropped": self.dropped, "operating": self.operating, "per_subject": self.per_subject,
            "macro": pd.concat(macro, ignore_index=True), "paired": pd.concat(paired, ignore_index=True),
            "oracle": self.oracle, "areas": self.areas, "curves": self.curves, "calibration_curves": self.calibration_curves,
            "epoch_areas": self.epoch_areas, "epoch_per_subject": self.epoch_per_subject,
        }
        written = []
        for name, table in tables.items():
            path = out_dir / f"{name}.csv"
            _atomic_write(path, lambda f, t=table: t.to_csv(f, index=False), newline="")
            written.append(path)
        parquet = {"epoch_curves": self.epoch_curves, "nested_counts": self.nested_counts}
        parquet |= {f"counts_{rater}__{view}": counts for (rater, view), counts in self.counts.items()}
        for name, table in parquet.items():
            path = out_dir / f"{name}.parquet"
            _atomic_write(path, lambda f, t=table: t.to_parquet(f, index=False), mode="wb")
            written.append(path)
        written.append(Path(write_json_atomic(out_dir / "config.json", {**self.config.to_dict(), "event_time_rule": EVENT_TIME_RULE})))
        return written


def _evaluate_rule(
    counts: pd.DataFrame,
    model: ModelInput,
    view: View,
    rule: Rule,
    calibration: list[str],
    test: list[str]
) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """Evaluates one model under one view and rule.

    Args:
        counts: Threshold counts of the model and view.
        model: Scored model.
        view: Evaluation view.
        rule: Operating-point rule.
        calibration: Calibration subjects.
        test: Test subjects.

    Returns:
        The operating row, the per-subject table, the counts of every subject at its threshold, and
        the oracle row.
    """
    keys = {"rater": model.name, "view": view.name, "rule": rule.name}
    cal_curve = aggregate(counts[counts["subject"].isin(calibration)], "threshold")
    point = select_operating_point(cal_curve, rule.metric, rule.constraint, rule.limit, rule.bound)
    at = cal_curve.loc[cal_curve["threshold"] == point["threshold"]].iloc[0]

    subjects = nested_thresholds(
        counts, rule.metric, constraint=rule.constraint, limit=rule.limit, selection_groups=calibration, bound=rule.bound
    )
    subjects = subjects.rename(columns={f"selection_{rule.metric}": "selection_value"})
    subjects.insert(0, "split", np.where(subjects["nested"], "calibration", "test"))
    for i, (col, value) in enumerate(keys.items()):
        subjects.insert(i, col, value)
    chosen = counts.merge(subjects[["subject", "threshold"]], on=["subject", "threshold"], how="inner")
    pooled = summarize_counts(chosen)
    nested_rows = subjects[subjects["nested"]]

    curve = aggregate(counts, "threshold")
    oracle_point = select_operating_point(curve, rule.metric, rule.constraint, rule.limit, rule.bound)
    oracle_at = curve.loc[curve["threshold"] == oracle_point["threshold"]].iloc[0]
    operating = {
        **keys, "metric": rule.metric, "constraint": rule.constraint, "limit": rule.limit, "bound": rule.bound,
        "threshold": point["threshold"], "at_top": point["at_top"], "at_floor": point["at_floor"], "feasible": point["feasible"],
        "n_calibration_subjects": len(calibration), "n_test_subjects": len(test),
        **{f"calibration_{m}": float(at[m]) for m in SUMMARY_METRICS},
        "nested_threshold_min": float(subjects["threshold"].min()),
        "nested_threshold_median": float(subjects["threshold"].median()),
        "nested_threshold_max": float(subjects["threshold"].max()),
        "n_nested_at_top": int(nested_rows["at_top"].sum()), "n_nested_at_floor": int(nested_rows["at_floor"].sum()),
        "n_nested_infeasible": int((~nested_rows["feasible"].astype(bool)).sum()),
        **{f"nested_{m}": float(pooled[m]) for m in SUMMARY_METRICS + ("epoch_kappa",)},
    }
    oracle = {
        **keys, "oracle_threshold": oracle_point["threshold"], "oracle_at_top": oracle_point["at_top"],
        "oracle_at_floor": oracle_point["at_floor"], "oracle_feasible": oracle_point["feasible"],
        **{f"oracle_{m}": float(oracle_at[m]) for m in SUMMARY_METRICS},
        f"nested_{rule.metric}": float(pooled[rule.metric]),
        "optimism": float(oracle_at[rule.metric]) - float(pooled[rule.metric]),
    }
    return operating, subjects, chosen.assign(**keys), oracle


def _evaluate_epochs(model: ModelInput, ref_df: pd.DataFrame, inventory: pd.DataFrame, view: View, config: EvalConfig) -> tuple[list[dict], list[pd.DataFrame], list[pd.DataFrame]]:
    """Computes the epoch areas and curves of one model and view under every epoch rule.

    Args:
        model: Scored model with epoch scores.
        ref_df: Reference event table.
        inventory: Recording inventory.
        view: Evaluation view (onset views collapse the epoch scores and the reference).
        config: Evaluation settings.

    Returns:
        The pooled area rows, the per-subject area tables and the thinned curves.
    """
    if view.level == "channel":
        scores, ref, inv = model.epoch_scores, ref_df, inventory
    else:
        scores = collapse_epoch_scores(model.epoch_scores, view.min_channels, inventory)
        ref, inv = collapse_reference(ref_df), onset_inventory(inventory)
    keys = {"rater": model.name, "view": view.name}
    areas, per_subject, curves = [], [], []
    for rule in config.epoch_rules:
        table = drop_excluded_epochs(epoch_table(scores, ref, inv, config.epoch_s, rule), config.exclusions, config.epoch_s, config.tolerance_s)
        curve = epoch_curve(table)
        areas.append({**keys, "epoch_rule": rule, **epoch_curve_areas(curve)})
        curves.append(_thin_epoch_curve(curve).assign(**keys, epoch_rule=rule))
        rows = [
            {**keys, "epoch_rule": rule, "subject": subject, **epoch_curve_areas(group.drop(columns="subject"))}
            for subject, group in epoch_curve(table, by="subject").groupby("subject", sort=True)
        ]
        per_subject.append(pd.DataFrame(rows))
    return areas, per_subject, curves


def _leading(frames: list[pd.DataFrame], lead: Sequence[str] = ("rater", "view", "rule")) -> pd.DataFrame:
    """Concatenates frames with the lead columns first.

    Args:
        frames: Tables to concatenate.
        lead: Columns placed first, when present.

    Returns:
        The concatenated table (empty without frames).
    """
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    first = [c for c in lead if c in table.columns]
    return table[first + [c for c in table.columns if c not in first]]


def evaluate_models(
    ref_df: pd.DataFrame,
    models: Sequence[ModelInput],
    inventory: pd.DataFrame,
    config: EvalConfig = EvalConfig(),
    cache_dir: str | Path | None = None,
    verbose: bool = True
) -> EvalResults:
    """Evaluates scored models against a reference rater under every view and rule of a configuration.

    The protocol is described in the module docstring. Only subjects of the inventory are
    evaluated.

    Args:
        ref_df: Reference event table (e.g. loading.load_ground_truth).
        models: Scored models (load_model_input, or built in memory).
        inventory: Recording inventory (ieddet.utils.bids.recording_inventory) defining the channel universe.
        config: Evaluation settings.
        cache_dir: Folder caching the threshold counts per model and view (validated by a settings
            sidecar).
        verbose: Whether progress is printed.

    Returns:
        The evaluation results (dropped is empty; see evaluate_runs).

    Raises:
        ValueError: If a model has fewer than two calibration subjects, or a channel view is
            configured with exclusions or with a reference without channel (ONSET_CHANNEL).
    """
    channel_agnostic = len(ref_df) > 0 and set(ref_df["channel"].astype(str)) == {ONSET_CHANNEL}
    if config.exclusions or channel_agnostic:
        channel_views = [v.name for v in config.views if v.level == "channel"]
        if channel_views:
            reason = "exclusion intervals" if config.exclusions else f"a reference without channel ({ONSET_CHANNEL})"
            raise ValueError(f"Views {channel_views} are channel views, but the evaluation has {reason}; use onset views only.")
    if config.exclusions:
        ref_df = apply_exclusions(ref_df, config.exclusions, config.tolerance_s)
        models = [replace(m, scored=apply_exclusions(m.scored, config.exclusions, config.tolerance_s)) for m in models]
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    subjects = sorted(inventory["subject"].unique())
    model_rows, counts_by, scored_by, merge_by, tests_by = [], {}, {}, {}, {}
    frames: dict[str, list] = {name: [] for name in (
        "curves", "calibration_curves", "areas", "operating", "per_subject", "nested_counts", "oracle",
        "epoch_areas", "epoch_per_subject", "epoch_curves",
    )}

    for model in models:
        test = [s for s in subjects if s in set(model.test_subjects)]
        calibration = [s for s in subjects if s not in test]
        if len(calibration) < 2:
            raise ValueError(f"{model.name} has {len(calibration)} calibration subjects; nested selection needs at least two.")
        model_rows.append({
            "rater": model.name, "detector": model.params.get("detector", ""),
            "score_name": model.params.get("scoring", {}).get("score_name"),
            "n_candidates": int(len(model.scored)), "n_thresholds": int(model.thresholds.size),
            "threshold_min": float(model.thresholds.min()), "threshold_max": float(model.thresholds.max()),
            "merge_s": model.merge_s, "test_subjects": test, "has_epochs": model.epoch_scores is not None,
        })
        scored_by[model.name], merge_by[model.name], tests_by[model.name] = model.scored, model.merge_s, test

        for view in config.views:
            if verbose:
                print(f"Evaluating {model.name}, view {view.name}: {len(model.scored)} candidates, {model.thresholds.size} thresholds")
            counts = _cached_counts(ref_df, model, inventory, view, config, cache_dir)
            counts_by[(model.name, view.name)] = counts
            keys = {"rater": model.name, "view": view.name}
            curve = aggregate(counts, "threshold")
            frames["curves"].append(curve.assign(**keys))
            frames["calibration_curves"].append(aggregate(counts[counts["subject"].isin(calibration)], "threshold").assign(**keys))
            frames["areas"].append({**keys, **{f"event_{k}": v for k, v in curve_areas(curve, config.fp_limit_per_min).items()}})
            for rule in view.rules:
                operating, subject_table, chosen, oracle = _evaluate_rule(counts, model, view, rule, calibration, test)
                frames["operating"].append(operating)
                frames["per_subject"].append(subject_table)
                frames["nested_counts"].append(chosen)
                frames["oracle"].append(oracle)
            if model.epoch_scores is not None:
                areas_e, subject_e, curves_e = _evaluate_epochs(model, ref_df, inventory, view, config)
                frames["epoch_areas"].extend(areas_e)
                frames["epoch_per_subject"].extend(subject_e)
                frames["epoch_curves"].extend(curves_e)

    def table(name: str) -> pd.DataFrame:
        """Builds one result table from its records or concatenates it from its frames.

        Args:
            name: Key of the result table.

        Returns:
            The table with the lead columns first.
        """
        items = frames[name]
        if items and isinstance(items[0], dict):
            return _leading([pd.DataFrame(items)])
        return _leading(items)

    return EvalResults(
        config=config,
        models=pd.DataFrame(model_rows),
        dropped=pd.DataFrame(columns=["rater", "recording", "channel", "issue", "n_events"]),
        counts=counts_by,
        curves=table("curves"),
        calibration_curves=table("calibration_curves"),
        areas=table("areas"),
        operating=table("operating"),
        per_subject=table("per_subject"),
        nested_counts=table("nested_counts"),
        oracle=table("oracle"),
        epoch_areas=table("epoch_areas"),
        epoch_per_subject=table("epoch_per_subject"),
        epoch_curves=table("epoch_curves"),
        scored=scored_by,
        merge_s=merge_by,
        test_subjects=tests_by,
    )


def evaluate_runs(
    detections_root: str | Path,
    ref_df: pd.DataFrame,
    inventory: pd.DataFrame,
    models: Sequence[str],
    config: EvalConfig = EvalConfig(),
    cache_dir: str | Path | None = None,
    verbose: bool = True
) -> EvalResults:
    """Loads and evaluates the scored runs detections_root/<model>.

    Runs are loaded by load_model_input and evaluated by evaluate_models. The dropped table of the
    results lists, per rater, recording, channel and issue, the candidate events outside the
    inventory.

    Args:
        detections_root: Root holding one folder per model.
        ref_df: Reference event table.
        inventory: Recording inventory.
        models: Model folder names to evaluate.
        config: Evaluation settings.
        cache_dir: Folder caching the threshold counts.
        verbose: Whether progress is printed.

    Returns:
        The evaluation results.

    Raises:
        ValueError: If a configured epoch rule is unknown, or a run cannot be evaluated (see
            load_model_input).
    """
    unknown = [r for r in (config.epoch_rule, *config.epoch_rules) if r not in EPOCH_RULES]
    if unknown:
        raise ValueError(f"Unknown epoch rules {unknown}; expected {EPOCH_RULES}.")
    inputs, dropped = [], []
    for name in models:
        model, bad = load_model_input(Path(detections_root) / name, inventory, config)
        inputs.append(model)
        if len(bad):
            dropped.append(bad.groupby(["rater", "recording", "channel", "issue"]).size().rename("n_events").reset_index())
    results = evaluate_models(ref_df, inputs, inventory, config, cache_dir, verbose)
    if dropped:
        results.dropped = pd.concat(dropped, ignore_index=True)
    return results


def operating_points(results: EvalResults, rater: str) -> dict[str, dict]:
    """Returns every global operating point of one rater, keyed '<view>_<rule>'.

    Used to record the deployment thresholds of the pretrained packages.

    Args:
        results: Evaluation results.
        rater: Model name.

    Returns:
        Mapping from '<view>_<rule>' to the view, level, min_channels and merge_s (onset views
        only), rule, metric, constraint, limit, bound, threshold, flags and pooled calibration and
        nested metrics.
    """
    points = {}
    for row in _filter(results.operating, rater=rater).itertuples(index=False):
        view = results.config.view(row.view)
        point = {
            "view": view.name, "level": view.level, "min_channels": view.min_channels, "merge_s": view.merge_s,
            "rule": row.rule, "metric": row.metric, "constraint": row.constraint, "limit": row.limit, "bound": row.bound,
            "threshold": float(row.threshold), "at_top": bool(row.at_top), "at_floor": bool(row.at_floor), "feasible": bool(row.feasible),
        }
        row_dict = row._asdict()
        point |= {k: float(v) for k, v in row_dict.items() if k.startswith(("calibration_", "nested_")) and not k.startswith("nested_threshold")}
        if view.level == "channel":
            point.pop("merge_s")
            point.pop("min_channels")
        points[f"{view.name}_{row.rule}"] = point
    return points
