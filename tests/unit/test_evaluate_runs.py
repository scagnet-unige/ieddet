"""Tests of the evaluation protocol of ieddet.evaluation.evaluate on synthetic scored models.

Covers the views and rules, the calibration and test subjects, the nested thresholds, the
caching of the counts, the epoch areas, the saved tables, the threshold grids and the exclusion
intervals.
"""
import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation import evaluate
from ieddet.evaluation.evaluate import (
    DEFAULT_VIEWS, F1_RULE, LGBM_GRID, PPV_SENS40_RULE, PROBABILITY_GRID, SENS_FP10_RULE, EvalConfig, ModelInput, Rule, View, default_thresholds,
    evaluate_models, holm_adjust, operating_points, probability_thresholds
)
from ieddet.utils.io import EVENT_COLUMNS
from ieddet.evaluation.metrics import aggregate, nested_thresholds, select_operating_point, select_threshold, threshold_counts
from ieddet.evaluation.onsets import collapse_reference, onset_inventory, onset_scores
from ieddet.utils.onsets import collapse_predictions
from ieddet.utils.postprocess import threshold_scored_events

SUBJECTS = ["sub-01", "sub-02", "sub-03", "sub-04"]
THRESHOLDS = np.round(np.arange(0.1, 1.0, 0.1), 2)
SENS_RULE = Rule("sens_fp", "sensitivity", "fp_per_rec_min", 30.0)
CONFIG = EvalConfig(n_boot=200, views=(
    View("channel", "channel", rules=(F1_RULE, SENS_RULE, PPV_SENS40_RULE)),
    View("onset_k1", "onset", 1, rules=(F1_RULE, SENS_FP10_RULE)),
    View("onset_k2", "onset", 2, rules=(F1_RULE,)),
))


@pytest.fixture
def inventory() -> pd.DataFrame:
    """Returns an inventory of four subjects with one 60 s recording of two channels each."""
    return pd.DataFrame([
        {"recording": f"{s}_task-x", "subject": s, "duration_s": 60.0, "channels": ["a", "b"], "n_channels": 2}
        for s in SUBJECTS
    ])


@pytest.fixture
def gt() -> pd.DataFrame:
    """Returns annotations every 10 s on channel a, and on both channels at 15 and 35 s."""
    rows = [
        {"rater": "GT", "recording": f"{s}_task-x", "subject": s, "channel": ch, "onset": float(t), "prob": np.nan}
        for s in SUBJECTS for t in range(5, 60, 10) for ch in (("a", "b") if t in (15, 35) else ("a",))
    ]
    return pd.DataFrame(rows)


def scored_model(name: str, gt: pd.DataFrame, seed: int, signal: float = 0.3) -> pd.DataFrame:
    """Builds the candidate events of a synthetic model.

    Candidates lie near every annotation with high scores, plus random false alarms with lower
    scores.

    Args:
        name: Rater name.
        gt: Annotation events.
        seed: Seed of the scores and false alarms.
        signal: Shift of the scores of the true candidates.

    Returns:
        The candidate events (EVENT_COLUMNS).
    """
    rng = np.random.default_rng(seed)
    hits = gt.assign(rater=name, onset=gt["onset"] + 0.05, prob=np.clip(rng.uniform(0.4, 1.0, len(gt)) + signal - 0.3, 0.1, 0.99))
    noise = []
    for s in SUBJECTS:
        for channel in ("a", "b"):
            onsets = rng.uniform(0.0, 60.0, 6)
            noise.append(pd.DataFrame({
                "rater": name, "recording": f"{s}_task-x", "subject": s, "channel": channel,
                "onset": onsets, "prob": rng.uniform(0.1, 0.8, onsets.size),
            }))
    events = pd.concat([hits] + noise, ignore_index=True)
    return events.assign(duration=0.05, is_IED=True, is_HFO=False)


def model_input(name: str, gt: pd.DataFrame, seed: int = 0, test_subjects: list[str] | None = None, signal: float = 0.3) -> ModelInput:
    """Builds a ModelInput of a synthetic model on THRESHOLDS.

    Args:
        name: Rater name.
        gt: Annotation events.
        seed: Seed of the model.
        test_subjects: Subjects outside the calibration set.
        signal: Shift of the scores of the true candidates.

    Returns:
        The model input.
    """
    return ModelInput(name=name, scored=scored_model(name, gt, seed, signal), thresholds=THRESHOLDS, test_subjects=test_subjects or [])


def epoch_scores_for(name: str) -> pd.DataFrame:
    """Builds epoch scores of 0.9 at the annotated epochs and 0.1 elsewhere.

    Args:
        name: Rater name.

    Returns:
        Long epoch table with attrs["epoch_s"] = 0.25.
    """
    rows = []
    for s in SUBJECTS:
        for channel in ("a", "b"):
            score = np.full(240, 0.1)
            score[np.array([5, 15, 25, 35, 45, 55] if channel == "a" else [15, 35]) * 4] = 0.9
            rows.append(pd.DataFrame({
                "rater": name, "recording": f"{s}_task-x", "subject": s, "channel": channel,
                "epoch": np.arange(240), "score": score, "peak_time": np.arange(240) * 0.25,
            }))
    epochs = pd.concat(rows, ignore_index=True)
    epochs.attrs["epoch_s"] = 0.25
    return epochs


def test_calibration_subjects_get_nested_thresholds(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that calibration subjects get the leave-one-subject-out thresholds of nested_thresholds."""
    model = model_input("M", gt, test_subjects=["sub-04"])
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    counts = threshold_counts(gt, model.scored, THRESHOLDS, inventory, epoch_rule="tolerant")
    expected = nested_thresholds(counts[counts["subject"] != "sub-04"])
    got = results.subjects("channel", "f1")
    got = got[got["split"] == "calibration"].reset_index(drop=True)
    assert got["subject"].tolist() == ["sub-01", "sub-02", "sub-03"]
    np.testing.assert_allclose(got["threshold"], expected["threshold"])
    np.testing.assert_allclose(got["f1"], expected["f1"])


def test_test_subjects_use_the_calibration_threshold(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that test subjects are reported at the threshold selected on the calibration subjects."""
    model = model_input("M", gt, test_subjects=["sub-04"])
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    counts = threshold_counts(gt, model.scored, THRESHOLDS, inventory, epoch_rule="tolerant")
    deploy, _ = select_threshold(aggregate(counts[counts["subject"] != "sub-04"], "threshold"))
    test_row = results.subjects("channel", "f1").set_index("subject").loc["sub-04"]
    assert test_row["split"] == "test" and not test_row["nested"]
    assert test_row["threshold"] == deploy == results.deployment_threshold("M")
    own = aggregate(counts[(counts["subject"] == "sub-04") & (counts["threshold"] == deploy)]).iloc[0]
    assert test_row["f1"] == pytest.approx(own["f1"])
    assert results.operating_point("M")["n_calibration_subjects"] == 3


def test_sensitivity_rule_respects_the_limit(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that the sensitivity rule respects its FP limit on the calibration curve."""
    model = model_input("M", gt)
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    curve = results.curve("M", "channel", calibration=True)
    point = select_operating_point(curve, "sensitivity", "fp_per_rec_min", 30.0)
    row = results.operating_point("M", "channel", "sens_fp")
    assert row["threshold"] == point["threshold"] and row["feasible"] == point["feasible"]
    if row["feasible"]:
        assert row["calibration_fp_per_rec_min"] < 30.0
    assert row["threshold"] <= results.deployment_threshold("M", "channel", "f1")


def test_precision_rule_respects_the_lower_bound(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that the precision rule respects its sensitivity lower bound."""
    results = evaluate_models(gt, [model_input("M", gt)], inventory, CONFIG, verbose=False)
    curve = results.curve("M", "channel", calibration=True)
    point = select_operating_point(curve, "ppv", "sensitivity", 0.4, "lower")
    row = results.operating_point("M", "channel", "ppv_sens40")
    assert row["bound"] == "lower" and row["threshold"] == point["threshold"]
    if row["feasible"]:
        assert row["calibration_sensitivity"] >= 0.4
    assert operating_points(results, "M")["channel_ppv_sens40"]["bound"] == "lower"


def test_default_views_carry_three_rules() -> None:
    """Checks that every default view carries f1, ppv_sens40 and a sensitivity rule with an upper bound."""
    for view in DEFAULT_VIEWS:
        assert [rule.name for rule in view.rules][:2] == ["f1", "ppv_sens40"]
        assert view.rules[2].metric == "sensitivity" and view.rules[2].bound == "upper"
    channel_rule = DEFAULT_VIEWS[0].rules[2]
    assert (channel_rule.name, channel_rule.constraint, channel_rule.limit) == ("sens_fpch7", "fp_per_min", 7.0)


def test_onset_view_counts(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that the onset view counts equal threshold_counts of the collapsed reference and onset scores.
    """
    model = model_input("M", gt)
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    for k, view in ((1, "onset_k1"), (2, "onset_k2")):
        counts = results.counts[("M", view)]
        assert set(counts["channel"]) == {"ANY"}
        expected = threshold_counts(collapse_reference(gt), onset_scores(model.scored, 0.1, k), THRESHOLDS, onset_inventory(inventory), epoch_rule="tolerant")
        pd.testing.assert_frame_equal(counts.reset_index(drop=True), expected.reset_index(drop=True))
        curve = results.curve("M", view)
        np.testing.assert_allclose(curve["fp_per_min"], curve["fp_per_rec_min"])
    assert results.counts[("M", "onset_k1")]["n_ref"].sum() == len(THRESHOLDS) * len(SUBJECTS) * 6


def test_onset_view_with_burst_merging_uses_per_threshold_collapse(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that runs with burst merging collapse the events at every threshold."""
    model = model_input("M", gt)
    model.merge_s = 0.12
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    t = THRESHOLDS[4]
    counts = results.counts[("M", "onset_k2")]
    kept = collapse_predictions(threshold_scored_events(model.scored, t, 0.12), 0.1, 2)
    assert counts.loc[counts["threshold"] == t, "n_pred"].sum() == len(kept)


def test_events_at_global(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks the events at the global thresholds of the channel and onset views."""
    model = model_input("M", gt)
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    t = results.deployment_threshold("M")
    assert len(results.events_at_global("M")) == int((model.scored["prob"] >= t).sum())
    t2 = results.deployment_threshold("M", "onset_k2", "f1")
    onsets = results.events_at_global("M", "onset_k2", "f1")
    assert (onsets["n_channels"] >= 2).all()
    assert len(onsets) == len(collapse_predictions(model.scored[model.scored["prob"] >= t2], 0.1, 2))


def test_oracle_is_the_pooled_optimum(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that the oracle is the pooled optimum and its optimism is non-negative."""
    results = evaluate_models(gt, [model_input("M", gt)], inventory, CONFIG, verbose=False)
    row = results.oracle.set_index(["view", "rule"]).loc[("channel", "f1")]
    assert row["oracle_f1"] == pytest.approx(results.curve("M")["f1"].max())
    assert row["optimism"] == pytest.approx(row["oracle_f1"] - results.operating_point("M")["nested_f1"])
    assert row["optimism"] >= -1e-12


def test_counts_are_cached(gt: pd.DataFrame, inventory: pd.DataFrame, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that cached counts are reused and invalidated when the scores change."""
    model = model_input("M", gt)
    first = evaluate_models(gt, [model], inventory, CONFIG, cache_dir=tmp_path, verbose=False)
    for view in CONFIG.views:
        assert (tmp_path / f"M__{view.name}_counts.parquet").exists()

    def fail(*args, **kwargs):
        """Raises when threshold_counts is called despite a valid cache.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("threshold_counts recomputed despite a valid cache")

    monkeypatch.setattr(evaluate, "threshold_counts", fail)
    second = evaluate_models(gt, [model], inventory, CONFIG, cache_dir=tmp_path, verbose=False)
    pd.testing.assert_frame_equal(first.per_subject, second.per_subject)
    changed = ModelInput("M", model.scored.assign(prob=model.scored["prob"] * 0.99), THRESHOLDS)
    with pytest.raises(AssertionError, match="recomputed"):
        evaluate_models(gt, [changed], inventory, CONFIG, cache_dir=tmp_path, verbose=False)


def test_epoch_areas_for_every_view(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks the epoch areas of every view and epoch rule, pooled and per subject."""
    model = model_input("M", gt)
    model.epoch_scores = epoch_scores_for("M")
    results = evaluate_models(gt, [model], inventory, CONFIG, verbose=False)
    areas = results.epoch_areas.set_index(["view", "epoch_rule"])
    assert len(areas) == 2 * len(CONFIG.views)
    assert areas.loc[("channel", "strict"), "epoch_ap"] == pytest.approx(1.0)
    assert areas.loc[("onset_k1", "strict"), "epoch_roc_auc"] == pytest.approx(1.0)
    assert len(results.epoch_per_subject) == 2 * len(CONFIG.views) * len(SUBJECTS)
    assert not results.epoch_curve("M", "onset_k2").empty


def test_save_and_operating_points(gt: pd.DataFrame, inventory: pd.DataFrame, tmp_path) -> None:
    """Checks the saved tables and the operating points of every view and rule."""
    results = evaluate_models(gt, [model_input("M", gt, test_subjects=["sub-04"])], inventory, CONFIG, verbose=False)
    written = results.save(tmp_path)
    names = {p.name for p in written}
    assert {"operating.csv", "per_subject.csv", "macro.csv", "paired.csv", "oracle.csv", "areas.csv", "config.json", "counts_M__onset_k2.parquet"} <= names
    assert all(p.exists() for p in written)
    points = operating_points(results, "M")
    assert set(points) == {"channel_f1", "channel_sens_fp", "channel_ppv_sens40", "onset_k1_f1", "onset_k1_sens_fp10", "onset_k2_f1"}
    assert points["onset_k2_f1"]["min_channels"] == 2 and points["onset_k2_f1"]["level"] == "onset"
    assert "min_channels" not in points["channel_f1"]
    assert points["channel_f1"]["threshold"] == results.deployment_threshold("M")


def test_too_few_calibration_subjects(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that fewer than two calibration subjects raise ValueError."""
    with pytest.raises(ValueError, match="calibration subjects"):
        evaluate_models(gt, [model_input("M", gt, test_subjects=SUBJECTS[1:])], inventory, CONFIG, verbose=False)


def test_holm_adjust() -> None:
    """Checks Holm-adjusted p-values, with NaN entries left out."""
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    adjusted = holm_adjust([np.nan, 0.5, 0.2])
    assert np.isnan(adjusted[0]) and adjusted[1:].tolist() == pytest.approx([0.5, 0.4])


def test_default_threshold_grids() -> None:
    """Checks the default threshold grids of CNN, LGBM and Envelope runs."""
    assert probability_thresholds(0.01).size == 122
    assert set(np.arange(2028, 2049) / 2048.0) <= set(PROBABILITY_GRID)
    assert (np.diff(LGBM_GRID) > 0).all() and LGBM_GRID[0] == pytest.approx(0.05) and LGBM_GRID[-1] == pytest.approx(0.9999)
    assert default_thresholds("probability", 0.05, "LGBMDetector")[0] == pytest.approx(0.05)
    assert default_thresholds("probability", 0.01, "CNNResNetDetector").size == 122
    envelope = default_thresholds("envelope_ratio", 2.0)
    assert envelope[0] == pytest.approx(2.0) and envelope[-1] == pytest.approx(50.0)
    assert (np.diff(envelope) > 0).all()
    with pytest.raises(ValueError, match="No default threshold grid"):
        default_thresholds("other", 0.0)


ONSET_CONFIG = EvalConfig(n_boot=50, views=(View("onset_k1", "onset", 1, rules=(F1_RULE,)),))


def test_exclusions_drop_candidates_and_references(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that exclusion intervals drop candidates, references and epochs inside them."""
    from ieddet.evaluation.evaluate import apply_exclusions, drop_excluded_epochs, exclusion_tuples
    exclusions = exclusion_tuples(pd.DataFrame({"recording": ["sub-01_task-x"], "start": [14.9], "end": [40.0]}))
    model = model_input("M", gt)
    model.epoch_scores = epoch_scores_for("M")
    kept = apply_exclusions(model.scored, exclusions, 0.25)
    inside = (model.scored["recording"] == "sub-01_task-x") & (model.scored["onset"] > 15.15) & (model.scored["onset"] <= 40.0)
    assert len(kept) == int((~inside).sum()) and inside.any()
    results = evaluate_models(gt, [model], inventory, replace_config(ONSET_CONFIG, exclusions), verbose=False)
    ref = apply_exclusions(gt, exclusions, 0.25)
    expected = threshold_counts(collapse_reference(ref), onset_scores(kept, 0.1, 1), THRESHOLDS, onset_inventory(inventory), epoch_rule="tolerant")
    pd.testing.assert_frame_equal(results.counts[("M", "onset_k1")].reset_index(drop=True), expected.reset_index(drop=True))
    # The reference mark at 15 s (the start mark) is kept, the marks at 25 and 35 s are excluded
    sub01 = ref[ref["recording"] == "sub-01_task-x"]["onset"].unique()
    assert 15.0 in sub01 and 25.0 not in sub01 and 35.0 not in sub01
    table = pd.DataFrame({"recording": ["sub-01_task-x"] * 3, "epoch": [60, 61, 161], "score": 0.5})
    assert drop_excluded_epochs(table, exclusions, 0.25, 0.25)["epoch"].tolist() == [60, 161]
    assert results.config.to_dict()["exclusions"] == [["sub-01_task-x", 14.9, 40.0]]


def test_exclusions_and_channel_agnostic_references_need_onset_views(gt: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Checks that exclusions and channel-agnostic references are refused with channel views."""
    model = model_input("M", gt)
    with pytest.raises(ValueError, match="channel views"):
        evaluate_models(gt, [model], inventory, replace_config(CONFIG, (("sub-01_task-x", 1.0, 2.0),)), verbose=False)
    # A reference whose marks carry no channel: every distinct onset on the pseudo-channel ANY
    onsets = collapse_reference(gt)
    ref = pd.DataFrame({
        "rater": "GT", "recording": onsets["recording"], "subject": onsets["subject"], "channel": onsets["channel"],
        "onset": onsets["onset"], "duration": 0.05, "prob": np.nan, "is_IED": True, "is_HFO": False,
    })[EVENT_COLUMNS]
    assert set(ref["channel"]) == {"ANY"}
    with pytest.raises(ValueError, match="without channel"):
        evaluate_models(ref, [model], inventory, CONFIG, verbose=False)
    onset_only = evaluate_models(ref, [model], inventory, ONSET_CONFIG, verbose=False)
    full = evaluate_models(gt, [model], inventory, ONSET_CONFIG, verbose=False)
    pd.testing.assert_frame_equal(onset_only.counts[("M", "onset_k1")], full.counts[("M", "onset_k1")])


def replace_config(config: EvalConfig, exclusions: tuple) -> EvalConfig:
    """Returns a copy of a configuration with other exclusion intervals.

    Args:
        config: Evaluation settings.
        exclusions: Exclusion intervals (recording, start, end).

    Returns:
        The modified settings.
    """
    from dataclasses import replace
    return replace(config, exclusions=exclusions)
