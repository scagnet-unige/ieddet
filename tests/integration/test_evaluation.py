"""End-to-end evaluation on the annotated subset.

Envelope detections are written by the pipeline, loaded back and scored against the subset
annotations; the golden runs are evaluated with every view and rule of evaluate_runs and combined
into an ensemble.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ieddet.evaluation.ensemble import ensemble_input
from ieddet.evaluation.evaluate import EvalConfig, evaluate_models, evaluate_runs, load_model_input
from ieddet.evaluation.loading import load_ground_truth, load_models
from ieddet.utils.bids import validate_raters
from ieddet.utils.bids import recording_inventory
from ieddet.evaluation.matching import match_events
from ieddet.evaluation.metrics import aggregate, count_table, select_operating_point, summarize_counts
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.utils.io import manual_annotations_to_json


@pytest.fixture(scope="module")
def evaluation_inputs(bids_subset: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs Envelope on the subset and loads the annotations, the detections and the inventory.

    Returns:
        The annotation events, the detection events and the recording inventory.
    """
    out = tmp_path_factory.mktemp("eval")
    EnvelopeDetector(model_name="Env_eval").predict_dataset(bids_subset, out)
    gt_dir = out / "gt"
    gt_dir.mkdir()
    for tsv in sorted((bids_subset / "derivatives").glob("sub-*_interpretation.tsv")):
        manual_annotations_to_json(tsv, gt_dir / tsv.name.replace("_interpretation.tsv", ".json"))
    return load_ground_truth(gt_dir), load_models(out / "detections"), recording_inventory(bids_subset)


def test_counts_match_tolerance_matcher(evaluation_inputs) -> None:
    """Checks that count_table agrees with the tolerance matcher channel by channel."""
    gt, pred, inventory = evaluation_inputs
    assert set(gt["recording"]) == set(pred["recording"]) == set(inventory["recording"])
    counts = count_table(gt, pred, inventory)
    expected_tp = expected_fn = 0
    for (rec, ch), g in gt.groupby(["recording", "channel"]):
        p = pred[(pred["recording"] == rec) & (pred["channel"] == ch)]["onset"].to_numpy()
        matched = match_events(g["onset"].to_numpy(), p, 0.25)
        expected_tp += matched.tp
        expected_fn += matched.fn
    assert counts["TP"].sum() == expected_tp and counts["FN"].sum() == expected_fn
    assert counts["FP"].sum() == len(pred) - expected_tp
    assert 0.0 < summarize_counts(counts)["sensitivity"] <= 1.0


@pytest.mark.slow
def test_evaluate_runs_on_scored_outputs(golden_outputs: dict[str, Path], evaluation_inputs, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Checks every view and rule of evaluate_runs against select_operating_point on the pooled curves.

    Also checks the events at the global thresholds, the epoch areas, the paired comparisons and the
    saved tables.
    """
    gt, _, inventory = evaluation_inputs
    out = tmp_path_factory.mktemp("eval_runs")
    names = sorted(golden_outputs)
    detections_root = next(iter(golden_outputs.values())).parent
    results = evaluate_runs(detections_root, gt, inventory, names, EvalConfig(n_boot=200), cache_dir=out / "cache", verbose=False)

    assert results.raters == names
    assert results.dropped.empty
    subjects = sorted(inventory["subject"].unique())
    n_rules = sum(len(view.rules) for view in results.config.views)
    assert len(results.operating) == len(names) * n_rules
    for name in names:
        for view in results.config.views:
            counts = results.counts[(name, view.name)]
            curve = aggregate(counts[counts["subject"].isin(subjects)], "threshold")
            for rule in view.rules:
                rows = results.subjects(view.name, rule.name, [name])
                assert rows["subject"].tolist() == subjects and rows["nested"].all()
                assert np.isin(rows["threshold"], counts["threshold"].unique()).all()
                point = select_operating_point(curve, rule.metric, rule.constraint, rule.limit, rule.bound)
                assert results.deployment_threshold(name, view.name, rule.name) == point["threshold"]
        events = results.events_at_global(name)
        assert validate_raters(events, inventory).empty
        assert (events["prob"] >= results.deployment_threshold(name)).all()
        onsets = results.events_at_global(name, "onset_k2", "f1")
        assert (onsets["channel"] == "ANY").all() and (onsets["n_channels"] >= 2).all()
    assert set(results.epoch_areas["rater"]) == set(names)
    assert set(results.epoch_areas["view"]) == {view.name for view in results.config.views}
    assert results.epoch_areas["epoch_roc_auc"].between(0.0, 1.0).all()
    assert len(results.paired(names, metrics=("f1", "sensitivity"))) == 2
    assert (out / "results" / "operating.csv") in results.save(out / "results")



@pytest.mark.slow
def test_ensemble_of_golden_runs(golden_outputs: dict[str, Path], evaluation_inputs) -> None:
    """Checks that the ensemble of the golden runs is evaluated under every view and rule."""
    gt, _, inventory = evaluation_inputs
    config = EvalConfig(n_boot=200)
    members = [load_model_input(path, inventory, config)[0] for _, path in sorted(golden_outputs.items())]
    ens = ensemble_input("ENS", members, inventory)
    assert validate_raters(ens.scored, inventory).empty
    assert ens.epoch_scores is not None and len(ens.scored) <= sum(len(m.scored) for m in members)

    results = evaluate_models(gt, [ens], inventory, config, verbose=False)
    n_rules = sum(len(view.rules) for view in config.views)
    assert len(results.operating) == n_rules
    assert results.operating["nested_f1"].between(0.0, 1.0).all()
    assert set(results.epoch_areas["view"]) == {view.name for view in config.views}
    onsets = results.events_at_global("ENS", "onset_k2", "f1")
    assert (onsets["n_channels"] >= 2).all()
