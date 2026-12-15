"""Tests of the label-free calibration of scored runs on the detection-rate scale (ieddet.ensemble.transform, ieddet.calibration).

Covers the reference transform of one model, the common floor, the mapping of scores and its inverse at a threshold,
the standard error, the detection-rate copy of a scored run and its evaluation through the threshold grid of the detection-rate scale, and the
checks of the reference outputs of a pipeline run with inner folds (the transforms of such a run are tested end to end
in tests/integration/test_loso.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ieddet.calibration import reference_candidates, run_checkpoint_root, write_rate_run
from ieddet.ensemble.transform import (
    RATE_SCORE_NAME, RateTransform, ceiling_z, common_floor, fit_reference_transform, rate_grid_floor, rate_thresholds,
    score_threshold, transform_from_record, transform_summary, z_standard_error,
)
from ieddet.evaluation.evaluate import EvalConfig, load_model_input
from ieddet.utils.io import load_scores_file
from ieddet.utils.io import epoch_scores_to_npz, events_to_tsv, load_epoch_scores_npz, scored_events_to_parquet, write_json_atomic
from ieddet.utils.postprocess import EVENT_TIME_RULE
from ieddet.utils.schemas import EventFrame
from ieddet.utils.scores import EpochScores

SUBJECTS = ["sub-01", "sub-02", "sub-03"]


@pytest.fixture
def inventory() -> pd.DataFrame:
    """Returns an inventory of three subjects with one 60 s recording of two channels each (2 channel-minutes each)."""
    return pd.DataFrame([
        {"recording": f"{s}_task-x", "subject": s, "duration_s": 60.0, "channels": ["a", "b"], "n_channels": 2}
        for s in SUBJECTS
    ])


def candidates(rows: list[tuple[str, float]]) -> pd.DataFrame:
    """Builds candidate events from (subject, prob) pairs.

    Args:
        rows: (subject, prob) pairs.

    Returns:
        A table with the columns subject and prob.
    """
    return pd.DataFrame(rows, columns=["subject", "prob"])


def test_reference_transform_uses_only_its_subjects(inventory: pd.DataFrame) -> None:
    """Checks that the reference transform counts the candidates and channel-minutes of its reference subjects only."""
    rows = [("sub-01", 0.2), ("sub-01", 0.6), ("sub-02", 0.4), ("sub-03", 0.9)]
    transform = fit_reference_transform(candidates(rows), inventory, ["sub-01", "sub-02"], floor=0.1)
    assert transform.scores.tolist() == [0.2, 0.4, 0.6] and transform.channel_minutes == pytest.approx(4.0)
    # A sentinel score on a subject outside the reference leaves the transform unchanged
    sentinel = fit_reference_transform(candidates(rows + [("sub-03", 0.99)]), inventory, ["sub-01", "sub-02"], floor=0.1)
    assert sentinel.scores.tolist() == transform.scores.tolist() and sentinel.channel_minutes == transform.channel_minutes
    with pytest.raises(ValueError):
        fit_reference_transform(candidates(rows), inventory, [], floor=0.1)
    with pytest.raises(ValueError, match="sub-09"):
        fit_reference_transform(candidates(rows), inventory, ["sub-09"], floor=0.1)


def test_common_floor_ceiling_and_summary() -> None:
    """Checks the common floor of several transforms, the ceiling and the summary of a transform."""
    sparse = RateTransform(scores=np.array([0.5, 0.7]), channel_minutes=10.0, floor=0.1)
    dense = RateTransform(scores=np.linspace(0.1, 0.9, 50), channel_minutes=10.0, floor=0.1)
    assert sparse.floor_z == pytest.approx(-np.log10(0.2)) and dense.floor_z == pytest.approx(-np.log10(5.0))
    assert common_floor({"a": sparse, "b": dense}) == pytest.approx(sparse.floor_z)
    assert ceiling_z(sparse) == pytest.approx(1.0)
    summary = transform_summary(dense)
    assert summary["n_scores"] == 50 and summary["ceiling_z"] == pytest.approx(1.0)
    rebuilt = transform_from_record(dense.scores, summary)
    assert rebuilt.scores.tolist() == dense.scores.tolist() and rebuilt.floor_z == dense.floor_z
    legacy = {k: v for k, v in summary.items() if k != "n_scores"} | {"n_candidates": 50}
    assert transform_from_record(dense.scores, legacy).scores.size == 50
    with pytest.raises(ValueError, match="does not match"):
        transform_from_record(dense.scores[1:], summary)
    with pytest.raises(ValueError, match="channel-minutes"):
        RateTransform.fit([0.5], 0.0, 0.1)
    with pytest.raises(ValueError):
        common_floor({})


def test_mapping_is_monotone_clipped_and_keeps_nan() -> None:
    """Checks that the mapping preserves the order of the scores, clips at the common floor and keeps NaN."""
    transform = RateTransform(scores=np.linspace(0.1, 0.9, 9), channel_minutes=3.0, floor=0.1)
    values = np.array([0.05, 0.1, 0.35, 0.5, 0.95, np.nan])
    # The floor maps to -log10(9 / 3), below the common floor -0.4
    z = transform.calibrated(values, z0=-0.4)
    assert np.isnan(z[-1]) and np.all(np.diff(z[:-1]) >= 0)
    assert z[0] == z[1] == pytest.approx(-0.4)
    np.testing.assert_allclose(z[2:5], -np.log10(np.array([6, 5, 1]) / 3.0))
    # Standard error of a Poisson count: 1 / (ln 10 sqrt(n)), n floored at one
    np.testing.assert_allclose(z_standard_error(transform, np.array([0.1, 0.95])), 1.0 / (np.log(10.0) * np.sqrt([9.0, 1.0])))


def test_score_threshold_keeps_the_candidates_of_the_calibrated_threshold() -> None:
    """Checks that thresholding the scores at score_threshold keeps exactly the scores whose calibrated score reaches z."""
    rng = np.random.default_rng(0)
    reference = np.round(rng.uniform(0.05, 1.0, 400), 3)
    transform = RateTransform(scores=np.sort(reference), channel_minutes=20.0, floor=0.05)
    z0 = -1.2
    # Candidates of the model, at or above its score floor as stored by every run
    values = np.concatenate([np.round(rng.uniform(0.05, 1.0, 2000), 3), reference, np.nextafter(reference, np.inf), [0.05, 1.0]])
    calibrated = transform.calibrated(values, z0)
    for z in np.round(np.arange(-1.5, ceiling_z(transform) + 0.01, 0.02), 2):
        threshold = score_threshold(transform, z, z0)
        assert np.array_equal(values >= threshold, calibrated >= z), z
    # At or below the common floor every score reaches z, and the threshold is the floor
    assert score_threshold(transform, z0, z0) == score_threshold(transform, -3.0, z0) == 0.05
    # The ceiling maps just above the top reference score; above it no score reaches z
    assert score_threshold(transform, ceiling_z(transform), z0) == np.nextafter(reference.max(), np.inf)
    with pytest.raises(ValueError, match="ceiling"):
        score_threshold(transform, ceiling_z(transform) + 0.01, z0)

def test_rate_grid() -> None:
    """Checks the threshold grid of the detection-rate scale."""
    grid = rate_thresholds(np.array([-1.31, -0.5, 0.42]))
    assert grid[0] == pytest.approx(rate_grid_floor(-1.31)) and grid[0] <= -1.31
    assert grid[-1] <= 0.42 < grid[-1] + 0.02
    np.testing.assert_allclose(np.diff(grid), 0.02, atol=1e-6)
    assert rate_thresholds(np.array([0.3])).size == 2


def write_source_run(root: Path, subjects: list[str]) -> None:
    """Writes a small scored run 'SRC' in the pipeline format: two candidates and one epoch row per channel.

    Args:
        root: Output root receiving derivatives/ and detections/.
        subjects: Subjects with one recording each.
    """
    detections = root / "detections" / "SRC"
    detections.mkdir(parents=True)
    scoring = {"score_name": "probability", "score_kind": "window", "threshold": 0.5, "score_floor": 0.1, "event_merge_s": None,
               "nms_min_distance_s": 0.25, "peak_search_s": 0.1, "event_time_rule": EVENT_TIME_RULE, "epoch_s": 0.25}
    write_json_atomic(detections / "params.json", {"detector": "CNNResNetDetector", "model_name": "SRC", "prob_threshold": 0.5,
                                                   "score_floor": 0.1, "scoring": scoring, "cv_scheme": "loso3_inner1"})
    for i, subject in enumerate(subjects):
        stem = f"{subject}_task-x"
        scored = pd.DataFrame({"onset": [1.0, 2.0, 3.0, 4.0], "duration": 0.5, "channel": ["a", "a", "b", "b"],
                               "is_IED": True, "is_HFO": False, "prob": [0.15, 0.55 + 0.1 * i, 0.3, 0.95]})
        scored_events_to_parquet(scored, detections / f"{stem}_scores.parquet")
        score = np.array([[0.15, np.nan, 0.55], [0.3, 0.95, 0.05]], dtype=np.float32)
        epoch_scores_to_npz(EpochScores(channels=["a", "b"], epoch_s=0.25, duration_s=0.75, score=score,
                                        peak_time=np.zeros((2, 3)), score_name="probability"), detections / f"{stem}_epochs.npz")
        write_json_atomic(detections / f"{stem}_provenance.json", {"source": {"file": f"{stem}_ieeg.edf"}, "preprocessing": {"fs": 250}})
        tsv = root / "derivatives" / "SRC" / subject / "ieeg" / f"{stem}_events.tsv"
        tsv.parent.mkdir(parents=True)
        events_to_tsv(EventFrame.build(None), tsv)


def test_rate_run_maps_every_score_and_evaluates(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks the detection-rate copy of a run: same candidates, mapped scores, epochs, outputs, params and grid."""
    write_source_run(tmp_path, SUBJECTS)
    transforms = {s: RateTransform(scores=np.linspace(0.1, 0.9, 9) + 0.01 * i, channel_minutes=2.0 + i, floor=0.1)
                  for i, s in enumerate(SUBJECTS)}
    z0 = common_floor(transforms)
    written = write_rate_run(tmp_path, "SRC", "SRC_z", transforms, z0, threshold=0.0, extra_params={"reference": "test"})
    assert [p.name for p in written] == [f"{s}_task-x_scores.parquet" for s in SUBJECTS]

    target = tmp_path / "detections" / "SRC_z"
    for subject in SUBJECTS:
        stem = f"{subject}_task-x"
        raw = load_scores_file(tmp_path / "detections" / "SRC" / f"{stem}_scores.parquet", "SRC")
        mapped = load_scores_file(target / f"{stem}_scores.parquet", "SRC_z")
        pd.testing.assert_frame_equal(raw[["channel", "onset", "duration"]], mapped[["channel", "onset", "duration"]])
        np.testing.assert_allclose(mapped["prob"], np.maximum(transforms[subject](raw["prob"].to_numpy()), z0))
        epochs = load_epoch_scores_npz(target / f"{stem}_epochs.npz")
        source = load_epoch_scores_npz(tmp_path / "detections" / "SRC" / f"{stem}_epochs.npz")
        assert epochs.score_name == RATE_SCORE_NAME and np.isnan(epochs.score[0, 1])
        np.testing.assert_allclose(epochs.score, np.maximum(transforms[subject](source.score), z0).astype(np.float32))
        detections = json.loads((target / f"{stem}_detections.json").read_text(encoding="utf-8"))
        n_events = sum(len(v) for v in detections.values())
        assert n_events == int((mapped["prob"] >= 0.0).sum())
        tsv = tmp_path / "derivatives" / "SRC_z" / subject / "ieeg" / f"{stem}_events.tsv"
        assert len(pd.read_csv(tsv, sep="\t")) == n_events
        provenance = json.loads((target / f"{stem}_provenance.json").read_text(encoding="utf-8"))
        assert provenance["calibration"]["source_run"] == "SRC" and provenance["source"] == {"file": f"{stem}_ieeg.edf"}

    params = json.loads((target / "params.json").read_text(encoding="utf-8"))
    assert params["model_name"] == "SRC_z" and params["cv_scheme"] == "loso3_inner1" and params["reference"] == "test"
    assert params["scoring"]["score_name"] == RATE_SCORE_NAME and params["scoring"]["score_floor"] == rate_grid_floor(z0)
    assert params["calibration"]["z0"] == pytest.approx(z0) and sorted(params["calibration"]["transforms"]) == SUBJECTS

    model, dropped = load_model_input(target, inventory, EvalConfig())
    assert dropped.empty and len(model.scored) == 12
    assert model.thresholds[0] == pytest.approx(rate_grid_floor(z0)) and model.thresholds[-1] <= model.scored["prob"].max()
    np.testing.assert_allclose(np.diff(model.thresholds), 0.02, atol=1e-6)

    with pytest.raises(FileExistsError):
        write_rate_run(tmp_path, "SRC", "SRC_z", transforms, z0, threshold=0.0)
    write_rate_run(tmp_path, "SRC", "SRC_z", transforms, z0, threshold=0.0, overwrite=True)
    with pytest.raises(ValueError, match="sub-03"):
        write_rate_run(tmp_path, "SRC", "SRC_y", {s: transforms[s] for s in SUBJECTS[:2]}, z0, threshold=0.0)
    with pytest.raises(ValueError, match="below the common floor"):
        write_rate_run(tmp_path, "SRC", "SRC_y", transforms, z0, threshold=z0 - 1.0)


def test_checkpoint_root_and_reference_checks(tmp_path: Path, inventory: pd.DataFrame) -> None:
    """Checks the resolution of the recorded checkpoint root and the refusal of a reference scored to another floor."""
    write_source_run(tmp_path, SUBJECTS)
    model_dir = tmp_path / "detections" / "SRC"
    with pytest.raises(ValueError, match="checkpoint_dir"):
        run_checkpoint_root(model_dir)
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    write_json_atomic(model_dir / "params.json", {**params, "checkpoint_dir": "data/running/x/loso/SRC"})
    assert run_checkpoint_root(model_dir, tmp_path) == tmp_path / "data/running/x/loso/SRC"
    assert run_checkpoint_root(model_dir) == Path.cwd() / "data/running/x/loso/SRC"
    write_json_atomic(model_dir / "params.json", {**params, "checkpoint_dir": (tmp_path / "ckpt").as_posix()})
    assert run_checkpoint_root(model_dir) == tmp_path / "ckpt"

    # The source run of write_source_run serves as the reference tree of sub-01 and sub-02 (it also holds sub-03)
    events = reference_candidates(tmp_path, "SRC", inventory, SUBJECTS, floor=0.1)
    assert sorted(events["subject"].unique()) == SUBJECTS and len(events) == 12
    with pytest.raises(ValueError, match="sub-03"):
        reference_candidates(tmp_path, "SRC", inventory, SUBJECTS[:2], floor=0.1)
    with pytest.raises(ValueError, match="floor"):
        reference_candidates(tmp_path, "SRC", inventory, SUBJECTS, floor=0.05)
