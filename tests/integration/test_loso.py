"""End-to-end checks of the Leave-One-Subject-Out pipeline.

Fold logic, skipping and manifests are tested with the untrained Envelope detector; one real
LGBM fold checks training, checkpoint reuse and scored outputs. The inner-fold scheme (training
subjects of the fold file, reference outputs of the inner subjects, deployment model) is tested
in the same way, with the detection-rate transforms fitted on its reference outputs.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from ieddet.calibration import final_reference_transform, inner_fold_transforms, write_rate_run
from ieddet.ensemble.transform import common_floor, fit_reference_transform
from ieddet.utils.bids import recording_inventory
from ieddet.utils.io import load_scores_file
from ieddet.detectors.base import BaseIEDDetector, RunParametersMismatchError
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.pipelines.loso_run import (
    FINAL_DIR, FOLD_MARKER, LOSO_MANIFEST, REFERENCE_DIR, InnerFolds, final_run, inner_folds_from_dict, list_subjects,
    loso_run,
)
from ieddet.utils.io import load_scored_events, scored_events_to_parquet

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow


class RecordingTrainCalls:
    """Fold training function that records the subjects of every call.

    Attributes:
        calls: (fold folder name, training subjects) of every call.
    """

    def __init__(self) -> None:
        """Initializes an empty call record."""
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, detector: BaseIEDDetector, train_root: Path, train_subjects: list[str]) -> None:
        """Records one fold training call.

        Args:
            detector: Detector of the fold.
            train_root: Training dataset.
            train_subjects: Training subjects of the fold.
        """
        self.calls.append((Path(detector.checkpoint_dir).name, list(train_subjects)))


def test_list_subjects(bids_subset: Path) -> None:
    """Checks that list_subjects returns the subjects of the subset."""
    assert list_subjects(bids_subset) == ["sub-01", "sub-05", "sub-17"]


def test_folds_exclude_held_out_and_share_outputs(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that folds train without their held-out subject and share one output tree and manifest."""
    train_fn = RecordingTrainCalls()
    folds = loso_run(
        EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path / "out", tmp_path / "ckpt", train_fn=train_fn
    )

    subjects = ["sub-01", "sub-05", "sub-17"]
    assert [f["held_out"] for f in folds] == subjects
    assert all(f["status"] == "processed" and f["trained"] for f in folds)
    for held_out, train_subjects in train_fn.calls:
        assert held_out not in train_subjects
        assert sorted(train_subjects + [held_out]) == subjects

    detector = EnvelopeDetector(model_name="Env_loso")
    for recording in subset_recordings:
        assert detector.get_output_paths(recording, tmp_path / "out").all_exist()

    detections_root = tmp_path / "out" / "detections" / "Env_loso"
    manifest = json.loads((detections_root / LOSO_MANIFEST).read_text())
    assert manifest["cv_scheme"] == "loso"
    assert sorted(manifest["folds"]) == subjects
    params = json.loads((detections_root / "params.json").read_text())
    assert params["cv_scheme"] == "loso"
    assert params["checkpoint_dir"] == (tmp_path / "ckpt" / "Env_loso").as_posix()
    assert all((tmp_path / "ckpt" / "Env_loso" / s / FOLD_MARKER).exists() for s in subjects)


def test_rerun_skips_and_reuses_trained_folds(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that reruns skip complete folds, reuse trained ones, and retrain on request."""
    args = (EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path / "out", tmp_path / "ckpt")
    loso_run(*args, train_fn=RecordingTrainCalls())

    train_fn = RecordingTrainCalls()
    rerun = loso_run(*args, train_fn=train_fn)
    assert all(f["status"] == "skipped" for f in rerun)
    assert not train_fn.calls

    forced = loso_run(*args, train_fn=train_fn, overwrite=True)
    assert all(f["status"] == "processed" and not f["trained"] for f in forced)
    assert not train_fn.calls

    loso_run(*args, train_fn=train_fn, overwrite=True, retrain=True)
    assert len(train_fn.calls) == 3


def test_folds_share_one_parameter_set(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that every fold has its own checkpoint folder and the run parameters match the stored ones."""
    train_fn = RecordingTrainCalls()
    folds = loso_run(EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path / "out", tmp_path / "ckpt", train_fn=train_fn)
    assert all(f["status"] == "processed" for f in folds)
    assert len({f["checkpoint_dir"] for f in folds}) == len(folds)
    detections_root = tmp_path / "out" / "detections" / "Env_loso"
    assert EnvelopeDetector(model_name="Env_loso").run_params_differences(detections_root) == {}


def test_rerun_with_changed_parameters_is_refused_before_training(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that changed parameters are refused before any training unless overwrite is set."""
    args = (bids_subset, tmp_path / "out", tmp_path / "ckpt")
    loso_run(EnvelopeDetector, {"model_name": "Env_loso", "k_val": 3.0}, *args, train_fn=RecordingTrainCalls())

    train_fn = RecordingTrainCalls()
    with pytest.raises(RunParametersMismatchError):
        loso_run(EnvelopeDetector, {"model_name": "Env_loso", "k_val": 5.0}, *args, train_fn=train_fn, retrain=True)
    assert not train_fn.calls

    folds = loso_run(EnvelopeDetector, {"model_name": "Env_loso", "k_val": 5.0}, *args, train_fn=train_fn, overwrite=True)
    assert all(f["status"] == "processed" for f in folds)


def test_subject_filter_and_validation(bids_subset: Path, tmp_path: Path) -> None:
    """Checks the subject filter and the validation of subjects and parameters."""
    folds = loso_run(
        EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path, tmp_path / "ckpt",
        subjects=["05"], train_fn=RecordingTrainCalls()
    )
    assert [f["held_out"] for f in folds] == ["sub-05"]

    with pytest.raises(ValueError):
        loso_run(EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path, tmp_path, subjects=["99"])
    with pytest.raises(ValueError):
        loso_run(EnvelopeDetector, {"model_name": "Env_loso", "checkpoint_dir": tmp_path}, bids_subset, tmp_path, tmp_path)
    with pytest.raises(ValueError):
        loso_run(EnvelopeDetector, {}, bids_subset, tmp_path, tmp_path)


def test_training_failure_marks_fold_failed(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that a training failure marks the fold failed without marker or manifest."""
    def failing_train(detector: BaseIEDDetector, train_root: Path, train_subjects: list[str]) -> None:
        """Raises a training error.

        Args:
            detector: Detector of the fold.
            train_root: Training dataset.
            train_subjects: Training subjects of the fold.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("training failed")

    folds = loso_run(
        EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path, tmp_path / "ckpt",
        subjects=["01"], train_fn=failing_train
    )
    assert folds[0]["status"] == "failed"
    assert not (tmp_path / "ckpt" / "Env_loso" / "sub-01" / FOLD_MARKER).exists()
    assert not (tmp_path / "detections" / "Env_loso" / LOSO_MANIFEST).exists()


def test_lgbm_fold_scored(bids_subset: Path, tmp_path: Path) -> None:
    """Checks one LGBM fold: training, booster, scored outputs, params.json and checkpoint reuse."""
    params = {"model_name": "LGBM_loso"}
    folds = loso_run(LGBMDetector, params, bids_subset, tmp_path / "out", tmp_path / "ckpt", subjects=["01"], scored=True)
    assert folds[0]["status"] == "processed" and folds[0]["trained"]
    assert folds[0]["train_subjects"] == ["sub-05", "sub-17"]

    fold_dir = tmp_path / "ckpt" / "LGBM_loso" / "sub-01"
    assert (fold_dir / "best_LGBM_loso.txt").exists()

    detector = LGBMDetector(**params, checkpoint_dir=fold_dir)
    assert detector.model is not None
    recordings = detector.find_recordings(bids_subset, ["01"])
    assert all(detector.get_output_paths(p, tmp_path / "out").all_exist(scored=True) for p in recordings)
    run_params = json.loads((tmp_path / "out" / "detections" / "LGBM_loso" / "params.json").read_text())
    assert run_params["cv_scheme"] == "loso" and run_params["scoring"]["score_name"] == "probability"

    reused = loso_run(
        LGBMDetector, params, bids_subset, tmp_path / "out", tmp_path / "ckpt", subjects=["01"], scored=True, overwrite=True
    )
    assert reused[0]["status"] == "processed" and not reused[0]["trained"]


def test_lgbm_fold_is_reproducible(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that two independent LGBM fold runs give identical scored outputs."""
    params = {"model_name": "LGBM_repro"}
    for run in ("a", "b"):
        loso_run(
            LGBMDetector, params, bids_subset, tmp_path / run / "out", tmp_path / run / "ckpt",
            subjects=["01"], scored=True, retrain=True
        )
    scores = [
        sorted((tmp_path / run / "out" / "detections" / "LGBM_repro").glob("*_scores.parquet")) for run in ("a", "b")
    ]
    assert scores[0] and len(scores[0]) == len(scores[1])
    for path_a, path_b in zip(*scores):
        pd.testing.assert_frame_equal(pd.read_parquet(path_a), pd.read_parquet(path_b))


def _inner_folds() -> InnerFolds:
    """Builds the inner folds of the subset: one training and one inner calibration subject per fold.

    Returns:
        The validated folds (scheme loso3_inner1), with deployment split sub-01, sub-05 / sub-17.
    """
    return inner_folds_from_dict({
        "folds": [
            {"train": ["sub-05"], "val": ["sub-17"], "test": ["sub-01"]},
            {"train": ["sub-17"], "val": ["sub-01"], "test": ["sub-05"]},
            {"train": ["sub-01"], "val": ["sub-05"], "test": ["sub-17"]},
        ],
        "final": {"train": ["sub-01", "sub-05"], "val": ["sub-17"]},
    })


def _scored_subjects(detections_root: Path) -> list[str]:
    """Lists the subjects with a detections JSON in a detections folder.

    Args:
        detections_root: Detections folder of a model.

    Returns:
        Sorted subject labels.
    """
    return sorted({p.name.split("_")[0] for p in detections_root.glob("*_detections.json")})


def test_inner_folds_train_and_reference(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that inner folds train on their training subjects only and score their inner subjects into the reference."""
    inner = _inner_folds()
    train_fn = RecordingTrainCalls()
    folds = loso_run(
        EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path / "out", tmp_path / "ckpt",
        train_fn=train_fn, inner_folds=inner
    )
    assert all(f["status"] == "processed" and f["trained"] for f in folds)
    for held_out, train_subjects in train_fn.calls:
        assert train_subjects == inner.folds[held_out]["train"]
        assert not set(train_subjects) & (set(inner.folds[held_out]["val"]) | {held_out})

    detections_root = tmp_path / "out" / "detections" / "Env_loso"
    assert _scored_subjects(detections_root) == ["sub-01", "sub-05", "sub-17"]
    for held_out, split in inner.folds.items():
        fold_dir = tmp_path / "ckpt" / "Env_loso" / held_out
        assert _scored_subjects(fold_dir / REFERENCE_DIR / "detections" / "Env_loso") == split["val"]
        assert json.loads((fold_dir / FOLD_MARKER).read_text())["inner_val"] == split["val"]

    manifest = json.loads((detections_root / LOSO_MANIFEST).read_text())
    assert manifest["cv_scheme"] == "loso3_inner1"
    assert manifest["folds"]["sub-01"]["inner_val"] == ["sub-17"] and manifest["folds"]["sub-01"]["fold"] == 1
    params = json.loads((detections_root / "params.json").read_text())
    assert params["cv_scheme"] == "loso3_inner1"
    assert params["loso_folds"] == inner.fold_params()


def test_incomplete_reference_reprocesses_the_fold(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that a fold whose reference outputs are incomplete is processed again, the others skipped."""
    args = (EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path / "out", tmp_path / "ckpt")
    loso_run(*args, train_fn=RecordingTrainCalls(), inner_folds=_inner_folds())
    reference = tmp_path / "ckpt" / "Env_loso" / "sub-01" / REFERENCE_DIR / "detections" / "Env_loso"
    next(reference.glob("*_detections.json")).unlink()

    rerun = loso_run(*args, train_fn=RecordingTrainCalls(), inner_folds=_inner_folds())
    assert {f["held_out"]: f["status"] for f in rerun} == {"sub-01": "processed", "sub-05": "skipped", "sub-17": "skipped"}
    assert _scored_subjects(reference) == ["sub-17"]


def test_held_out_subject_without_fold_is_refused_before_training(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that a held-out subject missing from the inner folds stops the run before any training."""
    inner = _inner_folds()
    partial = InnerFolds(folds={k: v for k, v in inner.folds.items() if k != "sub-17"}, final=inner.final)
    train_fn = RecordingTrainCalls()
    with pytest.raises(ValueError, match="without a fold"):
        loso_run(EnvelopeDetector, {"model_name": "Env_loso"}, bids_subset, tmp_path, tmp_path / "ckpt",
                 train_fn=train_fn, inner_folds=partial)
    assert not train_fn.calls


def test_lgbm_inner_fold_and_deployment_model(bids_subset: Path, tmp_path: Path) -> None:
    """Checks one LGBM inner fold and the deployment model: boosters, scored reference outputs and reuse."""
    params = {"model_name": "LGBM_inner"}
    inner = _inner_folds()
    folds = loso_run(LGBMDetector, params, bids_subset, tmp_path / "out", tmp_path / "ckpt", subjects=["01"],
                     scored=True, inner_folds=inner)
    assert folds[0]["status"] == "processed" and folds[0]["train_subjects"] == ["sub-05"]
    fold_dir = tmp_path / "ckpt" / "LGBM_inner" / "sub-01"
    assert (fold_dir / "best_LGBM_inner.txt").exists()
    detector = LGBMDetector(**params, checkpoint_dir=fold_dir)
    for path in detector.find_recordings(bids_subset, ["17"]):
        assert detector.get_output_paths(path, fold_dir / REFERENCE_DIR).all_exist(scored=True)

    record = final_run(LGBMDetector, params, bids_subset, tmp_path / "ckpt", inner.final, scored=True)
    assert record["status"] == "processed" and record["trained"]
    final_dir = tmp_path / "ckpt" / "LGBM_inner" / FINAL_DIR
    assert (final_dir / "best_LGBM_inner.txt").exists()
    marker = json.loads((final_dir / FOLD_MARKER).read_text())
    assert (marker["mode"], marker["train_subjects"], marker["val_subjects"]) == ("inner_val", ["sub-01", "sub-05"], ["sub-17"])
    assert _scored_subjects(final_dir / REFERENCE_DIR / "detections" / "LGBM_inner") == ["sub-17"]

    again = final_run(LGBMDetector, params, bids_subset, tmp_path / "ckpt", inner.final, scored=True)
    assert again["status"] == "skipped" and not again["trained"]


def test_inner_fold_calibration_uses_the_reference_of_each_fold(bids_subset: Path, tmp_path: Path) -> None:
    """Checks the rate transforms of an inner-fold run: each fitted on its fold's reference, never on the held-out subject."""
    inner = _inner_folds()
    args = (EnvelopeDetector, {"model_name": "Env_inner"})
    loso_run(*args, bids_subset, tmp_path / "out", tmp_path / "ckpt", train_fn=RecordingTrainCalls(), scored=True, inner_folds=inner)
    final_run(*args, bids_subset, tmp_path / "ckpt", inner.final, train_fn=RecordingTrainCalls(), scored=True)
    inventory = recording_inventory(bids_subset)
    model_dir = tmp_path / "out" / "detections" / "Env_inner"
    floor = float(json.loads((model_dir / "params.json").read_text())["scoring"]["score_floor"])

    transforms = inner_fold_transforms(model_dir, inventory)
    assert sorted(transforms) == ["sub-01", "sub-05", "sub-17"]
    for held_out, split in inner.folds.items():
        # The transform of a fold equals the one fitted on the candidates of its inner subject only
        reference = tmp_path / "ckpt" / "Env_inner" / held_out / REFERENCE_DIR / "detections" / "Env_inner"
        events = pd.concat([load_scores_file(p, "Env_inner") for p in sorted(reference.glob("*_scores.parquet"))])
        expected = fit_reference_transform(events, inventory, split["val"], floor)
        assert transforms[held_out].scores.tolist() == expected.scores.tolist()
        assert transforms[held_out].channel_minutes == pytest.approx(expected.channel_minutes)

    # A sentinel candidate of the held-out subject in the evaluated outputs leaves every transform unchanged
    held_out_file = next(model_dir.glob("sub-01_*_scores.parquet"))
    scored = load_scored_events(held_out_file)
    scored_events_to_parquet(pd.concat([scored, scored.iloc[:1].assign(prob=1e6)], ignore_index=True), held_out_file)
    again = inner_fold_transforms(model_dir, inventory)
    assert all(again[s].scores.tolist() == transforms[s].scores.tolist() for s in transforms)

    deployment = final_reference_transform(model_dir, inventory)
    reference = tmp_path / "ckpt" / "Env_inner" / FINAL_DIR / REFERENCE_DIR / "detections" / "Env_inner"
    events = pd.concat([load_scores_file(p, "Env_inner") for p in sorted(reference.glob("*_scores.parquet"))])
    assert deployment.scores.tolist() == fit_reference_transform(events, inventory, ["sub-17"], floor).scores.tolist()

    # The calibrated copy maps every subject through the transform of its fold model
    write_rate_run(tmp_path / "out", "Env_inner", "Env_inner_z", transforms, common_floor(transforms), threshold=0.0)
    params = json.loads((tmp_path / "out" / "detections" / "Env_inner_z" / "params.json").read_text())
    assert params["cv_scheme"] == "loso3_inner1" and sorted(params["calibration"]["transforms"]) == sorted(transforms)

    # An incomplete reference and a run without inner folds are refused
    next(reference.glob("*_scores.parquet")).unlink()
    with pytest.raises(FileNotFoundError, match="sub-17"):
        final_reference_transform(model_dir, inventory)
    loso_run(*args[:1], {"model_name": "Env_plain"}, bids_subset, tmp_path / "out", tmp_path / "ckpt", train_fn=RecordingTrainCalls(),
             scored=True)
    with pytest.raises(ValueError, match="loso_folds"):
        inner_fold_transforms(tmp_path / "out" / "detections" / "Env_plain", inventory)
