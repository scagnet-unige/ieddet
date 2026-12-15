"""Label-free calibration of scored runs on the detection-rate scale.

A scored run whose subjects are scored by different models (the leave-one-subject-out CNN and
LightGBM, one model per held-out subject) carries one score scale per model: the probabilities of
two models need not mean the same thing, so a threshold pooled over their subjects mixes scales.
Each model is given the rate transform of ieddet.ensemble.transform, fitted on the candidate events
and channel-minutes of reference recordings that the model was not trained on
(fit_reference_transform; the inner validation subjects of its fold for the CNN, the inner
calibration subjects of its fold for LightGBM).

write_rate_run writes a copy of a scored run in which every candidate and epoch score of a subject
is mapped through the transform of the model that scored it and clipped at the common floor z0 of
the transforms (RateTransform.calibrated). The copy is a scored run in the pipeline format with
score name RATE_SCORE_NAME, evaluated as any other rater; its threshold grid is uniform in z.

For a run of the pipeline with inner folds (ieddet.pipelines.loso_run with inner_folds, the
LightGBM run LGBM_LOSO), the reference of every fold model is the scored classification of its
inner calibration subjects in <checkpoint root>/<held-out subject>/reference/, and that of the
deployment model the classification of its calibration subjects in <checkpoint root>/final/reference/
(inner_fold_transforms, final_reference_transform). The CNN leave-one-subject-out runs keep their
own layout (ieddet.training.cnn.export).
"""
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ieddet.detectors.base import BIDS_VERSION
from ieddet.ensemble.transform import RATE_SCORE_NAME, RATE_STEP, RateTransform, fit_reference_transform, rate_grid_floor, transform_summary
from ieddet.pipelines.loso_run import FINAL_DIR, FOLD_MARKER, REFERENCE_DIR
from ieddet.utils.bids import parse_entities, recording_key, validate_raters
from ieddet.utils.io import (
    create_epochs_sidecar_json, create_events_sidecar_json, empty_events, epoch_scores_to_npz, events_to_json, events_to_tsv,
    load_epoch_scores_npz, load_scored_events, load_scores_file, read_params, scored_events_to_parquet, scores_files,
    write_json_atomic,
)
from ieddet.utils.postprocess import threshold_scored_events
from ieddet.utils.provenance import environment_info, write_provenance_json
from ieddet.utils.schemas import EventFrame
from ieddet.utils.scores import EpochScores

CALIBRATION_METHOD: str = "detection_rate"
SCORES_SUFFIX: str = "_scores.parquet"
# Reference of the fold models of a pipeline run with inner folds, recorded in the params.json of its calibrated copy
INNER_FOLD_REFERENCE: str = "inner calibration subjects of the fold model of every subject"


def run_checkpoint_root(model_dir: str | Path, base_dir: str | Path | None = None) -> Path:
    """Returns the per-model checkpoint root recorded in the params.json of a pipeline run.

    loso_run records the root as given, so a run launched from a work directory records a path
    relative to it; a relative path is resolved against base_dir.

    Args:
        model_dir: Detections folder of the run.
        base_dir: Directory against which a relative root is resolved (the work directory of the
            run); default: the current working directory.

    Returns:
        The absolute checkpoint root (<checkpoint root>/<model_name>).

    Raises:
        ValueError: If params.json records no checkpoint_dir.
    """
    params = read_params(model_dir)
    if not params.get("checkpoint_dir"):
        raise ValueError(f"{Path(model_dir) / 'params.json'} records no checkpoint_dir.")
    root = Path(params["checkpoint_dir"])
    return root if root.is_absolute() else Path(base_dir or Path.cwd()) / root


def reference_candidates(
    reference_root: str | Path, model_name: str, inventory: pd.DataFrame, subjects: list[str], floor: float
) -> pd.DataFrame:
    """Loads the candidate events of the scored reference classification of one model.

    Args:
        reference_root: Output root of the reference classification (<fold dir>/reference or
            final/reference), holding detections/<model_name>.
        model_name: Model name of the run.
        inventory: Recording inventory.
        subjects: Reference subjects ("sub-XX").
        floor: Score floor of the run, which the reference classification must share.

    Returns:
        The candidate events (ieddet.utils.io.load_scores_file) of the inventoried recordings and channels.

    Raises:
        FileNotFoundError: If an inventoried recording of the subjects has no scored events.
        ValueError: If the reference holds other subjects, or was scored down to another floor.
    """
    model_dir = Path(reference_root) / "detections" / model_name
    files = scores_files(model_dir)
    found = {recording_key(path.name) for path in files}
    expected = set(inventory.loc[inventory["subject"].isin(subjects), "recording"])
    missing = sorted(expected - found)
    if missing:
        raise FileNotFoundError(f"Reference recordings without scored events in {model_dir}: {missing}")
    extra = sorted({_subject(path) for path in files} - set(subjects))
    if extra:
        raise ValueError(f"{model_dir} holds subjects outside the reference {sorted(subjects)}: {extra}")
    reference_floor = read_params(model_dir).get("scoring", {}).get("score_floor")
    if reference_floor is None or not np.isclose(float(reference_floor), floor):
        raise ValueError(f"{model_dir} was scored down to {reference_floor}, not to the floor {floor} of the run.")
    parts = [part for part in (load_scores_file(path, model_name) for path in files) if len(part)]
    events = pd.concat(parts, ignore_index=True) if parts else empty_events()
    return events.drop(index=validate_raters(events, inventory).index).reset_index(drop=True)


def inner_fold_transforms(model_dir: str | Path, inventory: pd.DataFrame, base_dir: str | Path | None = None) -> dict[str, RateTransform]:
    """Fits the rate transform of every fold model of a pipeline run with inner folds.

    The model that holds out subject s is calibrated on its inner calibration subjects (the
    loso_folds entry of s in params.json): the candidates it scored for them into
    <checkpoint root>/s/reference, down to the score floor of the run, and their inventoried
    channel-minutes (fit_reference_transform). The held-out subject and the annotations are never
    used.

    Args:
        model_dir: Detections folder of the run (params.json with loso_folds and checkpoint_dir).
        inventory: Recording inventory of the annotated dataset.
        base_dir: Directory against which a relative checkpoint root is resolved (run_checkpoint_root).

    Returns:
        Mapping from held-out subject to the transform of the model that scores it.

    Raises:
        ValueError: If the run was not made with inner folds, or a fold lists its held-out subject
            among its inner subjects.
    """
    params = read_params(model_dir)
    folds = params.get("loso_folds")
    if not folds:
        raise ValueError(f"{Path(model_dir) / 'params.json'} has no loso_folds: the run was not made with inner folds.")
    root = run_checkpoint_root(model_dir, base_dir)
    name = str(params["model_name"])
    floor = float(params["scoring"]["score_floor"])
    transforms = {}
    for held_out, fold in sorted(folds.items()):
        subjects = list(fold["inner_val"])
        if held_out in subjects:
            raise ValueError(f"The fold of {held_out} lists it among its inner calibration subjects.")
        candidates = reference_candidates(root / held_out / REFERENCE_DIR, name, inventory, subjects, floor)
        transforms[held_out] = fit_reference_transform(candidates, inventory, subjects, floor)
    return transforms


def final_reference_transform(model_dir: str | Path, inventory: pd.DataFrame, base_dir: str | Path | None = None) -> RateTransform:
    """Fits the rate transform of the deployment model of a pipeline run with inner folds.

    The deployment model (loso_run.final_run, mode inner_val) is calibrated on its calibration
    subjects, as every fold model on its inner subjects: the candidates it scored for them into
    <checkpoint root>/final/reference and their inventoried channel-minutes.

    Args:
        model_dir: Detections folder of the evaluated run of the same scheme.
        inventory: Recording inventory of the annotated dataset.
        base_dir: Directory against which a relative checkpoint root is resolved (run_checkpoint_root).

    Returns:
        The transform of the deployment model.

    Raises:
        FileNotFoundError: If the deployment model has no marker.
        ValueError: If the deployment model was not trained in mode inner_val.
    """
    params = read_params(model_dir)
    final_dir = run_checkpoint_root(model_dir, base_dir) / FINAL_DIR
    marker_path = final_dir / FOLD_MARKER
    if not marker_path.is_file():
        raise FileNotFoundError(f"{marker_path} not found: the deployment model was not trained.")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("mode") != "inner_val":
        raise ValueError(f"The deployment model in {final_dir} was not trained with calibration subjects (mode {marker.get('mode')!r}).")
    subjects = list(marker["val_subjects"])
    floor = float(params["scoring"]["score_floor"])
    candidates = reference_candidates(final_dir / REFERENCE_DIR, str(params["model_name"]), inventory, subjects, floor)
    return fit_reference_transform(candidates, inventory, subjects, floor)


def _subject(path: Path) -> str:
    """Returns the subject of an output file.

    Args:
        path: Output file of a run.

    Returns:
        'sub-XX'.
    """
    return f"sub-{parse_entities(path.name)['sub']}"


def write_rate_run(
    output_root: str | Path,
    source_name: str,
    model_name: str,
    transforms: Mapping[str, RateTransform],
    z0: float,
    threshold: float,
    step: float = RATE_STEP,
    extra_params: dict[str, Any] | None = None,
    overwrite: bool = False
) -> list[Path]:
    """Writes the detection-rate copy of a scored run (module docstring).

    For every recording of output_root/detections/<source_name>, the candidate events and the epoch
    scores are mapped through the transform of the recording's subject and clipped at z0
    (RateTransform.calibrated); the thresholded events at threshold (in z) are derived from the mapped
    candidates with the burst rule of the source run, and the events TSV, its sidecar, the
    detections JSON, the epochs sidecar and the provenance JSON are written in the pipeline format
    under output_root/{derivatives,detections}/<model_name>. params.json is the source params.json
    with the model name, the threshold, the scoring block (score name RATE_SCORE_NAME, score floor
    rate_grid_floor(z0, step)) and a calibration block (method, source run, z0, z step and the
    summary of the transform of every subject), updated with extra_params.

    Args:
        output_root: Root holding the derivatives/ and detections/ trees of both runs.
        source_name: Name of the scored source run.
        model_name: Name of the calibrated run.
        transforms: Transform of every subject of the source run.
        z0: Common floor of the transforms (ieddet.ensemble.transform.common_floor).
        threshold: Threshold in z of the thresholded outputs, at or above z0.
        step: Step of the threshold grid in z.
        extra_params: Entries added to params.json.
        overwrite: Whether existing outputs of model_name are replaced.

    Returns:
        The scored events files written.

    Raises:
        FileNotFoundError: If the source run has no scored events.
        FileExistsError: If model_name already has a params.json and overwrite is not set.
        ValueError: If a subject of the source run has no transform, or threshold is below z0.
    """
    output_root = Path(output_root)
    source_dir = output_root / "detections" / source_name
    source_derivatives = output_root / "derivatives" / source_name
    target_dir = output_root / "detections" / model_name
    target_derivatives = output_root / "derivatives" / model_name
    files = sorted(source_dir.glob(f"*{SCORES_SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"{source_dir} holds no scored events ({SCORES_SUFFIX}).")
    if (target_dir / "params.json").exists() and not overwrite:
        raise FileExistsError(f"{target_dir} already holds a run; pass overwrite=True to replace it.")
    missing = sorted({_subject(p) for p in files} - set(transforms))
    if missing:
        raise ValueError(f"Subjects of {source_name} without a transform: {missing}")
    if threshold < z0:
        raise ValueError(f"The threshold {threshold} lies below the common floor {z0}.")

    params = read_params(source_dir)
    floor = rate_grid_floor(z0, step)
    scoring = {**params.get("scoring", {}), "score_name": RATE_SCORE_NAME, "threshold": float(threshold), "score_floor": floor}
    subjects = sorted({_subject(p) for p in files})
    calibration = {
        "method": CALIBRATION_METHOD, "source_run": source_name, "z0": float(z0), "z_step": float(step),
        "transforms": {s: transform_summary(transforms[s]) for s in subjects},
    }
    target_dir.mkdir(parents=True, exist_ok=True)
    target_derivatives.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target_derivatives / "dataset_description.json", {
        "Name": f"IED detections: {model_name}", "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "ieddet.calibration", "Description": f"{source_name} on the detection-rate scale"}],
    })
    write_json_atomic(target_dir / "params.json", {
        **params, "model_name": model_name, "prob_threshold": float(threshold), "score_floor": floor, "scoring": scoring,
        "calibration": calibration, **(extra_params or {}),
    })
    run_info = {"detector": params.get("detector"), "model_name": model_name, **scoring}

    written = []
    for path in files:
        stem = path.name[:-len(SCORES_SUFFIX)]
        transform = transforms[_subject(path)]
        scored = load_scored_events(path)
        scored["prob"] = transform.calibrated(scored["prob"].to_numpy(dtype=float), z0)
        scored_events_to_parquet(scored, target_dir / path.name)

        epochs = load_epoch_scores_npz(source_dir / f"{stem}_epochs.npz")
        mapped = EpochScores(
            channels=epochs.channels, epoch_s=epochs.epoch_s, duration_s=epochs.duration_s,
            score=transform.calibrated(epochs.score, z0).astype(np.float32), peak_time=epochs.peak_time,
            score_name=RATE_SCORE_NAME,
        )
        epoch_scores_to_npz(mapped, target_dir / f"{stem}_epochs.npz")
        create_epochs_sidecar_json(target_dir / f"{stem}_epochs.json", mapped, run_info)

        events = threshold_scored_events(scored, threshold, scoring.get("event_merge_s"))
        frame = EventFrame.build(events.to_dict("records") if len(events) else None)
        sources = sorted(source_derivatives.rglob(f"{stem}_events.tsv"))
        if len(sources) != 1:
            raise FileNotFoundError(f"Expected one events TSV of {stem} under {source_derivatives}, found {len(sources)}.")
        events_tsv = target_derivatives / sources[0].relative_to(source_derivatives)
        events_tsv.parent.mkdir(parents=True, exist_ok=True)
        events_to_tsv(frame, events_tsv)
        create_events_sidecar_json(events_tsv.with_suffix(".json"))
        events_to_json(frame, target_dir / f"{stem}_detections.json")

        source_provenance = source_dir / f"{stem}_provenance.json"
        provenance = json.loads(source_provenance.read_text(encoding="utf-8")) if source_provenance.exists() else {}
        write_provenance_json(target_dir / f"{stem}_provenance.json", {
            "run": {"detector": params.get("detector"), "model_name": model_name, "scored": True, "save_windows": False,
                    "params_file": "params.json"},
            "source": provenance.get("source"),
            "preprocessing": provenance.get("preprocessing"),
            "calibration": {"method": CALIBRATION_METHOD, "source_run": source_name, "z0": float(z0),
                            **transform_summary(transform)},
            "environment": environment_info(),
        })
        written.append(target_dir / path.name)
    return written
