"""Leave-One-Subject-Out (LOSO) training and classification.

For every held-out subject, a fresh detector is trained on all the other subjects and classifies
only the recordings of the held-out subject. All folds write into the same output trees
(output_root/derivatives/<model_name>/ and output_root/detections/<model_name>/), so the union
of the folds is one out-of-sample classification of the whole dataset, read by src/ieddet/evaluation
as a single rater.

With inner folds (InnerFolds, read from a fold file such as configs/folds_loso_inner4.json), every
fold trains on its own training subjects only and also classifies its inner calibration subjects
into a reference tree of its checkpoint folder (<fold dir>/reference/), the input of the
detection-rate transform of the fold model; final_run trains the deployment model of the same
scheme and classifies its calibration subjects in the same way.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Type, TypeVar

from ieddet.detectors.base import BaseIEDDetector, RunParametersMismatchError
from ieddet.utils.io import write_json_atomic


T = TypeVar("T", bound=BaseIEDDetector)

TrainFn = Callable[[BaseIEDDetector, Path, list[str]], None]

LOSO_MANIFEST = "loso.json"
FOLD_MARKER = "fold.json"
# Output root of the inner calibration subjects inside a fold (or final) checkpoint folder
REFERENCE_DIR = "reference"
# Checkpoint folder of the deployment model inside the per-model checkpoint root
FINAL_DIR = "final"


def train_on_subjects(detector: BaseIEDDetector, train_root: Path, train_subjects: list[str]) -> None:
    """Trains one fold with detector.train(train_root, subjects=train_subjects).

    This default is valid for detectors whose train accepts a subjects list (LGBMDetector) or
    ignores it (EnvelopeDetector). CNNResNetDetector does not train in-process: its
    leave-one-subject-out run is the 'loso' split scheme of its trainer, ieddet.training.cnn.

    Args:
        detector: Detector of the fold.
        train_root: Annotated dataset used for training.
        train_subjects: Training subjects ("sub-XX").
    """
    detector.train(train_root, subjects=train_subjects)


def list_subjects(bids_root: str | Path) -> list[str]:
    """Lists the subjects of a BIDS dataset that hold at least one supported recording.

    Args:
        bids_root: Root of the BIDS dataset.

    Returns:
        Sorted subject labels ("sub-XX").
    """
    return sorted({p.relative_to(bids_root).parts[0] for p in BaseIEDDetector.find_recordings(bids_root)})


def _normalize_subjects(subjects: list[str]) -> list[str]:
    """Adds the 'sub-' prefix to subject labels that lack it.

    Args:
        subjects: Subject labels ("01" or "sub-01").

    Returns:
        Labels in "sub-XX" notation, in input order.
    """
    return [s if s.startswith("sub-") else f"sub-{s}" for s in subjects]


@dataclass(frozen=True)
class InnerFolds:
    """Leave-one-subject-out folds with inner calibration subjects, and the deployment split.

    Attributes:
        folds: Mapping from held-out subject to {"fold": fold number (1-based), "train": training
            subjects, "val": inner calibration subjects}, in fold order.
        final: Deployment split {"train": training subjects, "val": calibration subjects}.
    """
    folds: dict[str, dict[str, Any]]
    final: dict[str, list[str]]

    @property
    def subjects(self) -> list[str]:
        """Sorted subjects of the folds (every subject is held out once)."""
        return sorted(self.folds)

    @property
    def n_inner(self) -> int:
        """Number of inner calibration subjects per fold."""
        return len(next(iter(self.folds.values()))["val"])

    @property
    def scheme(self) -> str:
        """cv_scheme label, 'loso<folds>_inner<inner subjects per fold>' (e.g. 'loso25_inner4')."""
        return f"loso{len(self.folds)}_inner{self.n_inner}"

    def fold_params(self) -> dict[str, dict[str, Any]]:
        """Returns the fold number and inner calibration subjects of every held-out subject.

        Returns:
            Mapping from held-out subject to {"fold", "inner_val"}, the loso_folds entry of params.json
            (the format of ieddet.training.cnn.export.loso_fold_params, the folds of the CNN).
        """
        return {held_out: {"fold": split["fold"], "inner_val": list(split["val"])} for held_out, split in self.folds.items()}


def inner_folds_from_dict(raw: dict[str, Any]) -> InnerFolds:
    """Builds and validates the inner folds of a parsed fold file.

    Args:
        raw: Mapping with "folds" (list of {"train", "val", "test"}, one held-out subject per fold,
            in fold order) and "final" ({"train", "val"}).

    Returns:
        The validated folds.

    Raises:
        ValueError: If a fold does not hold out exactly one subject, a subject is held out twice,
            the subjects of a fold overlap, the folds or the deployment split do not cover the same
            subjects, the folds differ in their number of inner subjects, or a split is empty.
    """
    folds: dict[str, dict[str, Any]] = {}
    covered: set[str] | None = None
    for k, fold in enumerate(raw["folds"], start=1):
        train, val, test = (_normalize_subjects(list(fold.get(role, []))) for role in ("train", "val", "test"))
        if len(test) != 1:
            raise ValueError(f"Fold {k} holds out {test}; exactly one subject is required.")
        held_out = test[0]
        if held_out in folds:
            raise ValueError(f"Fold {k} holds out {held_out}, already held out by fold {folds[held_out]['fold']}.")
        if not train or not val:
            raise ValueError(f"Fold {k} has {len(train)} training and {len(val)} inner subjects; both must be non-empty.")
        if set(train) & set(val) or held_out in set(train) | set(val) or len(set(train)) != len(train) or len(set(val)) != len(val):
            raise ValueError(f"Fold {k}: training, inner and held-out subjects overlap.")
        subjects = set(train) | set(val) | {held_out}
        if covered is not None and subjects != covered:
            raise ValueError(f"Fold {k} covers other subjects than fold 1: {sorted(subjects ^ covered)}.")
        covered = subjects
        folds[held_out] = {"fold": k, "train": train, "val": val}
    if not folds:
        raise ValueError("The fold file holds no fold.")
    if sorted(folds) != sorted(covered or ()):
        raise ValueError(f"Subjects never held out: {sorted(set(covered or ()) - set(folds))}.")
    if len({len(split["val"]) for split in folds.values()}) != 1:
        raise ValueError("The folds differ in their number of inner subjects.")
    final_train, final_val = (_normalize_subjects(list(raw["final"].get(role, []))) for role in ("train", "val"))
    if not final_train or not final_val or set(final_train) & set(final_val):
        raise ValueError("The deployment split needs disjoint, non-empty training and calibration subjects.")
    if set(final_train) | set(final_val) != covered:
        raise ValueError(f"The deployment split covers other subjects than the folds: {sorted((set(final_train) | set(final_val)) ^ set(covered or ()))}.")
    return InnerFolds(folds=folds, final={"train": final_train, "val": final_val})


def read_inner_folds(path: str | Path) -> InnerFolds:
    """Reads and validates a fold file (e.g. configs/folds_loso_inner4.json).

    Args:
        path: JSON fold file (format of inner_folds_from_dict).

    Returns:
        The validated folds.

    Raises:
        ValueError: If the folds are invalid (inner_folds_from_dict).
    """
    with open(path, "r", encoding="utf-8") as f:
        return inner_folds_from_dict(json.load(f))


def _write_json(path: Path, content: dict[str, Any]) -> None:
    """Writes a JSON document atomically, creating its parent folder.

    Args:
        path: Destination path.
        content: JSON-serializable content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, content)


def _read_json(path: Path) -> dict[str, Any]:
    """Reads a JSON document.

    Args:
        path: Source path.

    Returns:
        The document, or an empty mapping when the file does not exist.
    """
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def subjects_outputs_complete(
    detector: BaseIEDDetector, bids_root: Path, subjects: list[str], output_root: Path, scored: bool, save_windows: bool = False
) -> bool:
    """Checks that every recording of some subjects has complete outputs under an output root.

    Args:
        detector: Detector whose output layout is checked.
        bids_root: BIDS dataset holding the recordings.
        subjects: Subjects whose recordings are checked.
        output_root: Root of the derivatives/ and detections/ trees.
        scored: Whether the scored outputs are required.
        save_windows: Whether the raw window probabilities are required.

    Returns:
        True when every recording of the subjects has complete outputs (also for no subject).
    """
    recordings = detector.find_recordings(bids_root, subjects) if subjects else []
    return all(detector.outputs_complete(detector.get_output_paths(p, output_root), scored, save_windows) for p in recordings)


def loso_run(
    model_class: Type[T],
    params: dict[str, Any],
    bids_root: str | Path,
    output_root: str | Path,
    checkpoint_root: str | Path,
    train_root: str | Path | None = None,
    subjects: list[str] | None = None,
    train_fn: TrainFn = train_on_subjects,
    scored: bool = False,
    overwrite: bool = False,
    retrain: bool = False,
    save_windows: bool = False,
    inner_folds: InnerFolds | None = None
) -> list[dict[str, Any]]:
    """Trains and classifies a BIDS dataset with Leave-One-Subject-Out cross-validation.

    Each fold instantiates model_class(**params, checkpoint_dir=<fold dir>), where the fold
    directory is checkpoint_root/<model_name>/sub-XX, trains it through train_fn on every subject of
    train_root except the held-out one, and runs predict_dataset on the held-out subject only. A
    fold whose held-out outputs all exist is skipped without training unless overwrite is set. A
    fold already trained (its fold.json marker exists) is not retrained unless retrain is set; the
    detector must then restore its weights from checkpoint_dir at construction, as LGBMDetector
    does. A fold that fails is reported and the run continues.

    With inner_folds, a fold trains on the training subjects of its fold only (never on its inner
    calibration subjects) and, after the held-out subject, classifies its inner subjects of
    train_root into <fold dir>/reference (derivatives/ and detections/ trees, in the scored mode of
    the run); the fold is skipped only when both its held-out and its reference outputs exist.

    A run whose parameters differ from the params.json already in the detections folder is refused
    with RunParametersMismatchError before any training, unless overwrite is set.

    Besides the outputs written by predict_dataset, the detections folder receives loso.json
    (training subjects and checkpoint of every fold, and the inner subjects with inner_folds) and a
    params.json whose checkpoint_dir is the per-model checkpoint root and whose cv_scheme is "loso",
    or the scheme of inner_folds (e.g. "loso25_inner4") with the loso_folds of every held-out
    subject.

    Args:
        model_class: Detector class to instantiate for every fold.
        params: Constructor kwargs shared by all folds; must contain model_name and not
            checkpoint_dir.
        bids_root: BIDS dataset whose recordings are classified.
        output_root: Root receiving the derivatives/ and detections/ trees.
        checkpoint_root: Root of the per-fold checkpoint folders.
        train_root: Annotated dataset used for training; defaults to bids_root.
        subjects: Held-out subjects to classify ("01" or "sub-01"); defaults to every subject of
            bids_root.
        train_fn: Callable(detector, train_root, train_subjects) training one fold.
        scored: Whether to also write the scored events and epoch scores (see
            predict_single_file).
        overwrite: Whether to recompute held-out outputs that already exist.
        retrain: Whether to retrain folds that already have a fold.json marker.
        save_windows: Whether scored runs also write the raw window probabilities.
        inner_folds: Folds with inner calibration subjects (read_inner_folds), or None for the
            folds trained on every other subject.

    Returns:
        One record per fold with the keys held_out, train_subjects, inner_val (empty without
        inner_folds), checkpoint_dir, status ("skipped", "processed" or "failed"), trained, summary
        (the predict_dataset summary, or None when the fold did not reach inference) and
        reference_summary (that of the inner subjects, or None).

    Raises:
        ValueError: If params lacks model_name or sets checkpoint_dir, a requested subject has no
            recording, or, with inner_folds, a held-out subject has no fold or the subjects of a
            fold have no recording in train_root.
        RunParametersMismatchError: If the run parameters differ from the stored params.json and
            overwrite is not set.
    """
    if "model_name" not in params:
        raise ValueError("params must define model_name.")
    if "checkpoint_dir" in params:
        raise ValueError("checkpoint_dir is assigned per fold by loso_run and must not be set in params.")

    bids_root = Path(bids_root)
    output_root = Path(output_root)
    train_root = Path(train_root) if train_root is not None else bids_root
    model_name = params["model_name"]
    model_checkpoint_root = Path(checkpoint_root) / model_name

    available = list_subjects(bids_root)
    held_out_subjects = _normalize_subjects(subjects) if subjects else available
    missing = sorted(set(held_out_subjects) - set(available))
    if missing:
        raise ValueError(f"Subjects without recordings in {bids_root}: {missing}")

    train_pool = list_subjects(train_root)
    cv_scheme = "loso"
    if inner_folds is not None:
        cv_scheme = inner_folds.scheme
        without_fold = sorted(set(held_out_subjects) - set(inner_folds.folds))
        if without_fold:
            raise ValueError(f"Held-out subjects without a fold in the fold file: {without_fold}")
        for held_out in held_out_subjects:
            split = inner_folds.folds[held_out]
            outside = sorted((set(split["train"]) | set(split["val"])) - set(train_pool))
            if outside:
                raise ValueError(f"Fold of {held_out}: subjects without recordings in {train_root}: {outside}")
    detections_root = output_root / "detections" / model_name
    manifest_path = detections_root / LOSO_MANIFEST

    print("\n" + "=" * 70)
    print(f"STARTING LOSO RUN [{model_class.__name__}: {model_name}]: {len(held_out_subjects)} FOLDS ({cv_scheme})")
    print(f"Classified: {bids_root} | Training: {train_root}")
    print(f"Output Base Directory: {output_root}")
    print("=" * 70)

    folds: list[dict[str, Any]] = []
    last_detector: BaseIEDDetector | None = None

    for idx, held_out in enumerate(held_out_subjects, start=1):
        if inner_folds is None:
            train_subjects = [s for s in train_pool if s != held_out]
            inner_val: list[str] = []
        else:
            train_subjects = list(inner_folds.folds[held_out]["train"])
            inner_val = list(inner_folds.folds[held_out]["val"])
        fold_dir = model_checkpoint_root / held_out
        reference_root = fold_dir / REFERENCE_DIR
        fold = {
            "held_out": held_out,
            "train_subjects": train_subjects,
            "inner_val": inner_val,
            "checkpoint_dir": fold_dir.as_posix(),
            "status": "failed",
            "trained": False,
            "summary": None,
            "reference_summary": None
        }
        folds.append(fold)
        inner_text = f", {len(inner_val)} inner subjects" if inner_val else ""
        print(f"\n[Fold {idx}/{len(held_out_subjects)}] Held-out {held_out}, training on {len(train_subjects)} subjects{inner_text}")

        try:
            detector = model_class(**params, checkpoint_dir=fold_dir)
            last_detector = detector
            detector.check_run_compatible(detections_root, overwrite)

            if not overwrite and subjects_outputs_complete(detector, bids_root, [held_out], output_root, scored, save_windows) \
                    and subjects_outputs_complete(detector, train_root, inner_val, reference_root, scored):
                print(f"Skipping {held_out}: outputs already exist.")
                fold["status"] = "skipped"
                continue

            marker_path = fold_dir / FOLD_MARKER
            if retrain or not marker_path.exists():
                if not train_subjects:
                    raise RuntimeError(f"No training subjects left in {train_root} after holding out {held_out}.")
                train_fn(detector, train_root, train_subjects)
                marker = {"held_out": held_out, "train_root": train_root.as_posix(), "train_subjects": train_subjects}
                _write_json(marker_path, {**marker, "inner_val": inner_val} if inner_folds is not None else marker)
                fold["trained"] = True
            else:
                print(f"Reusing trained fold in {fold_dir}.")

            summary = detector.predict_dataset(
                bids_root, output_root, overwrite=overwrite, subjects=[held_out], scored=scored, save_windows=save_windows
            )
            fold["summary"] = summary
            failed = bool(summary["failed"])
            if inner_val:
                print(f"Inner calibration subjects of {held_out}: {inner_val} -> {reference_root}")
                reference_summary = detector.predict_dataset(
                    train_root, reference_root, overwrite=overwrite, subjects=inner_val, scored=scored
                )
                fold["reference_summary"] = reference_summary
                failed = failed or bool(reference_summary["failed"])
            fold["status"] = "failed" if failed else "processed"

        except RunParametersMismatchError:
            raise
        except Exception as e:
            print(f"Fold {held_out} failed: {e}")
            continue

        manifest = _read_json(manifest_path)
        manifest.update({"cv_scheme": cv_scheme, "train_root": train_root.as_posix()})
        entry: dict[str, Any] = {"train_subjects": train_subjects, "checkpoint_dir": fold_dir.as_posix()}
        if inner_folds is not None:
            entry.update({"fold": inner_folds.folds[held_out]["fold"], "inner_val": inner_val})
        manifest.setdefault("folds", {})[held_out] = entry
        _write_json(manifest_path, manifest)

    if last_detector is not None and detections_root.exists():
        run_params = {
            **last_detector.get_run_params(),
            "checkpoint_dir": model_checkpoint_root.as_posix(),
            "cv_scheme": cv_scheme
        }
        if inner_folds is not None:
            run_params["loso_folds"] = inner_folds.fold_params()
        _write_json(detections_root / "params.json", run_params)

    counts = {status: sum(f["status"] == status for f in folds) for status in ("processed", "skipped", "failed")}
    print("\n" + "=" * 70)
    print(f"LOSO RUN COMPLETED [{model_name}]: {counts['processed']} processed, {counts['skipped']} skipped, {counts['failed']} failed.")
    for fold in folds:
        if fold["status"] == "failed":
            print(f"  Failed fold: {fold['held_out']}")
    print("=" * 70)

    return folds


def final_run(
    model_class: Type[T],
    params: dict[str, Any],
    train_root: str | Path,
    checkpoint_root: str | Path,
    split: dict[str, list[str]],
    train_fn: TrainFn = train_on_subjects,
    scored: bool = False,
    overwrite: bool = False,
    retrain: bool = False
) -> dict[str, Any]:
    """Trains the deployment model of an inner-fold scheme and classifies its calibration subjects.

    The model model_class(**params, checkpoint_dir=checkpoint_root/<model_name>/final) is trained
    through train_fn on split["train"] and classifies the recordings of split["val"] of train_root
    into final/reference, the input of its detection-rate transform. The final/fold.json marker
    records both subject lists and mode "inner_val". A trained model (marker present) is reused
    unless retrain is set, and complete reference outputs are kept unless overwrite is set.

    Args:
        model_class: Detector class.
        params: Constructor kwargs; must contain model_name and not checkpoint_dir.
        train_root: Annotated dataset (training and calibration subjects).
        checkpoint_root: Root of the per-model checkpoint folders.
        split: {"train": training subjects, "val": calibration subjects} (InnerFolds.final).
        train_fn: Callable(detector, train_root, train_subjects) training the model.
        scored: Whether the calibration subjects are classified in scored mode.
        overwrite: Whether existing reference outputs are recomputed.
        retrain: Whether a model with a marker is retrained.

    Returns:
        Record with the keys train_subjects, val_subjects, checkpoint_dir, status ("skipped",
        "processed" or "failed"), trained and reference_summary.

    Raises:
        ValueError: If params lacks model_name or sets checkpoint_dir, or the split subjects overlap
            or lack recordings in train_root.
    """
    if "model_name" not in params:
        raise ValueError("params must define model_name.")
    if "checkpoint_dir" in params:
        raise ValueError("checkpoint_dir is assigned by final_run and must not be set in params.")
    train_root = Path(train_root)
    train_subjects, val_subjects = _normalize_subjects(list(split["train"])), _normalize_subjects(list(split["val"]))
    if set(train_subjects) & set(val_subjects):
        raise ValueError(f"Training and calibration subjects overlap: {sorted(set(train_subjects) & set(val_subjects))}")
    outside = sorted((set(train_subjects) | set(val_subjects)) - set(list_subjects(train_root)))
    if outside:
        raise ValueError(f"Subjects without recordings in {train_root}: {outside}")

    final_dir = Path(checkpoint_root) / params["model_name"] / FINAL_DIR
    reference_root = final_dir / REFERENCE_DIR
    record: dict[str, Any] = {
        "train_subjects": train_subjects, "val_subjects": val_subjects, "checkpoint_dir": final_dir.as_posix(),
        "status": "failed", "trained": False, "reference_summary": None,
    }
    print(f"\nDeployment model of {params['model_name']}: training on {len(train_subjects)} subjects, "
          f"calibration subjects {val_subjects}")
    detector = model_class(**params, checkpoint_dir=final_dir)
    marker_path = final_dir / FOLD_MARKER
    if not (retrain or overwrite) and marker_path.exists() \
            and subjects_outputs_complete(detector, train_root, val_subjects, reference_root, scored):
        print(f"Skipping the deployment model: outputs already exist in {final_dir}.")
        record["status"] = "skipped"
        return record
    if retrain or not marker_path.exists():
        train_fn(detector, train_root, train_subjects)
        _write_json(marker_path, {
            "mode": "inner_val", "train_root": train_root.as_posix(),
            "train_subjects": train_subjects, "val_subjects": val_subjects,
        })
        record["trained"] = True
    else:
        print(f"Reusing the trained deployment model in {final_dir}.")
    summary = detector.predict_dataset(train_root, reference_root, overwrite=overwrite, subjects=val_subjects, scored=scored)
    record["reference_summary"] = summary
    record["status"] = "failed" if summary["failed"] else "processed"
    return record
