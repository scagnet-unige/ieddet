"""Classification of new BIDS recordings with pretrained detector packages.

A pretrained package is a folder holding model.yaml and, for trained detectors, a weights file
next to it:

    pretrained/<name>/
        model.yaml          detector class, constructor parameters, operating points,
                            weights file name, training and selection provenance
        <weights file>      LightGBM booster (.txt) or ResNet state dict (.pth); absent for
                            Envelope

model.yaml keys:
    detector                 class name, one of DETECTOR_MODULES
    params                   constructor keyword arguments, without checkpoint_dir and the
                             threshold
    threshold                threshold of the default operating point, passed as
                             prob_threshold (k_val for EnvelopeDetector)
    default_operating_point  name of the default operating point (optional)
    operating_points         optional mapping name -> operating point selected in the
                             evaluation: view ('channel' or an onset view), level, rule,
                             threshold, and for onset views min_channels and merge_s, plus its
                             evaluation metrics; for a calibrated rater also z_threshold, the
                             threshold on the detection-rate scale that threshold maps
    weights                  weights file name relative to the package folder, or null
    score_name               score of the threshold ('probability' or 'envelope_ratio')
    training                 provenance of the training (subjects, dataset, date, ...),
                             informational
    selection                provenance of the parameters and thresholds, informational
    calibration              packages of a calibrated rater only: the transform of the
                             deployment model that maps every z_threshold to its threshold
                             (ieddet.cli.package), informational

load_pretrained builds the detector of a package at the threshold of an operating point (the
weights path is resolved relative to model.yaml, so packages work from any working directory);
classify runs it on a BIDS dataset through BaseIEDDetector.predict_dataset, writing the standard
derivatives/ and detections/ trees under output_root. For an onset operating point the run is
scored, and every recording also gets <prefix>_onsets.tsv and <prefix>_onsets.json in the
detections folder: the events of all channels collapsed into onsets seen on at least
min_channels channels (ieddet.utils.onsets.write_onset_files), the rule of the onset views of
the evaluation. package_model writes a package from a configured detector.

The detector classes are imported when a package needs them (detector_class), so importing this
module loads neither LightGBM nor PyTorch.
"""
import importlib
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from ieddet.detectors.base import BaseIEDDetector, OutputPaths, constructor_params
from ieddet.utils.io import load_scores_file
from ieddet.utils.onsets import write_onset_files
from ieddet.utils.postprocess import threshold_scored_events

MODEL_FILE: str = "model.yaml"

# Module of every detector class a package can name
DETECTOR_MODULES: dict[str, str] = {
    "EnvelopeDetector": "ieddet.detectors.envelope",
    "LGBMDetector": "ieddet.detectors.lgbm",
    "CNNResNetDetector": "ieddet.detectors.cnn",
}

# Constructor keyword carrying the decision threshold, when it is not prob_threshold
THRESHOLD_PARAMS: dict[str, str] = {"EnvelopeDetector": "k_val"}

# Parameters of the models-v1 packages that no detector accepts any more, dropped when a package is
# loaded so that the frozen packages load unchanged: max_file_size_gb (recordings are no longer
# refused by size), target_fs of Envelope and the CNN (neither resamples to it), and the training
# record epochs, learning_rate and loss_fn of the CNN. A parameter of the set that the detector
# accepts (target_fs of LightGBM) is kept.
LEGACY_PACKAGE_PARAMS: frozenset[str] = frozenset({"max_file_size_gb", "target_fs", "epochs", "learning_rate", "loss_fn"})

# Parameters never stored in a package: set by load_pretrained or tied to the machine
EXCLUDED_PARAMS: frozenset[str] = frozenset({"checkpoint_dir", "device", "prob_threshold", "k_val", "n_jobs", "max_memory_gb"})

DEFAULT_OPERATING_POINT: str = "channel_f1"


def detector_class(name: str) -> type[BaseIEDDetector]:
    """Returns the detector class of a package, importing its module.

    Args:
        name: Class name, a key of DETECTOR_MODULES.

    Returns:
        The detector class.

    Raises:
        ValueError: If the name is not a key of DETECTOR_MODULES.
    """
    if name not in DETECTOR_MODULES:
        raise ValueError(f"Unknown detector {name!r}; expected one of {sorted(DETECTOR_MODULES)}.")
    return getattr(importlib.import_module(DETECTOR_MODULES[name]), name)


def read_model_package(model_dir: str | Path) -> dict[str, Any]:
    """Reads the model.yaml of a package.

    Args:
        model_dir: Package folder.

    Returns:
        The contents of model.yaml.

    Raises:
        FileNotFoundError: If model_dir holds no model.yaml.
        ValueError: If the detector class is unknown or a required key (detector, params,
            threshold) is missing.
    """
    path = Path(model_dir) / MODEL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No {MODEL_FILE} in {model_dir}; a pretrained package is a folder holding {MODEL_FILE}.")
    with open(path, "r", encoding="utf-8") as fh:
        package = yaml.safe_load(fh) or {}
    missing = [key for key in ("detector", "params", "threshold") if key not in package]
    if missing:
        raise ValueError(f"{path} lacks the keys {missing}.")
    if package["detector"] not in DETECTOR_MODULES:
        raise ValueError(f"{path}: unknown detector {package['detector']!r}; expected one of {sorted(DETECTOR_MODULES)}.")
    return package


def resolve_operating_point(package: dict[str, Any], name: str | None = None) -> tuple[str | None, dict[str, Any] | None]:
    """Returns the requested operating point of a package.

    Without a name, the package's default_operating_point is used, else DEFAULT_OPERATING_POINT
    when the package has it.

    Args:
        package: Contents of model.yaml (read_model_package).
        name: Name of the operating point, or None for the default.

    Returns:
        (name, operating point), or (None, None) for a package without operating points when no
        name is requested.

    Raises:
        KeyError: If the requested operating point is not in the package.
    """
    points = package.get("operating_points") or {}
    if name is None:
        name = package.get("default_operating_point") or (DEFAULT_OPERATING_POINT if DEFAULT_OPERATING_POINT in points else None)
        if name is None:
            return None, None
    if name not in points:
        raise KeyError(f"Operating point {name!r} is not in the package; available: {sorted(points)}.")
    return name, dict(points[name])


def load_pretrained(
    model_dir: str | Path,
    threshold: float | None = None,
    model_name: str | None = None,
    device: str | None = None,
    operating_point: str | None = None,
    n_jobs: int | None = None,
    max_memory_gb: float | None = None
) -> BaseIEDDetector:
    """Builds the detector of a pretrained package.

    The weights file is resolved next to model.yaml and passed as checkpoint_dir.

    Args:
        model_dir: Package folder holding model.yaml.
        threshold: Decision threshold overriding the threshold of the operating point (a
            probability, or the k_val of EnvelopeDetector).
        model_name: Output model name overriding the one of the package.
        device: Compute device overriding the default of the detector (e.g. 'cpu', 'cuda').
        operating_point: Operating point of the package whose threshold is used (default: the
            package's default operating point, or its threshold key).
        n_jobs: Worker processes scoring the blocks of one recording (docs/ARCHITECTURE.md, Long recordings).
        max_memory_gb: Memory available to the run (default: half of the available memory).

    Returns:
        The configured detector.

    Raises:
        FileNotFoundError: If the package or its weights file is missing.
        KeyError: If the operating point is not in the package.
        ValueError: If model.yaml is invalid or lists parameters the detector does not accept.
    """
    model_dir = Path(model_dir).resolve()
    package = read_model_package(model_dir)
    cls = detector_class(package["detector"])
    accepted = constructor_params(cls)
    params = {k: v for k, v in package["params"].items() if k in accepted or k not in LEGACY_PACKAGE_PARAMS}
    unknown = set(params) - accepted
    if unknown:
        raise ValueError(f"{model_dir / MODEL_FILE}: parameters not accepted by {cls.__name__}: {sorted(unknown)}.")

    _, point = resolve_operating_point(package, operating_point)
    if threshold is None:
        threshold = point["threshold"] if point is not None else package["threshold"]
    params[THRESHOLD_PARAMS.get(cls.__name__, "prob_threshold")] = float(threshold)
    if model_name is not None:
        params["model_name"] = model_name
    if device is not None:
        params["device"] = device
    if n_jobs is not None:
        params["n_jobs"] = int(n_jobs)
    if max_memory_gb is not None:
        params["max_memory_gb"] = float(max_memory_gb)
    weights = package.get("weights")
    if weights:
        weights_path = model_dir / weights
        if not weights_path.is_file():
            raise FileNotFoundError(f"Weights file {weights_path} of the package {model_dir} is missing.")
        params["checkpoint_dir"] = weights_path
    return cls(**params)


def onset_paths(paths: OutputPaths) -> tuple[Path, Path]:
    """Returns the onset events TSV and its sidecar JSON of a recording.

    Args:
        paths: Output locations of the recording.

    Returns:
        <prefix>_onsets.tsv and <prefix>_onsets.json, next to the detections JSON.
    """
    stem = paths.detections_json.name[: -len("_detections.json")]
    return paths.detections_json.with_name(f"{stem}_onsets.tsv"), paths.detections_json.with_name(f"{stem}_onsets.json")


def write_onset_outputs(
    detector: BaseIEDDetector,
    recordings: list[Path],
    output_root: str | Path,
    point_name: str,
    point: dict[str, Any]
) -> list[Path]:
    """Writes the onset events of every recording from its scored candidates.

    The events at the detector threshold (bursts merged as in the detector) are collapsed across
    channels (ieddet.utils.onsets.write_onset_files). Recordings without a scores file are skipped.

    Args:
        detector: Detector of the run, at the threshold of the operating point.
        recordings: Classified recordings.
        output_root: Root of the derivatives/ and detections/ trees.
        point_name: Name of the operating point.
        point: Operating point with at least merge_s and min_channels.

    Returns:
        The written onset TSV files.
    """
    written = []
    for file_path in recordings:
        paths = detector.get_output_paths(file_path, output_root)
        if not paths.scores_parquet.exists():
            continue
        scored = load_scores_file(paths.scores_parquet, detector.model_name)
        events = threshold_scored_events(scored, detector.prob_threshold, detector.event_merge_s)
        tsv, sidecar = onset_paths(paths)
        written.append(write_onset_files(events, tsv, sidecar, point_name, point, detector.prob_threshold, detector.SCORE_NAME))
    return written


def classify(
    model_dir: str | Path,
    bids_root: str | Path,
    output_root: str | Path,
    subjects: list[str] | None = None,
    scored: bool = False,
    threshold: float | None = None,
    model_name: str | None = None,
    device: str | None = None,
    overwrite: bool = False,
    operating_point: str | None = None,
    n_jobs: int | None = None,
    max_memory_gb: float | None = None
) -> dict[str, list[Path]]:
    """Classifies every recording of a BIDS dataset with a pretrained package.

    Recordings of any length are classified: long recordings and recordings that do not fit the
    memory budget are processed in blocks and merged into one output set per recording
    (BaseIEDDetector.predict_single_file, docs/ARCHITECTURE.md, Long recordings). Outputs follow the pipeline
    layout: output_root/derivatives/<model_name>/ (BIDS events TSV and sidecar per recording) and
    output_root/detections/<model_name>/ (detections JSON, params.json, provenance, and with scored
    set the candidate events and epoch scores, from which events at any threshold above the score
    floor can be rebuilt without rerunning). An onset operating point forces scored mode and adds
    the onset files of write_onset_outputs.

    Args:
        model_dir: Package folder holding model.yaml.
        bids_root: Root of the BIDS dataset to classify.
        output_root: Root receiving the derivatives/ and detections/ trees.
        subjects: Optional subject filter ("sub-01" or "01").
        scored: Whether the scored outputs are also written.
        threshold: Decision threshold overriding the one of the operating point.
        model_name: Output model name; default: the package name, followed by
            '_<operating point>' for a non-default operating point. Use a new name when changing
            the threshold of an existing output folder.
        device: Compute device overriding the default of the detector.
        overwrite: Whether recordings that already have outputs are recomputed.
        operating_point: Operating point of the package (see model.yaml); default: the package
            default.
        n_jobs: Worker processes scoring the blocks of one recording; does not change the outputs.
        max_memory_gb: Memory available to the run (default: half of the available memory); does
            not change the outputs.

    Returns:
        The processed/skipped/failed summary of predict_dataset, plus 'onsets' (onset files
        written, empty for channel operating points).

    Raises:
        RunParametersMismatchError: If the output folder holds outputs of other parameters and
            overwrite is not set.
    """
    package = read_model_package(model_dir)
    name, point = resolve_operating_point(package, operating_point)
    if model_name is None and operating_point is not None and name != (package.get("default_operating_point") or DEFAULT_OPERATING_POINT):
        model_name = f"{package['params']['model_name']}_{name}"
    detector = load_pretrained(model_dir, threshold=threshold, model_name=model_name, device=device, operating_point=name,
                               n_jobs=n_jobs, max_memory_gb=max_memory_gb)
    onset_level = point is not None and point.get("level") == "onset"
    summary = detector.predict_dataset(bids_root, output_root, overwrite=overwrite, subjects=subjects, scored=scored or onset_level)
    summary["onsets"] = []
    if onset_level:
        summary["onsets"] = write_onset_outputs(detector, summary["processed"] + summary["skipped"], output_root, name, point)
    return summary


def package_model(
    detector: BaseIEDDetector,
    out_dir: str | Path,
    weights: str | Path | None = None,
    threshold: float | None = None,
    training: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None,
    operating_points: dict[str, dict[str, Any]] | None = None,
    default_operating_point: str = DEFAULT_OPERATING_POINT,
    calibration: dict[str, Any] | None = None
) -> Path:
    """Writes a pretrained package from a configured detector.

    The package holds the constructor parameters (get_params restricted to constructor keywords,
    without EXCLUDED_PARAMS), the threshold, the operating points, a copy of the weights file and
    the provenance.

    Args:
        detector: Configured (and trained) detector.
        out_dir: Package folder (created when missing).
        weights: Weights file copied into the package, or None (Envelope).
        threshold: Package threshold; default: the threshold of the default operating point when
            operating points are given, otherwise the detector's prob_threshold.
        training: Provenance of the training, stored as given.
        selection: Provenance of the parameters and thresholds, stored as given.
        operating_points: Mapping from name to operating point, or None.
        default_operating_point: Name of the default operating point.
        calibration: Record of the deployment transform of a calibrated rater, stored as given
            under 'calibration'; None writes no such key.

    Returns:
        Path of the written model.yaml.

    Raises:
        KeyError: If operating points are given without default_operating_point among them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted = constructor_params(type(detector))
    params = {k: v for k, v in detector.get_params().items() if k in accepted and k not in EXCLUDED_PARAMS}
    if operating_points and default_operating_point not in operating_points:
        raise KeyError(f"Default operating point {default_operating_point!r} missing from {sorted(operating_points)}.")
    if threshold is None:
        threshold = operating_points[default_operating_point]["threshold"] if operating_points else detector.prob_threshold
    weights_name = None
    if weights is not None:
        weights = Path(weights)
        weights_name = weights.name
        if weights.resolve() != (out_dir / weights_name).resolve():
            shutil.copy2(weights, out_dir / weights_name)
    package = {
        "detector": type(detector).__name__,
        "threshold": float(threshold),
        "score_name": detector.SCORE_NAME,
        "weights": weights_name,
        "params": params,
    }
    if operating_points:
        package["default_operating_point"] = default_operating_point
        package["operating_points"] = json.loads(json.dumps(operating_points))
    package["training"] = training or {}
    package["selection"] = selection or {}
    if calibration is not None:
        package["calibration"] = json.loads(json.dumps(calibration))
    path = out_dir / MODEL_FILE
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Pretrained IED detector package, read by ieddet.pipelines.classify.load_pretrained\n")
        yaml.safe_dump(package, fh, sort_keys=False, allow_unicode=False)
    return path
