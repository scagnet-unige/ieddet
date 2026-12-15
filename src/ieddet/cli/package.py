"""Builds a pretrained package from an evaluated run and its selected operating points.

Usage (docs/TRAINING.md; every path is an argument):

    ieddet-package envelope --run <detections>/Envelope --selection <selection.json> --out pretrained/envelope
    ieddet-package lgbm --run <detections>/LGBM_LOSO_z --selection <selection.json> --bids-root <dir>
                        --out pretrained/lgbm --name LGBM [--base-dir <dir>]
    ieddet-package cnn --run <detections>/CNN_LOSO_z --selection <selection.json> --bids-root <dir>
                       --cnn-run <work dir> --out pretrained/cnn --name CNN
    ieddet-package ensemble --ensemble ENS_min_Env_LGBM_CNN --operating <operating.csv> --bids-root <dir>
                            --member pretrained/envelope=<detections>/Envelope --member ... --fusion min
                            --operating-point channel_ppv_sens20 --out pretrained/ensemble --name ENSEMBLE
    ieddet-package manifest --root pretrained --packages envelope lgbm cnn ensemble [--source label=path ...]

Every detector package takes the constructor parameters of the run behind it (its params.json)
and the operating points of that run in selection.json (ieddet-select; the default operating point
is channel_f1):

- envelope: the scored Envelope run; unsupervised, no training; thresholds on the envelope ratio.
- lgbm: the deployment model of the LightGBM run with inner folds behind a calibrated run
  (ieddet-calibrate lgbm): the booster that ieddet.pipelines.loso_run.final_run trained on the
  deployment training subjects, in the final/ folder of the checkpoint root recorded in the
  params.json of the scored run.
- cnn: the deployment model of the leave-one-subject-out CNN run behind a calibrated run
  (ieddet-calibrate cnn): the final stage of the trainer in mode inner_val, in --cnn-run, for the
  unit recorded in the params.json of the exported run.

The operating points of a calibrated run are thresholds z* on the detection-rate scale of the
fold models (ieddet.calibration). A deployment model carries its own transform, fitted on the
candidates it scored for its calibration subjects (calibration.final_reference_transform for
LightGBM, training.cnn.export.final_rate_transform for the CNN), and every z* becomes the smallest
probability of the deployment model whose calibrated score max(z(p), z0) reaches it
(ieddet.ensemble.transform.score_threshold), with z0 the common floor of the calibrated run. The
package therefore keeps exactly the candidates whose calibrated score reaches z*, and the
detector needs no change. A z* above the ceiling of the deployment transform cannot be mapped and
is refused. model.yaml records z* (z_threshold) and the probability threshold of every operating
point, and the deployment transform (calibration: calibration subjects, channel-minutes,
ceiling), whose reference scores are stored next to it (calibration_scores.npy), so that the
ensemble packages map the probabilities of the package to z with the same transform.

An ensemble package is built after its member packages (ieddet.ensemble.package): the deployment
transform of each calibrated member package (calibration_scores.npy) and the ensemble transform of
each member, fitted on all subjects of the run behind it, are held fixed. Its operating points are
the global thresholds of the ensemble in the operating.csv of ieddet-select --views high_certainty;
the default operating point is named on the command line.

manifest freezes built packages: it writes <root>/MANIFEST.json with the SHA-256 of every file of
every package and of the given source files, and the code commit (ieddet.utils.manifest).

Paths are recorded in the package provenance as given on the command line. Existing packages are
replaced.
"""
import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ieddet.calibration import CALIBRATION_METHOD, final_reference_transform, run_checkpoint_root
from ieddet.detectors.base import BaseIEDDetector
from ieddet.ensemble import package as ensemble_package
from ieddet.ensemble.fusion import FUSIONS
from ieddet.ensemble.transform import (
    RateTransform, channel_minutes_by_subject, score_threshold, transform_from_record, transform_summary,
)
from ieddet.pipelines.classify import EXCLUDED_PARAMS, constructor_params, detector_class, package_model, read_model_package
from ieddet.pipelines.loso_run import FINAL_DIR, FOLD_MARKER
from ieddet.utils.bids import recording_inventory
from ieddet.utils.io import read_params

LGBM_WEIGHTS = "lgbm_booster.txt"
# Reference scores of the deployment transform of a calibrated package
CALIBRATION_SCORES = "calibration_scores.npy"
SELECTION_SOURCE = "ieddet-select"
THRESHOLD_RULE = (
    "probability threshold = smallest probability of the deployment model whose calibrated score max(z(p), z0) "
    "reaches z_threshold (ieddet.ensemble.transform.score_threshold)"
)


def load_selection(path: str | Path) -> dict[str, Any]:
    """Reads a selection.json written by ieddet-select.

    Args:
        path: selection.json.

    Returns:
        Its contents.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run ieddet-select first.")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def detector_from_run(run_dir: Path, model_name: str, **overrides: Any) -> BaseIEDDetector:
    """Builds a detector with the constructor parameters of a run.

    Args:
        run_dir: Detections folder of the run.
        model_name: Model name of the package.
        **overrides: Constructor arguments replacing those of the run (e.g. checkpoint_dir).

    Returns:
        The detector.

    Raises:
        FileNotFoundError: If the run has no params.json.
    """
    params = read_params(run_dir)
    if not params:
        raise FileNotFoundError(f"No params.json under {run_dir}.")
    cls = detector_class(params["detector"])
    accepted = constructor_params(cls)
    kwargs = {k: v for k, v in params.items() if k in accepted and k not in EXCLUDED_PARAMS}
    return cls(**{**kwargs, "model_name": model_name, **overrides})


def selection_block(selection: dict[str, Any], run_dir: Path, selection_path: Path) -> dict[str, Any]:
    """Builds the provenance of the parameters and operating points of a package.

    Args:
        selection: Contents of selection.json.
        run_dir: Evaluated run.
        selection_path: selection.json.

    Returns:
        Mapping with the source command, selection file, evaluated run, date, rule and number of
        calibration subjects of the thresholds.

    Raises:
        KeyError: If the run is not part of the selection.
    """
    rater = run_dir.name
    if rater not in selection["models"]:
        raise KeyError(f"{rater} is not part of the selection {selection_path}.")
    return {
        "source": SELECTION_SOURCE,
        "selection_file": selection_path.as_posix(),
        "evaluated_run": run_dir.as_posix(),
        "date": selection["created"],
        "rule": selection["rule"],
        "calibration_subjects": int(selection["models"][rater]["n_calibration_subjects"]),
    }


def operating_points(selection: dict[str, Any], rater: str) -> dict[str, dict[str, Any]]:
    """Returns the operating points of an evaluated run (keyed '<view>_<rule>').

    Args:
        selection: Contents of selection.json.
        rater: Evaluated run.

    Returns:
        The operating points.
    """
    return selection["models"][rater]["operating_points"]


def source_run(run_dir: Path) -> tuple[Path, float]:
    """Returns the scored run behind a calibrated run and the common floor of its calibrated scores.

    Args:
        run_dir: Calibrated run (calibration.write_rate_run).

    Returns:
        (detections folder of the source run, next to the calibrated run; z0).

    Raises:
        ValueError: If the run is not a copy on the detection-rate scale.
    """
    calibration = read_params(run_dir).get("calibration") or {}
    if calibration.get("method") != CALIBRATION_METHOD:
        raise ValueError(f"{run_dir} is not a run on the detection-rate scale (no calibration block).")
    return run_dir.parent / str(calibration["source_run"]), float(calibration["z0"])


def calibrated_operating_points(points: dict[str, dict[str, Any]], transform: RateTransform, z0: float) -> dict[str, dict[str, Any]]:
    """Maps the operating points of a calibrated run to probability thresholds of a deployment model.

    Args:
        points: Operating points of the run, with thresholds in z.
        transform: Transform of the deployment model.
        z0: Common floor of the calibrated scores of the run.

    Returns:
        The operating points with the probability threshold in 'threshold' and z* in 'z_threshold'.

    Raises:
        ValueError: If a threshold lies above the ceiling of the transform (score_threshold).
    """
    mapped = {}
    for name, point in points.items():
        z_threshold = float(point["threshold"])
        try:
            threshold = score_threshold(transform, z_threshold, z0)
        except ValueError as error:
            raise ValueError(f"Operating point {name}: {error}") from error
        mapped[name] = {**point, "threshold": threshold, "z_threshold": z_threshold}
    return mapped


def calibration_block(
    run_dir: Path, source_dir: Path, z0: float, transform: RateTransform, deployment_model: str, subjects: list[str]
) -> dict[str, Any]:
    """Builds the record of the deployment transform of a calibrated package.

    Args:
        run_dir: Calibrated run whose operating points are packaged.
        source_dir: Scored run behind it.
        z0: Common floor of the calibrated scores of the run.
        transform: Transform of the deployment model.
        deployment_model: Folder of the deployment model.
        subjects: Calibration subjects of the deployment model.

    Returns:
        The method, the runs, z0, the deployment model and its calibration subjects, the summary of
        the transform (ieddet.ensemble.transform.transform_summary) and the rule of the probability
        thresholds.
    """
    return {
        "method": CALIBRATION_METHOD,
        "evaluated_run": run_dir.as_posix(),
        "source_run": source_dir.as_posix(),
        "z0": float(z0),
        "deployment_model": deployment_model,
        "calibration_subjects": list(subjects),
        "transform": transform_summary(transform),
        "scores_file": CALIBRATION_SCORES,
        "threshold_rule": THRESHOLD_RULE,
    }


def package_envelope(run_dir: Path, selection_path: Path, out_dir: Path, name: str = "Envelope") -> Path:
    """Builds the Envelope package (unsupervised, parameters of the evaluated run).

    Args:
        run_dir: Scored Envelope run.
        selection_path: selection.json of ieddet-select.
        out_dir: Package folder.
        name: Model name of the package.

    Returns:
        Path of the written model.yaml.
    """
    selection = load_selection(selection_path)
    block = selection_block(selection, run_dir, selection_path)
    return package_model(
        detector_from_run(run_dir, name), out_dir, operating_points=operating_points(selection, run_dir.name),
        training={"subjects": [], "note": "unsupervised detector: no training; parameters of the evaluated run"},
        selection=block,
    )


def package_lgbm(
    run_dir: Path, selection_path: Path, inventory: pd.DataFrame, out_dir: Path, name: str = "LGBM", base_dir: Path | None = None
) -> Path:
    """Builds a LightGBM package from the deployment model of the run behind a calibrated run.

    Args:
        run_dir: Calibrated run (ieddet-calibrate lgbm).
        selection_path: selection.json of ieddet-select.
        inventory: Recording inventory of the annotated dataset.
        out_dir: Package folder.
        name: Model name of the package.
        base_dir: Directory the relative checkpoint root of the scored run refers to; None for the
            working directory.

    Returns:
        Path of the written model.yaml.

    Raises:
        FileNotFoundError: If the deployment model or its booster is missing.
        ValueError: If the run is not calibrated, the deployment model was not trained with
            calibration subjects, or an operating point lies above the ceiling of its transform.
    """
    selection = load_selection(selection_path)
    source_dir, z0 = source_run(run_dir)
    block = selection_block(selection, run_dir, selection_path)
    final_dir = run_checkpoint_root(source_dir, base_dir) / FINAL_DIR
    transform = final_reference_transform(source_dir, inventory, base_dir)
    marker = json.loads((final_dir / FOLD_MARKER).read_text(encoding="utf-8"))
    booster = final_dir / f"best_{read_params(source_dir)['model_name']}.txt"
    if not booster.is_file():
        raise FileNotFoundError(f"No booster of the deployment model: {booster}")
    points = calibrated_operating_points(operating_points(selection, run_dir.name), transform, z0)

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / LGBM_WEIGHTS
    shutil.copy2(booster, weights)
    np.save(out_dir / CALIBRATION_SCORES, transform.scores)
    detector = detector_from_run(source_dir, name, checkpoint_dir=weights)
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    deployment_model = final_dir.relative_to(base).as_posix() if final_dir.is_relative_to(base) else final_dir.as_posix()
    return package_model(
        detector, out_dir, weights=weights, operating_points=points,
        training={
            "subjects": marker["train_subjects"], "calibration_subjects": marker["val_subjects"],
            "dataset": marker["train_root"], "random_state": detector.random_state,
            "negative_channels": detector.negative_channels,
            "note": f"deployment model of {source_dir.name} (ieddet.pipelines.loso_run.final_run): trained on the training "
                    "subjects, calibrated on the calibration subjects",
        },
        selection=block,
        calibration=calibration_block(run_dir, source_dir, z0, transform, deployment_model, marker["val_subjects"]),
    )


def package_cnn(
    run_dir: Path, selection_path: Path, bids_root: Path, cnn_run: Path, out_dir: Path, name: str = "CNN"
) -> Path:
    """Builds the CNN package from the deployment model of the leave-one-subject-out run behind a calibrated run.

    Args:
        run_dir: Calibrated run (ieddet-calibrate cnn).
        selection_path: selection.json of ieddet-select.
        bids_root: Annotated BIDS dataset of the run.
        cnn_run: Work directory of the leave-one-subject-out CNN run (results/ and runs/).
        out_dir: Package folder.
        name: Model name of the package.

    Returns:
        Path of the written model.yaml.

    Raises:
        FileNotFoundError: If the deployment model or its weights are missing.
        ValueError: If the run is not calibrated, the deployment model was not trained with inner
            validation subjects or for another unit, or an operating point lies above the ceiling of
            its transform.
    """
    from ieddet.training.cnn import export

    selection = load_selection(selection_path)
    source_dir, z0 = source_run(run_dir)
    block = selection_block(selection, run_dir, selection_path)
    params = read_params(source_dir)
    results = export.load_bench_results(cnn_run)
    unit = results.unit(params["bench_unit"])
    final = results.final_metrics(unit)
    if final.get("unit") != unit.id or final.get("mode") != "inner_val":
        raise ValueError(f"The final model of {cnn_run} is for {final.get('unit')!r} in mode {final.get('mode')!r}, "
                         f"not for {unit.id!r} in mode 'inner_val'.")
    weights = results.final_weights(unit)
    floor = float(params["scoring"]["score_floor"])
    recordings = sorted(results.final_probs(unit)["recording"].unique())
    signals = export.preprocessed_signals(bids_root, unit.band, recordings, apply_notch=bool(results.config["apply_notch"]))
    transform = export.final_rate_transform(results, unit, signals, recording_inventory(bids_root), floor)
    points = calibrated_operating_points(operating_points(selection, run_dir.name), transform, z0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / CALIBRATION_SCORES, transform.scores)
    detector = detector_from_run(source_dir, name, checkpoint_dir=weights)
    return package_model(
        detector, out_dir, weights=weights, operating_points=points,
        training={
            "subjects": final["train_subjects"], "calibration_subjects": final["val_subjects"],
            "dataset": bids_root.as_posix(), "bench_unit": final["unit"], "best_epoch": final["best_epoch"],
            "epochs_rule": final["epochs_rule"], "seed": final["seed"], "deterministic": final["deterministic"],
            "n_train_windows": final["n_train_windows"], "device": final["device"],
            "note": f"final stage of the CNN trainer for {source_dir.name} (mode inner_val): trained on the training "
                    "subjects, early stopping and calibration on the inner validation subjects",
        },
        selection=block,
        calibration=calibration_block(run_dir, source_dir, z0, transform, f"<cnn_run>/runs/{unit.id}/final", final["val_subjects"]),
    )


def member_transform(package_dir: Path) -> tuple[str, RateTransform | None, float | None, str]:
    """Reads the output name and the deployment transform of a member package.

    Args:
        package_dir: Folder of the member package.

    Returns:
        (model name of its outputs, deployment transform or None, z0 or None, name of the evaluated
        run behind it).

    Raises:
        FileNotFoundError: If the package or the reference scores of its transform are missing.
        ValueError: If the stored scores do not match the transform recorded in model.yaml.
    """
    package = read_model_package(package_dir)
    name = package["params"]["model_name"]
    calibration = package.get("calibration")
    if calibration is None:
        return name, None, None, Path(package["selection"]["evaluated_run"]).name
    path = package_dir / calibration.get("scores_file", CALIBRATION_SCORES)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: rebuild the package {package_dir}.")
    transform = transform_from_record(np.load(path), calibration["transform"], str(path))
    return name, transform, float(calibration["z0"]), Path(calibration["evaluated_run"]).name


def ensemble_operating_points(operating_path: Path, ensemble: str) -> dict[str, dict[str, Any]]:
    """Returns the global operating points of an ensemble in an operating.csv of ieddet-select (keyed '<view>_<rule>').

    Args:
        operating_path: operating.csv.
        ensemble: Rater name of the ensemble.

    Returns:
        Per operating point: view, level, rule, metric, constraint, limit, bound, threshold (in
        ensemble z), min_channels and merge_s for onset views, and the out-of-sample metrics.

    Raises:
        FileNotFoundError: If the file is missing.
        KeyError: If the ensemble has no operating point there.
    """
    from ieddet.evaluation.evaluate import View

    if not operating_path.is_file():
        raise FileNotFoundError(f"{operating_path} is missing; run ieddet-select with the ensemble first.")
    table = pd.read_csv(operating_path)
    rows = table[table["rater"] == ensemble]
    if rows.empty:
        raise KeyError(f"{ensemble} has no operating point in {operating_path}.")
    points = {}
    for row in rows.to_dict("records"):
        view = str(row["view"])
        level = "onset" if view.startswith("onset_k") else "channel"
        point = {
            "view": view, "level": level, "rule": row["rule"], "metric": row["metric"],
            "constraint": None if pd.isna(row["constraint"]) else row["constraint"],
            "limit": None if pd.isna(row["limit"]) else float(row["limit"]), "bound": row["bound"],
            "threshold": float(row["threshold"]), "feasible": bool(row["feasible"]),
            "n_calibration_subjects": int(row["n_calibration_subjects"]),
            **{k: float(v) for k, v in row.items() if k.startswith("nested_") and not k.startswith("nested_threshold") and pd.notna(v)},
        }
        if level == "onset":
            point["min_channels"] = int(view[len("onset_k"):])
            point["merge_s"] = float(View(view, "onset", point["min_channels"]).merge_s)
        points[f"{view}_{row['rule']}"] = point
    return points


def parse_member(text: str) -> tuple[Path, Path]:
    """Parses a member given as <package dir>=<run dir>.

    Args:
        text: Member specification.

    Returns:
        (package folder, detections folder of the evaluated run behind it).

    Raises:
        ValueError: If the specification is malformed.
    """
    package, sep, run = text.partition("=")
    if not (sep and package and run):
        raise ValueError(f"Member {text!r}: expected <package dir>=<run dir>.")
    return Path(package), Path(run)


def package_ensemble(
    ensemble: str,
    operating_path: Path,
    members: list[tuple[Path, Path]],
    fusion: str,
    inventory: pd.DataFrame,
    operating_point: str,
    out_dir: Path,
    name: str = "ENSEMBLE",
    selection_path: Path | None = None
) -> Path:
    """Builds an ensemble package from its member packages and the evaluation of the ensemble.

    Args:
        ensemble: Rater name of the ensemble in operating.csv.
        operating_path: operating.csv of ieddet-select.
        members: (package folder, evaluated run) of every member, in fusion order.
        fusion: Fusion rule of the ensemble (a key of ieddet.ensemble.fusion.FUSIONS).
        inventory: Recording inventory of the annotated dataset (fit of the ensemble transforms).
        operating_point: Default operating point (a key of ensemble_operating_points).
        out_dir: Package folder.
        name: Model name of the package.
        selection_path: selection.json of the evaluation, recorded in the provenance, or None.

    Returns:
        Path of the written ensemble.yaml.

    Raises:
        FileNotFoundError: If a member package or the evaluation of the ensemble is missing.
        KeyError: If the operating point is not among those of the ensemble.
        ValueError: If a member package was built from another run than the given one.
    """
    from ieddet.evaluation.ensemble import member_floor
    from ieddet.evaluation.evaluate import EvalConfig, load_model_input

    points = ensemble_operating_points(operating_path, ensemble)
    if operating_point not in points:
        raise KeyError(f"Operating point {operating_point!r} is not among those of {ensemble}: {sorted(points)}.")
    minutes = float(channel_minutes_by_subject(inventory).sum())
    built_members, fitted = [], {}
    for package_dir, run_dir in members:
        member_name, deployment, z0, evaluated = member_transform(package_dir)
        if evaluated != run_dir.name:
            raise ValueError(f"{package_dir} packages {evaluated}, not {run_dir.name}, the member of {ensemble}: rebuild it.")
        run, _ = load_model_input(run_dir, inventory, EvalConfig())
        scores = run.scored.loc[run.scored["subject"].isin(inventory["subject"]), "prob"].to_numpy(dtype=float)
        transform = RateTransform.fit(scores, minutes, member_floor(run))
        fitted[member_name] = {"evaluated_run": run_dir.as_posix(), "package": package_dir.as_posix()}
        relative = Path(os.path.relpath(package_dir.resolve(), out_dir.resolve())).as_posix()
        built_members.append(ensemble_package.EnsembleMember(name=member_name, package=relative, ensemble=transform,
                                                             deployment=deployment, z0=z0))
    provenance = {
        "evaluated_ensemble": ensemble, "source": SELECTION_SOURCE, "operating_file": operating_path.as_posix(),
        "members": fitted, "fitting_subjects": sorted(inventory["subject"].unique()), "fitting_channel_minutes": minutes,
        "note": "ensemble transforms fitted once on all subjects of the evaluated member runs and held fixed; the "
                "evaluation fitted them on the other subjects of every subject",
    }
    if selection_path is not None:
        provenance |= {"selection_file": selection_path.as_posix(), "selection_date": load_selection(selection_path)["created"]}
    built = ensemble_package.EnsemblePackage(
        name=name, members=tuple(built_members), fusion=fusion,
        operating_points=points, default_operating_point=operating_point, provenance=provenance,
    )
    return ensemble_package.write_package(built, out_dir)


def parse_source(text: str) -> tuple[str, Path]:
    """Parses a manifest source given as label=path.

    Args:
        text: Source specification.

    Returns:
        (label, path).

    Raises:
        ValueError: If the specification is malformed.
    """
    label, sep, path = text.partition("=")
    if not (sep and label and path):
        raise ValueError(f"Source {text!r}: expected label=path.")
    return label, Path(path)


def main(argv: list[str] | None = None) -> None:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(prog="ieddet-package", description="Build a pretrained package from an evaluated run.")
    sub = parser.add_subparsers(dest="package", required=True)
    detectors = {}
    for kind, default_name, text in (("envelope", "Envelope", "scored Envelope run"), ("lgbm", "LGBM", "calibrated LightGBM run"),
                                     ("cnn", "CNN", "calibrated CNN run")):
        p = sub.add_parser(kind, help=f"Package of a {text}.")
        p.add_argument("--run", type=Path, required=True, help=f"Detections folder of the {text}.")
        p.add_argument("--selection", type=Path, required=True, help="selection.json of ieddet-select.")
        p.add_argument("--out", type=Path, required=True, help="Package folder.")
        p.add_argument("--name", default=default_name, help=f"Model name of the package (default {default_name}).")
        detectors[kind] = p
    for kind in ("lgbm", "cnn"):
        detectors[kind].add_argument("--bids-root", type=Path, required=True, help="Annotated BIDS dataset of the run.")
    detectors["lgbm"].add_argument("--base-dir", type=Path, help="Directory of the relative checkpoint root of the run (default: working directory).")
    detectors["cnn"].add_argument("--cnn-run", type=Path, required=True, help="Work directory of the leave-one-subject-out CNN run.")
    ens = sub.add_parser("ensemble", help="Package of an ensemble of member packages.")
    ens.add_argument("--ensemble", required=True, help="Rater name of the ensemble in operating.csv.")
    ens.add_argument("--operating", type=Path, required=True, help="operating.csv of ieddet-select --views high_certainty.")
    ens.add_argument("--member", action="append", required=True, metavar="PACKAGE_DIR=RUN_DIR",
                     help="Member package and the evaluated run behind it, in fusion order (repeat).")
    ens.add_argument("--fusion", required=True, choices=sorted(FUSIONS), help="Fusion rule of the ensemble.")
    ens.add_argument("--bids-root", type=Path, required=True, help="Annotated BIDS dataset of the evaluation.")
    ens.add_argument("--operating-point", required=True, help="Default operating point, <view>_<rule>.")
    ens.add_argument("--selection", type=Path, help="selection.json of the evaluation (recorded in the provenance).")
    ens.add_argument("--out", type=Path, required=True, help="Package folder.")
    ens.add_argument("--name", default="ENSEMBLE", help="Model name of the package (default ENSEMBLE).")
    man = sub.add_parser("manifest", help="Freeze built packages in <root>/MANIFEST.json.")
    man.add_argument("--root", type=Path, required=True, help="Folder of the packages.")
    man.add_argument("--packages", nargs="+", required=True, help="Package folder names under the root.")
    man.add_argument("--source", action="append", default=[], metavar="LABEL=PATH", help="Source file to record (repeat).")
    man.add_argument("--note", default="", help="Free text stored with the manifest.")
    args = parser.parse_args(argv)

    if args.package == "manifest":
        from ieddet.utils import manifest

        try:
            sources = dict(parse_source(text) for text in args.source)
        except ValueError as error:
            parser.error(str(error))
        path = manifest.write_manifest(args.root, args.packages, sources, Path(__file__).parent, note=args.note)
        print(f"Manifest written: {path} ({len(args.packages)} packages)")
        return
    if args.package == "envelope":
        path = package_envelope(args.run, args.selection, args.out, args.name)
    elif args.package == "lgbm":
        path = package_lgbm(args.run, args.selection, recording_inventory(args.bids_root), args.out, args.name, args.base_dir)
    elif args.package == "cnn":
        path = package_cnn(args.run, args.selection, args.bids_root, args.cnn_run, args.out, args.name)
    else:
        try:
            members = [parse_member(text) for text in args.member]
        except ValueError as error:
            parser.error(str(error))
        path = package_ensemble(args.ensemble, args.operating, members, args.fusion, recording_inventory(args.bids_root),
                                args.operating_point, args.out, args.name, args.selection)
    print(f"Package written: {path}")


if __name__ == "__main__":
    main()
