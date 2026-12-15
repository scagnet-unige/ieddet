"""Classifies the recordings of a BIDS dataset with a pretrained detector package.

Usage:

    ieddet-classify --model pretrained/cnn --bids-root <bids dir> --output <output dir>
        [--subjects sub-01 sub-02] [--scored] [--operating-point channel_sens_fpch7] [--threshold 0.95]
        [--model-name NAME] [--device cpu] [--overwrite] [--n-jobs 4] [--max-memory-gb 8]
    ieddet-classify --model pretrained/cnn --list-operating-points

The command works from any working directory (also as python -m ieddet.cli.classify). A relative
--model path is resolved against the working directory, then against the checkout of an editable
install, so '--model pretrained/lgbm' finds the packaged models from anywhere in that case. Outputs: <output>/derivatives/<model_name>/ (BIDS events TSV and sidecar per
recording) and <output>/detections/<model_name>/ (detections JSON, params.json and provenance;
with --scored also the candidate events and epoch scores). An onset operating point (e.g.
onset_k2_f1) also writes <prefix>_onsets.tsv per recording: events of all channels collapsed
into onsets seen on at least k channels. Recordings of any length are classified: long
recordings and recordings that do not fit in memory are processed in blocks and merged into one
output set per recording; --n-jobs and --max-memory-gb set the worker
processes and the memory of the run without changing the outputs. An ensemble package
(pretrained/ensemble, holding ensemble.yaml) runs its member packages in scored mode and writes the
fused run under <output>/detections/<ensemble name>/ and <output>/derivatives/<ensemble name>/
(ieddet.ensemble.package); --threshold and --scored do not apply to it. See docs/CLASSIFY.md.

The detector modules are imported when a package needs them, so --help and
--list-operating-points load neither LightGBM nor PyTorch.
"""
import argparse
import sys
from pathlib import Path

from ieddet.ensemble import package as ensemble_package
from ieddet.pipelines.classify import classify, read_model_package, resolve_operating_point
from ieddet.utils.paths import REPO_ROOT


def resolve_model_dir(path: str) -> Path:
    """Resolves the package folder of the --model argument.

    Args:
        path: Package folder as given on the command line.

    Returns:
        The path as given when it exists or is absolute, otherwise the path in the checkout of an
        editable install when it exists there, otherwise the path as given (reported as missing by
        the reader of the package).
    """
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    in_checkout = REPO_ROOT / candidate
    return in_checkout if in_checkout.exists() else candidate


def list_operating_points(model_dir: Path) -> None:
    """Prints the operating points of a package.

    Each point is printed with its threshold (and, for a calibrated rater, the threshold in z it
    maps) and the pooled metrics at that threshold on the calibration subjects of the evaluation
    (calibration_* of model.yaml).

    Args:
        model_dir: Package folder.
    """
    if ensemble_package.is_ensemble_package(model_dir):
        ensemble = ensemble_package.read_ensemble_package(model_dir)
        print(f"{model_dir}: {ensemble.fusion} fusion of {', '.join(m.name for m in ensemble.members)}, default operating point "
              f"{ensemble.default_operating_point}; thresholds in ensemble z, metrics out of sample over the evaluated subjects")
        for name, point in ensemble.operating_points.items():
            metrics = ", ".join(f"{k.removeprefix('nested_')}={point[k]:.3f}" for k in ("nested_sensitivity", "nested_ppv", "nested_f1") if k in point)
            k = f", k={point['min_channels']}" if point.get("level") == "onset" else ""
            print(f"  {name:<22} z={point['threshold']:<8.4g} {point.get('view', '')}{k}  ({metrics})")
        return
    package = read_model_package(model_dir)
    default, _ = resolve_operating_point(package)
    points = package.get("operating_points") or {}
    if not points:
        print(f"{model_dir}: no operating points; threshold {package['threshold']}")
        return
    print(f"{model_dir}: {package['detector']}, default operating point {default}; metrics pooled at each threshold over the evaluation's calibration subjects")
    for name, point in points.items():
        metrics = ", ".join(f"{k.removeprefix('calibration_')}={point[k]:.3f}" for k in ("calibration_sensitivity", "calibration_ppv", "calibration_f1", "calibration_fp_per_rec_min") if k in point)
        k = f", k={point['min_channels']}" if point.get("level") == "onset" else ""
        z = f" z={point['z_threshold']:<6.3g}" if "z_threshold" in point else ""
        print(f"  {name:<22} threshold={point['threshold']:<10.6g}{z} {point.get('view', '')}{k}  ({metrics})")


def main(argv: list[str] | None = None) -> int:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        The exit code: 1 when a recording failed, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Detect interictal epileptiform discharges in BIDS iEEG recordings with a pretrained model.")
    parser.add_argument("--model", required=True, help="Pretrained package folder holding model.yaml (or ensemble.yaml), e.g. pretrained/cnn.")
    parser.add_argument("--bids-root", help="Root of the BIDS dataset to classify.")
    parser.add_argument("--output", help="Output root receiving derivatives/ and detections/.")
    parser.add_argument("--operating-point", help="Operating point of the package (see --list-operating-points); default: the package default.")
    parser.add_argument("--list-operating-points", action="store_true", help="Print the operating points of the package and exit.")
    parser.add_argument("--subjects", nargs="+", help="Classify only these subjects (sub-01 or 01).")
    parser.add_argument("--scored", action="store_true", help="Also write candidate events and epoch scores (events at any threshold can be rebuilt later).")
    parser.add_argument("--threshold", type=float, help="Decision threshold overriding the package default (k_val for Envelope).")
    parser.add_argument("--model-name", help="Output model name overriding the package name (use a new name with a new threshold).")
    parser.add_argument("--device", help="Compute device, e.g. cpu or cuda (CNN only; default: CUDA when available).")
    parser.add_argument("--overwrite", action="store_true", help="Recompute recordings that already have outputs.")
    parser.add_argument("--n-jobs", type=int, help="Worker processes scoring the blocks of one long recording (default 1).")
    parser.add_argument("--max-memory-gb", type=float, help="Memory available to the run in GB (default: half of the available memory).")
    args = parser.parse_args(argv)

    model_dir = resolve_model_dir(args.model)
    if args.list_operating_points:
        list_operating_points(model_dir)
        return 0
    if not args.bids_root or not args.output:
        parser.error("--bids-root and --output are required to classify")
    if ensemble_package.is_ensemble_package(model_dir):
        if args.threshold is not None:
            parser.error("--threshold does not apply to an ensemble package; choose an --operating-point")
        result = ensemble_package.classify_ensemble(
            model_dir, args.bids_root, args.output, subjects=args.subjects, operating_point=args.operating_point,
            model_name=args.model_name, device=args.device, overwrite=args.overwrite, n_jobs=args.n_jobs,
            max_memory_gb=args.max_memory_gb,
        )
        if result["fused"] is not None:
            fused = result["fused"]
            print(f"Fused run {fused['model_name']} at {fused['operating_point']} (z >= {fused['threshold']:.4g}): "
                  f"{fused['n_events']} events in {len(fused['recordings'])} recordings.")
        return 1 if result["failed"] else 0
    summary = classify(
        model_dir, args.bids_root, args.output, subjects=args.subjects, scored=args.scored,
        threshold=args.threshold, model_name=args.model_name, device=args.device, overwrite=args.overwrite,
        operating_point=args.operating_point, n_jobs=args.n_jobs, max_memory_gb=args.max_memory_gb,
    )
    if summary["onsets"]:
        print(f"Onset events written for {len(summary['onsets'])} recordings.")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
