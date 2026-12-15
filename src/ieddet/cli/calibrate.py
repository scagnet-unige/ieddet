"""Calibrates a leave-one-subject-out run on the detection-rate scale (ieddet.calibration).

Usage (docs/TRAINING.md):

    ieddet-calibrate lgbm --output-root <dir> --run LGBM_LOSO --bids-root <dir> [--name LGBM_LOSO_z]
    ieddet-calibrate cnn --cnn-run <work dir> --unit <unit id> --output-root <dir> --bids-root <dir>
                         [--raw-name CNN_LOSO] [--name CNN_LOSO_z]

Every fold model of a leave-one-subject-out run gets the detection-rate transform fitted on the
candidates it scored for its inner calibration subjects, and the run is written again, as the run
<name>, with every score mapped through the transform of the fold model that produced it and
clipped at the common floor z0 of the transforms (calibration.write_rate_run). Scores of
different fold models then share one scale, z = -log10 of the detection rate, and ieddet-select
chooses one global threshold per operating point on them.

- lgbm: the scored run output_root/detections/<run> of ieddet-train lgbm with a fold file. The
  reference outputs of every fold are read from the checkpoint root recorded in its params.json
  (relative to --base-dir, by default the working directory).
- cnn: the leave-one-subject-out CNN run in --cnn-run (ieddet-train cnn). Its held-out
  probabilities are first exported as the scored run <raw-name> (training.cnn.export,
  thresholded outputs at --prob-threshold, candidates down to --score-floor), with the
  signals of --bids-root for the peak alignment; the transforms are fitted on the candidates of
  the inner validation subjects of every fold.

The thresholded outputs of the calibrated run use --threshold (in z, default 0.0, one detection
per channel-minute of the reference). Existing calibrated outputs are replaced.
"""
import argparse
from pathlib import Path
from typing import Any

# Defaults of the runs behind pretrained/
DEFAULT_Z_THRESHOLD: float = 0.0
DEFAULT_PROB_THRESHOLD: float = 0.5


def calibrate_lgbm(
    output_root: Path, run: str, name: str, bids_root: Path, threshold: float, base_dir: Path | None = None
) -> dict[str, Any]:
    """Writes the detection-rate copy of a LightGBM run with inner folds.

    Args:
        output_root: Root holding detections/<run> (and receiving the calibrated run).
        run: Scored run of ieddet-train lgbm.
        name: Name of the calibrated run.
        bids_root: Annotated BIDS dataset (inventory of the channel-minutes).
        threshold: Threshold in z of the thresholded outputs.
        base_dir: Directory the relative checkpoint root of the run refers to; None for the working
            directory.

    Returns:
        The calibration summary: source run, z0 and the number of fold transforms.
    """
    from ieddet.calibration import INNER_FOLD_REFERENCE, inner_fold_transforms, write_rate_run
    from ieddet.ensemble.transform import common_floor
    from ieddet.utils.bids import recording_inventory

    transforms = inner_fold_transforms(output_root / "detections" / run, recording_inventory(bids_root), base_dir)
    z0 = common_floor(transforms)
    write_rate_run(output_root, run, name, transforms, z0, threshold,
                   extra_params={"reference": INNER_FOLD_REFERENCE}, overwrite=True)
    return {"source_run": run, "z0": z0, "n_transforms": len(transforms)}


def calibrate_cnn(
    cnn_run: Path,
    unit_name: str,
    output_root: Path,
    raw_name: str,
    name: str,
    bids_root: Path,
    prob_threshold: float,
    threshold: float,
    score_floor: float | None = None,
    cache_dir: Path | None = None,
    overwrite: bool = False
) -> dict[str, Any]:
    """Exports a leave-one-subject-out CNN run as a scored run and writes its detection-rate copy.

    Args:
        cnn_run: Work directory of the run (results/ and runs/).
        unit_name: Unit id or rater name of the run.
        output_root: Root receiving detections/<raw_name> and detections/<name>.
        raw_name: Name of the exported run (raw probabilities).
        name: Name of the calibrated run.
        bids_root: Annotated BIDS dataset classified by the run.
        prob_threshold: Probability threshold of the thresholded outputs of the exported run.
        threshold: Threshold in z of the thresholded outputs of the calibrated run.
        score_floor: Lowest probability kept as a candidate; None for export.DEFAULT_FLOOR.
        cache_dir: Cache folder of the candidate events of the inner validation subjects, or None.
        overwrite: Whether existing outputs of the exported run are replaced.

    Returns:
        The calibration summary: source run, z0 and the number of fold transforms.
    """
    from ieddet.ensemble.transform import common_floor
    from ieddet.training.cnn import export
    from ieddet.utils.bids import recording_inventory

    floor = export.DEFAULT_FLOOR if score_floor is None else score_floor
    results = export.load_bench_results(cnn_run)
    unit = results.unit(unit_name)
    signals = export.preprocessed_signals(bids_root, unit.band, apply_notch=bool(results.config["apply_notch"]))
    export.export_loso_unit(results, unit, signals, output_root, raw_name, prob_threshold, score_floor=floor, overwrite=overwrite)
    transforms = export.loso_rate_transforms(results, unit, signals, recording_inventory(bids_root), cache_dir, floor)
    export.export_loso_rate_run(results, transforms, output_root, raw_name, name, threshold, overwrite=True)
    return {"source_run": raw_name, "z0": common_floor(transforms), "n_transforms": len(transforms)}


def main(argv: list[str] | None = None) -> None:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(prog="ieddet-calibrate", description="Calibrate a leave-one-subject-out run on the detection-rate scale.")
    sub = parser.add_subparsers(dest="detector", required=True)
    lgbm = sub.add_parser("lgbm", help="LightGBM run with inner folds (ieddet-train lgbm).")
    lgbm.add_argument("--run", required=True, help="Scored run under <output-root>/detections (e.g. LGBM_LOSO).")
    lgbm.add_argument("--name", help="Calibrated run (default: <run>_z).")
    lgbm.add_argument("--base-dir", type=Path, help="Directory of the relative checkpoint root of the run (default: working directory).")
    cnn = sub.add_parser("cnn", help="Leave-one-subject-out CNN run (ieddet-train cnn).")
    cnn.add_argument("--cnn-run", type=Path, required=True, help="Work directory of the CNN run (results/ and runs/).")
    cnn.add_argument("--unit", required=True, help="Unit of the run (e.g. 1-100Hz/cwt_nv4/channel_minmax/bce).")
    cnn.add_argument("--raw-name", default="CNN_LOSO", help="Exported run of raw probabilities (default CNN_LOSO).")
    cnn.add_argument("--name", help="Calibrated run (default: <raw-name>_z).")
    cnn.add_argument("--prob-threshold", type=float, default=DEFAULT_PROB_THRESHOLD,
                     help=f"Probability threshold of the exported run (default {DEFAULT_PROB_THRESHOLD}).")
    cnn.add_argument("--score-floor", type=float, help="Lowest probability kept as a candidate (default 0.01).")
    cnn.add_argument("--cache-dir", type=Path, help="Cache folder of the candidate events of the inner validation subjects.")
    cnn.add_argument("--overwrite", action="store_true", help="Replace existing outputs of the exported run.")
    for p in (lgbm, cnn):
        p.add_argument("--output-root", type=Path, required=True, help="Root holding derivatives/ and detections/.")
        p.add_argument("--bids-root", type=Path, required=True, help="Annotated BIDS dataset of the run.")
        p.add_argument("--threshold", type=float, default=DEFAULT_Z_THRESHOLD,
                       help=f"Threshold in z of the thresholded outputs (default {DEFAULT_Z_THRESHOLD}).")
    args = parser.parse_args(argv)

    if args.detector == "lgbm":
        name = args.name or f"{args.run}_z"
        summary = calibrate_lgbm(args.output_root, args.run, name, args.bids_root, args.threshold, args.base_dir)
    else:
        name = args.name or f"{args.raw_name}_z"
        summary = calibrate_cnn(args.cnn_run, args.unit, args.output_root, args.raw_name, name, args.bids_root,
                                args.prob_threshold, args.threshold, args.score_floor, args.cache_dir, args.overwrite)
    print(f"Calibrated run written: {args.output_root / 'detections' / name} (source {summary['source_run']}, "
          f"z0 = {summary['z0']:.4f}, {summary['n_transforms']} fold transforms)")


if __name__ == "__main__":
    main()
