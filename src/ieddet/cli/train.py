"""Trains a detector, or writes a fold file: the first step from an annotated dataset to a package.

Usage (docs/TRAINING.md):

    ieddet-train envelope --config configs/train_envelope.yaml
    ieddet-train lgbm --config configs/train_lgbm.yaml [--stage all] [--variants NAME ...]
    ieddet-train cnn --config configs/train_cnn.yaml [--stage all] [trainer options]
    ieddet-train folds --bids-root <dir> --out <fold file> [--n-inner 4] [--seed 0]
    ieddet-train folds --cnn-run <work dir> --unit <unit id> --out <fold file>

- envelope: the Envelope detector is unsupervised; its "training" is one scored run of the
  annotated dataset down to its score floor, from which ieddet-select chooses the thresholds.
- lgbm: leave-one-subject-out runs of LGBMDetector (ieddet.training.lgbm.run); with a fold file
  (loso.folds), every fold model also scores its inner calibration subjects and the final stage
  trains the deployment model (the input of ieddet-calibrate lgbm and ieddet-package lgbm).
- cnn: the stages of the CNN trainer (ieddet.training.cnn.run); the arguments after 'cnn' are
  passed to it unchanged.
- folds: writes a fold file (ieddet.training.folds) from the annotated channel events of a BIDS
  dataset, or from a leave-one-subject-out CNN run (the folds LightGBM shares with the CNN).

Relative paths of the configurations are resolved against the working directory.
"""
import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# Keys of the Envelope configuration
ENVELOPE_KEYS: frozenset[str] = frozenset({"bids_root", "output_root", "params"})


def read_envelope_config(path: str | Path) -> dict[str, Any]:
    """Reads and checks the configuration of the scored Envelope run.

    Args:
        path: YAML file with bids_root, output_root and params (EnvelopeDetector constructor
            arguments, model_name included).

    Returns:
        The configuration.

    Raises:
        ValueError: If keys are missing or unknown, or params is not a mapping with a model_name.
    """
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if set(raw) != ENVELOPE_KEYS:
        raise ValueError(f"{path}: expected the keys {sorted(ENVELOPE_KEYS)}, got {sorted(raw)}.")
    if not isinstance(raw["params"], dict) or "model_name" not in raw["params"]:
        raise ValueError(f"{path}: params must be a mapping of EnvelopeDetector arguments with a model_name.")
    return raw


def train_envelope(config_path: str | Path) -> Path:
    """Runs the scored Envelope detector on the annotated dataset of a configuration.

    Existing complete outputs are kept (predict_dataset skips them).

    Args:
        config_path: Envelope configuration (read_envelope_config).

    Returns:
        The detections folder of the run.
    """
    from ieddet.detectors.envelope import EnvelopeDetector

    config = read_envelope_config(config_path)
    detector = EnvelopeDetector(**config["params"])
    detector.predict_dataset(config["bids_root"], config["output_root"], scored=True)
    return Path(config["output_root"]) / "detections" / detector.model_name


def write_folds(args: argparse.Namespace) -> Path:
    """Writes the fold file requested on the command line.

    Args:
        args: Parsed arguments of the folds command.

    Returns:
        The written fold file.
    """
    from ieddet.training.folds import bids_fold_file, write_fold_file

    if args.cnn_run is not None:
        from ieddet.training.cnn.export import cnn_fold_file, load_bench_results

        results = load_bench_results(args.cnn_run)
        content = cnn_fold_file(results, results.unit(args.unit))
    else:
        content = bids_fold_file(args.bids_root, args.n_inner, args.seed)
    return write_fold_file(content, args.out)


def main(argv: list[str] | None = None) -> None:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    # The trainers parse their own arguments
    if argv and argv[0] == "lgbm":
        from ieddet.training.lgbm.run import main as lgbm_main

        lgbm_main(argv[1:])
        return
    if argv and argv[0] == "cnn":
        from ieddet.training.cnn.run import main as cnn_main

        cnn_main(argv[1:])
        return
    parser = argparse.ArgumentParser(prog="ieddet-train", description="Train a detector, or write a fold file.")
    sub = parser.add_subparsers(dest="detector", required=True)
    envelope = sub.add_parser("envelope", help="Scored Envelope run of the annotated dataset.")
    envelope.add_argument("--config", required=True, help="YAML configuration (e.g. configs/train_envelope.yaml).")
    sub.add_parser("lgbm", help="LightGBM leave-one-subject-out training (ieddet-train lgbm --help).")
    sub.add_parser("cnn", help="CNN trainer stages (ieddet-train cnn --help).")
    folds = sub.add_parser("folds", help="Write a fold file of the leave-one-subject-out scheme.")
    source = folds.add_mutually_exclusive_group(required=True)
    source.add_argument("--bids-root", type=Path, help="Annotated BIDS dataset: strata of its annotated channel events.")
    source.add_argument("--cnn-run", type=Path, help="Work directory of a leave-one-subject-out CNN run: its folds.")
    folds.add_argument("--unit", help="With --cnn-run: unit of the final model (e.g. 1-100Hz/cwt_nv4/channel_minmax/bce).")
    folds.add_argument("--n-inner", type=int, default=4, help="With --bids-root: inner subjects per fold (default 4).")
    folds.add_argument("--seed", type=int, default=0, help="With --bids-root: base seed of the inner draws (default 0).")
    folds.add_argument("--out", type=Path, required=True, help="Fold file to write (JSON).")
    args = parser.parse_args(argv)

    if args.detector == "envelope":
        print(f"Scored run written: {train_envelope(args.config)}")
    else:
        if args.cnn_run is not None and not args.unit:
            parser.error("folds --cnn-run needs --unit.")
        print(f"Fold file written: {write_folds(args)}")


if __name__ == "__main__":
    main()
