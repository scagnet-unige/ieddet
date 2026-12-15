"""Selects the operating points of scored runs and ensembles on an annotated dataset.

Usage (docs/TRAINING.md):

    ieddet-select --bids-root <dir> --detections-root <dir> --runs Envelope LGBM_LOSO_z CNN_LOSO_z --out <dir>
    ieddet-select --bids-root <dir> --detections-root <dir> --views high_certainty
                  --ensemble ENS_min_Env_LGBM_CNN=min:Envelope,LGBM_LOSO_z,CNN_LOSO_z --out <dir>

Every run (and every ensemble) is evaluated against the annotations of the dataset (the
derivatives/*_interpretation.tsv files, evaluation.loading.ground_truth_from_bids) by
evaluation.evaluate. For every view and rule the global threshold is the one that optimizes the
rule's metric pooled over the calibration subjects of the run (every subject, except the
test_subjects of its params.json); the out-of-sample metrics of the selection itself are the
nested ones, each subject evaluated at the threshold selected on the other subjects.

Views (--views):
- standard: the channel view and the onset views k = 1, 2, 3, each with the best-F1, high-precision
  (PPV with sensitivity >= 0.4) and high-sensitivity rules (evaluate.DEFAULT_VIEWS);
- high_certainty: the channel and onset_k1 views with the high-certainty rules added
  (evaluate.HIGH_CERTAINTY_VIEWS), those of the ensemble packages.

An ensemble NAME=fusion:member,member,... fuses the candidates of scored runs on the
detection-rate scale (evaluation.ensemble.ensemble_input; fusion min, mean or median), with the
transform of every member fitted on the other subjects of each subject. Its members are loaded
without epoch scores.

Outputs in --out:
- selection.json: the settings and, per run and ensemble, the calibration and test subjects and
  every operating point (evaluate.operating_points), read by ieddet-package for the detectors;
- operating.csv: the operating-point table of the evaluation, read by ieddet-package for the
  ensembles.
"""
import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from ieddet.utils.io import _atomic_write, write_json_atomic

if TYPE_CHECKING:
    from ieddet.evaluation.evaluate import EvalResults

SELECTION_FILE: str = "selection.json"
OPERATING_FILE: str = "operating.csv"
VIEW_SETS: tuple[str, ...] = ("standard", "high_certainty")
SELECTION_RULE: str = (
    "global threshold of every view and rule selected on the calibration subjects of each model (maximal pooled metric "
    "under the rule's constraint, ties to the highest threshold)"
)


def parse_ensemble(text: str) -> tuple[str, str, list[str]]:
    """Parses an ensemble given as NAME=fusion:member,member,...

    Args:
        text: Ensemble specification.

    Returns:
        (name, fusion, members).

    Raises:
        ValueError: If the specification is malformed or names fewer than two members.
    """
    name, sep, rest = text.partition("=")
    fusion, sep2, members = rest.partition(":")
    names = [m for m in members.split(",") if m]
    if not (sep and sep2 and name and fusion) or len(names) < 2:
        raise ValueError(f"Ensemble {text!r}: expected NAME=fusion:member,member[,...].")
    return name, fusion, names


def select(
    bids_root: str | Path,
    detections_root: str | Path,
    runs: list[str],
    ensembles: list[tuple[str, str, list[str]]],
    views: str = "standard",
    cache_dir: str | Path | None = None
) -> tuple[dict[str, Any], "EvalResults"]:
    """Evaluates the runs and ensembles and returns their operating points.

    Args:
        bids_root: Annotated BIDS dataset (recordings and annotations).
        detections_root: Folder holding one scored run per name.
        runs: Scored runs to evaluate.
        ensembles: Ensembles (name, fusion, members) of scored runs.
        views: Name of VIEW_SETS.
        cache_dir: Folder caching the threshold counts, or None.

    Returns:
        The contents of selection.json and the evaluation results (EvalResults; its operating table
        is operating.csv).

    Raises:
        ValueError: With nothing to evaluate, an unknown view set, or annotations outside the
            recordings of the dataset.
    """
    from ieddet.evaluation import evaluate
    from ieddet.evaluation.ensemble import ensemble_input
    from ieddet.evaluation.loading import ground_truth_from_bids
    from ieddet.utils.bids import recording_inventory, validate_raters

    if not runs and not ensembles:
        raise ValueError("Nothing to evaluate: give --runs or --ensemble.")
    if views not in VIEW_SETS:
        raise ValueError(f"Unknown view set {views!r}; expected one of {VIEW_SETS}.")
    config = evaluate.EvalConfig(views=evaluate.DEFAULT_VIEWS if views == "standard" else evaluate.HIGH_CERTAINTY_VIEWS)
    inventory = recording_inventory(bids_root)
    gt = ground_truth_from_bids(bids_root)
    outside = validate_raters(gt, inventory)
    if len(outside):
        raise ValueError(f"{len(outside)} annotations lie outside the recordings of {bids_root}.")

    detections_root = Path(detections_root)
    models = [evaluate.load_model_input(detections_root / name, inventory, config)[0] for name in runs]
    member_names = sorted({m for _, _, members in ensembles for m in members})
    loaded = {name: replace(evaluate.load_model_input(detections_root / name, inventory, config)[0], epoch_scores=None)
              for name in member_names}
    models += [ensemble_input(name, [loaded[m] for m in members], inventory, fusion=fusion) for name, fusion, members in ensembles]
    results = evaluate.evaluate_models(gt, models, inventory, config, cache_dir=cache_dir, verbose=False)

    selection = {
        "created": date.today().isoformat(),
        "rule": SELECTION_RULE,
        "bids_root": Path(bids_root).as_posix(),
        "detections_root": detections_root.as_posix(),
        "views": views,
        "config": config.to_dict(),
        "ensembles": {name: {"fusion": fusion, "members": members} for name, fusion, members in ensembles},
        "models": {
            rater: {
                "n_calibration_subjects": int(results.operating_point(rater, config.views[0].name, config.views[0].rules[0].name)["n_calibration_subjects"]),
                "test_subjects": results.test_subjects[rater],
                "operating_points": evaluate.operating_points(results, rater),
            }
            for rater in [*runs, *(name for name, _, _ in ensembles)]
        },
    }
    return selection, results


def write_selection(selection: dict[str, Any], operating: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Writes selection.json and operating.csv.

    Args:
        selection: Contents of selection.json.
        operating: Operating-point table.
        out_dir: Destination folder (created when missing).

    Returns:
        The written paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection_path = Path(write_json_atomic(out_dir / SELECTION_FILE, selection))
    operating_path = out_dir / OPERATING_FILE
    _atomic_write(operating_path, lambda f: operating.to_csv(f, index=False), newline="")
    return [selection_path, operating_path]


def main(argv: list[str] | None = None) -> None:
    """Runs the command-line interface.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(prog="ieddet-select", description="Select the operating points of scored runs and ensembles.")
    parser.add_argument("--bids-root", type=Path, required=True, help="Annotated BIDS dataset (derivatives/*_interpretation.tsv).")
    parser.add_argument("--detections-root", type=Path, required=True, help="Folder holding the scored runs (<output root>/detections).")
    parser.add_argument("--runs", nargs="+", default=[], help="Scored runs to evaluate.")
    parser.add_argument("--ensemble", action="append", default=[], metavar="NAME=fusion:m1,m2[,...]",
                        help="Ensemble of scored runs (repeatable); fusion min, mean or median.")
    parser.add_argument("--views", default="standard", choices=VIEW_SETS, help="Views and rules of the selection (default standard).")
    parser.add_argument("--cache-dir", type=Path, help="Cache folder of the threshold counts.")
    parser.add_argument("--out", type=Path, required=True, help="Folder receiving selection.json and operating.csv.")
    args = parser.parse_args(argv)
    try:
        ensembles = [parse_ensemble(text) for text in args.ensemble]
    except ValueError as error:
        parser.error(str(error))
    selection, results = select(args.bids_root, args.detections_root, args.runs, ensembles, args.views, args.cache_dir)
    for path in write_selection(selection, results.operating, args.out):
        print(f"Written {path}")


if __name__ == "__main__":
    main()
