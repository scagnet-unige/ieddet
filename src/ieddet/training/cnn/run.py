"""Command line of the CNN trainer, installed as ieddet-train cnn.

    ieddet-train cnn --config <yaml> --stage all
    ieddet-train cnn --config <yaml> --stage final [--tf-modes cwt_nv4 --norms channel_minmax --losses bce]

'all' runs the stages cache, train, predict and report in order; the final stage (deployment model
of the selected configuration) runs only when requested. The YAML configuration
(ieddet.training.cnn.config, docs/TRAINING.md) sets the dataset, the work directory, the folds
(subject-wise K folds, or one fold per subject with inner validation subjects), the grid of units and
the training and inference settings; its relative paths are resolved against the working directory,
so configs/train_cnn.yaml runs from the repository root. Stages are resumable: completed outputs
are detected and skipped, so an interrupted run continues where it stopped when the same command
is issued again. A GPU server without the console scripts runs the same command as
python -m ieddet.training.cnn.run.
"""
import argparse
import json
import logging
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import yaml

from ieddet.training.cnn.cache import run_cache
from ieddet.training.cnn.config import TrainConfig
from ieddet.training.cnn.final import run_final
from ieddet.training.cnn.infer import run_predict
from ieddet.training.cnn.report import run_report
from ieddet.training.cnn.train import fold_description, run_train, set_cublas_workspace

STAGES: dict[str, Callable[[TrainConfig], Any]] = {
    "cache": run_cache,
    "train": run_train,
    "predict": run_predict,
    "report": run_report,
}

# Stages run only when requested by name, never by '--stage all'
EXTRA_STAGES: dict[str, Callable[[TrainConfig], Any]] = {
    "final": run_final,
}


def setup_logging(work_dir: Path) -> logging.Logger:
    """Configures the logger of the benchmark, writing to the console and to the log file of work_dir.

    Args:
        work_dir: Work directory (created when missing).

    Returns:
        The 'cnn_bench' logger.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cnn_bench")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(work_dir / "bench.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def copy_log_to_results(cfg: TrainConfig) -> None:
    """Copies bench.log into results/ again, so the downloaded log includes the end of the run.

    Args:
        cfg: Benchmark configuration.
    """
    if cfg.results_dir.exists() and (cfg.work_dir / "bench.log").exists():
        for handler in logging.getLogger("cnn_bench").handlers:
            handler.flush()
        shutil.copy2(cfg.work_dir / "bench.log", cfg.results_dir / "bench.log")


def write_provenance(cfg: TrainConfig) -> None:
    """Stores the resolved configuration and the software and hardware environment.

    Args:
        cfg: Benchmark configuration.
    """
    with open(cfg.work_dir / "config_resolved.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    with open(cfg.work_dir / "env.json", "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)


def run(
    config_path: str | Path,
    stages: list[str],
    bands: list[str] | None = None,
    tf_modes: list[str] | None = None,
    norm_modes: list[str] | None = None,
    losses: list[str] | None = None
) -> TrainConfig:
    """Runs the given stages in order on the (optionally filtered) grid.

    Args:
        config_path: YAML configuration.
        stages: Stage names (STAGES or EXTRA_STAGES).
        bands: Band ids to keep, or None.
        tf_modes: TF variants to keep, or None.
        norm_modes: Normalization modes to keep, or None.
        losses: Losses to keep, or None.

    Returns:
        The filtered configuration.
    """
    cfg = TrainConfig.from_yaml(config_path).filtered(bands, tf_modes, norm_modes, losses)
    # cuBLAS reads its workspace setting once, when CUDA is first used by any stage
    set_cublas_workspace(cfg)
    logger = setup_logging(cfg.work_dir)
    write_provenance(cfg)
    logger.info(f"Grid: {len(cfg.units())} units x {fold_description(cfg)}; test subjects {list(cfg.test_subjects)}")
    for stage in stages:
        logger.info(f"Stage '{stage}' started")
        (STAGES | EXTRA_STAGES)[stage](cfg)
        logger.info(f"Stage '{stage}' finished")
    if "report" in stages:
        copy_log_to_results(cfg)
    return cfg


def main(argv: list[str] | None = None) -> None:
    """Parses the command-line arguments and runs the selected stage.

    Args:
        argv: Command-line arguments; None reads sys.argv.
    """
    parser = argparse.ArgumentParser(prog="ieddet-train cnn", description="ResNet18 scalogram trainer (subject-wise CV and held-out test, or "
                                                 "leave-one-subject-out with inner validation).")
    parser.add_argument("--config", required=True, help="YAML configuration of the run (e.g. configs/train_cnn.yaml).")
    parser.add_argument("--stage", default="all", choices=["all", *STAGES, *EXTRA_STAGES],
                        help="Stage to run; 'all' runs cache, train, predict and report in order; 'final' trains the "
                             "deployment model of the selected configuration (final.mode).")
    parser.add_argument("--bands", nargs="+", help="Restrict to band ids, e.g. 1-100Hz.")
    parser.add_argument("--tf-modes", nargs="+", help="Restrict to TF variants, e.g. cwt cwt_nv8.")
    parser.add_argument("--norms", nargs="+", help="Restrict to normalization modes.")
    parser.add_argument("--losses", nargs="+", help="Restrict to loss functions.")
    args = parser.parse_args(argv)

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    run(args.config, stages, args.bands, args.tf_modes, args.norms, args.losses)


if __name__ == "__main__":
    main()
