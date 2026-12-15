"""Builds the golden outputs checked by tests/integration/test_golden.py.

The Envelope detector (k_val = 3.65) and an LGBM detector are run in scored mode on the
annotated subset (tests/data/bids_subset), and the event-level outputs of every recording
(_detections.json, _scores.parquet, _epochs.npz) are stored under
tests/data/golden/<model_name>/. The LGBM detector loads a booster trained once on the subset
and stored as tests/data/golden/lgbm_booster.txt, so the golden outputs do not depend on
retraining (boosters trained before the seeding of the window sampling were not
reproducible, see docs/ARCHITECTURE.md, Known limitations); the booster is retrained only on request.

Regenerate the golden files only when a change of detector output is intended, and document
that change.

Usage (from the repository root):
    python tests/data/make_golden.py
    python tests/data/make_golden.py --retrain-lgbm
"""
import argparse
import json
import shutil
import tempfile
from datetime import date
from pathlib import Path

from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.paths import resolve_features_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(__file__).resolve().parent
SUBSET_ROOT = DATA_DIR / "bids_subset"
GOLDEN_DIR = DATA_DIR / "golden"
LGBM_BOOSTER = GOLDEN_DIR / "lgbm_booster.txt"

# Scored-mode outputs compared by the golden test, by file name suffix
GOLDEN_SUFFIXES: tuple[str, ...] = ("_detections.json", "_scores.parquet", "_epochs.npz")


def golden_detectors(booster_path: Path = LGBM_BOOSTER) -> list[BaseIEDDetector]:
    """Builds the detectors whose outputs are frozen as golden files.

    Args:
        booster_path: Booster loaded by the LGBM detector.

    Returns:
        The Envelope and LGBM golden detectors.

    Raises:
        FileNotFoundError: If the booster is missing.
    """
    if not booster_path.is_file():
        raise FileNotFoundError(f"LGBM booster missing at {booster_path}. Run: python tests/data/make_golden.py --retrain-lgbm")
    return [
        EnvelopeDetector(model_name="Env_golden", k_val=3.65),
        LGBMDetector(model_name="LGBM_golden", features_yaml_path=resolve_features_yaml(), checkpoint_dir=booster_path),
    ]


def golden_files(detections_dir: Path) -> list[Path]:
    """Lists the golden output files of one model folder, sorted by name.

    Args:
        detections_dir: Detections folder of a model.

    Returns:
        The files whose names end with a suffix of GOLDEN_SUFFIXES.
    """
    return sorted(p for p in detections_dir.iterdir() if p.name.endswith(GOLDEN_SUFFIXES))


def run_golden(output_root: Path, booster_path: Path = LGBM_BOOSTER, bids_root: Path = SUBSET_ROOT) -> dict[str, Path]:
    """Runs every golden detector in scored mode on a BIDS dataset.

    Args:
        output_root: Root receiving the derivatives/ and detections/ trees.
        booster_path: Booster loaded by the LGBM detector.
        bids_root: Dataset to classify.

    Returns:
        Mapping of model name to its detections folder under output_root.

    Raises:
        RuntimeError: If a detector fails on a recording.
    """
    folders = {}
    for detector in golden_detectors(booster_path):
        summary = detector.predict_dataset(bids_root, output_root, scored=True)
        if summary["failed"]:
            raise RuntimeError(f"{detector.model_name} failed on {[p.name for p in summary['failed']]}")
        folders[detector.model_name] = Path(output_root) / "detections" / detector.model_name
    return folders


def train_booster(booster_path: Path, bids_root: Path = SUBSET_ROOT) -> None:
    """Trains an LGBM detector on the subset with default parameters and saves its booster.

    Args:
        booster_path: Destination of the booster (replaced).
        bids_root: Training dataset.
    """
    booster_path.parent.mkdir(parents=True, exist_ok=True)
    booster_path.unlink(missing_ok=True)
    detector = LGBMDetector(model_name="LGBM_golden", features_yaml_path=resolve_features_yaml(), checkpoint_dir=booster_path)
    detector.train(bids_root)


def build_golden(retrain_lgbm: bool) -> None:
    """Rebuilds the golden model folders and their manifest.

    The booster is trained when requested or missing.

    Args:
        retrain_lgbm: Whether the stored booster is retrained.

    Raises:
        FileNotFoundError: If the test subset is missing.
    """
    if not SUBSET_ROOT.exists():
        raise FileNotFoundError(f"Test subset missing at {SUBSET_ROOT}. Run: python tests/data/make_subset.py")
    if retrain_lgbm or not LGBM_BOOSTER.exists():
        train_booster(LGBM_BOOSTER)

    manifest = {"created": date.today().isoformat(), "subset": SUBSET_ROOT.relative_to(REPO_ROOT).as_posix(), "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        folders = run_golden(Path(tmp))
        for detector in golden_detectors():
            source = folders[detector.model_name]
            target = GOLDEN_DIR / detector.model_name
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            files = golden_files(source)
            for path in files:
                shutil.copy2(path, target / path.name)
            params = detector.get_run_params()
            params.pop("checkpoint_dir", None)
            params.pop("features_yaml_path", None)
            manifest["models"][detector.model_name] = {"params": params, "files": [p.name for p in files]}
            print(f"{detector.model_name}: {len(files)} files written to {target}")

    with open(GOLDEN_DIR / "golden_manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)


def main() -> None:
    """Parses the command-line arguments and rebuilds the golden files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrain-lgbm", action="store_true", help="Retrain the stored LGBM booster on the subset.")
    args = parser.parse_args()
    build_golden(args.retrain_lgbm)


if __name__ == "__main__":
    main()
