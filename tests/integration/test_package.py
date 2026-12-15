"""Tests of the commands from an annotated dataset to a package, with LightGBM on the subset.

ieddet-train lgbm trains the leave-one-subject-out folds of a fold file (one inner calibration
subject per fold) and the deployment model; ieddet-calibrate lgbm writes the run on the
detection-rate scale, ieddet-select chooses its operating points, ieddet-package lgbm builds the
package from the deployment model, and ieddet-classify classifies with it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ieddet.calibration import final_reference_transform
from ieddet.cli.calibrate import main as calibrate_main
from ieddet.cli.classify import main as classify_main
from ieddet.cli.package import main as package_main
from ieddet.cli.package import package_lgbm
from ieddet.cli.select import main as select_main
from ieddet.cli.train import main as train_main
from ieddet.ensemble.transform import ceiling_z, score_threshold
from ieddet.pipelines.classify import read_model_package
from ieddet.pipelines.loso_run import FINAL_DIR, REFERENCE_DIR
from ieddet.training.folds import write_fold_file
from ieddet.utils.bids import recording_inventory
from ieddet.utils.io import load_scores_file, read_params
from ieddet.utils.postprocess import threshold_scored_events

# Long test (training, server run or block processing): excluded from the default suite, run with -m slow
# (docs/TESTING.md)
pytestmark = pytest.mark.slow

SOURCE = "LGBM_inner"
RATER = "LGBM_inner_z"
FOLDS = {
    "folds": [
        {"train": ["sub-05"], "val": ["sub-17"], "test": ["sub-01"]},
        {"train": ["sub-17"], "val": ["sub-01"], "test": ["sub-05"]},
        {"train": ["sub-01"], "val": ["sub-05"], "test": ["sub-17"]},
    ],
    "final": {"train": ["sub-01", "sub-05"], "val": ["sub-17"]},
}


@pytest.fixture(scope="module")
def commands(bids_subset: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Runs ieddet-train lgbm, ieddet-calibrate lgbm and ieddet-select on the subset.

    Returns:
        Mapping with the work directory (work), the output root (output), the selection folder
        (selection) and the inventory.
    """
    root = tmp_path_factory.mktemp("commands")
    folds = write_fold_file(FOLDS, root / "folds.json")
    config = root / "train_lgbm.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {"bids_root": bids_subset.as_posix(), "work_dir": (root / "work").as_posix()},
        "loso": {"subjects": None, "scored": True, "n_workers": 1, "folds": folds.as_posix()},
        "name_prefix": SOURCE, "base_params": {"random_state": 30}, "grid": {},
    }), encoding="utf-8")
    for stage in ("loso", "final"):
        train_main(["lgbm", "--config", str(config), "--stage", stage])
    output = root / "work" / "output"
    calibrate_main(["lgbm", "--output-root", str(output), "--run", SOURCE, "--bids-root", str(bids_subset)])
    select_main(["--bids-root", str(bids_subset), "--detections-root", str(output / "detections"), "--runs", RATER,
                 "--out", str(root / "selection")])
    return {"work": root / "work", "output": output, "selection": root / "selection", "inventory": recording_inventory(bids_subset)}


def write_selection(path: Path, points: dict[str, float]) -> Path:
    """Writes a selection.json of the calibrated run with given operating points in z.

    Args:
        path: Destination file.
        points: Mapping from operating point name to its threshold in z; names starting with 'onset' are
            onset points with one channel.

    Returns:
        The path.
    """
    def point(name: str, z: float) -> dict:
        if name.startswith("onset"):
            return {"view": "onset_k1", "level": "onset", "min_channels": 1, "merge_s": 0.1, "rule": "f1", "threshold": z}
        return {"view": "channel", "level": "channel", "rule": name.removeprefix("channel_"), "threshold": z}

    path.write_text(json.dumps({
        "created": "2026-10-29", "rule": "test",
        "models": {RATER: {"n_calibration_subjects": 1, "operating_points": {name: point(name, z) for name, z in points.items()}}},
    }), encoding="utf-8")
    return path


def test_commands_from_training_to_classification(commands: dict, bids_subset: Path, tmp_path: Path) -> None:
    """Checks the calibrated run, the selection, the package built from them and its classification."""
    output, detections = commands["output"], commands["output"] / "detections"
    calibration = read_params(detections / RATER)["calibration"]
    assert calibration["source_run"] == SOURCE
    assert sorted(calibration["transforms"]) == ["sub-01", "sub-05", "sub-17"]

    selection = json.loads((commands["selection"] / "selection.json").read_text(encoding="utf-8"))
    points = selection["models"][RATER]["operating_points"]
    assert {"channel_f1", "channel_ppv_sens40", "onset_k1_f1"} <= set(points)
    assert selection["models"][RATER]["n_calibration_subjects"] == 3
    operating = pd.read_csv(commands["selection"] / "operating.csv")
    assert set(operating["rater"]) == {RATER}

    package_dir = tmp_path / "pretrained" / "lgbm"
    package_main(["lgbm", "--run", str(detections / RATER), "--selection", str(commands["selection"] / "selection.json"),
                  "--bids-root", str(bids_subset), "--out", str(package_dir), "--name", SOURCE])
    package = read_model_package(package_dir)
    final_dir = commands["work"] / "loso" / SOURCE / FINAL_DIR
    assert (package_dir / package["weights"]).read_bytes() == (final_dir / f"best_{SOURCE}.txt").read_bytes()
    transform = final_reference_transform(detections / SOURCE, commands["inventory"])
    z0 = float(calibration["z0"])
    for name, point in points.items():
        assert package["operating_points"][name]["z_threshold"] == point["threshold"]
        assert package["operating_points"][name]["threshold"] == score_threshold(transform, point["threshold"], z0)
    assert package["calibration"]["calibration_subjects"] == ["sub-17"]
    assert package["training"]["subjects"] == ["sub-01", "sub-05"]

    # The package scores the calibration subject as the deployment model did, and keeps at its default
    # operating point exactly the candidates whose calibrated score reaches the threshold in z
    classify_main(["--model", str(package_dir), "--bids-root", str(bids_subset), "--output", str(tmp_path / "classified"),
                   "--subjects", "17", "--scored"])
    z_threshold = points["channel_f1"]["threshold"]
    for stored in sorted((final_dir / REFERENCE_DIR / "detections" / SOURCE).glob("*_scores.parquet")):
        classified = tmp_path / "classified" / "detections" / SOURCE / stored.name
        pd.testing.assert_frame_equal(pd.read_parquet(classified), pd.read_parquet(stored))
        scored = load_scores_file(classified, SOURCE)
        calibrated = np.maximum(transform(scored["prob"].to_numpy()), z0)
        kept = threshold_scored_events(scored, package["threshold"], None)
        assert len(kept) == int((calibrated >= z_threshold).sum())
        detections_json = json.loads(classified.with_name(classified.name.replace("_scores.parquet", "_detections.json")).read_text())
        assert sum(len(events) for events in detections_json.values()) == len(kept)


def test_lgbm_package_maps_every_operating_point(commands: dict, tmp_path: Path) -> None:
    """Checks the mapping of operating points to probability thresholds, the floor and the ceiling included."""
    detections = commands["output"] / "detections"
    transform = final_reference_transform(detections / SOURCE, commands["inventory"])
    z0 = float(read_params(detections / RATER)["calibration"]["z0"])
    points = {"channel_f1": 0.0, "channel_low": z0 - 1.0, "onset_k1_f1": 0.5, "channel_top": ceiling_z(transform)}
    selection = write_selection(tmp_path / "selection.json", points)
    path = package_lgbm(detections / RATER, selection, commands["inventory"], tmp_path / "lgbm", SOURCE)
    package = read_model_package(path.parent)
    floor = float(read_params(detections / SOURCE)["scoring"]["score_floor"])
    for name, z in points.items():
        assert package["operating_points"][name]["z_threshold"] == z
        assert package["operating_points"][name]["threshold"] == score_threshold(transform, z, z0)
    assert package["operating_points"]["channel_low"]["threshold"] == floor
    assert package["threshold"] == package["operating_points"]["channel_f1"]["threshold"]
    assert package["calibration"]["transform"]["channel_minutes"] == pytest.approx(transform.channel_minutes)


def test_lgbm_package_refuses_a_threshold_above_the_ceiling(commands: dict, tmp_path: Path) -> None:
    """Checks that an operating point above the ceiling of the deployment transform is refused before writing."""
    detections = commands["output"] / "detections"
    transform = final_reference_transform(detections / SOURCE, commands["inventory"])
    selection = write_selection(tmp_path / "selection.json", {"channel_f1": ceiling_z(transform) + 0.1})
    with pytest.raises(ValueError, match="channel_f1.*ceiling"):
        package_lgbm(detections / RATER, selection, commands["inventory"], tmp_path / "lgbm", SOURCE)
    assert not (tmp_path / "lgbm").exists()
    with pytest.raises(ValueError, match="detection-rate scale"):
        package_lgbm(detections / SOURCE, selection, commands["inventory"], tmp_path / "lgbm", SOURCE)
