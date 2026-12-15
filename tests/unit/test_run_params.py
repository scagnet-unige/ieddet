"""Comparison of a detector's parameters with the params.json stored in a detections folder."""
import json
from pathlib import Path

import pytest

from ieddet.detectors.base import RunParametersMismatchError
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.utils.postprocess import DEFAULT_PEAK_SEARCH_S, EVENT_TIME_RULE


def store(detector: EnvelopeDetector, folder: Path, **changes) -> None:
    """Writes the run parameters of a detector, with changes, as params.json of a folder.

    Args:
        detector: Detector whose run parameters are stored.
        folder: Detections folder (created when missing).
        **changes: Entries replacing those of the run parameters.
    """
    folder.mkdir(parents=True, exist_ok=True)
    params = detector.get_run_params()
    params.update(changes)
    (folder / "params.json").write_text(json.dumps(params))


def test_folder_without_params_is_compatible(tmp_path: Path) -> None:
    """Checks that a folder without params.json is compatible."""
    EnvelopeDetector(model_name="m").check_run_compatible(tmp_path / "detections" / "m")


def test_identical_parameters_are_compatible(tmp_path: Path) -> None:
    """Checks that identical parameters give no difference."""
    detector = EnvelopeDetector(model_name="m", k_val=3.0)
    store(detector, tmp_path)
    assert detector.run_params_differences(tmp_path) == {}
    detector.check_run_compatible(tmp_path)


def test_changed_parameter_is_refused_unless_overwrite(tmp_path: Path) -> None:
    """Checks that a changed parameter is refused unless overwrite is set."""
    store(EnvelopeDetector(model_name="m", k_val=3.0), tmp_path)
    other = EnvelopeDetector(model_name="m", k_val=5.0)
    assert other.run_params_differences(tmp_path)["prob_threshold"] == (3.0, 5.0)
    with pytest.raises(RunParametersMismatchError, match="prob_threshold"):
        other.check_run_compatible(tmp_path)
    other.check_run_compatible(tmp_path, overwrite=True)


def test_scoring_block_is_compared_key_by_key(tmp_path: Path) -> None:
    """Checks that the scoring block is compared key by key."""
    detector = EnvelopeDetector(model_name="m")
    store(detector, tmp_path, scoring={**detector.scoring_info(), "event_merge_s": 9.0})
    assert set(detector.run_params_differences(tmp_path)) == {"scoring.event_merge_s"}


def test_path_and_runtime_keys_are_ignored(tmp_path: Path) -> None:
    """Checks that path, device and pipeline keys are ignored."""
    detector = EnvelopeDetector(model_name="m", checkpoint_dir=tmp_path / "a", device="cpu")
    store(detector, tmp_path, checkpoint_dir="elsewhere", device="cuda", max_file_size_gb=99.0, weights_path="x.pth", cv_scheme="loso")
    assert detector.run_params_differences(tmp_path) == {}


def test_block_settings_are_ignored_but_the_context_is_compared(tmp_path: Path) -> None:
    """Checks that block settings are ignored, context_s is compared, and older folders stay compatible."""
    detector = EnvelopeDetector(model_name="m")
    store(detector, tmp_path, block_pad_s=5.0, max_memory_gb=1.0, n_jobs=8)
    assert detector.run_params_differences(tmp_path) == {}
    store(detector, tmp_path, context_s=None)
    assert detector.run_params_differences(tmp_path) == {"context_s": (None, 180.0)}
    # Folders written before the block pipeline lack context_s and stay compatible
    params = detector.get_run_params()
    for key in ("context_s", "block_pad_s", "max_memory_gb", "n_jobs"):
        params.pop(key)
    (tmp_path / "params.json").write_text(json.dumps(params))
    assert detector.run_params_differences(tmp_path) == {}


def test_block_settings_are_validated() -> None:
    """Checks that invalid block settings raise ValueError."""
    for bad in ({"context_s": 0.0}, {"block_pad_s": -1.0}, {"n_jobs": 0}, {"max_memory_gb": 0.0}):
        with pytest.raises(ValueError):
            EnvelopeDetector(model_name="m", **bad)


def test_legacy_folder_missing_keys_is_compatible_but_real_differences_are_not(tmp_path: Path) -> None:
    """Checks that missing keys are compatible while differing shared keys are not."""
    detector = LGBMDetector(model_name="m")
    legacy = {
        "detector": "LGBMDetector", "model_name": "m", "prob_threshold": 0.8, "overlap": 0.8,
        "scoring": {"score_name": "probability", "event_time_rule": EVENT_TIME_RULE},
    }
    (tmp_path / "params.json").write_text(json.dumps(legacy))
    assert detector.run_params_differences(tmp_path) == {}

    (tmp_path / "params.json").write_text(json.dumps({**legacy, "overlap": 0.5}))
    assert detector.run_params_differences(tmp_path) == {"overlap": (0.5, 0.8)}


def test_peak_search_s_is_recorded_and_compared(tmp_path: Path) -> None:
    """Checks that peak_search_s is recorded and compared at both levels."""
    detector = EnvelopeDetector(model_name="m")
    assert detector.get_run_params()["scoring"]["peak_search_s"] == DEFAULT_PEAK_SEARCH_S
    store(detector, tmp_path)
    other = EnvelopeDetector(model_name="m", peak_search_s=0.05)
    assert set(other.run_params_differences(tmp_path)) == {"peak_search_s", "scoring.peak_search_s"}


def _source() -> dict:
    """Returns a minimal source file description."""
    return {"file_name": "sub-01_task-sleep_ieeg.edf", "sfreq": 1000.0, "n_channels": 1, "channels": ["A1-A2"], "duration_s": 1.0}


def test_write_outputs_takes_exactly_one_input(tmp_path: Path) -> None:
    """Checks that write_outputs refuses calls without scores or events."""
    detector = EnvelopeDetector(model_name="m")
    paths = detector.get_output_paths(tmp_path / "sub-01" / "ieeg" / "sub-01_task-sleep_ieeg.edf", tmp_path / "out")
    with pytest.raises(ValueError, match="exactly one"):
        detector.write_outputs(paths, _source(), {})


def test_write_outputs_adds_extra_params(tmp_path: Path) -> None:
    """Checks that extra_params reach params.json without breaking compatibility."""
    detector = EnvelopeDetector(model_name="m")
    paths = detector.get_output_paths(tmp_path / "sub-01" / "ieeg" / "sub-01_task-sleep_ieeg.edf", tmp_path / "out")
    events = [{"onset": 0.5, "duration": 0.1, "channel": "A1-A2", "is_IED": True, "is_HFO": False}]
    detector.write_outputs(paths, _source(), {}, events=events, extra_params={"cv_scheme": "custom"})
    assert paths.all_exist() and not paths.scores_parquet.exists()
    params = json.loads((paths.detections_root / "params.json").read_text())
    assert params["cv_scheme"] == "custom" and params["model_name"] == "m"
    # Pipeline keys are not compared, so a rerun with the same detector stays compatible
    detector.check_run_compatible(paths.detections_root)
