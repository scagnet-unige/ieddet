"""Tests of the pretrained packages (ieddet.pipelines.classify) and of the feature-list resolution."""
from pathlib import Path

import pytest
import yaml

from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.detectors.lgbm import LGBMDetector
from ieddet.pipelines.classify import (
    LEGACY_PACKAGE_PARAMS, MODEL_FILE, constructor_params, load_pretrained, package_model, read_model_package,
)
from ieddet.utils.paths import PACKAGE_ROOT, resolve_features_yaml


def test_features_yaml_resolves_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that the features YAML resolves from any working directory, preferring a local file."""
    monkeypatch.chdir(tmp_path)
    assert resolve_features_yaml() == PACKAGE_ROOT / "features.yaml"
    detector = LGBMDetector(model_name="x")
    assert detector.features_yaml_path == "features.yaml"
    assert len(detector.target_features) == 14
    local = tmp_path / "features.yaml"
    local.write_text("lgbm_features_falach: [line_length]\n", encoding="utf-8")
    assert resolve_features_yaml() == Path("features.yaml")
    assert LGBMDetector(model_name="x").target_features == ["line_length"]


def test_constructor_params_include_base_class() -> None:
    """Checks that constructor_params includes the base class parameters and excludes self and kwargs."""
    names = constructor_params(EnvelopeDetector)
    assert {"k_val", "merge_ms", "window_s", "score_floor", "model_name"} <= names
    assert "kwargs" not in names and "self" not in names


def test_envelope_package_round_trip(tmp_path: Path) -> None:
    """Checks that an Envelope package round-trips its parameters and threshold."""
    detector = EnvelopeDetector(model_name="Envelope", k_val=6.25, merge_ms=100.0)
    path = package_model(detector, tmp_path, training={"subjects": []}, selection={"metric": "f1"})
    package = read_model_package(tmp_path)
    assert path.name == MODEL_FILE and package["detector"] == "EnvelopeDetector"
    assert package["threshold"] == 6.25 and package["weights"] is None and package["score_name"] == "envelope_ratio"
    assert "k_val" not in package["params"] and "prob_threshold" not in package["params"]
    loaded = load_pretrained(tmp_path)
    assert loaded.get_run_params() == detector.get_run_params()
    assert load_pretrained(tmp_path, threshold=4.0, model_name="Env_k4").k_val == 4.0


def test_machine_settings_are_not_packaged_but_can_be_overridden(tmp_path: Path) -> None:
    """Checks that n_jobs and max_memory_gb are not packaged but can be overridden at load time."""
    detector = EnvelopeDetector(model_name="Envelope", context_s=120.0, n_jobs=4, max_memory_gb=3.0)
    package_model(detector, tmp_path)
    params = read_model_package(tmp_path)["params"]
    assert params["context_s"] == 120.0 and params["block_pad_s"] == detector.block_pad_s
    assert "n_jobs" not in params and "max_memory_gb" not in params
    loaded = load_pretrained(tmp_path)
    assert (loaded.context_s, loaded.n_jobs, loaded.max_memory_gb) == (120.0, 1, None)
    overridden = load_pretrained(tmp_path, n_jobs=3, max_memory_gb=2.5)
    assert (overridden.n_jobs, overridden.max_memory_gb) == (3, 2.5)


def test_package_errors(tmp_path: Path) -> None:
    """Checks the errors of missing packages, unknown parameters, missing weights and unknown detectors."""
    with pytest.raises(FileNotFoundError, match=MODEL_FILE):
        load_pretrained(tmp_path)
    package = {"detector": "EnvelopeDetector", "threshold": 3.0, "params": {"model_name": "E", "bogus": 1}}
    (tmp_path / MODEL_FILE).write_text(yaml.safe_dump(package), encoding="utf-8")
    with pytest.raises(ValueError, match="bogus"):
        load_pretrained(tmp_path)
    package = {"detector": "LGBMDetector", "threshold": 0.9, "params": {"model_name": "L"}, "weights": "missing.txt"}
    (tmp_path / MODEL_FILE).write_text(yaml.safe_dump(package), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        load_pretrained(tmp_path)
    (tmp_path / MODEL_FILE).write_text(yaml.safe_dump({**package, "detector": "Other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown detector"):
        read_model_package(tmp_path)


OPERATING_POINTS = {
    "channel_f1": {"view": "channel", "level": "channel", "rule": "f1", "threshold": 6.0, "nested_f1": 0.4},
    "channel_sens_fp40": {"view": "channel", "level": "channel", "rule": "sens_fp40", "threshold": 3.0, "nested_sensitivity": 0.7},
    "onset_k2_f1": {"view": "onset_k2", "level": "onset", "rule": "f1", "min_channels": 2, "merge_s": 0.1, "threshold": 4.0},
}


def test_operating_points_select_the_threshold(tmp_path: Path) -> None:
    """Checks that operating points select the threshold and unknown points raise."""
    package_model(EnvelopeDetector(model_name="Envelope"), tmp_path, operating_points=OPERATING_POINTS)
    package = read_model_package(tmp_path)
    assert package["threshold"] == 6.0 and package["default_operating_point"] == "channel_f1"
    assert load_pretrained(tmp_path).k_val == 6.0
    assert load_pretrained(tmp_path, operating_point="channel_sens_fp40").k_val == 3.0
    assert load_pretrained(tmp_path, operating_point="onset_k2_f1", threshold=5.0).k_val == 5.0
    with pytest.raises(KeyError, match="not in the package"):
        load_pretrained(tmp_path, operating_point="onset_k9_f1")
    with pytest.raises(KeyError, match="Default operating point"):
        package_model(EnvelopeDetector(model_name="Envelope"), tmp_path / "bad", operating_points={"x": OPERATING_POINTS["channel_f1"]})


def test_list_operating_points(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Checks the output of ieddet-classify --list-operating-points."""
    from ieddet.cli.classify import main
    package_model(EnvelopeDetector(model_name="Envelope"), tmp_path, operating_points=OPERATING_POINTS)
    assert main(["--model", str(tmp_path), "--list-operating-points"]) == 0
    out = capsys.readouterr().out
    assert "default operating point channel_f1" in out and "onset_k2_f1" in out and "k=2" in out


def test_legacy_package_parameters_are_dropped_only_when_not_accepted(tmp_path: Path) -> None:
    """Checks that the parameters of the models-v1 packages that no detector accepts are dropped on loading."""
    legacy = {"max_file_size_gb": 10.0, "target_fs": 250.0, "epochs": 15, "learning_rate": 0.001, "loss_fn": "bce"}
    assert set(legacy) == LEGACY_PACKAGE_PARAMS
    (tmp_path / MODEL_FILE).write_text(yaml.safe_dump(
        {"detector": "EnvelopeDetector", "params": {"model_name": "Env", **legacy}, "threshold": 3.0}), encoding="utf-8")
    detector = load_pretrained(tmp_path)
    assert detector.k_val == 3.0 and not set(legacy) & set(detector.get_params())
    lgbm_dir = tmp_path / "lgbm"
    lgbm_dir.mkdir()
    (lgbm_dir / MODEL_FILE).write_text(yaml.safe_dump(
        {"detector": "LGBMDetector", "params": {"model_name": "L", "target_fs": 500.0, "max_file_size_gb": 10.0}, "threshold": 0.5}),
        encoding="utf-8")
    assert load_pretrained(lgbm_dir).target_fs == 500.0
    (tmp_path / MODEL_FILE).write_text(yaml.safe_dump(
        {"detector": "EnvelopeDetector", "params": {"model_name": "Env", "unknown_param": 1}, "threshold": 3.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown_param"):
        load_pretrained(tmp_path)
