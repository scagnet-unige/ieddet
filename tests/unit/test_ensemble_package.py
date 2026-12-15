"""Tests of the ensemble packages of ieddet.ensemble.package.

Covers the fixed transforms, the mapping of member scores, the package round trip, the fusion of
member runs on disk against ieddet.ensemble.fusion.fuse_candidates and a hand-computed case, the
recordings and subjects fused, the member-name check, and the fused run written with the layout of
a scored detector run.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import yaml

from ieddet.ensemble import package as ep
from ieddet.ensemble.fusion import fuse_candidates
from ieddet.ensemble.transform import RATE_SCORE_NAME, RateTransform
from ieddet.evaluation.evaluate import EvalConfig, load_model_input
from ieddet.utils.io import scored_events_to_parquet
from ieddet.utils.onsets import ONSET_TSV_COLUMNS
from ieddet.utils.postprocess import EVENT_TIME_RULE

RECORDINGS = ["sub-01_task-x", "sub-02_task-x"]
CHANNEL_MINUTES = 4.0


def write_member_run(root: Path, name: str, score_name: str, rows: list[tuple[str, str, float, float]], floor: float) -> Path:
    """Writes a scored member run (params.json and one scores file per recording).

    Args:
        root: Detections root.
        name: Model name of the run.
        score_name: score_name of its scoring block.
        rows: (recording, channel, onset, score) of its candidates.
        floor: Score floor of the run.

    Returns:
        The detections folder of the run.
    """
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "params.json").write_text(json.dumps({"detector": name, "model_name": name, "scoring": {
        "score_name": score_name, "score_kind": "event", "threshold": floor, "score_floor": floor, "event_merge_s": None,
        "event_time_rule": EVENT_TIME_RULE}}), encoding="utf-8")
    for recording in RECORDINGS:
        table = pd.DataFrame([{"onset": t, "duration": 0.05, "channel": ch, "is_IED": True, "is_HFO": False, "prob": p}
                              for rec, ch, t, p in rows if rec == recording])
        scored_events_to_parquet(table, run_dir / f"{recording}_scores.parquet")
    return run_dir


def transform(scores: list[float], floor: float) -> RateTransform:
    """Builds a fixed transform on CHANNEL_MINUTES channel-minutes.

    Args:
        scores: Reference scores.
        floor: Score floor.

    Returns:
        The transform.
    """
    return RateTransform.fit(np.array(scores), CHANNEL_MINUTES, floor)


@pytest.fixture
def package() -> ep.EnsemblePackage:
    """Returns a package of a probability member (with deployment transform) and an envelope member."""
    deployment = transform([0.2, 0.4, 0.6, 0.8, 0.9], 0.1)
    z0 = -0.5
    prob_ensemble = transform(list(np.linspace(-0.5, 1.0, 20)), z0)
    env_ensemble = transform(list(np.linspace(1.0, 10.0, 20)), 1.0)
    return ep.EnsemblePackage(
        name="ENS", fusion="min",
        members=(ep.EnsembleMember("P", "../p", ensemble=prob_ensemble, deployment=deployment, z0=z0),
                 ep.EnsembleMember("E", "../e", ensemble=env_ensemble)),
        operating_points={
            "channel_ppv_sens10": {"view": "channel", "level": "channel", "rule": "ppv_sens10", "threshold": -0.2},
            "onset_k1_f1": {"view": "onset_k1", "level": "onset", "rule": "f1", "threshold": -0.2, "min_channels": 1, "merge_s": 0.1},
        },
        default_operating_point="channel_ppv_sens10",
    )


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """Writes the member runs P (probabilities) and E (envelope ratios) and returns the output root."""
    detections = tmp_path / "out" / "detections"
    write_member_run(detections, "P", "probability", [
        ("sub-01_task-x", "a", 1.0, 0.95), ("sub-01_task-x", "b", 5.0, 0.3), ("sub-02_task-x", "a", 2.0, 0.7)], 0.1)
    write_member_run(detections, "E", "envelope_ratio", [
        ("sub-01_task-x", "a", 1.02, 9.0), ("sub-02_task-x", "a", 2.01, 2.0), ("sub-02_task-x", "b", 7.0, 6.0)], 1.0)
    return tmp_path / "out"


def test_fixed_transform_is_monotone_and_finite() -> None:
    t = transform([0.2, 0.4, 0.6, 0.8], 0.1)
    z = t(np.array([0.0, 0.1, 0.3, 0.5, 0.9, 5.0]))
    assert np.all(np.isfinite(z)) and np.all(np.diff(z) >= 0)
    assert z[0] == z[1] == pytest.approx(t.floor_z)
    assert z[-1] == pytest.approx(-np.log10(1 / CHANNEL_MINUTES))


def test_fixed_transform_refuses_empty_fits(package: ep.EnsemblePackage, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="channel-minutes"):
        RateTransform.fit(np.array([0.5]), 0.0, 0.1)
    empty = ep.EnsembleMember("X", "../x", ensemble=transform([0.05], 0.1))
    with pytest.raises(ValueError, match="no score at or above"):
        ep.write_package(ep.EnsemblePackage(name="ENS", members=(empty,), fusion="min"), tmp_path / "ens")


def test_member_scores(package: ep.EnsemblePackage) -> None:
    prob, env = package.members
    z = prob.member_scores(np.array([0.05, 0.9]), "probability")
    assert z[0] == pytest.approx(max(prob.deployment.floor_z, prob.z0))
    assert z[1] == pytest.approx(prob.deployment(np.array([0.9]))[0])
    assert np.array_equal(env.member_scores(np.array([2.0, 3.0]), "envelope_ratio"), [2.0, 3.0])
    assert np.array_equal(prob.member_scores(np.array([0.3]), RATE_SCORE_NAME), [0.3])
    with pytest.raises(ValueError):
        env.member_scores(np.array([0.5]), "probability")
    with pytest.raises(ValueError):
        prob.member_scores(np.array([0.5]), "logit")


def test_package_round_trip(package: ep.EnsemblePackage, tmp_path: Path) -> None:
    ep.write_package(package, tmp_path / "ens")
    assert ep.is_ensemble_package(tmp_path / "ens")
    read = ep.read_ensemble_package(tmp_path / "ens")
    assert (read.name, read.fusion, read.default_operating_point) == ("ENS", "min", "channel_ppv_sens10")
    assert read.z0 == pytest.approx(package.z0)
    for before, after in zip(package.members, read.members):
        assert after.name == before.name and Path(after.package) == (tmp_path / before.package.removeprefix("../")).resolve()
        assert np.array_equal(after.ensemble.scores, before.ensemble.scores)
        assert after.ensemble.channel_minutes == before.ensemble.channel_minutes and after.ensemble.floor == before.ensemble.floor
    assert np.array_equal(read.members[0].deployment.scores, package.members[0].deployment.scores)
    assert read.members[1].deployment is None and read.members[1].z0 is None


def test_write_package_refuses_unknown_default(package: ep.EnsemblePackage, tmp_path: Path) -> None:
    bad = ep.EnsemblePackage(name="ENS", members=package.members, fusion="min", operating_points={}, default_operating_point="x")
    with pytest.raises(ValueError):
        ep.write_package(bad, tmp_path / "ens")


def test_fuse_run_equals_fuse_candidates(package: ep.EnsemblePackage, runs: Path) -> None:
    fused, files, skipped = ep.fuse_run(package, runs / "detections")
    assert set(files["P"]) == set(RECORDINGS) and skipped == []
    events = {m.name: ep._member_events(m, runs / "detections" / m.name, files[m.name]) for m in package.members}
    subjects = ["sub-01", "sub-02"]
    expected = fuse_candidates(events, {m.name: {s: m.ensemble for s in subjects} for m in package.members}, "ENS",
                               package.merge_s, "min")
    pd.testing.assert_frame_equal(fused, expected)


def test_fusion_by_hand(package: ep.EnsemblePackage, runs: Path) -> None:
    fused, _, _ = ep.fuse_run(package, runs / "detections")
    prob, env = package.members
    # sub-01 channel a: P at 1.0 s and E at 1.02 s fall in one cluster, scored by the lower of the two z
    row = fused[(fused["recording"] == "sub-01_task-x") & (fused["channel"] == "a")].iloc[0]
    z_p = prob.ensemble(prob.member_scores(np.array([0.95]), "probability"))[0]
    z_e = env.ensemble(np.array([9.0]))[0]
    assert row["prob"] == pytest.approx(min(z_p, z_e)) and row["n_members"] == 2
    # sub-02 channel b: E alone, the absent member contributes the common floor
    alone = fused[(fused["recording"] == "sub-02_task-x") & (fused["channel"] == "b")].iloc[0]
    assert alone["prob"] == pytest.approx(package.z0) and alone["n_members"] == 1


def test_fuse_run_skips_recordings_missing_a_member(package: ep.EnsemblePackage, runs: Path) -> None:
    (runs / "detections" / "E" / "sub-02_task-x_scores.parquet").unlink()
    fused, files, skipped = ep.fuse_run(package, runs / "detections")
    assert skipped == ["sub-02_task-x"] and set(fused["recording"]) == {"sub-01_task-x"}
    assert all(set(f) == {"sub-01_task-x"} for f in files.values())
    result = ep.write_fused_outputs(package, runs)
    assert result["recordings"] == ["sub-01_task-x"] and result["skipped"] == ["sub-02_task-x"]
    assert not (runs / "detections" / "ENS" / "sub-02_task-x_scores.parquet").exists()


def test_fuse_run_respects_the_subject_filter(package: ep.EnsemblePackage, runs: Path) -> None:
    for subjects in (["02"], ["sub-02"]):
        fused, files, skipped = ep.fuse_run(package, runs / "detections", subjects=subjects)
        assert set(fused["subject"]) == {"sub-02"} and set(files["E"]) == {"sub-02_task-x"} and skipped == []


def test_classify_ensemble_checks_member_names(package: ep.EnsemblePackage, tmp_path: Path) -> None:
    ep.write_package(package, tmp_path / "ens")
    for folder, name in (("p", "Q"), ("e", "E")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "model.yaml").write_text(yaml.safe_dump(
            {"detector": "EnvelopeDetector", "params": {"model_name": name}, "threshold": 3.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="model_name is 'Q'"):
        ep.classify_ensemble(tmp_path / "ens", tmp_path / "bids", tmp_path / "out")


def test_fuse_run_with_member_dirs(package: ep.EnsemblePackage, runs: Path) -> None:
    moved = runs / "elsewhere"
    (runs / "detections" / "E").rename(moved)
    fused, _, _ = ep.fuse_run(package, runs / "detections", member_dirs={"E": moved})
    assert len(fused)


def test_write_fused_outputs(package: ep.EnsemblePackage, runs: Path) -> None:
    result = ep.write_fused_outputs(package, runs)
    assert result["model_name"] == "ENS" and result["operating_point"] == "channel_ppv_sens10" and result["skipped"] == []
    run_dir = runs / "detections" / "ENS"
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    assert params["scoring"]["score_name"] == RATE_SCORE_NAME and params["scoring"]["threshold"] == -0.2
    for recording in RECORDINGS:
        assert (run_dir / f"{recording}_scores.parquet").is_file() and (run_dir / f"{recording}_detections.json").is_file()
        assert (runs / "derivatives" / "ENS" / f"{recording}_events.tsv").is_file()
    detections = sum(len(v) for r in RECORDINGS for v in json.loads((run_dir / f"{r}_detections.json").read_text()).values())
    assert detections == result["n_events"]
    fused, _, _ = ep.fuse_run(package, runs / "detections")
    assert result["n_events"] == int((fused["prob"] >= -0.2).sum())

    inventory = pd.DataFrame([{"recording": r, "subject": r.split("_")[0], "duration_s": 120.0, "channels": ["a", "b"], "n_channels": 2}
                              for r in RECORDINGS])
    loaded, dropped = load_model_input(run_dir, inventory, EvalConfig())
    assert dropped.empty and len(loaded.scored) == len(fused)
    assert np.allclose(np.sort(loaded.scored["prob"]), np.sort(fused["prob"]))


def test_write_fused_outputs_onset_point(package: ep.EnsemblePackage, runs: Path) -> None:
    result = ep.write_fused_outputs(package, runs, operating_point="onset_k1_f1")
    assert result["model_name"] == "ENS_onset_k1_f1"
    run_dir = runs / "detections" / "ENS_onset_k1_f1"
    onsets = pd.read_csv(run_dir / "sub-01_task-x_onsets.tsv", sep="\t")
    assert list(onsets.columns) == ONSET_TSV_COLUMNS
    sidecar = json.loads((run_dir / "sub-01_task-x_onsets.json").read_text(encoding="utf-8"))
    assert sidecar["OperatingPoint"]["name"] == "onset_k1_f1" and sidecar["Threshold"] == -0.2 and sidecar["MinChannels"] == 1


def test_operating_point_errors(package: ep.EnsemblePackage) -> None:
    with pytest.raises(KeyError):
        package.operating_point("missing")
    no_default = ep.EnsemblePackage(name="ENS", members=package.members, fusion="min")
    with pytest.raises(KeyError):
        no_default.operating_point()
