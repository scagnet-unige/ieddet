"""End-to-end checks of the inference pipeline and its output layout.

The Envelope detector is used because it needs no training and runs in under a second per file.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from ieddet.evaluation.epochs import load_model_epochs
from ieddet.evaluation.loading import load_rater
from ieddet.utils.io import scores_files
from ieddet.utils.bids import recording_key
from ieddet.detectors.base import RunParametersMismatchError
from ieddet.detectors.envelope import EnvelopeDetector
from ieddet.pipelines.classify import classify, package_model
from ieddet.utils.blocks import PARTIAL_DIR
from ieddet.utils.schemas import EventFrame


@pytest.fixture
def detector() -> EnvelopeDetector:
    """Returns an Envelope detector named Env_it."""
    return EnvelopeDetector(model_name="Env_it")


def test_predict_dataset_layout(detector: EnvelopeDetector, bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks the derivative and detections layout, dataset_description.json and params.json of a dataset run.
    """
    summary = detector.predict_dataset(bids_subset, tmp_path)
    assert len(summary["processed"]) == len(subset_recordings)
    assert not summary["failed"]

    derivative_root = tmp_path / "derivatives" / "Env_it"
    detections_root = tmp_path / "detections" / "Env_it"

    description = json.loads((derivative_root / "dataset_description.json").read_text())
    assert description["DatasetType"] == "derivative"
    assert "BIDSVersion" in description

    params = json.loads((detections_root / "params.json").read_text())
    assert params["detector"] == "EnvelopeDetector"
    assert params["k_val"] == detector.k_val

    for recording in subset_recordings:
        paths = detector.get_output_paths(recording, tmp_path)
        rel = recording.relative_to(bids_subset).parent
        assert paths.events_tsv.parent == derivative_root / rel
        assert paths.all_exist()


def test_tsv_and_detections_agree(detector: EnvelopeDetector, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that the events TSV, its sidecar and the detections JSON describe the same events."""
    paths = detector.predict_single_file(subset_recordings[0], tmp_path)

    df = pd.read_csv(paths.events_tsv, sep="\t")
    assert list(df.columns) == list(EventFrame.SCHEMA)

    sidecar = json.loads(paths.events_sidecar.read_text())
    assert set(sidecar) == set(df.columns)

    detections = json.loads(paths.detections_json.read_text())
    assert sum(len(events) for events in detections.values()) == len(df)
    assert set(detections) == set(df["channel"])


def test_rerun_skips_and_overwrite_recomputes(detector: EnvelopeDetector, bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that a rerun skips every recording and overwrite recomputes them."""
    detector.predict_dataset(bids_subset, tmp_path)

    rerun = detector.predict_dataset(bids_subset, tmp_path)
    assert len(rerun["skipped"]) == len(subset_recordings)

    forced = detector.predict_dataset(bids_subset, tmp_path, overwrite=True)
    assert len(forced["processed"]) == len(subset_recordings)


def test_rerun_with_same_parameters_skips(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that a rerun differing only in non-compared parameters (device) skips."""
    EnvelopeDetector(model_name="Env_it", k_val=3.65).predict_dataset(bids_subset, tmp_path)
    rerun = EnvelopeDetector(model_name="Env_it", k_val=3.65, device="cpu").predict_dataset(bids_subset, tmp_path)
    assert len(rerun["skipped"]) == len(subset_recordings)


def test_rerun_with_changed_parameters_is_refused(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that changed parameters raise RunParametersMismatchError unless overwrite is set."""
    EnvelopeDetector(model_name="Env_it", k_val=3.65).predict_dataset(bids_subset, tmp_path)
    params_path = tmp_path / "detections" / "Env_it" / "params.json"
    stored = params_path.read_text()
    changed = EnvelopeDetector(model_name="Env_it", k_val=5.0)

    with pytest.raises(RunParametersMismatchError, match="prob_threshold"):
        changed.predict_dataset(bids_subset, tmp_path)
    with pytest.raises(RunParametersMismatchError):
        changed.predict_single_file(subset_recordings[0], tmp_path)
    assert params_path.read_text() == stored

    forced = changed.predict_dataset(bids_subset, tmp_path, overwrite=True)
    assert len(forced["processed"]) == len(subset_recordings)
    assert json.loads(params_path.read_text())["k_val"] == 5.0


def test_folder_missing_keys_is_compatible(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that a params.json lacking keys stays compatible while a shared key that differs is refused."""
    detector = EnvelopeDetector(model_name="Env_it")
    detector.predict_dataset(bids_subset, tmp_path)
    params_path = tmp_path / "detections" / "Env_it" / "params.json"
    current = json.loads(params_path.read_text())
    older = {k: v for k, v in current.items() if k not in ("scoring", "epoch_s", "score_floor", "peak_search_s")}
    params_path.write_text(json.dumps({**older, "scoring": {"event_time_rule": current["scoring"]["event_time_rule"]}}))
    assert len(detector.predict_dataset(bids_subset, tmp_path)["skipped"]) == len(subset_recordings)

    params_path.write_text(json.dumps({**older, "scoring": {"event_time_rule": "another rule"}}))
    with pytest.raises(RunParametersMismatchError, match="event_time_rule"):
        detector.predict_dataset(bids_subset, tmp_path)


def test_provenance_sidecar_is_written_and_not_required(detector: EnvelopeDetector, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks the provenance document and that its absence does not trigger a rerun."""
    paths = detector.predict_single_file(subset_recordings[0], tmp_path)
    assert paths.provenance_json.parent == paths.detections_json.parent

    document = json.loads(paths.provenance_json.read_text())
    assert document["schema_version"] == 1
    assert document["run"] == {
        "detector": "EnvelopeDetector", "model_name": "Env_it", "scored": False, "save_windows": False, "params_file": "params.json"
    }
    assert document["source"]["file_name"] == subset_recordings[0].name
    assert document["source"]["size_bytes"] == subset_recordings[0].stat().st_size
    assert document["preprocessing"]["sfreq_after"] == document["source"]["sfreq"]
    assert document["preprocessing"]["line_frequency_origin"] in ("sidecar", "default")
    assert "numpy" in document["environment"]["packages"]

    paths.provenance_json.unlink()
    assert paths.all_exist()
    assert detector.predict_single_file(subset_recordings[0], tmp_path) == paths
    assert not paths.provenance_json.exists()


def test_provenance_in_scored_mode(detector: EnvelopeDetector, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that the provenance of a scored run records scored = True."""
    paths = detector.predict_single_file(subset_recordings[0], tmp_path, scored=True)
    assert json.loads(paths.provenance_json.read_text())["run"]["scored"] is True


def test_subject_filter(detector: EnvelopeDetector, bids_subset: Path, tmp_path: Path) -> None:
    """Checks that the subject filter restricts the processed recordings."""
    summary = detector.predict_dataset(bids_subset, tmp_path, subjects=["01"])
    assert [p.name.split("_")[0] for p in summary["processed"]] == ["sub-01"]


def test_models_sharing_an_output_root_stay_separate(bids_subset: Path, tmp_path: Path) -> None:
    """Checks that every model run into the same output root writes its own folders and parameters."""
    models = [EnvelopeDetector(model_name=f"Env_k-{k:g}", k_val=k) for k in (3.0, 5.0)]
    for model in models:
        model.predict_dataset(bids_subset, tmp_path)

    for model in models:
        params = json.loads((tmp_path / "detections" / model.model_name / "params.json").read_text())
        assert params["k_val"] == model.k_val
        assert (tmp_path / "derivatives" / model.model_name / "dataset_description.json").exists()


@pytest.mark.slow
def test_long_recordings_get_one_output_set(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that recordings processed in contexts get one output set each, consistent with an unscored run.
    """
    # A 20 s context makes the 60 s subset recordings long: they are processed in contexts
    scored = EnvelopeDetector(model_name="Env_long", context_s=20.0, block_pad_s=10.0)
    summary = scored.predict_dataset(bids_subset, tmp_path, scored=True)
    assert len(summary["processed"]) == len(subset_recordings) and not summary["failed"]
    detections_root = tmp_path / "detections" / "Env_long"
    assert not (detections_root / PARTIAL_DIR).exists()
    for recording in subset_recordings:
        paths = scored.get_output_paths(recording, tmp_path)
        assert paths.all_exist(scored=True)
        processing = json.loads(paths.provenance_json.read_text())["processing"]
        assert processing["mode"] == "contexts" and processing["n_contexts"] == 3

    # One file of each kind per recording, readable by the evaluation
    assert len(scores_files(detections_root)) == len(subset_recordings)
    events = load_rater(detections_root, "Env_long")
    assert set(events["recording"]) == {recording_key(r.name) for r in subset_recordings}
    epochs = load_model_epochs(detections_root)
    assert epochs["score"].notna().any()

    # The thresholded outputs of an unscored run equal those rebuilt from the scored candidates
    unscored = EnvelopeDetector(model_name="Env_long_unscored", context_s=20.0, block_pad_s=10.0)
    unscored.predict_dataset(bids_subset, tmp_path)
    for recording in subset_recordings:
        a = scored.get_output_paths(recording, tmp_path).detections_json
        b = unscored.get_output_paths(recording, tmp_path).detections_json
        assert json.loads(a.read_text()) == json.loads(b.read_text())


@pytest.mark.slow
def test_onset_operating_point_on_long_recordings(bids_subset: Path, subset_recordings: list[Path], tmp_path: Path) -> None:
    """Checks that an onset operating point works on recordings processed in contexts."""
    points = {
        "channel_f1": {"view": "channel", "level": "channel", "rule": "f1", "threshold": 4.0},
        "onset_k2_f1": {"view": "onset_k2", "level": "onset", "rule": "f1", "min_channels": 2, "merge_s": 0.1, "threshold": 2.5},
    }
    package_model(EnvelopeDetector(model_name="Envelope", context_s=20.0, block_pad_s=10.0), tmp_path / "envelope", operating_points=points)
    summary = classify(tmp_path / "envelope", bids_subset, tmp_path / "out", operating_point="onset_k2_f1")
    assert len(summary["onsets"]) == len(subset_recordings) and not summary["failed"]
    for tsv in summary["onsets"]:
        provenance = tsv.with_name(tsv.name.replace("_onsets.tsv", "_provenance.json"))
        assert json.loads(provenance.read_text())["processing"]["mode"] == "contexts"


@pytest.mark.slow
def test_full_dataset_discovery(full_dataset: Path) -> None:
    """Checks that the full dataset holds 25 recordings (slow)."""
    recordings = EnvelopeDetector.find_recordings(full_dataset)
    assert len(recordings) == 25


@pytest.mark.slow
def test_full_dataset_envelope_run(full_dataset: Path, tmp_path: Path) -> None:
    """Checks that Envelope classifies the full dataset without failure (slow)."""
    summary = EnvelopeDetector(model_name="Env_full").predict_dataset(full_dataset, tmp_path)
    assert not summary["failed"]
    assert len(summary["processed"]) == 25
