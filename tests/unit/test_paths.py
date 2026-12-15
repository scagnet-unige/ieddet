"""Tests of the output paths and the BIDS discovery of BaseIEDDetector on empty-file BIDS trees."""
from pathlib import Path

import pytest

from ieddet.detectors.base import BaseIEDDetector
from ieddet.detectors.envelope import EnvelopeDetector


@pytest.fixture
def detector() -> EnvelopeDetector:
    """Returns an Envelope detector named Env_test."""
    return EnvelopeDetector(model_name="Env_test")


@pytest.mark.parametrize(
    "source, rel_tsv, detections_name",
    [
        (
            "sub-01/ieeg/sub-01_task-sleep_desc-bipolar_ieeg.edf",
            "sub-01/ieeg/sub-01_task-sleep_desc-bipolar_events.tsv",
            "sub-01_task-sleep_desc-bipolar_detections.json",
        ),
        (
            "sub-02/ses-night1/ieeg/sub-02_ses-night1_task-sleep_run-2_ieeg.fif",
            "sub-02/ses-night1/ieeg/sub-02_ses-night1_task-sleep_run-2_events.tsv",
            "sub-02_ses-night1_task-sleep_run-2_detections.json",
        ),
        (
            # Non-BIDS tokens of a file name are kept, so distinct source files never share outputs
            "chunks/sub-03_task-rest_ieeg_00600s_to_01200s_ieeg.fif",
            "sub-03/ieeg/sub-03_task-rest_ieeg_00600s_to_01200s_events.tsv",
            "sub-03_task-rest_ieeg_00600s_to_01200s_detections.json",
        ),
    ],
)
def test_output_paths_mirror_bids_entities(detector: EnvelopeDetector, tmp_path: Path, source: str, rel_tsv: str, detections_name: str) -> None:
    """Checks that the output paths mirror the subject, session and datatype folders and keep every entity."""
    paths = detector.get_output_paths(Path("/bids") / source, tmp_path)

    assert paths.derivative_root == tmp_path / "derivatives" / "Env_test"
    assert paths.detections_root == tmp_path / "detections" / "Env_test"
    assert paths.events_tsv == paths.derivative_root / rel_tsv
    assert paths.events_sidecar == paths.events_tsv.with_suffix(".json")
    assert paths.detections_json == paths.detections_root / detections_name


def test_output_paths_reject_files_without_subject(detector: EnvelopeDetector, tmp_path: Path) -> None:
    """Checks that a file without a 'sub-' entity raises ValueError."""
    with pytest.raises(ValueError):
        detector.get_output_paths(Path("recording_ieeg.edf"), tmp_path)


def test_find_recordings_handles_sessions_and_skips_derivatives(make_bids_tree) -> None:
    """Checks that discovery finds session recordings, skips derivatives and unsupported formats."""
    root = make_bids_tree([
        "sub-01/ieeg/sub-01_task-sleep_ieeg.edf",
        "sub-01/ieeg/sub-01_task-sleep_ieeg.json",
        "sub-02/ses-1/ieeg/sub-02_ses-1_task-sleep_ieeg.fif",
        "sub-02/ses-2/ieeg/sub-02_ses-2_task-sleep_ieeg.edf",
        "sub-03/ieeg/sub-03_task-sleep_ieeg.vhdr",
        "derivatives/model/sub-01/ieeg/sub-01_task-sleep_ieeg.edf",
    ])
    found = [p.relative_to(root).as_posix() for p in BaseIEDDetector.find_recordings(root)]
    assert found == [
        "sub-01/ieeg/sub-01_task-sleep_ieeg.edf",
        "sub-02/ses-1/ieeg/sub-02_ses-1_task-sleep_ieeg.fif",
        "sub-02/ses-2/ieeg/sub-02_ses-2_task-sleep_ieeg.edf",
    ]


def test_find_recordings_includes_scalp_eeg(make_bids_tree) -> None:
    """Checks that discovery includes scalp _eeg recordings and skips temporary files."""
    root = make_bids_tree([
        "sub-01/eeg/sub-01_task-clinical_eeg.edf",
        "sub-01/eeg/sub-01_task-clinical_eeg.json",
        "sub-01/eeg/sub-01_task-clinical_events.tsv",
        "sub-01/eeg/sub-01_task-clinical_eeg.tmp.edf",
        "sub-02/ieeg/sub-02_task-sleep_ieeg.edf",
        "sub-03/eeg/sub-03_task-x_eeg.vhdr",
    ])
    found = [p.relative_to(root).as_posix() for p in BaseIEDDetector.find_recordings(root)]
    assert found == ["sub-01/eeg/sub-01_task-clinical_eeg.edf", "sub-02/ieeg/sub-02_task-sleep_ieeg.edf"]


def test_output_paths_of_scalp_eeg(detector: EnvelopeDetector, tmp_path: Path) -> None:
    """Checks the output paths of a scalp EEG recording."""
    paths = detector.get_output_paths(Path("/bids/sub-S01/eeg/sub-S01_task-excerpt_eeg.edf"), tmp_path)
    assert paths.events_tsv == paths.derivative_root / "sub-S01/eeg/sub-S01_task-excerpt_events.tsv"
    assert paths.detections_json.name == "sub-S01_task-excerpt_detections.json"


@pytest.mark.parametrize("subjects", [["02"], ["sub-02"]])
def test_find_recordings_subject_filter(make_bids_tree, subjects: list[str]) -> None:
    """Checks that the subject filter accepts both notations."""
    root = make_bids_tree([
        "sub-01/ieeg/sub-01_task-sleep_ieeg.edf",
        "sub-02/ieeg/sub-02_task-sleep_ieeg.edf",
    ])
    found = BaseIEDDetector.find_recordings(root, subjects=subjects)
    assert [p.name for p in found] == ["sub-02_task-sleep_ieeg.edf"]


def test_unknown_parameter_warns() -> None:
    """Checks that an unknown constructor parameter emits a warning naming it."""
    with pytest.warns(UserWarning, match="k_vall"):
        EnvelopeDetector(model_name="typo", k_vall=3.0)


def test_params_are_json_serializable(detector: EnvelopeDetector) -> None:
    """Checks that get_params reports the model name and k_val."""
    params = detector.get_params()
    assert params["model_name"] == "Env_test"
    assert params["k_val"] == detector.k_val
