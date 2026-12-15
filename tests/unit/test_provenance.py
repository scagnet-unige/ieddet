"""Tests of the provenance helpers: source identity, environment, and line frequency resolution."""
import json
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np

from ieddet.utils.prep import resolve_line_frequency
from ieddet.utils.provenance import environment_info, source_info, write_provenance_json


def _raw(n_channels: int = 3, sfreq: float = 100.0, seconds: float = 2.0) -> mne.io.RawArray:
    """Builds a zero-valued EEG recording.

    Args:
        n_channels: Number of channels.
        sfreq: Sampling rate in Hz.
        seconds: Duration in seconds.

    Returns:
        The recording.
    """
    info = mne.create_info([f"C{i}" for i in range(n_channels)], sfreq, "eeg")
    return mne.io.RawArray(np.zeros((n_channels, int(sfreq * seconds))), info, verbose="ERROR")


def test_source_info_describes_file_and_signal(tmp_path: Path) -> None:
    """Checks that source_info describes the file and the signal and is JSON-serializable."""
    recording = tmp_path / "sub-01_task-sleep_ieeg.edf"
    recording.write_bytes(b"x" * 1234)
    info = source_info(recording, _raw())
    assert info["file_name"] == recording.name
    assert info["size_bytes"] == 1234
    assert info["sfreq"] == 100.0
    assert info["n_channels"] == 3 and info["channels"] == ["C0", "C1", "C2"]
    assert info["duration_s"] == 2.0
    json.dumps(info)


def test_environment_info_is_serializable_and_does_not_import_torch() -> None:
    """Checks that environment_info is serializable and does not import torch."""
    json.dumps(environment_info())
    code = "import sys; from ieddet.utils.provenance import environment_info; environment_info(); print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, '.'); {code}"], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_write_provenance_json_adds_schema_and_timestamp(tmp_path: Path) -> None:
    """Checks that the provenance document gets its schema version and creation time."""
    out = tmp_path / "x_provenance.json"
    write_provenance_json(out, {"run": {"model_name": "m"}})
    document = json.loads(out.read_text())
    assert document["schema_version"] == 1 and "created" in document
    assert document["run"] == {"model_name": "m"}


def test_resolve_line_frequency_sidecar_default_and_missing_path(tmp_path: Path) -> None:
    """Checks the line frequency from the sidecar, the default and a missing path."""
    recording = tmp_path / "sub-01_ieeg.edf"
    assert resolve_line_frequency(recording, 50.0) == (50.0, "default")
    recording.with_suffix(".json").write_text(json.dumps({"PowerLineFrequency": 60}))
    assert resolve_line_frequency(recording, 50.0) == (60.0, "sidecar")
    assert resolve_line_frequency(None, 50.0) == (50.0, "default")
