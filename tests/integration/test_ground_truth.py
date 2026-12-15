"""Agreement of the two ground-truth sources of the annotated dataset.

Training reads derivatives/sub-XX_task-sleep_events_interpretation.tsv, the evaluation reads
data/input/manual_der_JSONS/sub-XX_task-sleep_events.json. Every subject must give the same
channels and the same events in both.
"""
import json
from pathlib import Path

import pytest

from ieddet.utils.annotations import read_interpretation
from ieddet.utils.io import manual_annotations_to_json
from tests.conftest import FULL_DATASET_ROOT, REPO_ROOT

EVALUATION_JSON_DIR = REPO_ROOT / "data" / "input" / "manual_der_JSONS"
ONSET_DECIMALS: int = 4


def _subjects() -> list[str]:
    """Lists the subjects with an interpretation TSV in the full dataset.

    Returns:
        Sorted subject labels, empty when the dataset is missing.
    """
    tsv_dir = FULL_DATASET_ROOT / "derivatives"
    if not tsv_dir.exists():
        return []
    return sorted(p.name.split("_")[0] for p in tsv_dir.glob("sub-*_task-sleep_events_interpretation.tsv"))


SUBJECTS = _subjects()


@pytest.fixture(scope="module")
def sources() -> tuple[Path, Path]:
    """Returns the folders of the training TSVs and of the evaluation JSONs; skips when either is missing."""
    tsv_dir = FULL_DATASET_ROOT / "derivatives"
    if not tsv_dir.exists() or not EVALUATION_JSON_DIR.exists():
        pytest.skip(f"Ground-truth sources missing under {REPO_ROOT / 'data' / 'input'}")
    return tsv_dir, EVALUATION_JSON_DIR


def test_every_subject_has_both_sources(sources: tuple[Path, Path]) -> None:
    """Checks that the 25 subjects have both a training TSV and an evaluation JSON."""
    tsv_dir, json_dir = sources
    json_subjects = sorted(p.name.split("_")[0] for p in json_dir.glob("sub-*_task-sleep_events.json"))
    assert SUBJECTS == json_subjects
    assert len(SUBJECTS) == 25


@pytest.mark.parametrize("subject", SUBJECTS)
def test_training_tsv_equals_evaluation_json(subject: str, sources: tuple[Path, Path], tmp_path: Path) -> None:
    """Checks that the converter and the training reader reproduce the evaluation JSON of a subject."""
    tsv_dir, json_dir = sources
    tsv_path = tsv_dir / f"{subject}_task-sleep_events_interpretation.tsv"
    evaluation = json.loads((json_dir / f"{subject}_task-sleep_events.json").read_text())

    # Converter output: identical to the evaluation file, flags and durations included
    converted_path = manual_annotations_to_json(tsv_path, tmp_path / f"{subject}.json")
    assert json.loads(Path(converted_path).read_text()) == evaluation

    # Training reader: same channels and per-channel onsets, HFO events excluded from the evaluation side
    training = read_interpretation(tsv_path)
    evaluation_onsets = {
        channel: sorted(ev["Onset_S"] for ev in events if not ev["is_HFO"])
        for channel, events in evaluation.items()
    }
    training_onsets = {
        channel: sorted(round(float(t), ONSET_DECIMALS) for t in onsets)
        for channel, onsets in training.items()
    }
    assert training_onsets == {ch: on for ch, on in evaluation_onsets.items() if on}
