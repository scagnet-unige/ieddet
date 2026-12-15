"""Manual annotations of the annotated dataset.

Locates and reads the interpretation TSVs of the annotated BIDS dataset
(derivatives/sub-XX_task-sleep_events_interpretation.tsv). Each row holds the onset of one
annotated event (column time_in_sec), its label (annotation) and the space-separated names of
the channels on which it was marked (chans).
"""
from pathlib import Path

import pandas as pd


def interpretation_path(bids_root: str | Path, subject: str) -> Path:
    """Returns the interpretation TSV (manual annotations) of a subject.

    The canonical file derivatives/sub-XX_task-sleep_events_interpretation.tsv is preferred; when it
    is absent, the first file matching derivatives/sub-XX*_interpretation.tsv in sorted order is
    returned.

    Args:
        bids_root: Root of the BIDS dataset holding the derivatives folder.
        subject: Subject label, with or without the 'sub-' prefix (e.g. "01" or "sub-01").

    Returns:
        Path of the interpretation TSV.

    Raises:
        FileNotFoundError: If neither the canonical file nor an alternative exists.
    """
    subj_id = str(subject).removeprefix("sub-")
    derivatives = Path(bids_root) / "derivatives"
    path = derivatives / f"sub-{subj_id}_task-sleep_events_interpretation.tsv"
    if path.exists():
        return path
    alternatives = sorted(derivatives.glob(f"sub-{subj_id}*_interpretation.tsv"))
    if alternatives:
        return alternatives[0]
    raise FileNotFoundError(f"Interpretation TSV not found for sub-{subj_id}")


def read_interpretation(inter_subj_path: str | Path) -> dict[str, list[float]]:
    """Reads the annotated onsets per channel of an interpretation TSV.

    Every row contributes its onset to each channel listed in its space-separated chans field,
    in file order. Rows with an empty chans field carry no channel and are skipped.

    Args:
        inter_subj_path: Path of the interpretation TSV (see interpretation_path).

    Returns:
        Mapping from channel name to the list of its onsets in seconds (time_in_sec), in file
        order.
    """
    tags_df = pd.read_csv(inter_subj_path, sep='\t')
    result_dict: dict[str, list[float]] = {}
    for onset, chans in zip(tags_df['time_in_sec'], tags_df['chans']):
        if not isinstance(chans, str):
            continue
        for name in chans.split(' '):
            result_dict.setdefault(name, []).append(onset)
    result_dict.pop('', None)
    return result_dict
