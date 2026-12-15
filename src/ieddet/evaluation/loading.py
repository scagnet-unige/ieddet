"""Loading of event files and recording metadata into long-format tables.

Every event source (a detector run under detections/<model_name>/, its scored events, or the
manual annotations, as events JSONs or as the interpretation TSVs of an annotated BIDS dataset) is
loaded into the same table with one row per event and the columns of EVENT_COLUMNS. The source name is stored in the 'rater' column, so
ground truth is handled exactly like any model.

Scored runs are read from '*_scores.parquet' (candidate events with their score in 'prob').
Events at a threshold are rebuilt with ieddet.utils.postprocess.threshold_scored_events and the
run's event_merge_s (see scoring_params). Epoch scores are loaded by ieddet.evaluation.epochs.

The BIDS naming of the recordings (parse_entities, recording_key, recording_inventory) is defined
in ieddet.utils.bids, and the readers of one events JSON, scored events file or params.json
(load_events_json, load_scores_file, read_params, with EVENT_COLUMNS and empty_events) in
ieddet.utils.io next to their writers.
validate_raters (ieddet.utils.bids) lists events whose recording or channel is absent from the recording inventory;
metrics.count_table raises on events of an inventoried recording whose channel is unknown
(strict mode), instead of counting them on a phantom channel.
"""
import tempfile
from pathlib import Path

import pandas as pd

from ieddet.utils.io import empty_events, load_events_json, load_scores_file, manual_annotations_to_json, read_params, scores_files

# Suffix of the annotation files in the derivatives folder of an annotated BIDS dataset
INTERPRETATION_SUFFIX: str = "_interpretation.tsv"


def load_rater(directory: str | Path, rater: str, pattern: str = "*_detections.json", exclude_hfo: bool = True) -> pd.DataFrame:
    """Loads every events JSON matching a pattern in a directory as one rater.

    Args:
        directory: Folder of events JSONs.
        rater: Name stored in the 'rater' column.
        pattern: Glob pattern of the files.
        exclude_hfo: Whether events flagged as HFO are dropped.

    Returns:
        The concatenated event table (empty when no event is found).
    """
    frames = [load_events_json(p, rater, exclude_hfo) for p in sorted(Path(directory).glob(pattern))]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else empty_events()


def load_ground_truth(manual_dir: str | Path, rater: str = "GT", exclude_hfo: bool = True) -> pd.DataFrame:
    """Loads the manual annotation JSONs (one '*_events.json' per recording) as a rater.

    Args:
        manual_dir: Folder of the annotation JSONs.
        rater: Name stored in the 'rater' column.
        exclude_hfo: Whether events flagged as HFO are dropped.

    Returns:
        The event table of the annotations.
    """
    return load_rater(manual_dir, rater, pattern="*_events.json", exclude_hfo=exclude_hfo)


def ground_truth_from_bids(bids_root: str | Path, rater: str = "GT") -> pd.DataFrame:
    """Loads the manual annotations of an annotated BIDS dataset as a rater.

    Every derivatives/<recording>_events_interpretation.tsv (columns time_in_sec and chans, the
    format of scripts/make_annotated_dataset.py) is converted to an events JSON
    (ieddet.utils.io.manual_annotations_to_json) in a temporary folder and read by
    load_ground_truth, so the annotations need no separate copy.

    Args:
        bids_root: Annotated BIDS dataset.
        rater: Name stored in the 'rater' column.

    Returns:
        The event table of the annotations.

    Raises:
        FileNotFoundError: If the dataset has no interpretation file.
    """
    files = sorted((Path(bids_root) / "derivatives").glob(f"sub-*{INTERPRETATION_SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"No derivatives/*{INTERPRETATION_SUFFIX} in {bids_root}.")
    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            manual_annotations_to_json(path, Path(tmp) / path.name.replace(INTERPRETATION_SUFFIX, ".json"))
        return load_ground_truth(tmp, rater)


def scoring_params(model_dir: str | Path) -> dict:
    """Returns the scoring block of a model run (BaseIEDDetector.scoring_info, stored in params.json).

    Args:
        model_dir: Detections folder of a model.

    Returns:
        Mapping with score_name, score_kind, threshold, score_floor, event_merge_s, epoch_s and the
        other keys of the stored block; empty when the folder has no params.json or the file has
        no scoring block.
    """
    return dict(read_params(model_dir).get("scoring") or {})


def discover_models(detections_root: str | Path) -> pd.DataFrame:
    """Lists the model runs under a detections root.

    A model run is a folder holding params.json.

    Args:
        detections_root: Root holding one folder per model.

    Returns:
        One row per model with its folder, detector class, number of detections, scored events and
        epoch score files, the scoring parameters needed to rebuild events from the scored events
        (score_name, event_merge_s), the event-time rule of the run (event_time_rule, None for runs
        written before the marker existed; informational, not enforced), and every parameter of
        params.json as a column.
    """
    rows = []
    for model_dir in sorted(Path(detections_root).iterdir()) if Path(detections_root).is_dir() else []:
        if not model_dir.is_dir() or not (model_dir / "params.json").exists():
            continue
        params = read_params(model_dir)
        scoring = scoring_params(model_dir)
        n_scores = len(scores_files(model_dir))
        n_epochs = len(list(model_dir.glob("*_epochs.npz")))
        rows.append({
            "model": params.get("model_name", model_dir.name),
            "detector": params.get("detector", ""),
            "path": model_dir,
            "n_detections": len(list(model_dir.glob("*_detections.json"))),
            "n_scores": n_scores,
            "has_scores": n_scores > 0,
            "n_epochs": n_epochs,
            "has_epochs": n_epochs > 0,
            "score_name": scoring.get("score_name"),
            "event_merge_s": scoring.get("event_merge_s"),
            "event_time_rule": scoring.get("event_time_rule"),
            **{k: v for k, v in params.items() if k not in ("model_name", "detector")},
        })
    return pd.DataFrame(rows)


def load_models(
    detections_root: str | Path,
    models: list[str] | None = None,
    scored: bool = False,
    exclude_hfo: bool = True
) -> pd.DataFrame:
    """Loads the events of several model runs, one rater per model folder.

    Args:
        detections_root: Root holding one folder per model.
        models: Model folders to load; None loads every folder.
        scored: Whether the scored events (candidate events down to the score floor, with their
            score in 'prob'; see scores_files) are loaded instead of the thresholded
            '*_detections.json' files.
        exclude_hfo: Whether events flagged as HFO are dropped.

    Returns:
        The concatenated event table.
    """
    frames = []
    for model_dir in sorted(Path(detections_root).iterdir()):
        if not model_dir.is_dir() or (models is not None and model_dir.name not in models):
            continue
        if scored:
            parts = [load_scores_file(p, model_dir.name, exclude_hfo) for p in scores_files(model_dir)]
            parts = [p for p in parts if len(p)]
            frames.append(pd.concat(parts, ignore_index=True) if parts else empty_events())
        else:
            frames.append(load_rater(model_dir, model_dir.name, "*_detections.json", exclude_hfo))
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else empty_events()
