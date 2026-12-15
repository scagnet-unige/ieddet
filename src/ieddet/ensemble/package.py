"""Ensemble packages: the high-certainty ensemble applied to new recordings with fixed transforms.

In the evaluation (ieddet.evaluation.ensemble) the rate transform of every member is fitted per
subject on the other subjects of the annotated dataset. A new recording has no other subjects, so
an ensemble package carries transforms fitted once and held fixed:

- the deployment transform of each calibrated member (LightGBM, CNN), which maps the probability
  of its deployment model to the detection-rate scale of the fold models, max(z(p), z0), the scale
  on which the member's operating points were selected;
- the ensemble transform of each member, fitted on the candidates and channel-minutes of all
  subjects of the member's out-of-sample run, which maps the member score (calibrated z, or the
  envelope ratio of Envelope) to the common scale of the ensemble.

The fused candidates are ieddet.ensemble.fusion.fuse_candidates of the members with the same fixed
transforms for every subject, so the fusion rule, the grouping and the common floor z0 are those of
the evaluation; only the fitting subjects of the ensemble transforms differ (all subjects instead
of the other subjects). The operating points are global thresholds in ensemble z.

Package layout (pretrained/<name>/):

    ensemble.yaml       name, fusion, merge_s, members (name, package folder, the summary of each
                        transform and the z0 of the deployment transform), operating points,
                        default operating point, provenance
    transforms.npz      reference scores of every transform: <member>__deployment and
                        <member>__ensemble

The fused run is written under output_root with the layout of a scored detector run, so that every
reader of the evaluation applies: detections/<name>/params.json (scoring block with score_name
neg_log10_rate), <prefix>_scores.parquet (fused candidates, prob = fused z), the detections JSON
at the operating point, the onset files at an onset operating point, and the BIDS events TSV with
its sidecar under derivatives/<name>/, mirroring the derivative tree of the first member. Epoch
scores are not fused. classify_ensemble runs the member packages in scored mode and fuses their
runs (ieddet-classify with an ensemble package); a recording that a member failed is reported and
left out of the fused run.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ieddet.detectors.base import BIDS_VERSION, constructor_params
from ieddet.ensemble.fusion import check_fusion, fuse_candidates
from ieddet.ensemble.transform import (
    RATE_SCORE_NAME, RATE_STEP, RateTransform, rate_grid_floor, transform_from_record, transform_summary,
)
from ieddet.pipelines.classify import classify, detector_class, read_model_package
from ieddet.utils.bids import parse_entities, recording_key
from ieddet.utils.io import (
    EVENT_COLUMNS, _atomic_write, create_events_sidecar_json, events_to_json, events_to_tsv, load_scores_file, read_params,
    scored_events_to_parquet, write_json_atomic,
)
from ieddet.utils.onsets import write_onset_files
from ieddet.utils.postprocess import DEFAULT_NMS_MIN_DISTANCE_S, EVENT_TIME_RULE, threshold_scored_events
from ieddet.utils.schemas import EventFrame

PACKAGE_FILE: str = "ensemble.yaml"
TRANSFORMS_FILE: str = "transforms.npz"
DETECTOR_NAME: str = "Ensemble"
# Scores of the member runs that the package accepts: probabilities pass through the deployment
# transform, calibrated runs and envelope ratios enter the ensemble transform directly
PROBABILITY: str = "probability"
DIRECT_SCORES: frozenset[str] = frozenset({RATE_SCORE_NAME, "envelope_ratio"})


@dataclass(frozen=True)
class EnsembleMember:
    """One member of an ensemble package.

    Attributes:
        name: Model name of the member outputs (output_root/detections/<name>/); equal to the
            model_name of its package.
        package: Folder of the member package, relative to the ensemble package or absolute.
        ensemble: Fixed transform from the member score to the ensemble scale.
        deployment: Deployment transform from the probability of the member's deployment model to
            the detection-rate scale of its fold models; None for a member without calibration
            (Envelope).
        z0: Common floor of the calibrated scores of the member (max(z(p), z0)); None without
            deployment transform.
    """
    name: str
    package: str
    ensemble: RateTransform
    deployment: RateTransform | None = None
    z0: float | None = None

    def member_scores(self, scores: np.ndarray, score_name: str) -> np.ndarray:
        """Maps the scores of a member run to the scale of the ensemble transform.

        Args:
            scores: Candidate scores of the run.
            score_name: score_name of the run's scoring block.

        Returns:
            The calibrated z for probabilities (deployment transform, clipped at z0), the scores
            unchanged for calibrated runs and envelope ratios.

        Raises:
            ValueError: If the score is a probability and the member has no deployment transform,
                or the score name is not accepted.
        """
        scores = np.asarray(scores, dtype=float)
        if score_name == PROBABILITY:
            if self.deployment is None or self.z0 is None:
                raise ValueError(f"Member {self.name} scores probabilities but has no deployment transform.")
            return self.deployment.calibrated(scores, self.z0)
        if score_name in DIRECT_SCORES:
            return scores
        raise ValueError(f"Member {self.name}: score {score_name!r} is not accepted; expected {PROBABILITY!r} or one of {sorted(DIRECT_SCORES)}.")


@dataclass(frozen=True)
class EnsemblePackage:
    """An ensemble package (see the module docstring).

    Attributes:
        name: Model name of the fused outputs.
        members: Members, in the order of the fusion.
        fusion: Fusion rule (a key of ieddet.ensemble.fusion.FUSIONS).
        merge_s: Grouping distance in seconds of the fused candidates.
        operating_points: Mapping name -> operating point (threshold in ensemble z, view, level,
            rule, and min_channels and merge_s for onset views).
        default_operating_point: Name of the default operating point.
        provenance: Informational record of the build.
    """
    name: str
    members: tuple[EnsembleMember, ...]
    fusion: str
    merge_s: float = DEFAULT_NMS_MIN_DISTANCE_S
    operating_points: dict[str, dict[str, Any]] = field(default_factory=dict)
    default_operating_point: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def z0(self) -> float:
        """Common floor of the fused scores: the largest floor_z of the ensemble transforms."""
        return float(max(m.ensemble.floor_z for m in self.members))

    def operating_point(self, name: str | None = None) -> tuple[str, dict[str, Any]]:
        """Returns an operating point of the package.

        Args:
            name: Name of the operating point; None for the default.

        Returns:
            (name, operating point).

        Raises:
            KeyError: If the operating point is not in the package, or no name is given and the
                package has no default.
        """
        name = name or self.default_operating_point
        if name is None:
            raise KeyError("The package has no default operating point; name one.")
        if name not in self.operating_points:
            raise KeyError(f"Operating point {name!r} is not in the package; available: {sorted(self.operating_points)}.")
        return name, dict(self.operating_points[name])


def json_safe(value: Any) -> Any:
    """Converts numpy scalars and tuples of a nested structure to plain YAML/JSON types.

    Args:
        value: Nested mapping, sequence or scalar.

    Returns:
        The same structure with Python builtins only (NaN kept as float).
    """
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_package(package: EnsemblePackage, out_dir: str | Path) -> Path:
    """Writes an ensemble package (ensemble.yaml and transforms.npz); an existing one is replaced.

    Args:
        package: Package to write.
        out_dir: Package folder.

    Returns:
        Path of the written ensemble.yaml.

    Raises:
        ValueError: If the fusion rule is unknown, a transform has no score at or above its floor,
            or the default operating point is missing.
    """
    check_fusion(package.fusion)
    if package.default_operating_point is not None and package.default_operating_point not in package.operating_points:
        raise ValueError(f"Default operating point {package.default_operating_point!r} is not among the operating points.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    members = []
    for member in package.members:
        transforms = {"ensemble": member.ensemble, "deployment": member.deployment}
        for kind, transform in transforms.items():
            if transform is not None and not np.any(transform.scores >= transform.floor):
                raise ValueError(f"The {kind} transform of {member.name} has no score at or above its floor {transform.floor}.")
        arrays[f"{member.name}__ensemble"] = member.ensemble.scores
        record = {"name": member.name, "package": member.package, "ensemble_transform": transform_summary(member.ensemble)}
        if member.deployment is not None:
            arrays[f"{member.name}__deployment"] = member.deployment.scores
            record["deployment_transform"] = transform_summary(member.deployment)
            record["z0"] = float(member.z0)
        members.append(record)
    _atomic_write(out_dir / TRANSFORMS_FILE, lambda f: np.savez_compressed(f, **arrays), mode="wb")
    content = {
        "detector": DETECTOR_NAME, "name": package.name, "fusion": package.fusion, "merge_s": float(package.merge_s),
        "score_name": RATE_SCORE_NAME, "z0": package.z0, "members": members,
        "default_operating_point": package.default_operating_point,
        "operating_points": json_safe(package.operating_points),
        "transforms_file": TRANSFORMS_FILE, "provenance": json_safe(package.provenance),
    }
    path = out_dir / PACKAGE_FILE
    _atomic_write(path, lambda f: yaml.safe_dump(content, f, sort_keys=False, allow_unicode=True))
    return path


def is_ensemble_package(model_dir: str | Path) -> bool:
    """Tells whether a folder holds an ensemble package.

    Args:
        model_dir: Package folder.

    Returns:
        True when the folder holds ensemble.yaml.
    """
    return (Path(model_dir) / PACKAGE_FILE).is_file()


def read_ensemble_package(model_dir: str | Path) -> EnsemblePackage:
    """Reads an ensemble package.

    Args:
        model_dir: Package folder.

    Returns:
        The package, with member package folders resolved relative to model_dir.

    Raises:
        FileNotFoundError: If ensemble.yaml or transforms.npz is missing.
        ValueError: If the fusion rule is unknown or a stored transform does not match its record
            in ensemble.yaml.
    """
    model_dir = Path(model_dir).resolve()
    path = model_dir / PACKAGE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No {PACKAGE_FILE} in {model_dir}.")
    with open(path, "r", encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    check_fusion(content["fusion"])
    arrays = np.load(model_dir / content.get("transforms_file", TRANSFORMS_FILE))

    def transform(key: str, record: dict[str, Any]) -> RateTransform:
        return transform_from_record(arrays[key], record, f"{path} ({key})")

    members = []
    for record in content["members"]:
        name = record["name"]
        deployment = transform(f"{name}__deployment", record["deployment_transform"]) if "deployment_transform" in record else None
        package_dir = Path(record["package"])
        members.append(EnsembleMember(
            name=name, package=str(package_dir if package_dir.is_absolute() else (model_dir / package_dir).resolve()),
            ensemble=transform(f"{name}__ensemble", record["ensemble_transform"]), deployment=deployment,
            z0=float(record["z0"]) if "z0" in record else None,
        ))
    return EnsemblePackage(
        name=content["name"], members=tuple(members), fusion=content["fusion"], merge_s=float(content["merge_s"]),
        operating_points=content.get("operating_points") or {}, default_operating_point=content.get("default_operating_point"),
        provenance=content.get("provenance") or {},
    )


def _member_files(member: EnsembleMember, member_dir: Path, subjects: list[str] | None) -> dict[str, Path]:
    """Lists the scores files of one member run, by recording.

    Args:
        member: Member of the package.
        member_dir: Detections folder of the member run.
        subjects: Optional subject filter ("sub-01" or "01").

    Returns:
        The scores file of every recording of the subjects.

    Raises:
        FileNotFoundError: If the run has no params.json.
        ValueError: If the run was written under another event-time rule.
    """
    if not (member_dir / "params.json").is_file():
        raise FileNotFoundError(f"No params.json in {member_dir}: run the member {member.name} in scored mode first.")
    scoring = read_params(member_dir).get("scoring") or {}
    if scoring.get("event_time_rule") != EVENT_TIME_RULE:
        raise ValueError(f"{member_dir} was written under event-time rule {scoring.get('event_time_rule')!r}, not {EVENT_TIME_RULE!r}.")
    wanted = {s.removeprefix("sub-") for s in subjects} if subjects else None
    files = {recording_key(p.name): p for p in sorted(member_dir.glob("*_scores.parquet"))}
    return {key: path for key, path in files.items() if wanted is None or parse_entities(path.name).get("sub") in wanted}


def _member_events(member: EnsembleMember, member_dir: Path, files: Mapping[str, Path]) -> pd.DataFrame:
    """Loads the candidate events of one member run, mapped to the scale of its ensemble transform.

    Args:
        member: Member of the package.
        member_dir: Detections folder of the member run.
        files: Scores files to load, by recording.

    Returns:
        The candidate events (EVENT_COLUMNS, prob on the scale of the ensemble transform).

    Raises:
        ValueError: If the run scores an unaccepted score.
    """
    score_name = str((read_params(member_dir).get("scoring") or {}).get("score_name"))
    parts = [load_scores_file(p, member.name) for p in files.values()]
    events = pd.concat([p for p in parts if len(p)] or [pd.DataFrame(columns=EVENT_COLUMNS)], ignore_index=True)
    events["prob"] = member.member_scores(events["prob"].to_numpy(dtype=float), score_name)
    return events


def fuse_run(
    package: EnsemblePackage,
    detections_root: str | Path,
    member_dirs: Mapping[str, str | Path] | None = None,
    subjects: list[str] | None = None
) -> tuple[pd.DataFrame, dict[str, dict[str, Path]], list[str]]:
    """Fuses the scored member runs found under a detections root.

    Only the recordings scored by every member are fused; the others are returned as skipped.

    Args:
        package: Ensemble package.
        detections_root: Folder holding one detections folder per member (output_root/detections).
        member_dirs: Detections folder of a member replacing detections_root/<member>, by member
            name (e.g. the out-of-sample runs of the annotated dataset, for the consistency check).
        subjects: Optional subject filter ("sub-01" or "01"); recordings of other subjects in the
            member folders are ignored.

    Returns:
        The fused candidates (EVENT_COLUMNS plus z_<member> and n_members, prob = fused z) of every
        recording scored by all members, the scores files of every member for those recordings, and
        the sorted recordings scored by some members only.

    Raises:
        FileNotFoundError: If a member run has no params.json, or no member scored any recording.
    """
    detections_root = Path(detections_root)
    dirs = {m.name: Path((member_dirs or {}).get(m.name, detections_root / m.name)) for m in package.members}
    found = {m.name: _member_files(m, dirs[m.name], subjects) for m in package.members}
    common = set.intersection(*(set(f) for f in found.values()))
    scored = set().union(*(set(f) for f in found.values()))
    if not scored:
        raise FileNotFoundError(f"No member of {package.name} holds scored events under {detections_root}.")
    files = {name: {key: path for key, path in f.items() if key in common} for name, f in found.items()}
    events = {m.name: _member_events(m, dirs[m.name], files[m.name]) for m in package.members}
    fused_subjects = sorted(set().union(*(set(e["subject"]) for e in events.values())))
    transforms = {m.name: {s: m.ensemble for s in fused_subjects} for m in package.members}
    fused = fuse_candidates(events, transforms, package.name, package.merge_s, package.fusion)
    return fused, files, sorted(scored - common)


def write_fused_outputs(
    package: EnsemblePackage,
    output_root: str | Path,
    operating_point: str | None = None,
    model_name: str | None = None,
    subjects: list[str] | None = None
) -> dict[str, Any]:
    """Fuses the member runs under output_root and writes the fused run.

    Args:
        package: Ensemble package.
        output_root: Root holding the members' detections/ and derivatives/ trees; receives the
            fused run under the same trees.
        operating_point: Operating point of the package (default: its default).
        model_name: Name of the fused run; default: the package name, followed by
            '_<operating point>' for a non-default operating point.
        subjects: Optional subject filter ("sub-01" or "01").

    Returns:
        Mapping with the fused run name, the operating point, its threshold, the fused recordings,
        the recordings skipped because some member did not score them, and the number of fused
        candidates and of events at the threshold.
    """
    output_root = Path(output_root)
    point_name, point = package.operating_point(operating_point)
    if model_name is None:
        model_name = package.name if point_name == package.default_operating_point else f"{package.name}_{point_name}"
    threshold = float(point["threshold"])
    fused, files, skipped = fuse_run(package, output_root / "detections", subjects=subjects)
    fused["rater"] = model_name

    detections_root = output_root / "detections" / model_name
    derivative_root = output_root / "derivatives" / model_name
    detections_root.mkdir(parents=True, exist_ok=True)
    derivative_root.mkdir(parents=True, exist_ok=True)
    first = package.members[0]
    write_json_atomic(derivative_root / "dataset_description.json", {
        "Name": f"IED detections: {model_name}", "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
        "GeneratedBy": [{"Name": DETECTOR_NAME, "Description": f"{package.fusion} fusion of {', '.join(m.name for m in package.members)}"}],
    })
    write_json_atomic(detections_root / "params.json", json_safe({
        "detector": DETECTOR_NAME, "model_name": model_name, "package": package.name,
        "members": [m.name for m in package.members], "fusion": f"{package.fusion}_{RATE_SCORE_NAME}", "merge_s": package.merge_s,
        "operating_point": {"name": point_name, **point},
        "scoring": {"score_name": RATE_SCORE_NAME, "score_kind": "event", "threshold": threshold, "score_floor": rate_grid_floor(package.z0, RATE_STEP),
                    "event_merge_s": None, "event_time_rule": EVENT_TIME_RULE},
        "provenance": package.provenance,
    }))
    n_events = 0
    for recording, member_scores in sorted(files[first.name].items()):
        stem = member_scores.name[: -len("_scores.parquet")]
        candidates = fused[fused["recording"] == recording]
        scored_events_to_parquet(candidates[["onset", "duration", "channel", "is_IED", "is_HFO", "prob"]], detections_root / f"{stem}_scores.parquet")
        events = threshold_scored_events(candidates, threshold, None)
        n_events += len(events)
        table = EventFrame.build(events.to_dict("records") if len(events) else None)
        member_tsv = next((output_root / "derivatives" / first.name).rglob(f"{stem}_events.tsv"), None)
        rel_dir = member_tsv.parent.relative_to(output_root / "derivatives" / first.name) if member_tsv is not None else Path(".")
        events_tsv = derivative_root / rel_dir / f"{stem}_events.tsv"
        events_tsv.parent.mkdir(parents=True, exist_ok=True)
        events_to_tsv(table, events_tsv)
        create_events_sidecar_json(events_tsv.with_suffix(".json"))
        events_to_json(table, detections_root / f"{stem}_detections.json")
        if point.get("level") == "onset":
            write_onset_files(events, detections_root / f"{stem}_onsets.tsv", detections_root / f"{stem}_onsets.json",
                              point_name, point, threshold, RATE_SCORE_NAME)
    return {"model_name": model_name, "operating_point": point_name, "threshold": threshold, "recordings": sorted(files[first.name]),
            "skipped": skipped, "n_candidates": int(len(fused)), "n_events": int(n_events)}


def classify_ensemble(
    model_dir: str | Path,
    bids_root: str | Path,
    output_root: str | Path,
    subjects: list[str] | None = None,
    operating_point: str | None = None,
    model_name: str | None = None,
    device: str | None = None,
    overwrite: bool = False,
    n_jobs: int | None = None,
    max_memory_gb: float | None = None
) -> dict[str, Any]:
    """Classifies a BIDS dataset with an ensemble package.

    Every member package classifies the dataset in scored mode at its default operating point
    (outputs under output_root/detections/<member>/, recordings already classified are kept unless
    overwrite is set), then write_fused_outputs fuses the recordings that every member scored.

    Args:
        model_dir: Folder of the ensemble package.
        bids_root: Root of the BIDS dataset to classify.
        output_root: Root receiving the derivatives/ and detections/ trees of the members and of
            the fused run.
        subjects: Optional subject filter ("sub-01" or "01").
        operating_point: Operating point of the ensemble package (default: its default).
        model_name: Name of the fused run (see write_fused_outputs).
        device: Compute device of the members that accept one (the CNN).
        overwrite: Whether recordings that already have member outputs are recomputed.
        n_jobs: Worker processes scoring the blocks of one recording.
        max_memory_gb: Memory available to the run.

    Returns:
        Mapping with the summary of every member (pipelines.classify.classify), 'failed' (the
        recordings failed by any member) and 'fused' (write_fused_outputs; None when no member
        scored any recording).

    Raises:
        ValueError: If a member name differs from the model_name of its package.
    """
    package = read_ensemble_package(model_dir)
    member_packages = {m.name: read_model_package(m.package) for m in package.members}
    for member in package.members:
        package_name = member_packages[member.name]["params"].get("model_name")
        if package_name != member.name:
            raise ValueError(f"Member {member.name!r} of {package.name} names the package {member.package}, whose model_name is {package_name!r}.")
    summaries, failed = {}, []
    for member in package.members:
        detector = detector_class(member_packages[member.name]["detector"])
        summaries[member.name] = classify(
            member.package, bids_root, output_root, subjects=subjects, scored=True, overwrite=overwrite,
            device=device if "device" in constructor_params(detector) else None, n_jobs=n_jobs, max_memory_gb=max_memory_gb,
        )
        failed += [str(p) for p in summaries[member.name]["failed"]]
    scored = any(summaries[m.name]["processed"] or summaries[m.name]["skipped"] for m in package.members)
    fused = write_fused_outputs(package, output_root, operating_point, model_name, subjects=subjects) if scored else None
    return {"members": summaries, "failed": failed, "fused": fused}
