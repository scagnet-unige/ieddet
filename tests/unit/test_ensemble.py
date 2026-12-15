"""Tests of the score-level ensembles (ieddet.ensemble.fusion and ieddet.evaluation.ensemble).

Covers the rate transforms, the fusion of candidates and epoch scores, and the evaluation of an
ensemble as a rater.
"""
import numpy as np
import pandas as pd
import pytest

from ieddet.ensemble.fusion import common_floors
from ieddet.ensemble.fusion import fuse_candidates as fuse_tables
from ieddet.ensemble.transform import RateTransform
from ieddet.evaluation.ensemble import ensemble_input, fit_rate_transforms, fuse_epoch_scores
from ieddet.evaluation.evaluate import F1_RULE, EvalConfig, ModelInput, View, evaluate_models

SUBJECTS = ["sub-01", "sub-02", "sub-03"]


def fuse_candidates(members: list[ModelInput], transforms: dict, name: str, **kwargs) -> pd.DataFrame:
    """Fuses the candidates of model inputs (ieddet.ensemble.fusion.fuse_candidates on their tables)."""
    return fuse_tables({m.name: m.scored for m in members}, transforms, name, **kwargs)


@pytest.fixture
def inventory() -> pd.DataFrame:
    """Returns an inventory of three subjects with one 60 s recording of two channels each."""
    return pd.DataFrame([
        {"recording": f"{s}_task-x", "subject": s, "duration_s": 60.0, "channels": ["a", "b"], "n_channels": 2}
        for s in SUBJECTS
    ])


def events(name: str, rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """Builds candidate events from (subject, channel, onset, prob) tuples.

    Args:
        name: Rater name.
        rows: (subject, channel, onset, prob) tuples.

    Returns:
        The event table.
    """
    return pd.DataFrame([
        {"rater": name, "recording": f"{s}_task-x", "subject": s, "channel": ch, "onset": t, "duration": 0.05,
         "prob": p, "is_IED": True, "is_HFO": False}
        for s, ch, t, p in rows
    ])


def member(name: str, rows: list[tuple[str, str, float, float]], floor: float, test_subjects: list[str] | None = None,
           epoch_scores: pd.DataFrame | None = None) -> ModelInput:
    """Builds an ensemble member.

    Args:
        name: Rater name.
        rows: (subject, channel, onset, prob) tuples of its candidates.
        floor: Score floor of the member.
        test_subjects: Subjects outside the calibration set.
        epoch_scores: Epoch scores of the member, or None.

    Returns:
        The model input.
    """
    return ModelInput(name=name, scored=events(name, rows), thresholds=np.linspace(floor, 10 * floor, 10), test_subjects=test_subjects or [],
                      epoch_scores=epoch_scores, params={"scoring": {"score_floor": floor}})


def background(seed: int, scale: float, n: int = 40) -> list[tuple[str, str, float, float]]:
    """Builds random candidates on every subject and channel, with scores uniform in [scale * 0.1, scale].

    Args:
        seed: Seed of the candidates.
        scale: Upper bound of the scores.
        n: Candidates per channel.

    Returns:
        (subject, channel, onset, prob) tuples.
    """
    rng = np.random.default_rng(seed)
    return [(s, ch, float(t), float(p)) for s in SUBJECTS for ch in ("a", "b")
            for t, p in zip(np.sort(rng.uniform(0.0, 60.0, n)), rng.uniform(0.1 * scale, scale, n))]


def test_rate_transform_is_monotone_and_floored() -> None:
    """Checks the values of the rate transform, its floor and NaN handling."""
    transform = RateTransform(scores=np.array([0.1, 0.2, 0.3, 0.4]), channel_minutes=2.0, floor=0.1)
    z = transform(np.array([0.0, 0.1, 0.25, 0.4, 5.0, np.nan]))
    np.testing.assert_allclose(z[:5], -np.log10(np.array([4, 4, 2, 1, 1]) / 2.0))
    assert np.isnan(z[5])
    assert transform.floor_z == pytest.approx(-np.log10(2.0))


def test_rate_transform_excludes_the_held_out_subject(inventory: pd.DataFrame) -> None:
    """Checks that the transform of a subject is fitted on the other subjects only."""
    rows = [("sub-01", "a", float(t), 0.9) for t in range(10)] + [("sub-02", "a", 1.0, 0.5), ("sub-03", "a", 1.0, 0.5)]
    transforms = fit_rate_transforms(member("M", rows, 0.1), inventory)
    assert transforms["sub-01"].scores.tolist() == [0.5, 0.5]
    assert transforms["sub-02"].scores.size == 11
    assert transforms["sub-01"].channel_minutes == pytest.approx(4.0)


def test_candidates_fuse_within_merge_distance(inventory: pd.DataFrame) -> None:
    """Checks that candidates within merge_s fuse, scores are member means clipped at z0, and anchors are spaced.
    """
    a = member("A", background(0, 1.0) + [("sub-01", "a", 10.02, 1.5)], 0.1)
    b = member("B", background(1, 10.0) + [("sub-01", "a", 10.0, 15.0), ("sub-01", "a", 30.0, 15.0)], 1.0)
    transforms = {m.name: fit_rate_transforms(m, inventory) for m in (a, b)}
    fused = fuse_candidates([a, b], transforms, "E", merge_s=0.25)
    z0 = common_floors(transforms)

    near = fused[(fused["subject"] == "sub-01") & (fused["channel"] == "a") & fused["onset"].between(9.9, 10.1)]
    assert len(near) == 1 and near["n_members"].iloc[0] == 2
    assert near["onset"].iloc[0] in (10.0, 10.02)
    alone = fused[(fused["subject"] == "sub-01") & (fused["channel"] == "a") & (fused["onset"] == 30.0)]
    assert len(alone) == 1 and alone["n_members"].iloc[0] in (1, 2)
    if alone["n_members"].iloc[0] == 1:
        assert alone["z_A"].iloc[0] == pytest.approx(z0["sub-01"])
    np.testing.assert_allclose(fused["prob"], fused[["z_A", "z_B"]].mean(axis=1))
    assert (fused[["z_A", "z_B"]].to_numpy() >= z0.reindex(fused["subject"]).to_numpy()[:, None] - 1e-12).all()
    for _, g in fused.groupby(["recording", "channel"]):
        assert (np.diff(np.sort(g["onset"].to_numpy())) > 0.25).all()
    assert len(fused) <= len(a.scored) + len(b.scored)
    assert (fused["rater"] == "E").all()


def test_single_member_keeps_the_order_within_a_subject(inventory: pd.DataFrame) -> None:
    """Checks that a single-member ensemble keeps the score order within a subject."""
    rows = [(s, "a", float(t), float(p)) for s in SUBJECTS for t, p in zip(range(1, 30, 2), np.linspace(0.1, 0.9, 15))]
    a = member("A", rows, 0.1)
    fused = fuse_candidates([a], {"A": fit_rate_transforms(a, inventory)}, "E")
    for subject, g in fused.groupby("subject"):
        original = a.scored[a.scored["subject"] == subject].sort_values("onset")
        assert len(g) == len(original)
        assert (np.argsort(g["prob"].to_numpy(), kind="stable") == np.argsort(original["prob"].to_numpy(), kind="stable")).all()


def epoch_frame(name: str, score: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    """Builds the epoch scores of a member.

    Args:
        name: Rater name ('A' and other names get different peak-time offsets).
        score: Mapping from (subject, channel) to epoch scores.

    Returns:
        Long epoch table with attrs["epoch_s"] = 0.25.
    """
    parts = [pd.DataFrame({"rater": name, "recording": f"{s}_task-x", "subject": s, "channel": ch, "epoch": np.arange(v.size),
                           "score": v, "peak_time": np.arange(v.size) * 0.25 + (0.01 if name == "A" else 0.02)})
             for (s, ch), v in score.items()]
    frame = pd.concat(parts, ignore_index=True)
    frame.attrs["epoch_s"] = 0.25
    return frame


def test_epoch_fusion_aligns_and_keeps_unscored_epochs(inventory: pd.DataFrame) -> None:
    """Checks the alignment of member epochs, the z0 fill and the peak time of the best member."""
    keys = [(s, ch) for s in SUBJECTS for ch in ("a", "b")]
    a_scores = {k: np.array([np.nan, 0.2, 0.9, 0.1]) for k in keys}
    b_scores = {k: np.array([np.nan, np.nan, 2.0, 9.0]) for k in keys}
    a = member("A", background(0, 1.0), 0.1, epoch_scores=epoch_frame("A", a_scores))
    b = member("B", background(1, 10.0), 1.0, epoch_scores=epoch_frame("B", b_scores))
    transforms = {m.name: fit_rate_transforms(m, inventory) for m in (a, b)}
    fused = fuse_epoch_scores([a, b], transforms, "E")
    z0 = common_floors(transforms)

    assert len(fused) == len(keys) * 4 and fused.attrs["epoch_s"] == 0.25
    one = fused[(fused["subject"] == "sub-02") & (fused["channel"] == "b")].set_index("epoch")
    assert np.isnan(one.loc[0, "score"])
    za = np.maximum(transforms["A"]["sub-02"](np.array([0.2, 0.9, 0.1])), z0["sub-02"])
    zb = np.maximum(transforms["B"]["sub-02"](np.array([2.0, 9.0])), z0["sub-02"])
    assert one.loc[1, "score"] == pytest.approx((za[0] + z0["sub-02"]) / 2)
    assert one.loc[2, "score"] == pytest.approx((za[1] + zb[0]) / 2)
    assert one.loc[3, "score"] == pytest.approx((za[2] + zb[1]) / 2)
    assert one.loc[1, "peak_time"] == pytest.approx(0.26)


def test_ensemble_input_is_evaluable(inventory: pd.DataFrame) -> None:
    """Checks that an ensemble input is evaluated with the members' calibration subjects."""
    gt = events("GT", [(s, "a", float(t), np.nan) for s in SUBJECTS for t in (5.0, 25.0, 45.0)])
    hits_a = [(s, "a", t + 0.03, 0.95) for s, _, t, _ in gt[["subject", "channel", "onset", "prob"]].itertuples(index=False)]
    hits_b = [(s, "a", t - 0.02, 9.5) for s, _, t, _ in gt[["subject", "channel", "onset", "prob"]].itertuples(index=False)]
    a = member("A", background(0, 0.8) + hits_a, 0.1, test_subjects=["sub-03"])
    b = member("B", background(1, 8.0) + hits_b, 1.0)
    ens = ensemble_input("E", [a, b], inventory)

    assert ens.test_subjects == ["sub-03"]
    assert ens.merge_s is None and ens.epoch_scores is None
    assert np.all(np.diff(ens.thresholds) > 0) and ens.thresholds.min() <= ens.scored["prob"].min()
    assert ens.params["members"] == ["A", "B"]
    config = EvalConfig(n_boot=50, views=(View("channel", "channel", rules=(F1_RULE,)), View("onset_k1", "onset", 1, rules=(F1_RULE,))))
    results = evaluate_models(gt, [a, b, ens], inventory, config, verbose=False)
    ops = results.operating.set_index(["rater", "view"])
    assert set(results.raters) == {"A", "B", "E"}
    assert ops.loc[("E", "channel"), "n_calibration_subjects"] == 2
    assert ops.loc[("E", "channel"), "nested_sensitivity"] > 0.5


def test_ensemble_rejects_duplicate_members(inventory: pd.DataFrame) -> None:
    """Checks that duplicate members raise ValueError."""
    a = member("A", background(0, 1.0), 0.1)
    with pytest.raises(ValueError):
        ensemble_input("E", [a, a], inventory)


@pytest.mark.parametrize("fusion", ["min", "median"])
def test_candidate_fusion_rules_reduce_the_member_scores(inventory: pd.DataFrame, fusion: str) -> None:
    """Checks that the min and median rules reduce the member scores and keep the fused candidates of the mean."""
    members = [member(n, background(seed, scale), scale / 10) for n, seed, scale in (("A", 0, 1.0), ("B", 1, 10.0), ("C", 2, 5.0))]
    transforms = {m.name: fit_rate_transforms(m, inventory) for m in members}
    mean = fuse_candidates(members, transforms, "E")
    fused = fuse_candidates(members, transforms, "E", fusion=fusion)
    z = fused[["z_A", "z_B", "z_C"]].to_numpy()
    expected = z.min(axis=1) if fusion == "min" else np.median(z, axis=1)
    np.testing.assert_allclose(fused["prob"], expected)
    pd.testing.assert_frame_equal(fused.drop(columns="prob"), mean.drop(columns="prob"))
    if fusion == "min":
        assert (fused["prob"] <= mean["prob"] + 1e-12).all()


def test_epoch_fusion_rule_reduces_the_member_scores(inventory: pd.DataFrame) -> None:
    """Checks that the min rule of the epoch scores takes the lowest member score, z0 for an unscored member."""
    keys = [(s, ch) for s in SUBJECTS for ch in ("a", "b")]
    a = member("A", background(0, 1.0), 0.1, epoch_scores=epoch_frame("A", {k: np.array([np.nan, 0.2, 0.9]) for k in keys}))
    b = member("B", background(1, 10.0), 1.0, epoch_scores=epoch_frame("B", {k: np.array([np.nan, np.nan, 9.0]) for k in keys}))
    transforms = {m.name: fit_rate_transforms(m, inventory) for m in (a, b)}
    fused = fuse_epoch_scores([a, b], transforms, "E", fusion="min")
    z0 = common_floors(transforms)
    one = fused[(fused["subject"] == "sub-02") & (fused["channel"] == "a")].set_index("epoch")
    za = np.maximum(transforms["A"]["sub-02"](np.array([0.2, 0.9])), z0["sub-02"])
    zb = np.maximum(transforms["B"]["sub-02"](np.array([9.0])), z0["sub-02"])
    assert np.isnan(one.loc[0, "score"])
    assert one.loc[1, "score"] == pytest.approx(z0["sub-02"])
    assert one.loc[2, "score"] == pytest.approx(min(za[1], zb[0]))


def test_ensemble_records_and_validates_the_fusion_rule(inventory: pd.DataFrame) -> None:
    """Checks that the fusion rule is recorded in the parameters and that an unknown rule raises ValueError."""
    a, b = member("A", background(0, 1.0), 0.1), member("B", background(1, 10.0), 1.0)
    assert ensemble_input("E", [a, b], inventory).params["fusion"] == "mean_neg_log10_rate"
    assert ensemble_input("E", [a, b], inventory, fusion="min").params["fusion"] == "min_neg_log10_rate"
    with pytest.raises(ValueError):
        ensemble_input("E", [a, b], inventory, fusion="max")
