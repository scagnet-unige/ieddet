# Architecture

This document describes how the code is organized and how its parts fit together, for developers
who maintain or extend it. Output files are specified in [OUTPUTS.md](OUTPUTS.md); the commands
and their order in [TRAINING.md](TRAINING.md).

## Package layout

```
src/ieddet/
  detectors/     base.py (BaseIEDDetector), envelope.py, lgbm.py, cnn.py, cnn_losses.py
  ensemble/      transform.py (RateTransform: the detection-rate scale), fusion.py (fusion of candidate
                 events), package.py (ensemble packages and their classification)
  calibration.py run-level calibration: the transforms of the fold and deployment models of a run with
                 inner folds, and the calibrated copy of a scored run (write_rate_run)
  evaluation/    loading, matching, metrics, epochs, onsets, ensemble, evaluate (the protocol of ieddet-select)
  training/      folds.py (fold files), lgbm/ (LightGBM trainer), cnn/ (CNN trainer: stages cache, train,
                 predict, report, final; export.py turns its outputs into scored runs)
  pipelines/     classify.py (pretrained packages), loso_run.py (leave-one-subject-out runs)
  utils/         BIDS naming, signal processing, features, windows, output formats, paths, block processing,
                 manifest of the packages
  cli/           ieddet-classify, ieddet-train, ieddet-calibrate, ieddet-select, ieddet-package
  features.yaml  feature lists of the LightGBM detector
configs/         training configurations and the fold file of the thesis
pretrained/      the frozen packages (MANIFEST.json); the CNN weights are a release asset
notebooks/       calibration, detectors, ensemble: the library functions on the outputs of the release asset
scripts/         make_annotated_dataset.py (the dataset from its DOI), fetch_assets.py (release assets)
tests/           unit, detector and integration tests, with a subset of the dataset in tests/data
```

`ieddet.utils.paths` locates the root of the checkout from the package folder (`REPO_ROOT`) for an
editable install, so a relative package path given to `ieddet-classify` is also found there. Every
other location is an argument of a command or a path of a configuration, resolved against the
working directory. No module under `src/` holds a drive-letter path (tested).

## Dependencies

The subpackages form layers (checked statically, lazy imports included, by
`tests/unit/test_import_isolation.py`):

| Module | Does not import |
|---|---|
| `utils` | any other subpackage of `ieddet` |
| `detectors` | anything but `utils` |
| `pipelines` | anything but `detectors` and `utils` |
| `training` (the CNN trainer: only `detectors`, `utils`, `training`), `calibration` | `evaluation`, `cli` |
| `ensemble` | `evaluation`, `calibration`, `cli` |
| `evaluation` | `pipelines`, `cli` |
| `cli` | (any) |

No module imports `scripts`, `tests` or `notebooks`, which are not installed with the package.
Classification stays light: `ieddet.cli.classify` loads neither the evaluation nor scikit-learn,
LightGBM or PyTorch until a package needs them, and the LightGBM side never imports PyTorch.
Private names (leading underscore) are not imported across modules, except `utils.io._atomic_write`,
the atomic writer of every output.

## Detector interface

Every detector subclasses `BaseIEDDetector` (`detectors/base.py`) and overrides:

- `train(...)`: a no-op for Envelope; LightGBM trains on a list of subjects;
  `CNNResNetDetector.train` raises `NotImplementedError` and names its trainer,
  `ieddet-train cnn` (`ieddet.training.cnn`),
- `preprocess(raw, file_path)`, which may modify `raw` in place,
- `predict_scores(preprocessed) -> RecordingScores`, which receives only the output of
  `preprocess` and takes the sampling rate, channel names and peak-alignment signal from it.

Shared hyperparameters (`model_name`, `target_fs`, `prob_threshold`, `window_s`,
`nms_min_distance_s`, `peak_search_s`, `apply_notch`, `checkpoint_dir`, `device`,
`score_floor`, `epoch_s`, and the block settings `context_s`, `block_pad_s`,
`max_memory_gb`, `n_jobs`) are constructor keywords of the base class; subclasses add their own and
forward the rest through `super().__init__(..., **kwargs)`. Unrecognized keywords reach the base
class and emit a warning. Onsets are always seconds from the recording start.

### Scores and events

Inference has two steps (`utils/scores.py`):

- **Scores.** `predict_scores` returns a `RecordingScores`: one `ChannelScores` per channel plus
  the recording duration. `SCORE_KIND = "window"` (LightGBM, CNN: window centers and
  probabilities, with the alignment signal) or `"peak"` (Envelope: candidate peak times and
  scores). `SCORE_NAME` is `probability` or `envelope_ratio`.
- **Events.** `candidate_events(scores, threshold)` returns nested candidates with their score in
  `prob`. The base default is `nms_aligned_peaks` on window scores: each window is aligned to the
  largest |x| of the detector's preprocessed signal within `min(peak_search_s, window_s / 2)` of its
  center (`DEFAULT_PEAK_SEARCH_S` = 0.1 s), and the minimum-distance test (`DEFAULT_NMS_MIN_DISTANCE_S`
  = 0.25 s) runs on the aligned times. `events_at_threshold` applies `threshold_scored_events`
  (`utils/postprocess.py`): it keeps `prob >= t` and, when `event_merge_s` is set (Envelope),
  merges consecutive kept candidates into bursts reported at their highest-scoring candidate.

`predict` is concrete in the base class and chains the two steps at `prob_threshold`. A detector
without a continuous score overrides `predict` instead and cannot run in scored mode.

The event-time rule is versioned: `EVENT_TIME_RULE` (`utils/postprocess.py`, currently
`aligned_peak_v1`) is written in every `params.json`. Change it whenever the rule changes; outputs
of another rule are refused by the evaluation and by reruns.

### Scored mode

With `scored=True` (`predict_single_file`, `predict_dataset`, `loso_run`), the detector
calls `predict_scores` once and writes:

- the candidate events down to `min(score_floor, prob_threshold)` as Parquet (`_scores.parquet`),
- the epoch scores (`pool_epoch_scores`, grid of `epoch_s` = 0.25 s; epoch e covers
  [e * epoch_s, (e + 1) * epoch_s)): window scores pooled as the maximum of the piecewise-linear
  interpolant of probability versus window center, peak scores as the maximum per epoch,
- the thresholded outputs at `prob_threshold`, identical to `predict`.

This is exact because candidate selection is nested: `nms_aligned_peaks` keeps at a threshold the
lower-threshold peaks whose probability reaches it, and Envelope bursts depend only on the kept
set. One scored run therefore gives the events at every threshold above the floor, which is how the
evaluation sweeps thresholds without rerunning detectors. `score_floor` defaults to 0.05 (2.0
envelope ratio for Envelope). `save_windows=True` (window detectors) adds the raw window
probabilities.

### Per-file pipeline and outputs

`predict_single_file` owns the inference of one file: processing plan (`plan_processing`, from the
file header and the memory budget), MNE loading, `preprocess`, `predict` or `predict_scores`, and
`write_outputs`, which enforces the schema (`EventFrame.build`, `utils/schemas.py`) and writes every
output (`utils/io.py`). `predict_dataset` discovers recordings with `find_recordings`
(`utils/bids.py`: `sub-*/**/*{_ieeg,_eeg}.{edf,fif}`, `derivatives/` excluded, optional subject
filter) and returns a processed/skipped/failed summary. Output paths (`get_output_paths`) keep every BIDS entity of the
source name and mirror the sub/ses/datatype folders; the output prefix drops the `_ieeg`, `_eeg` or
`_raw` suffix.

Skipping and consistency:

- A recording is skipped when all its outputs exist (`OutputPaths.all_exist`) and the run
  parameters agree with the `params.json` already in the model's detections folder.
- Otherwise `RunParametersMismatchError` is raised before the skip test (`check_run_compatible`),
  unless `overwrite=True`. Only keys present in both files are compared; locations, hardware and
  block settings (`RUN_PARAMS_NOT_COMPARED`) and keys written by pipelines (`cv_scheme`) are
  ignored; the scoring block is compared key by key; `scoring.event_time_rule` is required
  (`RUN_PARAMS_REQUIRED`). The legacy feature-list value `src/features.yaml` compares equal to the
  current `features.yaml` (`canonical_features_yaml`).
- Every file is written to `<name>.tmp` and moved with `os.replace`, so an interrupted run never
  leaves a truncated file counted as complete.

`get_run_params()` = `{"detector", **get_params(), "scoring": scoring_info()}` is what
`params.json` stores; its scoring block (`score_name`, `score_kind`, `threshold`, `score_floor`,
`event_merge_s`, `nms_min_distance_s`, `peak_search_s`, `event_time_rule`, `epoch_s`) is what the
evaluation needs to rebuild events from scored outputs.

### Long recordings

`plan_processing(n_times, sfreq, channels)` (`utils/blocks.py`) picks `whole` (one normalization
context, all channels within the memory budget), `channel_groups` (one context, channels in
groups; bit-identical outputs) or `contexts` (recordings of at least `2 * context_s`: contexts of
180 s, the length of the training clips, each read with 30 s of padding). Units (context x channel
group) are scored by `score_unit` with a `BlockSpec`, written to
`detections/<model>/.partial/<prefix>/`, and merged by `MergedScores` into the standard outputs; an
interrupted run resumes from its completed units. Memory is planned from the linear model
`estimate_memory_bytes` with per-class coefficients set from the peaks measured on 2026-10-14
(`tests/unit/test_blocks.py`, `MEASURED_PEAKS`, keeps every estimate between 1 and 4 times them).
A context mode is used only for recordings of at least 6 minutes; no recording of the annotated
dataset is that long, so the evaluated scores all come from whole-recording processing.

## The detectors

### EnvelopeDetector (`detectors/envelope.py`), Janca et al. 2014

Unsupervised: 10-60 Hz band-pass, Hilbert envelope, threshold `K * (mode + median)` over 5 s
segments with 80% overlap; `train` is a no-op. Scored by the envelope ratio
`r = envelope / (mode + median)` at every envelope peak, timed at the largest |x| of the band-passed
signal within `peak_search_s`. `k_val` aliases `prob_threshold`; `event_merge_s = merge_ms / 1000`.
One scored run reproduces any `k_val >= score_floor` exactly (tested against a reference
implementation).

### LGBMDetector (`detectors/lgbm.py`), Falach et al. 2024

LightGBM on time-domain and statistical features of 0.25 s windows (80% overlap, step
`window_step_samples`: 50 samples at 1 kHz) of the band-passed, resampled and z-scored channel.
The default preprocessing is that of Falach et al.: 1 kHz, band-pass 0.1-500 Hz with the upper
edge capped at 0.9 times the Nyquist frequency by `preprocess_raw` (450 Hz). Feature lists come
from `features.yaml` (`features_yaml_path`, default `features.yaml` in the package):
`lgbm_features_falach`, the 14 features, all computable at 1 kHz (the six TKEO bands need the db4
decomposition at level 5, 250 samples); `lgbm_features_500hz`, the 12 of the 500 Hz model without
the TKEO band 5 (250-500 Hz). A model works only at the rate it was trained at: `scoring_fs` (called
first by the planning, so before loading), `preprocess`, `train` and `build_lgbm_subject_dataset`
refuse a source sampled below `target_fs` (`prep.check_source_rate`, `SourceRateError`, relative
tolerance 1e-3; `predict_dataset` lists the recording as failed), and `scores_from_features` refuses
a booster whose feature names differ from the computed ones. Training windows (`utils/lgbm_features.py`,
`build_lgbm_subject_dataset`) are balanced: positives centered on the annotated peaks, negatives
drawn `safe_margin_s` (2 s) away from the annotations of their channel, from annotated channels only
(`negative_channels="annotated"`, Falach et al.) or from every channel (`"all"`). `channel_mask`
restricts the windows of listed recordings to mask channels. Training is reproducible: sampling and
the classifier are seeded by `random_state` and the subject number. The TKEO features are computed
in one batch (`tkeo_features`, bit-identical to `mne_features`). Scoring is split into
`window_features` (normalization, windows and features of a preprocessed recording, independent
of the booster) and `scores_from_features` (any booster, columns aligned to its feature names);
`predict_scores` chains them with the loaded booster, so one feature pass can serve several
boosters trained with the same parameters.

### CNNResNetDetector (`detectors/cnn.py`)

ResNet18 with a 1-channel input and one logit, on time-frequency scalograms: continuous wavelet
transform (`tf_mode="cwt"`, ssqueezepy, `cwt_nv` voices per octave) or superlets
(`utils/superlet.py`). The recording is resampled to `RESAMPLE_FACTOR * fmax` (`utils/cnn_unit.py`,
2.5, shared with the trainer). Scalograms are normalized by `norm_mode`
(`utils/scalogram_norm.py`: `legacy`, `channel_minmax`, `subject_zscore`, `none`); losses (`bce`,
`focal`, `tversky`, `soft_sens`) are in `detectors/cnn_losses.py`, used by the trainer.
Weights load at construction from `checkpoint_dir` (a `.pth` file, or a folder holding
`model.pth`, the layout of the trainer's folds and final models); `predict` raises without
weights. The detector does inference only: the CNN is trained by `ieddet.training.cnn`
(`ieddet-train cnn`, [TRAINING.md](TRAINING.md): subject-wise folds or leave-one-subject-out folds with
inner validation subjects, checkpoints selected on validation PR-AUC, and the final deployment
model), and `train` raises. Sliding-window inference
(`window_probabilities`), the window step and the network builder are shared with the trainer, so
training and inference cut the same windows.

### Adding a detector

1. Subclass `BaseIEDDetector` and implement `train`, `preprocess` and `predict_scores` (`train`
   raises `NotImplementedError` when the detector is trained elsewhere, as the CNN). Window
   scores need nothing else; other score layouts also implement `candidate_events` and set
   `event_merge_s` if events are merged.
2. A detector without a continuous score overrides `predict(preprocessed) -> list[dict]` instead
   (keys of the `EventFrame` schema: `onset`, `duration`, `channel`, `is_IED`, `is_HFO`).
3. Add a factory to `tests/detectors/conftest.py`; `test_contract.py` then checks the detector
   against the shared contract. Register it in `DETECTOR_MODULES` (`pipelines/classify.py`) to package it.

## Commands and pipelines

- **Pretrained packages** (`pipelines/classify.py`). A package is a folder with `model.yaml`
  (detector class from `DETECTOR_MODULES`, constructor `params`, `operating_points` keyed
  `<view>_<rule>`, `default_operating_point`, `threshold`, `weights`, `score_name`, `training` and
  `selection` provenance, and for a calibrated detector `calibration`) and the weights file.
  `load_pretrained` builds the detector; `classify` wraps `predict_dataset` (a non-default point
  names the output `<model_name>_<point>`; an onset point forces scored mode and writes
  `_onsets.tsv`); `package_model` writes a package (`ieddet-package`). The operating points of a
  calibrated package are thresholds z* on the detection-rate scale; each becomes the smallest
  probability of the deployment model whose calibrated score reaches it, through the transform of
  the deployment model (`ensemble.transform.score_threshold`), so the package keeps exactly the
  candidates whose calibrated score reaches z*; `model.yaml` records z* (`z_threshold`) and the
  transform, and a z* above its ceiling is refused. Packages of the frozen `models-v1` build may
  carry parameters that no detector accepts any more (`LEGACY_PACKAGE_PARAMS`); they are dropped
  when a package is loaded.
- **Ensemble packages** (`ensemble/package.py`): `ensemble.yaml` names the member packages, the
  fusion rule, the merge distance and the operating points, `transforms.npz` the fixed transform of
  every member. `classify_ensemble` runs every member in scored mode, maps its candidates through its
  transform, clipped at the common floor z0, and fuses them (`ensemble.fusion.fuse_candidates`:
  candidates of a channel within the merge distance are one event, scored by the fusion of the
  member scores, z0 for a member without a candidate).
- **Leave-one-subject-out** (`pipelines/loso_run.py`, used by `ieddet-train lgbm`): for each held-out
  subject, trains a detector on the others (`checkpoint_dir = <checkpoint_root>/<model_name>/sub-XX`)
  and classifies the held-out subject; folds share one output tree with `loso.json`; complete folds
  are skipped and fold checkpoints reused. With a fold file (`read_inner_folds`), every fold trains
  on its training subjects only and also classifies its inner calibration subjects into
  `<fold dir>/reference/` (`cv_scheme` `loso25_inner4`, `loso_folds` in `params.json`); `final_run`
  trains the deployment model and classifies its calibration subjects into `final/reference/`. The
  CNN trainer runs the same folds (`split.scheme: loso`), and `training/cnn/export.py` exports its
  held-out window probabilities as a scored run of the same layout.
- **Calibration** (`calibration.py`, `ieddet-calibrate`): `inner_fold_transforms` fits the transform
  of every fold model on its `reference/` outputs (`ensemble.transform.fit_reference_transform`),
  `final_reference_transform` that of the deployment model, and `write_rate_run` writes the copy of
  a scored run on the detection-rate scale (score name `neg_log10_rate`).
- **Selection** (`cli/select.py`, `ieddet-select`): the evaluation of `evaluation/evaluate.py`
  (views `channel`, `onset_k1`, `onset_k2`, `onset_k3`; rules `f1`, `ppv_sens40`, `sens_fpch7` or
  `sens_fp10`, and the high-certainty rules) against the annotations read from the BIDS
  derivatives (`evaluation.loading.ground_truth_from_bids`); ensembles of scored runs are built by
  `evaluation.ensemble.ensemble_input`, with the transform of each member for a subject fitted on the
  other subjects.

## Utilities (`ieddet.utils`)

`paths` (repository root and configuration paths; standard library only at import time),
`bids` (discovery of the recordings, suffixes, entities, `recording_key`, sidecar and channel
readers, `recording_inventory`), `annotations` (`read_interpretation`), `bipolar` (bipolar
re-referencing of BIDS recordings and annotations; scalp double banana montage), `channel_mask`,
`windows` (training window sampling, shared by LightGBM and the CNN trainer), `lgbm_features`,
`cnn_unit` (band, TF variant, normalization and loss of a CNN configuration, shared with the
trainer; standard library only), `scalogram_norm`, `superlet` (third-party implementation kept
close to the original, two of its helpers unused), `postprocess` (event-time rule, NMS), `scores`,
`schemas`, `io` (writers and readers of the outputs, and the readers of the long event table),
`onsets` (collapse of channel events into onsets), `provenance`, `prep` (BIDS-aware notch filter, filtering and resampling),
`blocks`, `manifest` (the SHA-256 manifest of the packages). No utility imports torch, and the LightGBM side does not import it (tested).

## Known limitations

Verify these before relying on the affected code paths.

**Data**

- The ground-truth path is fixed as `derivatives/sub-XX_task-sleep_events_interpretation.tsv`
  (`utils/annotations.py`), which is not a BIDS derivative layout and cannot distinguish sessions.
- Recordings of the annotated dataset differ in duration (61 to 291 s) and channel count (4 to 67).
- The zone label of the annotated dataset (`soz_region` of the channels tables) is "seizure onset zone considering laterality and lobe": a lobe-level
  label, so every channel of a lobe shares it; three subjects have no channel in it and five have
  only such channels. At TASMC only some channels were annotated, so rates outside the zone
  partly reflect the review.
- The EDF of sub-25 holds an extra monopolar channel `LSTG1` (an unpaired contact left by the
  successive-contact pairing; absent from its channels table). Detectors classify it; the evaluation
  drops its events (`validate_raters`, the `dropped` table of `evaluate_runs`); LightGBM with
  `negative_channels="all"` also draws negatives from it.
- 12 of the 25 EDF files of the rebuilt dataset end with about 1 s of zeros (likely the padding of
  the last EDF record by `mne.export`, `utils/bipolar.py`). Envelope places about a third of its
  pooled false positives in the last 2 s; LightGBM and the CNN show no such edge effect. Not fixed:
  the frozen packages and their operating points include it.

**Detectors**

- LightGBM: `compute_features_for_epochs` drops, with a warning, requested features it cannot
  compute. At the default 1 kHz the 0.25 s window has 250 samples and all 14
  `lgbm_features_falach` features exist (TKEO bands 0 to 5); at 500 Hz band 5 is absent, hence the
  12 features of `lgbm_features_500hz`. The shipped packages compute exactly the features of their boosters (`lgbm` at 1 kHz,
  `lgbm_500` at 500 Hz), and `scores_from_features` refuses a booster whose features differ from the computed ones.
  `LGBMDetector.train` iterates subject numbers `1..bids_n_subj` unless `subjects` is passed (as
  `loso_run` does).
- CNN: the `legacy` normalization applies `log1p` to amplitudes in volts, where it is close to the
  identity (effectively a linear min-max); the other modes use log10 amplitude in microvolts.
  Checkpoints work only with the `norm_mode` they were trained with.
- The window steps of the CNN (`detectors/cnn.py`, `window_step_samples`) and of the Envelope baseline segments
  are `int(n * (1.0 - overlap))`, which floating-point error rounds one sample short of the exact
  product (24 samples instead of 25 for the 0.5 s CNN window at 250 Hz; 999 instead of 1000 for
  the 5 s Envelope segment at 1 kHz). Every stored result uses these steps, so they are kept.
  LightGBM rounds the exact product (`LGBMDetector.window_step_samples`: 50 samples at 1 kHz).
- `EnvelopeDetector` runs at the native rate; `CNNResNetDetector.preprocess`
  only downsamples. The fallback line frequency without a sidecar value is `notch_hz` (50 Hz by
  default).
- Recordings of at least 6 min are normalized per 180 s context and scored in padded blocks; their
  scores equal the whole-recording preprocessing scored per context only within a tolerance. No
  evaluated recording is that long.

**Calibration and evaluation**

- The detection-rate calibration of a model is as good as its reference: z saturates at log10 of
  the reference channel-minutes (`ceiling_z`, `notebooks/01_calibration.ipynb`), its noise where n
  reference candidates lie above the threshold is about 0.43 / sqrt(n), and the reference holds
  IEDs, so z is a rate of detections, not of false positives.
- The calibration subjects of the CNN also drive its early stopping; those of LightGBM only serve as
  reference (LightGBM has no early stopping), and LightGBM trains on 20 subjects per fold.
- The CNN configuration (band, transform, normalization, loss) was selected on the same annotated
  dataset before its leave-one-subject-out run; the out-of-sample protocol removes the calibration
  asymmetry, not that selection.
- The 25 recordings are sleep recordings of one annotated dataset; this repository measures no
  performance on other recording conditions, centres or montages (the external datasets of the
  thesis are scalp EEG, a domain shift for every detector, and are not included).
