# Detector outputs: events and scores

This document specifies every file written by a detector run and explains how to compute
evaluation metrics from it. The loaders and metric functions named here are in
`src/ieddet/utils/io.py` and `src/ieddet/evaluation/`. Commands and their order:
[TRAINING.md](TRAINING.md); classification: [CLASSIFY.md](CLASSIFY.md).

## Two steps of inference

Every scoring detector (`EnvelopeDetector`, `LGBMDetector`, `CNNResNetDetector`) splits inference
into two steps:

1. **Scores** (`predict_scores`). The detector computes a continuous score for every channel.
   This is the core output. It does not depend on any threshold.
2. **Events** (`candidate_events`, `events_at_threshold`). Events at a threshold are derived
   from the scores. `predict` runs both steps at the run threshold.

| Detector | Score (`score_name`) | Score layout (`score_kind`) | Run threshold | Events at threshold t |
|---|---|---|---|---|
| `LGBMDetector` | `probability`, LightGBM output of each sliding window | `window`: one value per window center | `prob_threshold` | Peak-aligned NMS over the windows with prob >= t |
| `CNNResNetDetector` | `probability`, sigmoid of the ResNet logit of each window | `window` | `prob_threshold` | Same as LGBM |
| `EnvelopeDetector` | `envelope_ratio`, r = envelope / (mode + median) at each local maximum of the 10-60 Hz Hilbert envelope | `peak`: one value per envelope peak | `k_val` (stored as `prob_threshold`) | Peaks with r >= t, merged into bursts when closer than `merge_ms` |

For the Envelope detector, `r >= k_val` is exactly the detection rule `envelope >= k_val *
(mode + median)` of Janca et al. 2014. A single scored run therefore replaces a `k_val` grid.

## Run modes

| Call | Writes | Use |
|---|---|---|
| `predict_dataset(bids_root, output_root)` | events only | Fast classification at the run threshold |
| `predict_dataset(..., scored=True)` | events plus scored events and epoch scores | Evaluation at every threshold from one inference |
| `predict_dataset(..., scored=True, save_windows=True)` | additionally the raw window probabilities (LGBM, CNN) | Window-level analyses; rarely needed |

`predict_single_file` and `loso_run` take the same `scored` and `save_windows` arguments.
In scored mode, the event files are rebuilt from the scored events at the run threshold. They are
identical to the output of a non-scored run.

A recording is skipped when every requested output already exists, provided the parameters of the run
match the `params.json` of the model folder (below). Every file is written to `<name>.tmp` and renamed,
so an interrupted run leaves no truncated output. A scored run over an output
root written by an event-only run therefore processes every recording again.

## File layout

```
<output_root>/
  derivatives/<model_name>/                         BIDS derivative dataset
    dataset_description.json
    sub-XX/[ses-YY/]ieeg/<prefix>_events.tsv        events at the run threshold
    sub-XX/[ses-YY/]ieeg/<prefix>_events.json       column descriptions of the TSV
  detections/<model_name>/                          evaluation input
    params.json                                     detector, parameters, scoring block
    <prefix>_detections.json                        events at the run threshold, per channel
    <prefix>_scores.parquet                         scored mode: candidate events with their score
    <prefix>_epochs.npz                             scored mode: one score per (channel, epoch)
    <prefix>_epochs.json                            scored mode: sidecar describing the NPZ
    <prefix>_windows.npz                            scored mode with save_windows: window probabilities
    <prefix>_provenance.json                        source file, preprocessing and environment of the run
    <prefix>_onsets.tsv / _onsets.json              ieddet-classify with an onset operating point: channel-agnostic onsets
    .partial/<prefix>/                              transient: unit scores of a recording processed in blocks
```

Every recording produces exactly this set of files, whether it was scored in one call or in blocks
(long recordings, or recordings that do not fit in memory; see [ARCHITECTURE.md](ARCHITECTURE.md#long-recordings)). Block runs
write the scores of every unit to `.partial/<prefix>/unit-<context>-<group>.npz` with a `plan.json`,
merge them into the files above and delete the folder; an interrupted run leaves it behind and the
next run with the same plan layout, parameters and source resumes from it (keeping its channel
groups). The evaluation never reads `.partial/`.

`<prefix>` is the source file name without its `_ieeg` suffix, so every BIDS entity (sub, ses,
task, acq, run, desc) is kept. The evaluation aligns files of different raters by
`recording_key` (sub, ses, task and run).

### params.json

The file holds the detector class name (`detector`), every constructor parameter (`get_params()`)
and a `scoring` block with the parameters needed to rebuild events from the scored outputs:

| Key | Meaning |
|---|---|
| `score_name` | `probability` or `envelope_ratio`; `neg_log10_rate` for a calibrated run (below) |
| `score_kind` | `window` or `peak` |
| `threshold` | Run threshold (`prob_threshold`, or `k_val` for Envelope) |
| `score_floor` | Lowest score kept in `_scores.parquet`: `min(score_floor, threshold)`. Event curves are exact at or above it |
| `event_merge_s` | Burst-merging distance in seconds (Envelope: `merge_ms / 1000`), `null` when events are not merged |
| `nms_min_distance_s` | NMS minimum distance of window detectors, `null` for Envelope |
| `peak_search_s` | Radius in seconds of the search for the largest absolute sample that times every event (default 0.1; capped at `window_s / 2` for window detectors) |
| `event_time_rule` | Identifier of the event-time rule (`EVENT_TIME_RULE` in `src/ieddet/utils/postprocess.py`, currently `aligned_peak_v1`) |
| `epoch_s` | Epoch length of `_epochs.npz` |

**Reruns.** A run into an existing model folder compares its parameters with this file and raises
`RunParametersMismatchError` on any difference, unless `overwrite=True` (which replaces the file). Only
keys present in both are compared; `checkpoint_dir`, `weights_path`, `device`, `max_file_size_gb`,
the block settings `block_pad_s`, `max_memory_gb` and `n_jobs`, and `cv_scheme` are ignored, and the
`scoring` block is compared key by key. `context_s` (normalization context of long recordings) is
compared. Folders without a key (written
by older code) therefore stay compatible, with one exception: a file without `scoring.event_time_rule`
was written under an earlier event-time rule and is refused. No hash is stored. The window
probabilities of the CNN trainer carry no marker: they are raw window probabilities, and the
event-time rule is applied when they are exported (`ieddet-calibrate cnn`).

LOSO runs add `cv_scheme: "loso"`. `ieddet.evaluation.loading.scoring_params(model_dir)` returns the block.
For runs made before the block existed, it returns the probability defaults.

Leave-one-subject-out runs of the CNN trainer exported by `ieddet-calibrate cnn` (`training.cnn.export.export_loso_unit`) add `cv_scheme: "loso<folds>_inner<k>"`
(e.g. `loso25_inner4`), `bench_root`, `bench_unit`, an empty `test_subjects` and `loso_folds` (fold and inner validation
subjects of every held-out subject).

LOSO runs with inner calibration subjects (`loso_run(inner_folds=...)`, fold file `configs/folds_loso_inner4.json`, e.g.
`ieddet-train lgbm --config configs/train_lgbm.yaml`) write `cv_scheme: "loso<folds>_inner<k>"` and `loso_folds` in the same
format, so `CNN_LOSO` and `LGBM_LOSO` describe their folds identically. Their `loso.json` adds `fold` and `inner_val` to
every fold entry, and each fold checkpoint folder holds `fold.json` (with `inner_val`) and `reference/`: the
`derivatives/` and `detections/` trees of the inner calibration subjects classified by the fold model, in the scored
mode of the run. The deployment model lives in `<checkpoint_root>/<model_name>/final/`: booster, `fold.json`
(`mode: "inner_val"`, `train_subjects`, `val_subjects`) and `reference/` (its calibration subjects).

**Calibrated runs.** `ieddet.calibration.write_rate_run` (`ieddet-calibrate`) writes a copy of a scored run in which every
candidate and epoch score of a subject is mapped to the detection-rate scale of the model that scored it,
z = -log10 (detections per channel-minute on the reference recordings of that model), clipped at the common floor
z0 of the models. The files have the layouts below; the candidates, onsets and channels are those of the source run.
`params.json` is that of the source run with `model_name`, `prob_threshold` (the threshold in z), the scoring block
(`score_name: neg_log10_rate`, `score_floor` the multiple of 0.02 at or below z0) and a `calibration` block:
`method` (`detection_rate`), `source_run`, `z0`, `z_step` and, per subject, the summary of its transform
(`n_scores` and `channel_minutes` of the reference; `n_candidates` in runs written before v1.0.0, `floor`, `floor_z`, `ceiling_z`). The evaluation builds the
threshold grid of such a run in steps of `z_step` from the floor of its lowest score (`ieddet.ensemble.transform.rate_thresholds`).

### `<prefix>_scores.parquet`: candidate events

One row per candidate event with a score of at least `score_floor`, sorted by channel and onset.
Columns follow the `ScoredEventFrame` schema:

| Column | Type | Meaning |
|---|---|---|
| `onset` | float64 | Event time in seconds from recording start (aligned peak: largest absolute sample within +/- 0.1 s, of the preprocessed signal around the window center for window detectors, of the 10-60 Hz band-passed signal around the envelope peak for Envelope; a burst is reported at its highest-ratio peak) |
| `duration` | float64 | Candidate duration (s): 0.05 for LGBM and single Envelope peaks, 0.1 for the CNN |
| `channel` | string | Channel name |
| `is_IED`, `is_HFO` | bool | Event flags (always True, False) |
| `prob` | float64 | Detector score of the candidate (probability, or envelope ratio for Envelope) |

The events of the detector at any threshold t >= `score_floor` are:

```python
from ieddet.utils.postprocess import threshold_scored_events
events_t = threshold_scored_events(scored, t, merge_s=scoring["event_merge_s"])
```

The result is exact for both kinds of detector:

- **Window detectors.** Candidates are the NMS peaks at `score_floor`. NMS is nested (the peaks kept
  at a threshold are the lower-threshold peaks whose probability reaches it), so keeping
  `prob >= t` reproduces a run at t.
- **Envelope.** Candidates are single envelope peaks. Bursts depend only on the set of kept peaks,
  so filtering at t and then merging consecutive peaks of a channel closer than or at
  `event_merge_s` reproduces a run at `k_val = t`. Peak times are aligned (largest absolute sample
  of the band-passed signal within +/- 0.1 s) before merging. A burst takes the onset and `prob` of
  its highest-ratio peak, and its duration spans first to last peak (0.05 s for a single peak).

`load_scored_events(path)` reads the file as a `ScoredEventFrame`.

### `<prefix>_epochs.npz`: epoch scores

A compressed NumPy archive, read with `ieddet.utils.io.load_epoch_scores_npz` (returns `EpochScores`)
or `ieddet.evaluation.epochs.load_model_epochs` (long table of a whole run):

| Array | Shape, dtype | Meaning |
|---|---|---|
| `channels` | (n_channels,), str | Channel names, in row order |
| `score` | (n_channels, n_epochs), float32 | Epoch score; NaN where the epoch is not scored |
| `peak_time` | (n_channels, n_epochs), float64 | Time (s) of the strongest evidence in the epoch; NaN when none |
| `epoch_s` | scalar | Epoch length (s), default 0.25 |
| `duration_s` | scalar | Duration of the scored recording (s) |
| `score_name` | scalar str | `probability`, `envelope_ratio`, or `neg_log10_rate` (calibrated run) |

**Epoch grid.** Epoch e covers [e * epoch_s, (e + 1) * epoch_s) seconds from recording start, and
n_epochs = ceil(duration_s / epoch_s). This is the convention of `matching.epoch_mask`, so the
epoch labels built from annotations align with the scores without conversion.

**Pooling of window scores (LGBM, CNN).** The epoch score is the maximum, over the epoch, of the
piecewise-linear interpolation of window probability against window center. This is the maximum of
the windows centered in the epoch and of the interpolated values at both epoch edges. Taking the
maximum of the windows alone would give higher scores to epochs that hold more window centers,
which happens when the window step does not divide `epoch_s` (the CNN step of 0.1 s puts 2 or 3
centers in a 0.25 s epoch). An epoch is scored when it holds a window center or its left edge lies
within the span of the centers. Epochs that end before the first window center, or start after the
last one, are NaN. With 0.5 s CNN windows this is the first epoch. LGBM windows (0.25 s) score
every epoch.
`peak_time` is the aligned peak (largest absolute sample of the preprocessed signal within
`min(0.1 s, window_s / 2)` of the center) of the best window centered in the epoch.

**Pooling of peak scores (Envelope).** The epoch score is the maximum envelope ratio of the envelope
peaks in the epoch, or 0 when the epoch holds none. Every epoch of a scored channel is scored.
`peak_time` is the time of that peak.

The sidecar `<prefix>_epochs.json` repeats these definitions (`EpochGrid`, `Arrays`, `Pooling`) and
the `scoring` block of the run (`Run`). The file is self-describing without this document.

**Size.** For sub-01 (11 channels, 181 s), the LGBM scored outputs take 115 KB: 60 KB of scored
events and 55 KB of epoch scores.

### `<prefix>_windows.npz`: window probabilities (optional)

Written only with `save_windows=True` by window detectors. Each channel has two arrays,
`<channel>__center_sec` and `<channel>__prob`. Read the file with
`ieddet.utils.io.load_window_probs_npz`.

### `<prefix>_provenance.json`: provenance of the recording's outputs

Written in every mode after the other outputs. It is small (about 1 KB), never required by the skip
rule, and does not repeat the model parameters, which stay in `params.json` of the same folder.
No recording or code hash is computed.

| Key | Content |
|---|---|
| `schema_version`, `created` | Format version (1) and creation time of the file. |
| `run` | `detector`, `model_name`, `scored`, `save_windows` (effective), `params_file`. |
| `source` | `file_name`, `path` as given to the run, `size_bytes`, `mtime`, `sfreq`, `n_channels`, `channels`, `duration_s` of the loaded recording. |
| `preprocessing` | `apply_notch`, `line_frequency_hz` and `line_frequency_origin` (`sidecar` or `default`; null without notch), `sfreq_before`, `sfreq_after` (rate of the preprocessed signal), `target_fs`. |
| `processing` | Processing mode of the recording ([ARCHITECTURE.md](ARCHITECTURE.md#long-recordings)): `mode` (`whole`, `channel_groups` or `contexts`), `context_s`, `n_contexts` and `contexts_s` (start and end of every normalization context, s), `block_pad_s` (contexts mode), `grid_samples`, `n_channel_groups`, `channels_per_group`, `n_units`, `n_jobs`, `memory_estimate_gb` (estimate for all channels of the longest unit read) and `memory_budget_gb` (per worker). Absent from the CNN outputs exported from the trainer. |
| `environment` | `python`, `platform`, `packages` (versions of numpy, scipy, pandas, mne, lightgbm, scikit-learn, torch, ssqueezepy, pyarrow; null when not installed). |

### `<prefix>_onsets.tsv`: channel-agnostic onsets (classification only)

Written by `ieddet-classify` / `ieddet.pipelines.classify.classify` when an onset operating point of a
pretrained package is selected (the run is then scored). The events of the run threshold (bursts
merged for Envelope) are rebuilt from `_scores.parquet` and grouped across channels by
`ieddet.utils.onsets.collapse_predictions`: in decreasing score, the highest unclaimed event claims
every unclaimed event of any channel within `merge_s` (0.1 s) of its onset; the group is kept when
it spans at least `min_channels` channels. This is exactly the onset view of the evaluation.

| Column | Content |
|---|---|
| `onset`, `duration` | Onset (s from the recording start) and duration of the highest-scoring event of the group. |
| `prob` | Score of that event (probability, or envelope ratio for Envelope). |
| `n_channels` | Number of distinct channels in the group. |
| `channels` | Space-separated channels of the group. |

The sidecar `<prefix>_onsets.json` describes the columns and records the operating point
(`OperatingPoint`), `Threshold`, `MergeS` and `MinChannels`.

## Evaluating scored runs

`ieddet-select` evaluates scored runs against the annotations of a BIDS dataset and selects the
operating points ([TRAINING.md](TRAINING.md)); the notebooks `notebooks/02_detectors.ipynb` and
`notebooks/03_ensemble.ipynb` call it from Python (`ieddet.cli.select.select`) and show its tables.
Every metric is computed over the channel universe of the recording inventory, so channels without
events count. The building blocks, for other analyses:

```python
from ieddet.evaluation import epochs, loading, metrics
from ieddet.utils.bids import recording_inventory
from ieddet.utils.postprocess import threshold_scored_events

inventory = recording_inventory(BIDS_ROOT)
gt = loading.ground_truth_from_bids(BIDS_ROOT)            # the annotations as a long event table
scoring = loading.scoring_params(MODEL_DIR)
```

- **Events at a threshold t** (t at or above `scoring["score_floor"]`): `threshold_scored_events(scored, t,
  scoring["event_merge_s"])` on the scored events; `metrics.count_table(gt, events, inventory, 0.25, 0.25)`
  counts them per channel against the annotations (tolerance 0.25 s).
- **Event curves:** `metrics.threshold_curve` over a threshold grid. For Envelope the thresholds are
  envelope ratios (for example `np.arange(2.0, 8.0, 0.25)`), not probabilities.
- **Epoch curves, without a threshold grid:** `epochs.load_model_epochs(MODEL_DIR)`, then
  `epochs.epoch_table(scores, gt, inventory)` and `epochs.epoch_curve(table)`: for every distinct score,
  the epoch TP, FP, FN and TN of predicting positive every epoch with a score at or above it. Unscored
  epochs (NaN) are never predicted positive.

The two views differ at the same threshold: in the epoch curve an epoch is positive when any window
or envelope peak in it reaches the threshold, while the events of a run mark only the epoch of each
event onset, after NMS or burst merging. Select thresholds on calibration subjects, not on the
subjects the metrics are reported on (the nested protocol of `ieddet-select`).
