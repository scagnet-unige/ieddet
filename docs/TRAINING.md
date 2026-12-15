# Training the detectors

This guide trains the three detectors and turns them into packages for `ieddet-classify`
([CLASSIFY.md](CLASSIFY.md)). Every step is one command. The packages in `pretrained/` were built
with these commands on the annotated dataset of Falach et al. (2024), and the names used below
(`Envelope`, `LGBM_LOSO`, `CNN_LOSO`, ...) are those of that build.

Commands run from the repository folder with the environment active (`conda activate ieddet`):
the relative paths of the configurations are resolved against the working directory.

## The steps

| Step | Command | Writes |
|---|---|---|
| 0. Dataset | `python scripts/make_annotated_dataset.py --download` | `data/input/ieeg_ieds_bids_BIPOLAR` |
| 1. Train (out of sample) | `ieddet-train envelope`, `ieddet-train lgbm`, `ieddet-train cnn` | scored runs: every subject classified by a model that never saw it, and the deployment models |
| 2. Calibrate | `ieddet-calibrate lgbm`, `ieddet-calibrate cnn` | `<run>_z`: the scores on the detection-rate scale of the fold model that produced them |
| 3. Select | `ieddet-select` | `selection.json` and `operating.csv`: the threshold of every operating point |
| 4. Package | `ieddet-package envelope|lgbm|cnn|ensemble`, then `ieddet-package manifest` | `pretrained/<name>/` and `pretrained/MANIFEST.json` |

Training data is a BIDS dataset laid out as the annotated dataset: the recordings
(`sub-<label>/ieeg/*_ieeg.edf`, with their sidecars and channels tables) and, for every subject, the
manual annotations in `derivatives/sub-<label>_task-sleep_events_interpretation.tsv`, one row per
annotated discharge with its time in seconds (`time_in_sec`) and the space-separated channels on
which it was marked (`chans`; `ieddet.utils.annotations`). The selection reads the same files.

**Folds.** LightGBM and the CNN are trained leave-one-subject-out: for every held-out subject a model
is trained on 20 subjects, and 4 inner subjects of the fold calibrate it (and drive the early
stopping of the CNN). The deployment model is trained on 21 subjects with 4 calibration subjects.
The folds of the thesis are `configs/folds_loso_inner4.json`. For another dataset,

```
ieddet-train folds --bids-root <dataset> --n-inner 4 --out configs/my_folds.json
```

draws the inner subjects of every fold stratified by the number of annotated channel events
(`ieddet.training.folds`); `--cnn-run <work dir> --unit <unit>` reads the folds of a CNN run instead.
Point `loso.folds` (LightGBM) and the split of the CNN configuration at the file.

## 1. Train

### Envelope (Janca et al. 2014)

Envelope is not trained: one scored run of the dataset stores the envelope ratio of every candidate
peak down to 2.0, from which the selection rebuilds the events of every threshold.

```
ieddet-train envelope --config configs/train_envelope.yaml
```

writes `data/output/{derivatives,detections}/Envelope`. Parameters (`EnvelopeDetector`; the
configuration sets `params`):

| Parameter | Default | Meaning |
|---|---|---|
| `band_low`, `band_hi` | 10, 60 Hz | band-pass of the envelope |
| `k_val` | 3.65 | threshold on the envelope ratio (envelope / (mode + median)); a package sets the selected value |
| `win_s`, `overlap_pct` | 5 s, 0.8 | segments over which mode and median of the envelope are computed |
| `merge_ms` | 120 ms | detections closer than this are merged into one event |
| `notch_hz` | 50 Hz | line frequency when the recording sidecar gives none |
| `score_floor` | 2.0 | lowest envelope ratio stored in scored mode |

### LightGBM (Falach et al. 2024)

`LGBMDetector.train` builds balanced training windows from the annotated subjects: positive windows
centered on the annotated peaks, negative windows at least 2 s away from the annotations of their
channel, from annotated channels only (Falach et al.); every window is described by time-domain and
statistical features (`src/ieddet/features.yaml`) and a LightGBM classifier is trained on them.
Sampling and classifier are seeded, so a training is reproducible.

```
ieddet-train lgbm --config configs/train_lgbm.yaml --stage check
ieddet-train lgbm --config configs/train_lgbm.yaml --stage all
```

`--stage all` runs `check`, `loso` (one booster per held-out subject, which classifies its subject
and its 4 calibration subjects), `final` (the deployment model), `check_run` and `report`. The run
writes the scored held-out outputs to `data/running/lgbm_bench_inner/output`, the fold boosters with
their reference outputs and the deployment model to `data/running/lgbm_bench_inner/loso/LGBM_LOSO`.
It is resumable and takes several hours. `configs/train_lgbm_500.yaml` trains the 500 Hz
model for recordings sampled at 500-999 Hz (`LGBM_LOSO_500Hz`).

Parameters (`LGBMDetector`; the configurations state them in `base_params`):

| Parameter | Default | Meaning |
|---|---|---|
| `target_fs` | 1000 Hz | rate of the model; slower recordings are refused, faster ones resampled (500 for the 500 Hz model) |
| `band_low`, `band_hi` | 0.1, 500 Hz | band-pass, upper edge capped at 0.9 times the Nyquist frequency |
| `feat_list_key` | `lgbm_features_falach` | feature list of `features.yaml` (14 features; `lgbm_features_500hz`, 12, at 500 Hz) |
| `window_s`, `overlap` | 0.25 s, 0.8 | sliding windows of training and classification |
| `negative_channels` | `annotated` | channels giving negative windows (`all`: every channel) |
| `neg_pos_ratio` | 1.0 | negative windows per positive window |
| `random_state` | 30 | seed of the window sampling and of the classifier |
| `jitter_s`, `channel_mask` | 0, none | maximum random shift of the positive window centers; restriction of the training windows of listed recordings to their mask channels |
| `notch_hz` | 50 Hz | line frequency when the recording sidecar gives none |

A configuration with a `grid` trains one variant per combination of its values (the name
`<name_prefix>_<grid tokens>`; `--variants` restricts the run).

### CNN (ResNet18 on scalograms)

```
ieddet-train cnn --config configs/train_cnn.yaml --stage all
ieddet-train cnn --config configs/train_cnn.yaml --stage final
```

`--stage all` runs, in order, `cache` (scalograms of every recording and the training windows),
`train` (one model per fold), `predict` (window probabilities of every fold model) and `report`
(tables in `results/`); `final` trains the deployment model. Every stage skips completed outputs, so
an interrupted run continues with the same command. A GPU is needed in practice (`training.device:
auto` falls back to the CPU). The run writes to
`data/running/cnn_bench_loso`.

Main configuration keys (the full list is in the docstring of `ieddet.training.cnn.config`):

| Key | Thesis value | Meaning |
|---|---|---|
| `paths.bids_root`, `paths.work_dir` | annotated dataset, `data/running/cnn_bench_loso` | input dataset and output folder |
| `split.scheme` | `loso` | `loso`: one fold per subject with `split.inner_val.n_subjects` validation subjects; `kfold`: subject-wise folds with test subjects |
| `grid.bands` | 1-100 Hz | scalogram band; the recording is resampled to 2.5 times its upper edge (250 Hz) |
| `grid.tf_modes`, `tf_params` | `cwt_nv4` (CWT, 4 voices per octave) | time-frequency transform |
| `grid.norm_modes` | `channel_minmax` | scalogram normalization |
| `grid.losses` | `bce` | training loss |
| `windows.window_s`, `windows.jitter_s` | 0.5 s, 0.1 s | window length and maximum random time shift of the training windows |
| `training.epochs`, `training.early_stop_patience` | 30, 5 | maximum epochs and early stopping on the validation PR-AUC |
| `training.deterministic` | true | deterministic GPU kernels (identical weights on a rerun) |
| `inference.overlap` | 0.6 | overlap of the sliding windows of classification |
| `final.mode` | `inner_val` | deployment model with validation subjects (`all_subjects`: every subject, fixed epochs) |

The unit of a run is `<band>/<tf mode>/<normalization>/<loss>`, for the thesis
`1-100Hz/cwt_nv4/channel_minmax/bce`.

## 2. Calibrate

Every fold model scores on its own probability scale. The calibration maps the scores of each
subject to the detection-rate scale of the model that scored it, z = -log10 (detections per
channel-minute of that model on its 4 calibration subjects), without annotations; the transforms
are those of `notebooks/01_calibration.ipynb`. The selection and the ensembles work on this scale.

The scored runs to select are kept under one output root. For LightGBM, copy the held-out run next
to the Envelope run first (the checkpoint root in its `params.json` is relative to the repository
folder, the `--base-dir`):

```
(copy data/running/lgbm_bench_inner/output/derivatives/LGBM_LOSO and .../detections/LGBM_LOSO
 into data/output/derivatives and data/output/detections)
ieddet-calibrate lgbm --run LGBM_LOSO --output-root data/output --bids-root data/input/ieeg_ieds_bids_BIPOLAR --base-dir .
ieddet-calibrate cnn --cnn-run data/running/cnn_bench_loso --unit 1-100Hz/cwt_nv4/channel_minmax/bce --output-root data/output --bids-root data/input/ieeg_ieds_bids_BIPOLAR
```

The first writes `LGBM_LOSO_z`; the second exports the held-out probabilities of the CNN run as
`CNN_LOSO` and writes `CNN_LOSO_z`.

## 3. Select the operating points

```
ieddet-select --bids-root data/input/ieeg_ieds_bids_BIPOLAR --detections-root data/output/detections --runs Envelope LGBM_LOSO_z LGBM_LOSO_500Hz_z CNN_LOSO_z --out data/output/selection/standard
ieddet-select --bids-root data/input/ieeg_ieds_bids_BIPOLAR --detections-root data/output/detections --views high_certainty --ensemble ENS_min_Env_LGBM_CNN=min:Envelope,LGBM_LOSO_z,CNN_LOSO_z --ensemble ENS_min_Env_LGBM500_CNN=min:Envelope,LGBM_LOSO_500Hz_z,CNN_LOSO_z --out data/output/selection/high_certainty
```

For every view (per channel, or onsets seen on at least k channels) and rule (best F1, best
precision with sensitivity of at least 0.4, best sensitivity under a false-positive limit, and for
`high_certainty` the precision rules of the ensembles), the global threshold is the one that
optimizes the rule's metric pooled over the calibration subjects of the run. The out-of-sample
metrics are nested: every subject evaluated at the threshold selected on the other subjects.
`--cache-dir` keeps the threshold counts between runs. The evaluation settings are those of the
thesis (tolerance 0.25 s, epochs of 0.25 s).

## 4. Package

```
ieddet-package envelope --run data/output/detections/Envelope --selection data/output/selection/standard/selection.json --out pretrained/envelope --name Envelope
ieddet-package lgbm --run data/output/detections/LGBM_LOSO_z --selection data/output/selection/standard/selection.json --bids-root data/input/ieeg_ieds_bids_BIPOLAR --base-dir . --out pretrained/lgbm --name LGBM
ieddet-package cnn --run data/output/detections/CNN_LOSO_z --selection data/output/selection/standard/selection.json --bids-root data/input/ieeg_ieds_bids_BIPOLAR --cnn-run data/running/cnn_bench_loso --out pretrained/cnn --name CNN
ieddet-package ensemble --ensemble ENS_min_Env_LGBM_CNN --operating data/output/selection/high_certainty/operating.csv --fusion min --bids-root data/input/ieeg_ieds_bids_BIPOLAR --operating-point channel_ppv_sens20 --selection data/output/selection/standard/selection.json --member pretrained/envelope=data/output/detections/Envelope --member pretrained/lgbm=data/output/detections/LGBM_LOSO_z --member pretrained/cnn=data/output/detections/CNN_LOSO_z --out pretrained/ensemble --name ENSEMBLE
ieddet-package manifest --root pretrained --packages envelope lgbm cnn ensemble
```

A LightGBM or CNN package holds the deployment model. Its operating points are thresholds z* on the
detection-rate scale; each becomes the smallest probability of the deployment model whose
calibrated score reaches z*, through the transform of the deployment model fitted on its own
calibration subjects (`ieddet.ensemble.transform.score_threshold`); a z* above the highest score of
that reference is refused. The package records the parameters of the detector that classify with
the trained weights (for the CNN `fmin`, `fmax`, `tf_mode`, `cwt_nv`, `norm_mode`, `window_s`,
`overlap`, taken from the run), so a recording is scored as the model was trained.

An ensemble package holds its members (relative paths to their packages), the fusion rule, the rate
transforms of the members fitted on the whole dataset and held fixed (`transforms.npz`), and the
operating points of the `high_certainty` selection. `ieddet-package manifest` freezes the packages:
the SHA-256 of every file, which `ieddet.utils.manifest.manifest_problems` compares with a package
folder (and `scripts/fetch_assets.py` with the downloaded CNN weights).
