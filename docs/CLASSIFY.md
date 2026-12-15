# Classifying recordings

This guide runs a pretrained detector on your own intracranial EEG recordings. It assumes the
installation of the [README](../README.md#install) is done and the environment is active
(`conda activate ieddet`). The CNN package and the ensembles, which run the CNN, need its weights:
`python scripts/fetch_assets.py --only weights` downloads them once into `pretrained/cnn/model.pth`
and checks them against `pretrained/MANIFEST.json`.

## Prepare the recordings

The detectors read datasets organized in [BIDS](https://bids-specification.readthedocs.io), the
standard folder layout for neuroimaging and electrophysiology data. The minimum the classifier
needs:

```
my_study/
  sub-01/
    ieeg/
      sub-01_task-sleep_ieeg.edf      the recording (EDF or FIF)
      sub-01_task-sleep_ieeg.json     sidecar with "PowerLineFrequency": 50 (or 60)
  sub-02/
    ...
```

- File names start with `sub-<label>` and end in `_ieeg.edf`, `_ieeg.fif`, `_eeg.edf` or
  `_eeg.fif`. Other entities (`ses-`, `task-`, `acq-`, `run-`, `desc-`) are allowed and kept in
  the output names.
- `PowerLineFrequency` in the `_ieeg.json` sidecar sets the notch filter. Without it, 50 Hz is
  assumed.
- **Montage.** The detectors were trained on **bipolar** channels (difference of neighbouring
  contacts, named like `LA1-LA2`). Recordings referenced to a common electrode should be converted
  first (see below), otherwise the detections are not comparable with the evaluated performance.
- **Sampling rate.** The training data are at 1000 Hz. `pretrained/lgbm` works at 1000 Hz and
  refuses a recording sampled below it (recordings are never upsampled); for recordings at 500-999
  Hz use `pretrained/lgbm_500` (or `pretrained/ensemble_500`), trained at 500 Hz. The CNN resamples
  to 250 Hz (2.5 times the top of its 1-100 Hz band); Envelope works at the native rate. Recordings
  sampled below 500 Hz have not been tested.
- **Length.** Any length. Recordings of 6 minutes or more are normalized per 3-minute context and
  processed in blocks, so memory stays bounded ([ARCHITECTURE.md](ARCHITECTURE.md#long-recordings)).

### Converting files to BIDS

Recordings exported from clinical systems can be organized into BIDS with
[MNE-BIDS](https://mne.tools/mne-bids) (`pip install mne-bids`, then `write_raw_bids`), or by
hand: create the folders, rename the files and write the JSON sidecar with a text editor.

### Converting to a bipolar montage

For a BIDS dataset whose recordings are referential, `extract_bids_bipolar_only` writes a bipolar
copy of each recording, pairing successive contacts of each electrode (`LA1-LA2`, `LA2-LA3`, ...),
or picking the bipolar channels that the `_channels.tsv` already lists:

```python
from pathlib import Path
from ieddet.utils.bipolar import extract_bids_bipolar_only

source = Path("D:/my_study")
target = Path("D:/my_study_bipolar")
for edf in source.glob("sub-*/ieeg/*_ieeg.edf"):
    channels = edf.with_name(edf.name.replace("_ieeg.edf", "_channels.tsv"))
    extract_bids_bipolar_only(edf, channels, target / edf.parent.relative_to(source))
```

This is how the annotated dataset of the thesis was prepared (`scripts/make_annotated_dataset.py`).

## Run the classifier

```
ieddet-classify --model pretrained/lgbm --bids-root D:\my_study_bipolar --output D:\my_results
```

| Option | Meaning |
|---|---|
| `--model` | Package folder: a detector (`pretrained/envelope`, `pretrained/lgbm`, `pretrained/lgbm_500`, `pretrained/cnn`) or the high-certainty ensemble (`pretrained/ensemble`, `pretrained/ensemble_500`; next section). With an editable install (`pip install -e .`), a relative path is also looked up in the repository folder, so the command works from any folder. |
| `--bids-root` | The BIDS dataset to classify. |
| `--output` | Output folder (created if missing). |
| `--subjects sub-01 sub-02` | Only these subjects. |
| `--operating-point <name>` | Another operating point of the package (next section). |
| `--list-operating-points` | Print the operating points and exit. |
| `--threshold <value>` | A custom threshold (a probability for LightGBM and CNN, the envelope factor `k` for Envelope; not for an ensemble). Use it together with a new `--model-name`. |
| `--model-name <name>` | Name of the output folders (default: the package name). |
| `--scored` | Also store every candidate event with its score, so the events at any other threshold can be rebuilt later without running the detector again (an ensemble always runs its members in this mode). |
| `--overwrite` | Recompute recordings that already have outputs. |
| `--n-jobs <n>` | Worker processes for long recordings. |
| `--max-memory-gb <GB>` | Memory the run may use (default: half of the available memory). |
| `--device cpu` or `cuda` | CNN only: where the network runs (default: the GPU when available). |

A recording whose outputs already exist is skipped, so an interrupted run can simply be started
again. Running into an existing output folder with other settings is refused with an explanation:
choose a new `--model-name`, or `--overwrite`.

**Running time.** Envelope and LightGBM classify a 3-minute recording of a few dozen channels in
about a minute or less on a laptop. The CNN is much slower on a processor (hours for the 25
recordings of the annotated dataset); use a GPU (`--device cuda`) for large datasets. An ensemble
runs its three members, the CNN among them, so it takes the time of all three.

**The high-certainty ensemble.** `pretrained/ensemble` runs Envelope, LightGBM and the CNN (each at
its default threshold, in scored mode, outputs under their own names) and fuses their candidate
events: an event is kept only when every detector scores it high (`min` fusion on a common
detection-rate scale whose transforms were fitted on the annotated dataset and are held fixed). It
reports far fewer events than any detector, with a higher precision (next section). Its outputs
have the layout of a detector run, under the ensemble name (`ENSEMBLE`).

## Choose an operating point

The thresholds were selected on out-of-sample predictions of the annotated dataset of the thesis.
Every package carries several of them, for different needs:

| Operating point | Rule | Use it when |
|---|---|---|
| `channel_f1` (default) | best F1 (balance of precision and sensitivity), per channel | general use |
| `channel_ppv_sens40` | highest precision while finding at least 40% of the annotated IEDs | false alarms are costly (e.g. IED rates in a selected region) |
| `channel_sens_fpch7` | highest sensitivity with fewer than 7 false alarms per channel-minute | missing IEDs is costly (screening, later manual review) |
| `onset_k1_f1`, `onset_k2_f1`, `onset_k3_f1` | best F1 of *onsets*: detections of all channels within 0.1 s grouped into one event, counted when seen on at least k channels | you need IED times, not channels |
| `onset_k<k>_ppv_sens40`, `onset_k<k>_sens_fp10` | as above for onsets (fewer than 10 false alarms per minute for `sens_fp10`) | |
| `channel_ppv_sens20` (default of the ensembles) | highest precision while finding at least 20% of the annotated IEDs | only the most certain IEDs (the ensembles also carry `channel_ppv_sens10`, `channel_sens_ppv80`, `channel_sens_ppv90` and the `onset_k1` points of the same rules) |

`ieddet-classify --model pretrained/lgbm --list-operating-points` prints each point with its
threshold and the sensitivity, precision (PPV), F1 and false-alarm rate on the annotated dataset at
that threshold. For a detector these figures are pooled over the subjects the threshold was
selected on, so they are slightly optimistic; for an ensemble they are out of sample. The
out-of-sample performance of every package is stored with its operating points (`nested_*` in
`model.yaml` and `ensemble.yaml`) and reported in the thesis.

**Interpreting the performance.** On the annotated dataset, out of sample, at the default operating
point (`channel_f1`) the detectors find 41 to 51% of the annotated IEDs, and 35 to 43% of their
detections are annotated IEDs (channel F1 0.42 for Envelope and LightGBM, 0.44 for the CNN). The
ensemble at its default point (`channel_ppv_sens20`) finds 21% of them, and 74% of its detections
are annotated IEDs (0.12 false alarms per channel-minute). Detections are therefore estimates:
suitable for comparing IED rates between conditions or regions, to be reviewed by an expert before
any clinical use. The detectors are research software, not medical devices.

## Read the outputs

```
my_results/
  derivatives/<model>/                   BIDS derivative: one events table per recording
    dataset_description.json
    sub-01/ieeg/sub-01_task-sleep_events.tsv
    sub-01/ieeg/sub-01_task-sleep_events.json
  detections/<model>/                    detailed outputs
    params.json                          detector, parameters and threshold of the run
    sub-01_task-sleep_detections.json    detections per channel
    sub-01_task-sleep_provenance.json    source file, preprocessing, library versions
    sub-01_task-sleep_scores.parquet     with --scored: every candidate event and its score
    sub-01_task-sleep_epochs.npz/.json   with --scored: one score per channel and 0.25 s epoch
    sub-01_task-sleep_onsets.tsv/.json   with an onset operating point: grouped onsets
```

The events table (`_events.tsv`) has one row per detected IED:

| Column | Meaning |
|---|---|
| `onset` | time of the IED peak, in seconds from the start of the recording |
| `duration` | duration of the event, in seconds |
| `channel` | channel where it was detected |
| `is_IED`, `is_HFO` | event type flags (`is_IED` is true for every detection of these detectors) |

The onsets table (`_onsets.tsv`) has `onset`, `duration`, `prob` (score of the strongest channel),
`n_channels` and `channels` (the channels that detected it).

The tables open in Excel, LibreOffice or any statistics software. Every file is described in
[OUTPUTS.md](OUTPUTS.md).

## In Python

```python
from ieddet.pipelines.classify import classify, load_pretrained

summary = classify("pretrained/lgbm", "D:/my_study_bipolar", "D:/my_results", operating_point="channel_ppv_sens40")
detector = load_pretrained("pretrained/lgbm")          # a configured detector object
detector.predict_single_file("D:/my_study_bipolar/sub-01/ieeg/sub-01_task-sleep_ieeg.edf", output_root="D:/my_results")
```
