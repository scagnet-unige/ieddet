# Data folder

Everything here except this file is ignored by git. The commands and notebooks read and write:

```
data/
  source/                       the downloaded archive of the annotated dataset
  input/
    ieeg_ieds_bids_BIPOLAR/     the annotated dataset, bipolar (scripts/make_annotated_dataset.py)
    manual_der_JSONS/           its annotations as per-channel event JSONs (same script)
  output/
    detections/, derivatives/   scored runs (ieddet-train envelope, ieddet-calibrate; the release
                                asset ieddet-outputs-v1.zip holds those behind the packages)
  running/                      work folders of the trainers (ieddet-train lgbm, ieddet-train cnn);
                                the asset holds the LightGBM reference outputs read by the calibration
```

## The annotated dataset

The dataset is the public release of Falach et al. (2024):

- Data: *Annotated interictal epileptiform discharges in intracranial EEG (iEEG) sleep data*,
  figshare, version 3. https://doi.org/10.6084/m9.figshare.26131978.v3
- Descriptor: *Annotated interictal discharges in intracranial EEG sleep data and related machine
  learning detection scheme*, *Scientific Data* 11, 1354 (2024).
  https://doi.org/10.1038/s41597-024-04187-y

Licence: figshare lists CC BY 4.0, while the dataset's own `dataset_description.json` states
CC BY-NC. Treat the data as CC BY-NC 4.0 (attribution, non-commercial use) unless the authors state
otherwise.

```
python scripts/make_annotated_dataset.py --download
```

downloads the archive, checks its MD5 and writes the bipolar dataset and the annotation JSONs. It
keeps the bipolar derivations that the release already lists for a recording, forms pairs of
successive contacts for the others, and assigns every annotated contact to each bipolar channel
that uses it. `--compare <folder>` and `--compare-json <folder>` check a result against another
copy (identical text files, identical EDF samples).

## The detector outputs

```
python scripts/fetch_assets.py --only outputs
```

downloads `ieddet-outputs-v1.zip` from the release v1.0.0, checks it against
`RESULTS_MANIFEST.json` and unpacks it here. It holds only what the three notebooks read (456
files, 55 MB):

- `output/detections/{Envelope, LGBM_LOSO_z, LGBM_LOSO_500Hz_z, CNN_LOSO_z}/`: `params.json`, the
  candidate scores (`*_scores.parquet`) and the epoch scores (`*_epochs.npz`) of the four evaluated
  runs;
- `output/detections/{LGBM_LOSO, LGBM_LOSO_500Hz}/params.json`: the folds and checkpoint root of
  the two uncalibrated LightGBM runs;
- `running/lgbm_bench_inner*/loso/*/sub-*/reference/`: the scores each LightGBM fold model gave
  its inner calibration subjects, from which `01_calibration` fits the fold transforms.
