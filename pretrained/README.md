# Pretrained IED detectors

Each folder is a package read by `ieddet-classify` (see the main `README.md` and `docs/CLASSIFY.md`):

```
ieddet-classify --model pretrained/<name> --bids-root <bids dir> --output <output dir>
```

| Package | Detector | Model | Threshold |
|---|---|---|---|
| `envelope` | `EnvelopeDetector` (Janca et al. 2014), native sampling rate | none (unsupervised) | envelope ratio selected on the annotated dataset |
| `lgbm` | `LGBMDetector` (Falach et al. 2024), 1 kHz | deployment booster of `LGBM_LOSO`: trained on 21 subjects, calibrated on 4 | detection-rate threshold of `LGBM_LOSO_z`, mapped to a probability |
| `lgbm_500` | `LGBMDetector`, 500 Hz, for recordings at 500-999 Hz | deployment booster of `LGBM_LOSO_500Hz` | detection-rate threshold of `LGBM_LOSO_500Hz_z` |
| `cnn` | `CNNResNetDetector` (ResNet18 on scalograms, 1-100 Hz at 250 Hz) | `inner_val` final model of `CNN_LOSO`: trained on 21 subjects, early stopping and calibration on 4 | detection-rate threshold of `CNN_LOSO_z`, mapped to a probability |
| `ensemble` | high-certainty ensemble `ENS_min_Env_LGBM_CNN`: `min` fusion of `envelope`, `lgbm`, `cnn` | the three member packages and fixed rate transforms (`transforms.npz`) | threshold on the ensemble rate scale; default `channel_ppv_sens20` |
| `ensemble_500` | `ENS_min_Env_LGBM500_CNN`: the same with `lgbm_500` | idem | idem |

`model.yaml` lists the detector class, its constructor parameters, its operating points, the weights file and the provenance of the training and of the selection (the thesis code that built `models-v1`: the `evaluation/` notebooks named there are not part of this repository; `notebooks/02_detectors.ipynb` repeats the selection); the calibrated packages also store the reference scores of their deployment transform (`calibration_scores.npy`). An ensemble package holds `ensemble.yaml` (members, fusion, merge distance, operating points of the high-certainty selection, repeated by `notebooks/03_ensemble.ipynb`) and `transforms.npz`; `ieddet-classify --model pretrained/ensemble` runs the member packages in scored mode and fuses their outputs. Packages are built with `ieddet-package` (`docs/TRAINING.md`).

`MANIFEST.json` freezes the packages (`ieddet-package manifest`): the SHA-256 of every file, of `selection.json` and of the ensemble operating points, and the code commit. The weights `cnn/model.pth` are not tracked by git: `python scripts/fetch_assets.py --only weights` downloads them from the release and checks them against their digest in the manifest.

Operating points (`ieddet-classify --model pretrained/<name> --list-operating-points`), each a threshold selected on out-of-sample predictions of the annotated dataset:

| Name | Meaning |
|---|---|
| `channel_f1` (default) | maximal F1 of per-channel detections |
| `channel_ppv_sens40` | maximal precision (PPV) of per-channel detections with sensitivity >= 0.4 |
| `channel_sens_fpch7` | maximal sensitivity of per-channel detections with fewer than 7 false positives per channel-minute |
| `onset_k<k>_f1` | maximal F1 of channel-agnostic onsets seen on at least k channels (k = 1, 2, 3) |
| `onset_k<k>_ppv_sens40` | maximal precision of those onsets with sensitivity >= 0.4 |
| `onset_k<k>_sens_fp10` | maximal sensitivity of those onsets with fewer than 10 false positives per minute |

Select one with `--operating-point`; onset operating points also write `<prefix>_onsets.tsv` per recording. The ensemble packages add `channel_ppv_sens10` and `channel_ppv_sens20` (maximal precision with sensitivity >= 0.1 or 0.2, and the same for `onset_k1`) and the precision targets `sens_ppv80` and `sens_ppv90` (maximal sensitivity with PPV >= 0.8 or 0.9), with the `onset_k1` view only; the targets marked `feasible: false` in `ensemble.yaml` were not reached out of sample. The default `channel_ppv_sens20` was decided on 2026-10-29, before any sleep recording was analysed.

The detectors were developed on bipolar intracranial EEG recorded during sleep (1000 Hz; 50 or 60 Hz power line). Recordings should use a bipolar montage, carry `PowerLineFrequency` in their `_ieeg.json` sidecar (the notch filter falls back to 50 Hz without it), and follow the BIDS naming (`sub-<label>_..._ieeg.edf` or `.fif`).

Licence: CC BY-NC 4.0, derived from the dataset of Falach et al. (2024) (`LICENSE` in this folder).
