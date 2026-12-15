# ieddet: detection of interictal epileptiform discharges in intracranial EEG

`ieddet` finds interictal epileptiform discharges (IEDs, the "spikes" seen between seizures) in
intracranial EEG recordings. It is the code of a master's thesis in Bioengineering at the
University of Genoa, and provides three detectors and their high-certainty ensemble, each with a
ready-to-use pretrained package:

| Detector | Method | Pretrained package |
|---|---|---|
| Envelope | Envelope thresholding (Janca et al. 2014); no training | `pretrained/envelope` |
| LightGBM | Gradient-boosted trees on time-domain features (Falach et al. 2024) | `pretrained/lgbm` (1 kHz), `pretrained/lgbm_500` (500 Hz) |
| CNN | ResNet18 on time-frequency scalograms | `pretrained/cnn` |
| Ensemble | An event is kept only when all three detectors score it high | `pretrained/ensemble`, `pretrained/ensemble_500` |

All were developed and evaluated, leave-one-subject-out, on the 25 annotated sleep recordings of
[Falach et al. (2024)](https://doi.org/10.6084/m9.figshare.26131978.v3).

The detectors are research software, not medical devices.

---

## Install

You need about 5 GB of disk space and an internet connection. No programming is required to
classify recordings; you type a few commands into a terminal window.

1. **Install Miniconda**, the program that manages the Python environment:
   https://docs.conda.io/projects/miniconda (Windows: run the installer with the default options).
2. **Get the code.** Download this repository as a ZIP file and extract it, or clone it with
   `git clone https://github.com/scagnet-unige/ieddet`. The folder you get (with this `README.md`
   inside) is called the *repository folder* below.
3. **Open a terminal in the repository folder.** On Windows, open *Anaconda Prompt* from the Start
   menu and type `cd ` followed by the folder path, e.g. `cd C:\Users\me\ieddet`.
4. **Create the environment and install `ieddet`** (about 10 minutes, done once):

   ```
   conda env create -f environment.yml
   conda activate ieddet
   pip install -e ".[dev]"
   ```

5. **Download the CNN weights** (used by `pretrained/cnn` and the ensembles; 45 MB, checked against
   their SHA-256): `python scripts/fetch_assets.py --only weights`.
6. **Check the installation:** `ieddet-classify --help` prints the options.

Each time you open a new terminal, type `conda activate ieddet` first. The environment pins the
library versions the results were produced with; `pip install -e .` in any Python 3.12 environment
also works, with the lower bounds of `pyproject.toml`.

---

## Classify your recordings

```
ieddet-classify --model pretrained/lgbm --bids-root D:\my_study --output D:\my_study_results
```

- `--model`: the package (`pretrained/envelope`, `pretrained/lgbm`, `pretrained/cnn`,
  `pretrained/ensemble`, ...).
- `--bids-root`: the folder of your recordings, organized as a
  [BIDS](https://bids-specification.readthedocs.io) dataset (`sub-01/ieeg/sub-01_task-sleep_ieeg.edf`
  and so on).
- `--output`: where the results are written (created if missing).

The recordings should use the same kind of data the detectors were trained on: **bipolar**
intracranial channels, with the power-line frequency (50 or 60 Hz) in the `_ieeg.json` sidecar
of each recording. Recordings of any length can be classified.

**What you get.** For every recording, an events table in
`<output>/derivatives/<model>/sub-XX/ieeg/<recording>_events.tsv`, which opens in Excel or any
spreadsheet. Each row is one detected IED: time from the start of the recording (`onset`, in
seconds), duration, and channel.

**How strict the detector is.** Every package carries several *operating points*, thresholds
selected out of sample on the annotated dataset:

| Operating point | Use it when |
|---|---|
| `channel_f1` (default of the detectors) | you want the best balance between missed IEDs and false alarms |
| `channel_ppv_sens40` | false alarms are costly: fewer detections, but more of them are true IEDs |
| `channel_sens_fpch7` | missing IEDs is costly: more detections, including more false alarms |
| `channel_ppv_sens20` (default of the ensembles) | only the most certain IEDs |

Choose one with `--operating-point <name>`; list them all, with the precision and sensitivity
measured on the annotated dataset, with `ieddet-classify --model pretrained/lgbm --list-operating-points`.

The complete guide, including converting recordings to BIDS and a bipolar montage, every option and
every output file: [docs/CLASSIFY.md](docs/CLASSIFY.md).

---

## Train the detectors

One command per step, from the annotated dataset to the packages: `ieddet-train`
(Envelope, LightGBM, CNN), `ieddet-calibrate` (the detection-rate scale), `ieddet-select` (the
operating points) and `ieddet-package`. The annotated dataset is rebuilt from its DOI by
`python scripts/make_annotated_dataset.py --download`. The CNN needs a GPU in practice. Guide:
[docs/TRAINING.md](docs/TRAINING.md).

## Notebooks

The three notebooks in `notebooks/` call the library on the detector outputs behind the pretrained
packages: the calibration of the fold models (`01_calibration`), the operating points and the
comparison of the detectors (`02_detectors`), and the ensembles with their high-certainty operating
points (`03_ensemble`). They need the annotated dataset and the outputs, a release asset:

```
pip install -e ".[notebooks]"
python scripts/make_annotated_dataset.py --download
python scripts/fetch_assets.py --only outputs
```

The executed notebooks are stored with their outputs.

---

## Repository map

| Folder | Content |
|---|---|
| `src/ieddet/` | the Python package: detectors, ensemble, calibration, evaluation, trainers, pipelines, commands ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| `pretrained/` | the frozen packages and their manifest ([pretrained/README.md](pretrained/README.md)) |
| `configs/` | the training configurations and the folds of the thesis |
| `notebooks/` | calibration, detectors, ensemble |
| `scripts/` | the annotated dataset from its DOI; the release assets |
| `tests/` | the test suite, with a small subset of the annotated dataset ([docs/TESTING.md](docs/TESTING.md)) |
| `data/` | datasets and outputs, not tracked by git ([data/README.md](data/README.md)) |

Documentation: [classifying recordings](docs/CLASSIFY.md), [training](docs/TRAINING.md),
[output files](docs/OUTPUTS.md), [architecture and known limitations](docs/ARCHITECTURE.md),
[testing](docs/TESTING.md).

## Cite

If you use `ieddet`, cite the repository and the thesis (`CITATION.cff`; GitHub shows it under
"Cite this repository"):

> Scagnet, M. (2026). *Automated detection of interictal epileptiform discharges (IED) in iEEG: A
> comparative evaluation and the influence of vigilance states.* Master's thesis, University of
> Genoa. Code: https://github.com/scagnet-unige/ieddet (v1.0.0).

and the annotated dataset the detectors were trained on: Falach et al. (2024), *Scientific Data* 11,
1354, https://doi.org/10.1038/s41597-024-04187-y; dataset
https://doi.org/10.6084/m9.figshare.26131978.v3.

## Licence

- The code is released under the MIT licence ([LICENSE](LICENSE)).
- The pretrained packages (`pretrained/`), the release assets (CNN weights and detector outputs) and
  the test data (`tests/data/`) are derived from the dataset of Falach et al. (2024) and released
  under CC BY-NC 4.0 ([pretrained/LICENSE](pretrained/LICENSE), [tests/data/LICENSE](tests/data/LICENSE)).
- The annotated dataset itself is not redistributed: `scripts/make_annotated_dataset.py` downloads
  it from its DOI and rebuilds the bipolar version used here.
