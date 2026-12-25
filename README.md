
# Acoustic Impact Object Classification

A group project exploring classification of objects from the acoustic transients produced when they strike a wooden tabletop. The repository contains the live audio-acquisition script and the Jupyter notebook used for feature analysis and offline model training.

## Project scope

Five impact-object classes are covered:

- Hand palm
- Notebook
- Plastic pen
- Metal coin
- Metal keys

The repository includes our self-collected dataset of 250 impact recordings (50 per class). Each recording is stored in both `.npy` and `.wav` formats, resulting in 500 files occupying approximately 6.91 MB.

## Signal acquisition

`data_acquire.py` records mono audio from the first microphone channel while opening a two-channel input stream. The implemented acquisition pipeline uses:

- 48 kHz sampling and 5 ms processing blocks (240 samples per block).
- A second-order Butterworth band-pass filter from 110 Hz to 10 kHz, implemented in second-order sections (SOS) form.
- A 1.5 s ambient-noise calibration and a short-time-energy trigger set to 20 times the measured mean ambient block energy.
- A 10 ms pre-trigger buffer and a 90 ms post-trigger capture, producing a 100 ms / 4,800-sample transient.
- A 300 ms cooldown to reduce repeat triggers.
- Peak normalization and storage in both `.npy` and `.wav` formats.

The acquisition script defaults to 40 recordings per class. Enter `50` at the prompt to request 50 recordings, matching the sample count reported by the notebook.

## Feature engineering and analysis

`acoustic_main.ipynb` loads the `.npy` transient recordings and extracts 12 features:

1. Dominant resonant frequency
2. Gated spectral centroid
3. Spectral spread
4. 85% spectral roll-off
5. Crest factor
6. Onset zero-crossing rate
7. Temporal energy centroid
8. Log energy-decay ratio
9. Four log sub-band energy ratios (110–350, 350–1,000, 1,000–3,000 and 3,000–10,000 Hz)

The notebook also includes waveform inspection, feature correlation analysis, violin plots, pair plots, outlier handling and mutual-information-based feature ranking.

## Classifier and recorded result

The notebook implements a multiclass softmax classifier in NumPy, trained with batch steepest-descent updates and L2 regularization. It evaluates a five-fold stratified softmax-voting ensemble.

| Notebook experiment | Reported out-of-fold accuracy |
|---|---:|
| Selected feature set | 76.4% |
| Full 12-feature set | **77.6%** |

The full-feature experiment is the better of the two runs recorded in the notebook. These are **cross-validation results on the 250-sample dataset**, not results from an independent held-out test set.

### Evaluation caveat

In the notebook as currently written, outlier handling and mutual-information feature ranking/selection are performed before the cross-validation folds are created. Consequently, information from validation folds can influence preprocessing and feature selection. Treat the reported accuracy as a preliminary project result, not as an unbiased estimate of performance on unseen data. For a rigorous evaluation, move all data-dependent preprocessing and feature selection inside each training fold and rerun the experiment.

## Repository contents

```text
acoustic-impact-object-classification/
├── dataset/
│   ├── hand_palm/
│   ├── notebook/
│   ├── plastic_pen/
│   ├── metal_coin/
│   └── metal_keys/
├── acoustic_main.ipynb   # Feature extraction, EDA and model training
├── data_acquire.py       # Microphone-based impact transient acquisition
├── requirements.txt      # Python dependencies
├── README.md
├── .gitignore
└── .gitattributes
```

## Setup

Use Python 3.10–3.12. From the repository directory:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For microphone acquisition, ensure that the operating system grants microphone access and that a compatible audio input device is available. On Linux, `sounddevice` may also require the system PortAudio library.

## Dataset setup

The self-collected dataset is already included in the repository under the `dataset/` directory. No separate dataset download or manual copying is required after cloning the repository.

The directory contains five class folders:

```text
dataset/
├── hand_palm/
├── notebook/
├── plastic_pen/
├── metal_coin/
└── metal_keys/
```

Each class folder contains:

- 50 normalized `.npy` recordings used by the feature extraction and classification notebook.
- 50 corresponding `.wav` recordings for audio playback and signal inspection.

The notebook loads the `.npy` recordings directly from the corresponding class folders using relative paths. Run it from the repository root to ensure the dataset paths resolve correctly.

## Run

To acquire a class of recordings:

```bash
python data_acquire.py
```

Choose the displayed class index and enter the desired number of impacts. Repeat for all five classes.

To run the analysis and training notebook:

```bash
jupyter notebook acoustic_main.ipynb
```

Run the notebook from the repository root so its relative `dataset/` path resolves correctly. The notebook writes `.npz` model parameter files to the working directory; these generated files are excluded from Git.

## Implementation boundary

The supplied files implement live acoustic acquisition and offline feature extraction/model training. They do not include a separate, complete live inference application that consumes microphone events and displays predicted object labels. Do not describe the submitted code as a fully deployed real-time classifier unless that component exists elsewhere in the project.

## Team contributions

This was developed as a group project. Add the team members and briefly identify individual contributions here before publishing, if required by the course or team agreement.
