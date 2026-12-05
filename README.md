# NERV UBC Bionics

## Proposed Project Structure Diagram
📂 nerv-bionics/
│── 📂 src/
│   │── 📂 acquisition/           # Handles real-time data streaming
│   │── 📂 preprocessing/         # Segmentation, filtering.
│   │── 📂 feature_extraction/    # Extract CSP features.
│   │── 📂 classification/        # Machine learning models.
│   │── 📂 controller/             # Real-time BCI control. (binary keyboard control, continous control)

│   │── 📂 visualization /                    # displaying viz windows (ex: raw 8-channel data, processed data)
│   │── 📂 ui/                    # GUI and CLI
│   │   ├── gui.py                # PyQt-based GUI
│   │   ├── cli.py                # Command-line interface
│   │── main.py                   # Entry point, runs the system
│
│── 📂 models/                     # Trained ML models
│── 📂 config/                     # Config files (JSON)
│── 📂 utils/                      # Helper functions
│── 📂 tests/                      # Unit tests
│── requirements.txt                # Python dependencies
│── README.md                      # Documentation

## Datasets:
### Main datasets:
https://www.bbci.de/competition/iv/ 

### A CSV converted above dataset:
https://www.kaggle.com/datasets/aymanmostafa11/eeg-motor-imagery-bciciv-2a/data 

## Motor-Imagery Classification (BCI Competition IV-2a)

### Code layout
| File | What it does |
|---|---|
| `src/preprocessing/epochs.py` | Loads a `.mat` file (`load_raw`), band-pass filters (`bandpass`), and cuts one 2 s epoch per cue, 0.5–2.5 s after the cue (`make_epochs`). Output: `X [trials, 22, 500]`, `y` with labels 0 = left hand, 1 = right hand, 2 = feet, 3 = tongue. Trials marked rejected (1023) are dropped. |
| `src/classification/models.py` | The 5 classifiers below, plus the `MODELS` dict (`name -> (factory, band)`). |
| `run_benchmark.py` | Cross-validates every model on every subject and saves `results/benchmark.csv` and a confusion matrix PNG per model. |
| `tests/test_models.py` | pytest tests for epoching and all models (`pytest tests/ -q`). |

### The models (all in `src/classification/models.py`)
| Name in `MODELS` | Function / class | Input band | What it is |
|---|---|---|---|
| `csp_lda` | `csp_lda()` | 8–30 Hz | Common Spatial Patterns (8 components, Ledoit-Wolf regularised, log-variance) + Linear Discriminant Analysis. The classic MI baseline. |
| `fbcsp_svm` | `fbcsp_svm()`, uses the `FilterBankCSP` class | unfiltered (filters itself) | Filter-Bank CSP: 8 sub-bands from 4–40 Hz, 4 CSP components each → standardise → keep the 16 best features by mutual information → RBF SVM. |
| `riemann_ts_lr` | `riemann_ts_lr()` | 8–30 Hz | Riemannian geometry: OAS covariance matrix per trial → tangent-space projection → Logistic Regression. |
| `eegnet` | `eegnet()`, uses the `EEGNet` class | 4–40 Hz | EEGNet-8,2 (Lawhern et al., 2018), a compact CNN, in PyTorch. |
| `shallow_convnet` | `shallow_convnet()`, uses the `ShallowConvNet` class | 4–40 Hz | Shallow ConvNet (Schirrmeister et al., 2017), a CNN that learns band-power features, in PyTorch. |

Both CNNs are trained through `TorchEEGClassifier` (Adam, lr 1e-3, cosine LR schedule, batch size 32, per-trial channel standardisation, fixed seed), which gives them the same `fit`/`predict` interface as the scikit-learn models.

### Accuracy
5-fold stratified cross-validation (`shuffle=True, random_state=42`) within each subject's training session. 4 classes, so chance level is 25%. Values are mean ± std over the 5 folds.

| Model | A01T accuracy | A04T accuracy | **Average** | Average kappa | Run time (both subjects) |
|---|---|---|---|---|---|
| `riemann_ts_lr` | 82.1% ± 2.2 | 52.6% ± 3.1 | **67.3%** | 0.565 | 2 s |
| `csp_lda` | 78.8% ± 4.3 | 50.0% ± 3.1 | **64.4%** | 0.525 | 9 s |
| `fbcsp_svm` | 78.8% ± 5.6 | 49.3% ± 6.4 | **64.0%** | 0.520 | 91 s |
| `eegnet` | not yet run | not yet run | – | – | – |
| `shallow_convnet` | not yet run | not yet run | – | – | – |

The CNNs have not been benchmarked yet because PyTorch was not working in the environment used for this run. A04T is a harder subject than A01T for every model. With only two subjects, differences of a few percent between models are within the noise.

Reproduce with:
```bash
python run_benchmark.py            # full: 5 folds, 150 CNN epochs
python run_benchmark.py --quick    # 3 folds, 30 CNN epochs
```
