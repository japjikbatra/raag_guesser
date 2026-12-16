# Short-Context Rāga Recognition

This project studies how reliably a rāga can be identified from a short audio
excerpt taken from an arbitrary point in a full-length performance. The main
question is how recognition changes as the available context increases.

Hindustani and Carnatic music are evaluated as two separate classification
tasks. They are not merged into one 70-class problem. The same preprocessing,
split rules, durations, and baseline models are used for both corpora whenever
possible.

## Reproducibility setup

Start from a clean checkout of this repository.

### 1. Create the environment

The project uses Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The raw-audio extractor also requires `ffmpeg`. On macOS with Homebrew:

```bash
brew install ffmpeg
```

### 2. Obtain and place the datasets

Obtain the CompMusic Hindustani Music Dataset and Carnatic Music Dataset
separately according to their distribution and licensing instructions. This
repository does not download the datasets automatically.

The expected local layout is:

```text
data/raw/
├── RagaDatasetAudio/
│   ├── Hindustani/audio/      # source .mp3 files
│   └── Carnatic/audio/        # source .mp3 files
└── RagaDatasetFeatures/
    ├── Hindustani/
    │   ├── _info_/             # mapping and recording metadata
    │   └── features/           # official .pitch and .tonicFine sidecars
    └── Carnatic/
        ├── _info_/
        └── features/
```

The exact archive may use slightly different top-level packaging. The paths
used by this repository are the important part: each corpus needs its audio,
`.pitch` files, `.tonicFine` files, and `_info_` metadata under the matching
corpus directory.

## What data the current pipeline uses

We no longer use the old pre-extracted feature table or feature ZIP as the
primary classifier input. The current context-v2 pipeline decodes the raw MP3
files and creates reusable frame-level audio caches.

The official sidecars are still used:

- `.pitch` supplies the official pitch track;
- `.tonicFine` supplies the official fine-tuned tonic used to express pitch
  relative to Sa.

Therefore, the first baseline is not fully audio-only: its `pitch12` features
come from the official pitch track and tonic sidecar. Raw audio is processed as
well so that we can later compare pitch-derived, chroma, mel, MFCC, and other
representations while preserving frame-level time structure for CNN, recurrent,
or Transformer-style models.

This design gives us one reusable audio cache rather than recomputing the same
recordings separately for every future representation. Automatic tonic
estimation remains a later condition; the current controlled baseline uses the
official tonic to reduce uncertainty.

## Preliminary exploration

Before the controlled experiment, we inspected both dataset layouts, checked
the official pitch and tonic files, examined raw-audio availability, tested
several feature groups, and compared simple model choices. This revealed
practical issues such as a corrupt Hindustani audio file and the need to split
complete recordings before creating excerpts.

That work was preliminary exploration rather than the main reported
experiment. Older scripts and intermediate outputs remain for context, but the
reproducible study below uses the versioned context-v2 pipeline.

## Study organization and result names

The project uses the following naming scheme:

| Role | Runs |
|---|---|
| Baselines | Baseline 1, Baseline 1.1, Baseline 2, Baseline 2.1, Baseline 2.2 |
| CNN regularization and multi-window experiments | Dropout/patience checks and the multi-window CNN |
| Temporal-model experiments | `cnn_attention`, `cnn_lstm`, `cnn_tcn`, and `direct_lstm` |
| Pitch-event experiments | `ngram_v1`, `ngram_v1_excerpt`, `ngram_v2_min_df2`, `ngram_v3_stronger_reg`, and `ngram_v4_bigrams` |

All generated outputs remain under `results/final/` and are documented below;
the directory names preserve the run identifiers used by the commands. Model
checkpoints remain local under `checkpoints/` and are ignored by Git.

The output groups are:

- Baselines: `baseline_1/`, `baseline_1_1/`, `baseline_2/`, `baseline_2_1/`, and `baseline_2_2/`.
- CNN experiments: `dropout_04_patience_1/`, `dropout_04_patience_3/`, and `multi_segment_cnn/`.
- Temporal experiments: `cnn_attention/`, `cnn_lstm/`, `cnn_tcn/`, and `direct_lstm/`.
- N-gram experiments: `ngram_v1/`, `ngram_v1_excerpt/`, `ngram_v2_min_df2/`, `ngram_v3_stronger_reg/`, and `ngram_v4_bigrams/`.

## Dataset and split protocol

The independent unit is the complete recording. Recordings are assigned to
train, validation, and test before any excerpts are generated. No recording can
appear in more than one split.

| Corpus | Classes | Original recordings | Current usable recordings | Split |
|---|---:|---:|---:|---|
| Hindustani | 30 | 300 | 299 | 179 train / 60 validation / 60 test |
| Carnatic | 40 | 480 | 480 | 320 train / 80 validation / 80 test |

For Baselines 1–2.2, each recording receives one deterministic
maximum-context anchor. The 15-, 30-, 60-, and 120-second examples are nested
excerpts from that same anchor. The multi-window CNN is the multi-segment extension:
it creates non-overlapping windows throughout each recording. All windows from
one recording remain in the same split.

A recording that is shorter than a requested duration is omitted only from
that duration; it is not padded or duplicated.

There are currently 297 eligible Hindustani recordings and 477 eligible
Carnatic recordings for the 120-second condition.

## Preprocessing and feature extraction

Audio is converted to mono and resampled to 22,050 Hz. The extractor uses an
STFT with `n_fft=2048` and `hop_length=512`. Silence trimming, source
separation, and augmentation are not used.

The feature bank contains:

- `pitch12_*`: 12-bin tonic-relative pitch histogram;
- `pitch120_*`: 120-bin tonic-relative pitch distribution;
- `melodic_*`: 13 summary statistics from the relative pitch track;
- `chroma120_mean_*`: 120-bin tonic-relative raw-audio chroma summary;
- `acoustic_*`: 36 mean/std acoustic features, including MFCC, RMS, spectral,
  and zero-crossing features.

The first baseline intentionally uses only `pitch12_*`, so its input is exactly
12 features. The remaining groups are cached for later controlled comparisons.

First build the raw-audio cache from the downloaded recordings. This is the
stage that decodes MP3 files and computes reusable frame-level audio features.
It is resumable: existing per-recording caches are reused unless
`--overwrite` is supplied.

```bash
./.venv/bin/python -m src.extract_audio_features \
  --corpus Hindustani \
  --durations 15 30 60 120 \
  --output-dir data/processed/raw_audio/Hindustani

./.venv/bin/python -m src.extract_audio_features \
  --corpus Carnatic \
  --durations 15 30 60 120 \
  --output-dir data/processed/raw_audio/Carnatic
```

This intermediate cache is written under
`data/processed/raw_audio/Hindustani/` and
`data/processed/raw_audio/Carnatic/`. The context-v2 step below creates the
fixed-duration modeling tables from those caches.

Run a two-recording smoke test for each corpus. Smoke outputs go into a
separate folder and use the same filenames as full outputs:

```bash
./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Hindustani \
  --output-dir data/processed/Hindustani_context_v2/smoke

./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Carnatic \
  --output-dir data/processed/Carnatic_context_v2/smoke
```

The smoke directories contain `feature_table.csv`,
`preprocessing_report.json`, and `chromagram_example.png`. After the smoke
reports pass, run the full extraction at the corpus context-v2 roots:

```bash
./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Hindustani \
  --full \
  --output-dir data/processed/Hindustani_context_v2

./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Carnatic \
  --full \
  --output-dir data/processed/Carnatic_context_v2
```

Outputs are kept separate:

- `data/processed/Hindustani_context_v2/`
- `data/processed/Carnatic_context_v2/`

Each full output directory contains a `feature_table.csv`, one `.npz` cache per
recording, a manifest, preprocessing configuration and report, and preserved
error/exclusion files. These are local generated outputs and can be recreated
with the commands above.

## Visual inspection

Generate example chromagram heatmaps from the cached features with:

```bash
./.venv/bin/python -m src.plot_context_chromagrams \
  --root data/processed/Hindustani_context_v2

./.venv/bin/python -m src.plot_context_chromagrams \
  --root data/processed/Carnatic_context_v2
```

The plots are written under the corresponding context-v2 directory. The
notebooks are for exploratory inspection and visualization; the reproducible
extraction and training commands are the scripts under `src/`.
To inspect baseline score tables and overfitting gaps, open
`notebooks/04_baseline_results_eda.ipynb` after running the baseline commands.
For complete-recording length distributions and context-excerpt counts, open
`notebooks/05_recording_duration_eda.ipynb`.

## Baseline 1: 12-bin pitch features

The first controlled baseline compares the same three basic models for both
corpora:

- multinomial logistic regression;
- a small MLP;
- k-nearest neighbors.

For each model and duration, hyperparameters are selected using the validation
recordings. The selected configuration is refit on train plus validation. The
test set is used once at the end and is not used for tuning. Standardization is
fitted inside each pipeline using training data only during selection, and
training plus validation data for the final fit.

### Baseline 1 model definitions

All three models receive the same 12-element `pitch12` vector. Each model is
inside a pipeline with `StandardScaler`; the scaler is fitted only on the
relevant training recordings.

| Model | Training objective and settings |
|---|---|
| Logistic regression | Multiclass log-loss with L2 regularization. `C` is selected from `0.01, 0.1, 1, 10, 100`; `max_iter=2000`; solver and penalty use scikit-learn defaults (`lbfgs` and L2); `random_state=271`. |
| MLP | Multiclass cross-entropy/log-loss; ReLU hidden units; Adam optimizer; hidden layers selected from `[16]`, `[32]`, and `[32, 16]`; `alpha` selected from `1e-4` and `1e-2`; `batch_size=32`; `max_iter=1000`; `early_stopping=False`; `random_state=271`. |
| kNN | No learned loss function. Euclidean distance with `n_neighbors` selected from `1, 3, 5, 7` and `weights` selected from `uniform` or `distance`. |

No class weighting, oversampling, or data augmentation is used in Baseline 1.

For every duration, validation Macro-F1 is the primary selection criterion,
followed by validation Top-1 and Top-3 accuracy as tie-breakers. The complete
candidate settings and validation scores are recorded in
`validation_tuning.csv`.

Run the Hindustani baseline:

```bash
./.venv/bin/python -m src.train_context_baseline \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/baseline_1/Hindustani \
  --durations 15 30 60 120 \
  --models logistic mlp knn \
  --seed 271
```

Run the same baseline independently for Carnatic:

```bash
./.venv/bin/python -m src.train_context_baseline \
  --input-dir data/processed/Carnatic_context_v2 \
  --output-dir results/final/baseline_1/Carnatic \
  --durations 15 30 60 120 \
  --models logistic mlp knn \
  --seed 271
```

Results are written to separate directories. Each contains:

- `baseline_summary.csv`: one row per model and duration;
- `validation_tuning.csv`: validation scores and selected settings;
- `metrics_by_split.csv`: train, validation, and test precision, recall, F1,
  Top-1, and Top-3 scores;
- `per_raga_recall.csv`: test recall for each rāga;
- `confusion_matrices.csv`: test confusion counts;
- one confusion-matrix PNG per model;
- `run_config.json`: the protocol used for the run.

`baseline_summary.csv` also reports `test_inference_time_sec` and
`test_inference_ms_per_excerpt` for every model and duration. These measure
prediction on already-loaded test features; preprocessing and training are not
included. Hardware and software details are recorded in `run_config.json`.
For one compact table covering both corpora, see
`results/final/baseline_1_metrics_by_split.csv`.

## Baseline 1 results

Cells show
`Macro-F1 / Top-1 accuracy / Top-3 accuracy` on held-out test recordings.

### Hindustani

| Context | Logistic regression | MLP | kNN |
|---|---|---|---|
| 15 s | 0.226 / 0.250 / 0.533 | 0.197 / 0.217 / 0.483 | 0.151 / 0.167 / 0.317 |
| 30 s | 0.392 / 0.433 / 0.700 | 0.368 / 0.400 / 0.683 | 0.104 / 0.133 / 0.333 |
| 60 s | 0.522 / 0.550 / 0.750 | 0.453 / 0.483 / 0.733 | 0.227 / 0.283 / 0.583 |
| 120 s | 0.556 / 0.583 / 0.817 | 0.539 / 0.583 / 0.767 | 0.355 / 0.383 / 0.600 |

Performance improves with more context, and logistic regression is the
strongest of these three controls on this representation. These are initial
controlled results, not a claim about the best possible model.

One Hindustani Jōg recording could not be decoded because its MP3 file was
corrupt. It was excluded entirely, leaving 299 usable recordings and a final
179/60/60 train/validation/test split. Two other recordings were valid but
shorter than 120 seconds: Madhukauns in validation (115.1 seconds) and Śrī in
training (97.5 seconds). They remain in the 15-, 30-, and 60-second conditions
but are omitted from the 120-second condition, which therefore has 178 train,
59 validation, and 60 test recordings.

### Carnatic

| Context | Logistic regression | MLP | kNN |
|---|---|---|---|
| 15 s | 0.266 / 0.304 / 0.532 | 0.202 / 0.253 / 0.544 | 0.180 / 0.203 / 0.354 |
| 30 s | 0.272 / 0.313 / 0.588 | 0.259 / 0.313 / 0.538 | 0.151 / 0.163 / 0.200 |
| 60 s | 0.443 / 0.475 / 0.700 | 0.288 / 0.325 / 0.638 | 0.248 / 0.288 / 0.450 |
| 120 s | 0.540 / 0.563 / 0.750 | 0.529 / 0.550 / 0.713 | 0.370 / 0.413 / 0.613 |

Two otherwise duration-eligible Carnatic 15-second excerpts had no valid
voiced-pitch frames in the official pitch track: Pūrvīkaḷyāṇi in the test split
and Śaṅkarābharaṇaṁ in the training split. This does not mean that the audio was
missing or silent; it means that the pitch tracker did not identify a reliable
fundamental frequency in those windows. A `pitch12` histogram cannot be formed
without pitch values, so these rows were excluded only from the pitch12 model.
Raw-audio representations can still use the excerpts. The condition therefore
has 319 training and 79 test excerpts; the exact handling is recorded in
`results/final/baseline_1/Carnatic/run_config.json`.

The compact result organization is:

- `results/final/baseline_1/Hindustani/`: current controlled Hindustani
  baseline;
- `results/final/baseline_1/Carnatic/`: current controlled Carnatic baseline;
- `results/final/baseline_1_1/`: four-window pitch12 baseline for both corpora;
- `results/preliminary/`: older exploratory baseline outputs, retained for
  context but not part of Baseline 1.

## Baseline 1.1: four-window pitch12 control

Baseline 1.1 tests whether Baseline 1 improves when each recording contributes
up to four fixed, non-overlapping windows instead of one anchor window. The
feature remains the same 12-bin tonic-relative pitch histogram, and the same
logistic regression, MLP, and kNN models are used. Hyperparameters are selected
on recording-level validation Macro-F1. Window probabilities are averaged per
recording for the primary metrics; window-level metrics are saved separately.

Prepare the four-window pitch12 tables:

```bash
./.venv/bin/python -m src.prepare_baseline_1_1 \
  --corpus Hindustani \
  --seed 271

./.venv/bin/python -m src.prepare_baseline_1_1 \
  --corpus Carnatic \
  --seed 271
```

Run the models:

```bash
./.venv/bin/python -m src.train_baseline_1_1 \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_baseline_1_1 \
  --output-dir results/final/baseline_1_1/Hindustani \
  --baseline-name baseline_1_1 \
  --seed 271

./.venv/bin/python -m src.train_baseline_1_1 \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_baseline_1_1 \
  --output-dir results/final/baseline_1_1/Carnatic \
  --baseline-name baseline_1_1 \
  --seed 271
```

The result directories contain readable split metrics, tuning results,
per-rāga recall, confusion matrices, and runtime measurements. Baseline 1.1
does not increase the number of independent recordings; it increases the
number of within-recording training examples while preserving the split.
The final fitted scikit-learn models are also saved locally as ignored
checkpoints under `checkpoints/baseline_1_1/{Hindustani,Carnatic}/`.
The other training scripts use the same ignored `checkpoints/` directory with
one checkpoint per model and duration.

### Baseline 1.1 results

Cells show recording-level test `Macro-F1 / Top-1 / Top-3`.

| Corpus | Context | Logistic | MLP | kNN |
|---|---:|---:|---:|---:|
| Hindustani | 15 s | 0.343 / 0.350 / 0.583 | 0.235 / 0.283 / 0.517 | 0.181 / 0.217 / 0.417 |
| Hindustani | 30 s | 0.341 / 0.400 / 0.767 | 0.386 / 0.433 / 0.700 | 0.268 / 0.317 / 0.583 |
| Hindustani | 60 s | 0.538 / 0.567 / 0.800 | 0.510 / 0.567 / 0.767 | 0.408 / 0.467 / 0.733 |
| Hindustani | 120 s | 0.701 / 0.733 / 0.900 | 0.632 / 0.650 / 0.883 | 0.616 / 0.633 / 0.867 |
| Carnatic | 15 s | 0.404 / 0.450 / 0.750 | 0.421 / 0.450 / 0.750 | 0.371 / 0.400 / 0.638 |
| Carnatic | 30 s | 0.529 / 0.550 / 0.813 | 0.510 / 0.525 / 0.750 | 0.435 / 0.475 / 0.738 |
| Carnatic | 60 s | 0.597 / 0.613 / 0.825 | 0.590 / 0.613 / 0.825 | 0.513 / 0.538 / 0.813 |
| Carnatic | 120 s | 0.633 / 0.663 / 0.788 | 0.600 / 0.625 / 0.788 | 0.565 / 0.575 / 0.763 |

The combined train/validation/test table is
`results/final/baseline_1_1_metrics_by_split.csv`.

## Baseline 2: temporal CNN

Baseline 2 uses frame-level, tonic-relative 120-bin chromagrams from raw audio.
Each excerpt is represented as a sequence at 10 frames per second, standardized
using training recordings only. The input to the CNN is `[batch, 120, time]`.

### Architecture and training

This is a small two-layer **1D temporal CNN**:

| Stage | Operation |
|---|---|
| Input | `[batch, 120, T]` |
| 1 | `Conv1d(120, 32, kernel_size=7, padding=3)` → BatchNorm1d → ReLU |
| 2 | `MaxPool1d(kernel_size=4)` |
| 3 | `Conv1d(32, 64, kernel_size=7, padding=3)` → BatchNorm1d → ReLU |
| 4 | `MaxPool1d(kernel_size=4)` |
| 5 | `AdaptiveAvgPool1d(1)` → Dropout `p=0.25` |
| 6 | `Linear(64, number_of_ragas)` producing class logits |

Training uses `CrossEntropyLoss`, Adam, batch size 16, a maximum of 25 epochs,
and early stopping after 5 epochs without validation Macro-F1 improvement.
Validation tuning searches four learning-rate/weight-decay pairs:
`(1e-3, 1e-4)`, `(1e-3, 1e-3)`, `(3e-4, 1e-4)`, and `(3e-4, 1e-3)`.

The selected model is refit on train plus validation before the final test
evaluation. The selected epoch and candidate settings are recorded in
`validation_tuning.csv`; metrics and inference runtime are in
`baseline_summary.csv`.

Run the Hindustani CNN:

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/baseline_2/Hindustani \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

Run the same CNN independently for Carnatic:

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_context_v2 \
  --output-dir results/final/baseline_2/Carnatic \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

The compact outputs are stored under
`results/final/baseline_2/{Hindustani,Carnatic}/`. Local CNN checkpoints are
saved under `checkpoints/` for reuse and are ignored by Git. The result
directories contain the summary metrics, validation tuning table, split
metrics, per-rāga recall, confusion matrix counts and figure, and
`run_config.json`.
`--device auto` uses MPS when available and otherwise CPU; the selected device
and hardware are recorded in `run_config.json`. The summary reports test
inference time in seconds and milliseconds per excerpt, excluding preprocessing
and training. For one compact table covering both corpora, see
`results/final/baseline_2_metrics_by_split.csv`.

### Initial Baseline 2 results

Cells show `Macro-F1 / Top-1 accuracy / Top-3 accuracy` on held-out test
recordings.

| Corpus | Context | CNN |
|---|---:|---|
| Hindustani | 15 s | 0.160 / 0.200 / 0.300 |
| Hindustani | 30 s | 0.135 / 0.183 / 0.267 |
| Hindustani | 60 s | 0.158 / 0.183 / 0.317 |
| Hindustani | 120 s | 0.134 / 0.183 / 0.300 |
| Carnatic | 15 s | 0.016 / 0.025 / 0.088 |
| Carnatic | 30 s | 0.008 / 0.013 / 0.075 |
| Carnatic | 60 s | 0.013 / 0.025 / 0.063 |
| Carnatic | 120 s | 0.018 / 0.038 / 0.075 |

These are the first CNN results, not a claim that this architecture is
optimized. In this initial comparison, the temporal raw-audio chroma CNN is
weaker than the simple `pitch12` control, especially for Carnatic.

The train/validation/test split metrics are in
`results/final/baseline_2_metrics_by_split.csv`.

## Baseline 2.1: 5-fps temporal CNN

Baseline 2.1 repeats Baseline 2 with the same 120-bin chromagrams, CNN,
recording-level splits, tuning grid, and seed. The only change is temporal
pooling from 10 frames per second to 5 frames per second.

Run the Hindustani condition:

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/baseline_2_1/Hindustani \
  --baseline-name baseline_2_1 \
  --frames-per-second 5 \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

Run the Carnatic condition:

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_context_v2 \
  --output-dir results/final/baseline_2_1/Carnatic \
  --baseline-name baseline_2_1 \
  --frames-per-second 5 \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

### Baseline 2.1 results

| Corpus | Context | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|
| Hindustani | 15 s | 0.148 | 0.183 | 0.317 |
| Hindustani | 30 s | 0.131 | 0.167 | 0.283 |
| Hindustani | 60 s | 0.182 | 0.217 | 0.333 |
| Hindustani | 120 s | 0.201 | 0.233 | 0.367 |
| Carnatic | 15 s | 0.020 | 0.025 | 0.113 |
| Carnatic | 30 s | 0.028 | 0.037 | 0.075 |
| Carnatic | 60 s | 0.012 | 0.025 | 0.075 |
| Carnatic | 120 s | 0.032 | 0.037 | 0.100 |

The consolidated train/validation/test table is
`results/final/baseline_2_1_metrics_by_split.csv`.

## Baseline 2.2: optional 2D chroma CNN

Baseline 2.2 uses the same 5-fps input and tuning protocol as Baseline 2.1,
but applies convolutions across both time and the 120-bin pitch axis. It uses
circular pitch padding and temporal-only pooling.

Run either corpus with:

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/baseline_2_2/Hindustani \
  --baseline-name baseline_2_2 \
  --architecture 2d \
  --frames-per-second 5 \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

Use the analogous Carnatic paths to run the Carnatic condition. The completed
outputs are under `results/final/baseline_2_2/{Hindustani,Carnatic}/`.

For a staged run, execute 15/30 first and then execute 60/120 with
`--append-results`; the latter preserves the earlier duration rows.

```bash
# First run
./.venv/bin/python -m src.train_context_cnn \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_context_v2 \
  --output-dir results/final/baseline_2_2/Carnatic \
  --baseline-name baseline_2_2 \
  --architecture 2d \
  --frames-per-second 5 \
  --durations 15 30 \
  --device auto \
  --seed 271

# Resume with the longer conditions
./.venv/bin/python -m src.train_context_cnn \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_context_v2 \
  --output-dir results/final/baseline_2_2/Carnatic \
  --baseline-name baseline_2_2 \
  --architecture 2d \
  --frames-per-second 5 \
  --durations 60 120 \
  --append-results \
  --device auto \
  --seed 271
```

### Baseline 2.2 results

| Corpus | Context | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|
| Hindustani | 15 s | 0.293 | 0.333 | 0.533 |
| Hindustani | 30 s | 0.438 | 0.450 | 0.533 |
| Hindustani | 60 s | 0.409 | 0.433 | 0.567 |
| Hindustani | 120 s | 0.295 | 0.333 | 0.600 |
| Carnatic | 15 s | 0.092 | 0.125 | 0.225 |
| Carnatic | 30 s | 0.130 | 0.150 | 0.287 |
| Carnatic | 60 s | 0.161 | 0.175 | 0.375 |
| Carnatic | 120 s | 0.190 | 0.225 | 0.450 |

The consolidated train/validation/test table is
`results/final/baseline_2_2_metrics_by_split.csv`.

## CNN regularization: dropout 0.4, patience 1

This Hindustani-only regularization experiment keeps Baseline 2.2 unchanged
except for dropout `0.4` and early-stopping patience `1`.

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/dropout_04_patience_1/Hindustani \
  --baseline-name dropout_04_patience_1 \
  --architecture 2d \
  --frames-per-second 5 \
  --dropout 0.4 \
  --patience 1 \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

| Context | Macro-F1 | Top-1 | Top-3 |
|---:|---:|---:|---:|
| 15 s | 0.020 | 0.033 | 0.133 |
| 30 s | 0.025 | 0.033 | 0.100 |
| 60 s | 0.012 | 0.033 | 0.117 |
| 120 s | 0.010 | 0.033 | 0.150 |

Results are under `results/final/dropout_04_patience_1/Hindustani/`.

## CNN regularization: dropout 0.4, patience 3

This repeats the previous regularization check with patience increased to `3`. All data, model,
seed, and tuning settings are otherwise unchanged.

```bash
./.venv/bin/python -m src.train_context_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_context_v2 \
  --output-dir results/final/dropout_04_patience_3/Hindustani \
  --baseline-name dropout_04_patience_3 \
  --architecture 2d \
  --frames-per-second 5 \
  --dropout 0.4 \
  --patience 3 \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

| Context | Macro-F1 | Top-1 | Top-3 |
|---:|---:|---:|---:|
| 15 s | 0.148 | 0.200 | 0.417 |
| 30 s | 0.025 | 0.033 | 0.100 |
| 60 s | 0.226 | 0.233 | 0.483 |
| 120 s | 0.010 | 0.033 | 0.150 |

Results are under `results/final/dropout_04_patience_3/Hindustani/`.

These are regularization checks, not replacements for the original Baseline
2.2. The complete train/validation/test tables and selected settings are in
each result directory.

## Multi-window CNN

The multi-window CNN uses the same 120-bin tonic-relative chromagram representation,
but creates non-overlapping windows throughout every recording instead of one
anchor window. Each window is a separate training example with its source
recording's rāga label. Recording splits are created first, so windows from one
recording never cross train, validation, or test boundaries.

Training samples are recording-balanced: up to four windows are sampled per
recording per epoch. For the primary evaluation, all available windows are
used and their predicted probabilities are averaged within each recording.
The primary metrics are therefore recording-level; segment-level metrics are
also saved separately.

The model is the same small 2D CNN used in Baseline 2.2. It uses dropout
`0.25`, Adam with cross-entropy loss, batch size `32`, a maximum of `10`
epochs, early-stopping patience `5`, and validation selection over two
learning-rate / weight-decay settings. The seed is `271`.

The original multi-window protocol selects the configuration and epoch using
validation recordings, refits on train plus validation, and then evaluates
the test set once. The saved primary checkpoint is still the state with the
highest validation recording-level Macro-F1, with Top-1 and Top-3 as
tie-breakers, so it can be reused for encoder extraction. Test scores are not
used to select the checkpoint.

Prepare the multi-segment caches:

```bash
./.venv/bin/python -m src.prepare_multi_segment \
  --corpus Hindustani \
  --seed 271 \
  --full

./.venv/bin/python -m src.prepare_multi_segment \
  --corpus Carnatic \
  --seed 271 \
  --full
```

Run the multi-window CNN:

```bash
./.venv/bin/python -m src.train_multi_segment_cnn \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --output-dir results/final/multi_segment_cnn/Hindustani \
  --baseline-name multi_segment_cnn \
  --checkpoint-dir checkpoints/multi_segment_cnn/Hindustani \
  --evaluation-protocol refit_train_validation \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271

./.venv/bin/python -m src.train_multi_segment_cnn \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_multi_segment_v1 \
  --output-dir results/final/multi_segment_cnn/Carnatic \
  --baseline-name multi_segment_cnn \
  --durations 15 30 60 120 \
  --device auto \
  --seed 271
```

Each result directory contains `baseline_summary.csv`,
`metrics_by_split.csv`, `segment_metrics_by_split.csv`,
`validation_tuning.csv`, `training_history.csv`, `per_raga_recall.csv`,
`confusion_matrices.csv`, `confusion_matrix_cnn.png`,
`test_predictions.csv`, `test_recording_predictions.csv`, and
`run_config.json`. The summary reports test inference runtime on the selected
hardware. Checkpoints are local ignored `.pt` files under `checkpoints/` and
contain the model, optimizer state, selected epoch, validation score, class
mapping, model/feature configuration, normalization statistics, and split path.

### Hindustani multi-window CNN results

| Context | Test Macro-F1 | Test Top-1 | Test Top-3 |
|---|---:|---:|---:|
| 15 s | 0.517 | 0.550 | 0.817 |
| 30 s | 0.628 | 0.633 | 0.817 |
| 60 s | 0.569 | 0.617 | 0.817 |
| 120 s | 0.617 | 0.650 | 0.833 |

The complete train/validation/test metrics and inference timings are in
`results/final/multi_segment_cnn/Hindustani/`.

### Carnatic multi-window CNN results

| Context | Test Macro-F1 | Test Top-1 | Test Top-3 |
|---|---:|---:|---:|
| 15 s | 0.079 | 0.150 | 0.288 |
| 30 s | 0.426 | 0.463 | 0.650 |
| 60 s | 0.311 | 0.363 | 0.588 |
| 120 s | 0.362 | 0.425 | 0.650 |

The complete train/validation/test metrics and inference timings are in
`results/final/multi_segment_cnn/Carnatic/`.

## Temporal-model experiments

These experiments use Hindustani multi-window CNN `model_state_dict` checkpoints
as frozen CNN encoders. The temporal head receives the encoder feature map
after pitch-only pooling from 120 to 12 bins and projection from 384 to 64
features per timestep. The LSTM and TCN use the same windows, recording split,
seed, optimizer candidates, validation selection, and recording-level
aggregation. No new audio features are extracted.

### Hindustani test results

These are recording-level test results. Each entry is
`Macro-F1 / Top-1 / Top-3`:

| Duration | Multi-window CNN | CNN-LSTM | CNN-TCN |
|---|---:|---:|---:|
| 15 s | **0.517 / 0.550 / 0.817** | 0.061 / 0.083 / 0.350 | 0.162 / 0.183 / 0.467 |
| 30 s | **0.628 / 0.633 / 0.817** | 0.116 / 0.150 / 0.333 | 0.249 / 0.267 / 0.500 |
| 60 s | **0.569 / 0.617 / 0.817** | 0.306 / 0.350 / 0.500 | 0.255 / 0.300 / 0.533 |
| 120 s | **0.617 / 0.650 / 0.833** | 0.127 / 0.183 / 0.533 | 0.277 / 0.283 / 0.517 |

The multi-window CNN values follow its reported refit evaluation protocol. The
temporal heads use the best-validation multi-window CNN checkpoint as a frozen
encoder. The complete split metrics, predictions, checkpoints, and inference
timings are stored under `results/final/cnn_lstm/Hindustani/` and
`results/final/cnn_tcn/Hindustani/`. The combined comparison table is
`results/final/temporal_comparison_Hindustani.csv`.

The 60-second attention-pooling pilot achieved `0.216 / 0.250 / 0.517`
(Macro-F1 / Top-1 / Top-3) at the recording level. Its training and validation
Macro-F1 values were `0.828` and `0.393`, respectively. The attention model has
49,501 total parameters and 11,935 trainable parameters. This is currently a
pilot result; the other durations have not yet been run for attention pooling.

Run the 60-second pilots:

```bash
./.venv/bin/python -m src.train_temporal_heads \
  --model lstm \
  --durations 60 \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --encoder-checkpoint-dir checkpoints/multi_segment_cnn/Hindustani \
  --output-dir results/final/cnn_lstm/Hindustani \
  --checkpoint-dir checkpoints/cnn_lstm/Hindustani \
  --device auto \
  --seed 271

./.venv/bin/python -m src.train_temporal_heads \
  --model tcn \
  --durations 60 \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --encoder-checkpoint-dir checkpoints/multi_segment_cnn/Hindustani \
  --output-dir results/final/cnn_tcn/Hindustani \
  --checkpoint-dir checkpoints/cnn_tcn/Hindustani \
  --device auto \
  --seed 271

./.venv/bin/python -m src.train_temporal_heads \
  --model attention \
  --durations 60 \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --encoder-checkpoint-dir checkpoints/multi_segment_cnn/Hindustani \
  --output-dir results/final/cnn_attention/Hindustani \
  --checkpoint-dir checkpoints/cnn_attention/Hindustani \
  --device auto \
  --seed 271
```

Run shape and frozen-gradient checks with:

```bash
./.venv/bin/python -m src.train_temporal_heads --self-test
```

Export attention weights from the saved 60-second pilot for inspection:

```bash
./.venv/bin/python -m src.export_attention_weights \
  --duration 60 \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --encoder-checkpoint-dir checkpoints/multi_segment_cnn/Hindustani \
  --checkpoint checkpoints/cnn_attention/Hindustani/duration_60s.pt \
  --output-dir results/final/cnn_attention/Hindustani \
  --device auto \
  --seed 271
```

This writes the full attention arrays to `test_attention_weights.npz` and
the five highest-weighted times for each test window to `attention_top_times.csv`.

Run the direct-LSTM control:

```bash
./.venv/bin/python -m src.train_direct_lstm \
  --corpus Hindustani \
  --durations 60 \
  --segments-per-recording-per-epoch 4 \
  --input-dir data/processed/Hindustani_multi_segment_v1 \
  --output-dir results/final/direct_lstm/Hindustani \
  --checkpoint-dir checkpoints/direct_lstm/Hindustani \
  --device auto \
  --seed 271
```

The direct-LSTM outputs include the split metrics, predictions,
training history, confusion matrix, checkpoint, and runtime under
`results/final/direct_lstm/Hindustani/`.

Each temporal result directory stores split metrics, segment and recording
predictions, training history, validation tuning, confusion matrices,
per-rāga recall, parameter counts, inference runtime, and run configuration.

## N-gram experiments

This experiment represents each excerpt as contiguous tonic-relative pitch-event
3-grams. The vocabulary and TF-IDF statistics are learned from training
windows only. A logistic-regression model selects `C` on validation recordings,
then refits on train plus validation. Window probabilities are averaged at the
recording level.

Prepare and run it for both corpora:

```bash
./.venv/bin/python -m src.prepare_ngram_features \
  --corpus Hindustani \
  --seed 271 \
  --max-windows 4 \
  --output-dir data/processed/Hindustani_ngram_v1

./.venv/bin/python -m src.prepare_ngram_features \
  --corpus Carnatic \
  --seed 271 \
  --max-windows 4 \
  --output-dir data/processed/Carnatic_ngram_v1

./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_ngram_v1 \
  --output-dir results/final/ngram_v1/Hindustani \
  --baseline-name ngram_v1 \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --seed 271

./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_ngram_v1 \
  --output-dir results/final/ngram_v1/Carnatic \
  --baseline-name ngram_v1 \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --seed 271
```

The fitted n-gram models are saved locally under
`checkpoints/ngram_v1/{Hindustani,Carnatic}/` and are ignored by Git.

### N-gram results: recording-aggregated run

| Corpus | Context | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|
| Hindustani | 15 s | 0.296 | 0.333 | 0.567 |
| Hindustani | 30 s | 0.461 | 0.517 | 0.800 |
| Hindustani | 60 s | 0.585 | 0.617 | 0.883 |
| Hindustani | 120 s | 0.585 | 0.617 | 0.850 |
| Carnatic | 15 s | 0.458 | 0.500 | 0.763 |
| Carnatic | 30 s | 0.582 | 0.613 | 0.800 |
| Carnatic | 60 s | 0.656 | 0.700 | 0.850 |
| Carnatic | 120 s | 0.443 | 0.500 | 0.725 |

The combined train/validation/test table is
`results/final/ngram_v1_metrics_by_split.csv`.

### N-gram results: excerpt-level selection

The corrected run keeps the recording-level split but selects `C` using
individual-window validation Macro-F1. Its primary test metrics are also
individual-window metrics; recording-aggregated metrics remain available as a
secondary analysis.

Run the corrected protocol with:

```bash
./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_ngram_v1 \
  --output-dir results/final/ngram_v1_excerpt/Hindustani \
  --baseline-name ngram_v1_excerpt \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --selection-unit segment \
  --seed 271

./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_ngram_v1 \
  --output-dir results/final/ngram_v1_excerpt/Carnatic \
  --baseline-name ngram_v1_excerpt \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --selection-unit segment \
  --seed 271
```

| Corpus | Context | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|
| Hindustani | 15 s | 0.228 | 0.247 | 0.489 |
| Hindustani | 30 s | 0.344 | 0.368 | 0.623 |
| Hindustani | 60 s | 0.486 | 0.513 | 0.757 |
| Hindustani | 120 s | 0.510 | 0.543 | 0.814 |
| Carnatic | 15 s | 0.353 | 0.371 | 0.632 |
| Carnatic | 30 s | 0.489 | 0.506 | 0.694 |
| Carnatic | 60 s | 0.551 | 0.570 | 0.773 |
| Carnatic | 120 s | 0.422 | 0.485 | 0.719 |

The corrected combined table is
`results/final/ngram_v1_excerpt_metrics_by_split.csv`.

### N-gram rare-feature filtering (`min_df=2`)

This follow-up keeps the corrected excerpt-level protocol but removes
3-grams that occur in only one training window. The vocabulary is still fit on
training windows only.

```bash
./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_ngram_v1 \
  --output-dir results/final/ngram_v2_min_df2/Hindustani \
  --baseline-name ngram_v2_min_df2 \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --min-df 2 \
  --selection-unit segment \
  --seed 271

./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Carnatic \
  --input-dir data/processed/Carnatic_ngram_v1 \
  --output-dir results/final/ngram_v2_min_df2/Carnatic \
  --baseline-name ngram_v2_min_df2 \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --min-df 2 \
  --selection-unit segment \
  --seed 271
```

Each run also writes `test_window_predictions.csv`, containing recording and
window IDs, true and predicted labels, Top-3 labels, confidence scores, and
their probabilities.

The `min_df=2` primary excerpt-level results are:

| Corpus | Context | Macro-F1 | Top-1 | Top-3 | Vocabulary |
|---|---:|---:|---:|---:|---:|
| Hindustani | 15 s | 0.231 | 0.251 | 0.481 | 12,744 |
| Hindustani | 30 s | 0.355 | 0.381 | 0.632 | 20,917 |
| Hindustani | 60 s | 0.490 | 0.518 | 0.770 | 32,427 |
| Hindustani | 120 s | 0.520 | 0.553 | 0.809 | 43,831 |
| Carnatic | 15 s | 0.353 | 0.371 | 0.635 | 28,527 |
| Carnatic | 30 s | 0.485 | 0.500 | 0.700 | 47,706 |
| Carnatic | 60 s | 0.548 | 0.570 | 0.776 | 69,118 |
| Carnatic | 120 s | 0.443 | 0.505 | 0.735 | 84,488 |

The combined table is `results/final/ngram_v2_min_df2_metrics_by_split.csv`.

### Latest n-gram comparison runs

These two runs keep the recording-level split and use window-level validation
selection. The 3-gram regularization experiment tests `C=0.001, 0.1, 10`; the
bigram experiment uses fixed `C=10`.

```bash
./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_ngram_v1 \
  --output-dir results/final/ngram_v3_stronger_reg/Hindustani \
  --baseline-name ngram_v3_stronger_reg \
  --durations 15 30 60 120 \
  --ngram-size 3 \
  --min-df 2 \
  --candidate-c 0.001 0.1 10 \
  --selection-unit segment \
  --seed 271

./.venv/bin/python -m src.train_ngram_baseline \
  --corpus Hindustani \
  --input-dir data/processed/Hindustani_ngram_v1 \
  --output-dir results/final/ngram_v4_bigrams/Hindustani \
  --baseline-name ngram_v4_bigrams \
  --durations 15 30 60 120 \
  --ngram-size 2 \
  --min-df 2 \
  --candidate-c 10 \
  --selection-unit segment \
  --seed 271
```

Use the analogous `Carnatic` corpus and paths for the replication runs. The
result directories contain split metrics, tuning tables, confusion matrices,
per-window predictions, and local ignored checkpoints.

## Error analysis and robustness

The main qualitative error analysis uses the saved multi-window CNN predictions.
It produces per-rāga metrics, top confusion pairs, incorrect examples with
recording/window IDs and Top-3 predictions, model-comparison metrics, and
representative error chromagrams. It does not retrain a model.

```bash
./.venv/bin/python -m src.error_analysis --corpus Hindustani
./.venv/bin/python -m src.error_analysis --corpus Carnatic
```

Outputs are written under `results/final/error_analysis/{corpus}/`. The
Hindustani multi-window run has individual prediction files and therefore
supports example-level error analysis. The current Carnatic multi-window
directory contains aggregate metrics but no individual prediction file, so the
Carnatic command records that limitation rather than inventing examples.

The fast robustness test uses the saved Hindustani multi-window CNN checkpoint.
It evaluates the same four windows from ten held-out test recordings before and
after adding 10 dB Gaussian noise to the raw audio in memory. The noisy audio
is not saved and the model is not retrained.

```bash
./.venv/bin/python -m src.robustness_test
```

Outputs are written under `results/final/robustness/`. The run configuration
records the checkpoint, state source, duration, SNR, recording limit, window
limit, and seed.

### Error-analysis findings

The multi-window CNN's Hindustani recording-level test results were:

| Context | Top-1 | Top-3 |
|---|---:|---:|
| 15 s | 0.550 | 0.817 |
| 30 s | 0.633 | 0.817 |
| 60 s | 0.617 | 0.817 |
| 120 s | 0.650 | 0.833 |

Across all durations, the correct rāga appeared in the Top-3 predictions for
82.1% of test recordings. Among incorrect Top-1 predictions, the correct rāga
was still present in the Top-3 for 53.8% of cases. Frequent short-context
confusions included Bhūp → Mārūbihāg, Hamsadhvāni → Mārūbihāg, and
Bilāsakhānī tōḍī → Tōḍī.

At 60 seconds, the multi-window CNN achieved `0.569 / 0.617 / 0.817`
(Macro-F1 / Top-1 / Top-3). The CNN-attention, CNN-LSTM, CNN-TCN, and direct
LSTM experiments achieved Macro-F1 values of `0.216`, `0.306`, `0.255`, and
`0.212`, respectively. The filtered n-gram experiment achieved `0.612` at
60 seconds. At 120 seconds, the multi-window CNN achieved `0.617`, while the
four-window logistic-regression control achieved `0.701`.

### Robustness findings

The fast 10 dB noise test used ten held-out Hindustani recordings and 40 total
windows at 60 seconds:

| Condition | Macro-F1 | Top-1 |
|---|---:|---:|
| Clean | 0.500 | 0.600 |
| 10 dB noise | 0.158 | 0.300 |

The noisy condition reduced Macro-F1 by `0.342` and Top-1 accuracy by `0.300`.
This is an exploratory robustness result based on a fixed ten-recording sample,
not a full-test-set claim.
