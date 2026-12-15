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

## Dataset and split protocol

The independent unit is the complete recording. Recordings are assigned to
train, validation, and test before any excerpts are generated. No recording can
appear in more than one split.

| Corpus | Classes | Original recordings | Current usable recordings | Split |
|---|---:|---:|---:|---|
| Hindustani | 30 | 300 | 299 | 179 train / 60 validation / 60 test |
| Carnatic | 40 | 480 | 480 | 320 train / 80 validation / 80 test |

Each recording receives one deterministic maximum-context anchor. The 15-,
30-, 60-, and 120-second examples are nested excerpts from that same anchor.
The shorter conditions therefore do not use different starting points. A
recording that is shorter than a requested duration is omitted only from that
duration; it is not padded or duplicated.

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
- `per_raga_recall.csv`: test recall for each rāga;
- `confusion_matrices.csv`: test confusion counts;
- one confusion-matrix PNG per model;
- `run_config.json`: the protocol used for the run.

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
- `results/preliminary/`: older exploratory baseline outputs, retained for
  context but not part of Baseline 1.

## Baseline 2: temporal CNN

Baseline 2 uses the frame-level `chroma120` matrices computed from raw audio.
Each sequence is mean-pooled to 10 frames per second, transformed with
`log1p`, and standardized using per-bin statistics learned from training
recordings only. The model is a small two-layer 1D CNN. It uses the official
tonic for relative chroma normalization, but does not use the aggregated
`pitch12` feature table.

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
`results/final/baseline_2/{Hindustani,Carnatic}/`. The CNN checkpoints are not
saved. The result directories contain the summary metrics, validation tuning
table, per-rāga recall, confusion matrix counts and figure, and `run_config.json`.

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
