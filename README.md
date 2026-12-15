# Short-Context Rāga Recognition

This project studies how reliably a rāga can be identified from a short audio
excerpt taken from an arbitrary point in a full-length performance. The main
question is how recognition changes as the available context increases.

The Hindustani and Carnatic datasets are treated as separate classification
tasks. The current controlled experiment is Hindustani; Carnatic is prepared as
a later replication.

## Preliminary exploration

Before the controlled experiment, we inspected the repository and dataset,
checked the official pitch and tonic files, examined raw-audio availability,
tested several feature groups, and compared simple model choices. This also
revealed practical issues such as a corrupt audio file and the need to split
complete recordings before creating excerpts.

That work was exploratory rather than the main reported experiment. The older
scripts and intermediate outputs remain in the repository for context, but the
reproducible study below uses the versioned context-v2 pipeline.

## Dataset and split

The primary data are the CompMusic Hindustani Music Dataset. The original
collection contains 300 recordings across 30 rāgas. One recording could not be
decoded, so the current experiment uses 299 recordings.

The independent unit is the complete recording. Recordings are split before
excerpt generation and never cross splits:

| Split | Recordings |
|---|---:|
| Train | 179 |
| Validation | 60 |
| Test | 60 |

Each recording receives one deterministic maximum-context anchor. The 15-,
30-, 60-, and 120-second examples are nested excerpts from that same anchor.
Thus, the shorter conditions do not use different starting points. The two
recordings without 120 seconds of available audio are retained for the other
durations and omitted only from the 120-second condition.

## Preprocessing and feature extraction

The current extractor uses the raw audio together with the dataset's official
pitch and tonic sidecars. Audio is converted to mono and resampled to 22,050 Hz.
We use an STFT with `n_fft=2048` and `hop_length=512`; silence trimming,
source separation, and augmentation are not used.

The official fine-tuned tonic is used to express pitch relative to Sa. It is a
normalization reference, not a classifier feature. The extractor writes one
compact `.npz` cache per recording and a human-readable feature table. The
feature table contains these groups:

- `pitch12_*`: 12-bin tonic-relative pitch histogram;
- `pitch120_*`: 120-bin tonic-relative pitch distribution;
- `melodic_*`: 13 summary statistics from the relative pitch track;
- `chroma120_mean_*`: 120-bin tonic-relative raw-audio chroma summary;
- `acoustic_*`: 36 mean/std acoustic features, including MFCC, RMS, spectral,
  and zero-crossing features.

This is a feature bank for later experiments. The first baseline intentionally
uses only `pitch12_*`, so its input is exactly 12 features.

Run a two-recording smoke test first:

```bash
./.venv/bin/python -m src.prepare_context_v2 --corpus Hindustani
```

After the smoke test completes, run the full Hindustani extraction:

```bash
./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Hindustani --full
```

The main outputs are written to
`data/processed/Hindustani_context_v2/`:

- `feature_table.csv`: one row per recording-duration pair;
- `recordings/*.npz`: one frame-level cache per recording;
- `manifest.csv`: labels, split assignments, anchors, and duration eligibility;
- `metadata.json`, `preprocessing_config.json`, and
  `preprocessing_report.json`: reproducibility information and checks;
- `errors.csv` and `excluded_recordings.csv`: preserved data-quality records.

These generated data files are excluded from Git.

## Baseline 1: 12-bin pitch features

The first controlled baseline compares three basic models on the same 12
tonic-relative pitch features:

- multinomial logistic regression;
- a small MLP;
- k-nearest neighbors.

For each model and duration, the validation set selects the hyperparameters.
The selected configuration is then refit on train plus validation. The test set
is used once at the end and is not used for tuning. Standardization is fitted
inside each model pipeline using training data only during selection, and
training plus validation data for the final fit.

Run all three models and all four durations with:

```bash
./.venv/bin/python -m src.train_context_baseline
```

The compact results are written to
`results/context_baseline/Hindustani/`:

- `baseline_summary.csv`: one row per model and duration;
- `validation_tuning.csv`: validation scores and selected settings;
- `per_raga_recall.csv`: test recall for each rāga;
- `confusion_matrices.csv`: test confusion counts;
- `confusion_matrix_logistic.png`, `confusion_matrix_mlp.png`, and
  `confusion_matrix_knn.png`: readable confusion-matrix figures;
- `run_config.json`: the protocol used for the run.

### First controlled results

Cells show `Macro-F1 / Top-1 accuracy / Top-3 accuracy` on the held-out test
recordings.

| Context | Logistic regression | MLP | kNN |
|---|---|---|---|
| 15 s | 0.226 / 0.250 / 0.533 | 0.197 / 0.217 / 0.483 | 0.151 / 0.167 / 0.317 |
| 30 s | 0.392 / 0.433 / 0.700 | 0.368 / 0.400 / 0.683 | 0.104 / 0.133 / 0.333 |
| 60 s | 0.522 / 0.550 / 0.750 | 0.453 / 0.483 / 0.733 | 0.227 / 0.283 / 0.583 |
| 120 s | 0.556 / 0.583 / 0.817 | 0.539 / 0.583 / 0.767 | 0.355 / 0.383 / 0.600 |

These are initial controlled results, not a final claim about the best possible
model. Performance improves with more context, and logistic regression is the
strongest of these three controls on this representation. The 15- and
60-second selected MLP configurations reached the iteration limit; this is
recorded in `baseline_summary.csv`.

## Visual inspection

To generate example chromagram heatmaps from the cached features:

```bash
./.venv/bin/python -m src.plot_context_chromagrams
```

The plots are written under
`data/processed/Hindustani_context_v2/`, including representative samples and
a nested 15/30/60/120-second example.

## Carnatic replication

Carnatic is kept separate from Hindustani. First run its smoke test:

```bash
./.venv/bin/python -m src.prepare_context_v2 --corpus Carnatic
```

If the report is valid, run the full extraction with:

```bash
./.venv/bin/python -m src.prepare_context_v2 \
  --corpus Carnatic --full
```

Carnatic outputs are written separately under
`data/processed/Carnatic_context_v2/`. A Carnatic baseline should be run only
after this separate preprocessing step is checked.

## Environment

The project uses Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Datasets, raw audio, generated feature caches, virtual environments, model
checkpoints, and secrets should not be committed to Git. The compact baseline
CSV summaries and PNG figures under `results/context_baseline/` are the
human-readable results intended to accompany the experiment; logs and large
exploratory result grids should remain local.
