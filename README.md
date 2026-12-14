# Raag Guesser: Short-Context Raga Recognition

This project investigates how reliably a raga can be identified from
short audio excerpts taken from arbitrary points in full-length performances.

## Research Question

How does raga-recognition performance change as the available audio
context is reduced?

## Dataset

CompMusic Hindustani and Carnatic Raga Recognition Datasets.

## Current baselines

The first baseline uses the official pitch and fine-tuned tonic sidecars. It
creates one deterministic anchor per complete recording and derives nested
5-, 10-, 20-, 30-, and 60-second examples from that anchor:

```bash
./.venv/bin/python -m src.prepare_baseline --corpus Hindustani
./.venv/bin/python -m src.train_baseline --corpus Hindustani --duration 30 --model logistic
./.venv/bin/python -m src.evaluate --corpus Hindustani --duration 30 --model logistic
```

Supported control models are `logistic`, `mlp`, and `knn`. Generated arrays
are stored below `data/processed`, which is intentionally excluded from Git.

For validation-based selection, use the separate tuner. It searches candidate
settings on training data, selects by validation Macro-F1 across three seeds,
refits on train plus validation, and writes final test predictions separately:

```bash
./.venv/bin/python -m src.tune_baseline \
  --corpus Hindustani \
  --durations 5 10 20 30 60 \
  --model all \
  --seeds 271 272 273
```

Search tables, selected configurations, final test metrics, and confusion
matrices are written below `results/tuned_baseline/Hindustani/`. The test set
is not used to choose a configuration.

## Raw-audio feature cache

The raw-audio pipeline streams each complete recording in blocks and stores
per-recording log-mel, chroma, tonic-relative chroma, MFCC, spectral, energy,
and official pitch-sidecar features. It then writes compact mean/std summaries
for the selected excerpt durations. It is resumable: existing per-recording
`.npz` files are reused.

Run the primary Hindustani extraction overnight with:

```bash
./.venv/bin/python -m src.extract_audio_features \
  --corpus Hindustani \
  --durations 5 10 20 30 60 \
  > results/raw_audio_hindustani.log 2>&1
```

To include the optional 120-second condition, add `120` to `--durations`.
This is a longer-context comparison, not a substitute for a separate
full-recording experiment. The cache and its summaries are written under
`data/processed/raw_audio/Hindustani/`.
