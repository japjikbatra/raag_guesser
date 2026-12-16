"""Run a small, reproducible robustness and domain-shift test.

The same trained multi-window CNN is evaluated on clean excerpts and on the
same raw-audio excerpts after controlled additive noise is applied.  The model
is never retrained and no corrupted audio files are written.  A second pass
can apply the Hindustani model to Carnatic excerpts as a domain-shift
diagnostic; because the output vocabularies differ, that pass reports
confidence and entropy rather than accuracy.

Run from the repository root::

    ./.venv/bin/python -m src.robustness_test

The default is the Hindustani 60-second checkpoint, four windows per selected
recording, ten test recordings, and 10 dB additive noise.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from .prepare_context_v2 import (
    HOP_LENGTH,
    SAMPLE_RATE,
    audio_features,
    decode_audio,
    read_csv,
    read_tonic,
)
from .train_context_cnn import SmallChromaCNN2D


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "multi_segment_cnn" / "Hindustani" / "duration_60s.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "final" / "robustness"
FPS = 5
N_FFT = 2_048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-corpus", choices=("Hindustani", "Carnatic"), default="Hindustani")
    parser.add_argument("--target-corpus", choices=("Hindustani", "Carnatic"), default="Carnatic")
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--max-recordings", type=int, default=10)
    parser.add_argument("--windows-per-recording", type=int, default=4)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--state-source",
        choices=("reported", "best_validation"),
        default="reported",
        help="Use the state used for the reported test table or the best-validation state.",
    )
    return parser.parse_args()


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_recording_metadata(corpus: str) -> dict[str, dict[str, str]]:
    path = PROJECT_ROOT / "data" / "processed" / f"{corpus}_context_v2" / "manifest.csv"
    rows = read_csv(path)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        result.setdefault(row["recording_id"], row)
    return result


def load_segments(corpus: str, duration: int) -> pd.DataFrame:
    path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / f"{corpus}_multi_segment_v1"
        / "segments_manifest.csv"
    )
    table = pd.read_csv(path)
    return table[
        table["split"].eq("test") & table["duration_sec"].eq(duration)
    ].sort_values(["recording_id", "segment_index"])


def choose_recordings(table: pd.DataFrame, max_recordings: int, seed: int) -> list[str]:
    recording_ids = np.asarray(sorted(table["recording_id"].unique()), dtype=object)
    if len(recording_ids) <= max_recordings:
        return recording_ids.tolist()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(recording_ids, size=max_recordings, replace=False)
    return sorted(str(value) for value in chosen)


def pool_to_fps(chroma: np.ndarray, duration_sec: int) -> np.ndarray:
    """Average frame-rate chroma into the 5-fps representation used by the CNN."""

    frame_count = max(1, int(duration_sec * FPS))
    frame_times = np.arange(chroma.shape[1], dtype=np.float64) * HOP_LENGTH / SAMPLE_RATE
    buckets = np.floor(frame_times * FPS).astype(np.int64)
    rows: list[np.ndarray] = []
    for bucket in range(frame_count):
        values = chroma[:, buckets == bucket]
        if values.shape[1]:
            rows.append(values.mean(axis=1))
        elif rows:
            rows.append(rows[-1].copy())
        else:
            rows.append(np.zeros(chroma.shape[0], dtype=np.float32))
    return np.stack(rows).astype(np.float32)


def noisy_chroma(
    audio_path: Path,
    tonic_hz: float,
    start_sec: float,
    duration_sec: int,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    audio = decode_audio(audio_path, start_sec, float(duration_sec))
    signal_rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=audio.shape).astype(np.float32)
    features = audio_features(audio + noise, tonic_hz)
    return pool_to_fps(features["chroma120"], duration_sec)


def clean_chroma(
    cache_path: Path,
    start_sec: float,
    duration_sec: int,
) -> np.ndarray:
    with np.load(cache_path, allow_pickle=False) as cache:
        full = cache["chroma120_5fps"]
    start = int(round(start_sec * FPS))
    count = int(duration_sec * FPS)
    excerpt = full[start : start + count]
    if excerpt.shape[0] == count:
        return excerpt.astype(np.float32)
    if excerpt.shape[0] == 0:
        return np.zeros((count, full.shape[1]), dtype=np.float32)
    return np.pad(excerpt, ((0, count - excerpt.shape[0]), (0, 0)), mode="edge").astype(np.float32)


def load_model(checkpoint_path: Path, state_source: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    # This is a local project checkpoint created by our own training script.
    # The metadata (class names and normalization statistics) is required here.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    model = SmallChromaCNN2D(
        class_count=len(checkpoint["class_names"]),
        dropout=float(config.get("dropout", 0.25)),
    )
    state_key = (
        "test_refit_model_state_dict"
        if state_source == "reported"
        else "model_state_dict"
    )
    if state_key not in checkpoint:
        raise KeyError(f"Checkpoint does not contain {state_key}")
    model.load_state_dict(checkpoint[state_key])
    model.eval()
    return model, checkpoint


def predict(
    model: torch.nn.Module,
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    logged = np.log1p(np.maximum(values, 0.0)).astype(np.float32)
    normalized = (logged - mean[None, :]) / std[None, :]
    with torch.no_grad():
        logits = model(torch.from_numpy(normalized[None, ...]))
        return torch.softmax(logits, dim=1).numpy()[0]


def top_prediction(probabilities: np.ndarray, class_names: list[str]) -> dict[str, object]:
    order = np.argsort(probabilities)[::-1]
    return {
        "predicted_raga": class_names[int(order[0])],
        "predicted_confidence": float(probabilities[order[0]]),
        "top1_raga": class_names[int(order[0])],
        "top1_probability": float(probabilities[order[0]]),
        "top2_raga": class_names[int(order[1])],
        "top2_probability": float(probabilities[order[1]]),
        "top3_raga": class_names[int(order[2])],
        "top3_probability": float(probabilities[order[2]]),
        "entropy": float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)))),
    }


def run_same_domain(
    args: argparse.Namespace,
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    segments = load_segments(args.source_corpus, args.duration)
    metadata = load_recording_metadata(args.source_corpus)
    chosen = choose_recordings(segments, args.max_recordings, args.seed)
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    class_names = list(checkpoint["class_names"])
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    recording_rows: list[dict[str, object]] = []
    for recording_id in chosen:
        selected = segments[segments["recording_id"].eq(recording_id)].head(args.windows_per_recording)
        info = metadata[recording_id]
        audio_path = project_path(info["audio_path"])
        tonic_hz = read_tonic(project_path(info["tonic_path"]))
        clean_probabilities: list[np.ndarray] = []
        noisy_probabilities: list[np.ndarray] = []
        true_raga = str(selected.iloc[0]["raga_name"])
        for _, segment in selected.iterrows():
            clean = clean_chroma(
                project_path(str(segment["feature_cache_path"])),
                float(segment["start_sec"]),
                args.duration,
            )
            noisy = noisy_chroma(
                audio_path,
                tonic_hz,
                float(segment["start_sec"]),
                args.duration,
                args.snr_db,
                rng,
            )
            clean_prob = predict(model, clean, mean, std)
            noisy_prob = predict(model, noisy, mean, std)
            clean_probabilities.append(clean_prob)
            noisy_probabilities.append(noisy_prob)
            clean_top = top_prediction(clean_prob, class_names)
            noisy_top = top_prediction(noisy_prob, class_names)
            rows.append(
                {
                    "corpus": args.source_corpus,
                    "recording_id": recording_id,
                    "window_index": int(segment["segment_index"]),
                    "start_sec": float(segment["start_sec"]),
                    "duration_sec": args.duration,
                    "true_raga": str(segment["raga_name"]),
                    **{f"clean_{key}": value for key, value in clean_top.items()},
                    **{f"noisy_{key}": value for key, value in noisy_top.items()},
                    "clean_correct": clean_top["predicted_raga"] == str(segment["raga_name"]),
                    "noisy_correct": noisy_top["predicted_raga"] == str(segment["raga_name"]),
                }
            )
        clean_top = top_prediction(np.mean(clean_probabilities, axis=0), class_names)
        noisy_top = top_prediction(np.mean(noisy_probabilities, axis=0), class_names)
        recording_rows.append(
            {
                "corpus": args.source_corpus,
                "recording_id": recording_id,
                "duration_sec": args.duration,
                "n_windows": len(selected),
                "true_raga": true_raga,
                **{f"clean_{key}": value for key, value in clean_top.items()},
                **{f"noisy_{key}": value for key, value in noisy_top.items()},
                "clean_correct": clean_top["predicted_raga"] == true_raga,
                "noisy_correct": noisy_top["predicted_raga"] == true_raga,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(recording_rows)


def run_domain_shift(args: argparse.Namespace, model: torch.nn.Module, checkpoint: dict[str, Any]) -> pd.DataFrame:
    if args.target_corpus == args.source_corpus:
        return pd.DataFrame()
    segments = load_segments(args.target_corpus, args.duration)
    metadata = load_recording_metadata(args.target_corpus)
    chosen = choose_recordings(segments, args.max_recordings, args.seed)
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    class_names = list(checkpoint["class_names"])
    rows: list[dict[str, object]] = []
    for recording_id in chosen:
        selected = segments[segments["recording_id"].eq(recording_id)].head(args.windows_per_recording)
        info = metadata[recording_id]
        tonic_hz = read_tonic(project_path(info["tonic_path"]))
        for _, segment in selected.iterrows():
            clean = clean_chroma(
                project_path(str(segment["feature_cache_path"])),
                float(segment["start_sec"]),
                args.duration,
            )
            probabilities = predict(model, clean, mean, std)
            top = top_prediction(probabilities, class_names)
            rows.append(
                {
                    "source_model_corpus": args.source_corpus,
                    "input_corpus": args.target_corpus,
                    "recording_id": recording_id,
                    "window_index": int(segment["segment_index"]),
                    "start_sec": float(segment["start_sec"]),
                    "duration_sec": args.duration,
                    "input_true_raga": str(segment["raga_name"]),
                    "input_tonic_hz": tonic_hz,
                    **top,
                }
            )
    return pd.DataFrame(rows)


def summarize_same_domain(window_table: pd.DataFrame, recording_table: pd.DataFrame) -> pd.DataFrame:
    if window_table.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for (corpus, duration), group in window_table.groupby(["corpus", "duration_sec"]):
        for condition in ("clean", "noisy"):
            labels = group["true_raga"].to_numpy()
            predictions = group[f"{condition}_predicted_raga"].to_numpy()
            rows.append(
                {
                    "corpus": corpus,
                    "duration_sec": duration,
                    "condition": condition,
                    "evaluation_unit": "window",
                    "n_windows": len(group),
                    "n_recordings": group["recording_id"].nunique(),
                    "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
                    "top1_accuracy": accuracy_score(labels, predictions),
                }
            )
    for (corpus, duration), group in recording_table.groupby(["corpus", "duration_sec"]):
        for condition in ("clean", "noisy"):
            labels = group["true_raga"].to_numpy()
            predictions = group[f"{condition}_predicted_raga"].to_numpy()
            rows.append(
                {
                    "corpus": corpus,
                    "duration_sec": duration,
                    "condition": condition,
                    "evaluation_unit": "recording",
                    "n_windows": int(group["n_windows"].sum()),
                    "n_recordings": len(group),
                    "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
                    "top1_accuracy": accuracy_score(labels, predictions),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(args.checkpoint, args.state_source)
    same, same_recordings = run_same_domain(args, model, checkpoint)
    same_dir = args.output_dir / "same_domain_noise"
    same_dir.mkdir(parents=True, exist_ok=True)
    same.to_csv(same_dir / "window_predictions.csv", index=False)
    same_recordings.to_csv(same_dir / "recording_predictions.csv", index=False)
    summarize_same_domain(same, same_recordings).to_csv(same_dir / "summary.csv", index=False)

    shift = run_domain_shift(args, model, checkpoint)
    shift_dir = args.output_dir / "cross_domain"
    shift_dir.mkdir(parents=True, exist_ok=True)
    shift.to_csv(shift_dir / "predictions.csv", index=False)

    config = {
        "checkpoint": str(args.checkpoint),
        "state_source": args.state_source,
        "source_corpus": args.source_corpus,
        "target_corpus": args.target_corpus,
        "duration_sec": args.duration,
        "snr_db": args.snr_db,
        "max_recordings": args.max_recordings,
        "windows_per_recording": args.windows_per_recording,
        "seed": args.seed,
        "same_domain_note": "Raw audio is decoded in memory, noise is added, and features are re-extracted; noisy audio is not saved.",
        "cross_domain_note": "The source model is forced to predict its own label vocabulary on the target corpus; confidence and entropy are reported, not accuracy.",
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote robustness outputs to {args.output_dir}")
    print(f"Same-domain windows: {len(same)}")
    print(f"Cross-domain windows: {len(shift)}")


if __name__ == "__main__":
    main()
