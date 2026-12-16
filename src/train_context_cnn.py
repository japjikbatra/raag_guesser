"""Train a compact temporal CNN on context-v2 chromagram sequences.

The model uses the frame-level 120-bin tonic-relative chromagram computed from
raw audio. One sequence is loaded for each complete recording-duration row;
recording-level splits are inherited from the context-v2 manifest. Candidate
learning rates and weight decay values are selected on validation Macro-F1.
The selected configuration is refit on train plus validation and evaluated once
on the test recordings.

Run from the repository root, for example::

    ./.venv/bin/python -m src.train_context_cnn \
        --corpus Hindustani \
        --input-dir data/processed/Hindustani_context_v2 \
        --output-dir results/final/baseline_2/Hindustani

Compact aggregate results are written, and local model checkpoints are saved
under the ignored ``checkpoints/`` directory for later inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (15, 30, 60, 120)
CHROMA_BINS = 120
TARGET_FRAMES_PER_SECOND = 10
MAX_EPOCHS = 25
DEFAULT_PATIENCE = 5
DEFAULT_DROPOUT = 0.25
BATCH_SIZE = 16
CANDIDATE_CONFIGS = (
    {"learning_rate": 1e-3, "weight_decay": 1e-4},
    {"learning_rate": 1e-3, "weight_decay": 1e-3},
    {"learning_rate": 3e-4, "weight_decay": 1e-4},
    {"learning_rate": 3e-4, "weight_decay": 1e-3},
)


def write_combined_metrics_table(output_dir: Path, baseline_name: str) -> None:
    """Combine the per-corpus split tables into one compact baseline table."""
    final_dir = output_dir.parent.parent
    frames = []
    for corpus_name in ("Hindustani", "Carnatic"):
        metrics_path = final_dir / baseline_name / corpus_name / "metrics_by_split.csv"
        if metrics_path.exists():
            frame = pd.read_csv(metrics_path)
            if "baseline" not in frame.columns:
                frame.insert(0, "baseline", baseline_name)
            frames.append(frame)
    if frames:
        pd.concat(frames, ignore_index=True).sort_values(
            ["corpus", "model", "duration_sec", "split"]
        ).to_csv(final_dir / f"{baseline_name}_metrics_by_split.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--frames-per-second", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--baseline-name", default="baseline_2")
    parser.add_argument("--architecture", choices=("1d", "2d"), default="1d")
    parser.add_argument(
        "--append-results",
        action="store_true",
        help="Append completed durations to existing result tables in output-dir.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Local ignored directory for model checkpoints.",
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return torch.device("mps")
    if requested == "auto" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def human_baseline_name(name: str) -> str:
    return f"Baseline {name.removeprefix('baseline_').replace('_', '.')}"


def merge_existing_results(
    output_dir: Path,
    filename: str,
    current: pd.DataFrame,
    keys: list[str],
    append_results: bool,
) -> pd.DataFrame:
    """Append newly completed durations to an existing result table."""
    path = output_dir / filename
    if append_results and path.exists():
        previous = pd.read_csv(path)
        current = pd.concat([previous, current], ignore_index=True)
        current = current.drop_duplicates(keys, keep="last")
    return current


def matrices_from_frame(
    matrix_frame: pd.DataFrame,
    class_names: list[str],
) -> dict[int, np.ndarray]:
    matrices: dict[int, np.ndarray] = {}
    for duration in sorted(matrix_frame["duration_sec"].astype(int).unique()):
        matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
        rows = matrix_frame[matrix_frame["duration_sec"].eq(duration)]
        for row in rows.itertuples(index=False):
            true_index = class_names.index(row.true_raga)
            predicted_index = class_names.index(row.predicted_raga)
            matrix[true_index, predicted_index] = int(row.count)
        matrices[duration] = matrix
    return matrices


def temporal_pool(chroma: np.ndarray, target_frames: int) -> np.ndarray:
    """Average raw frames into a fixed-rate sequence for one duration."""

    if chroma.ndim != 2 or chroma.shape[1] != CHROMA_BINS:
        raise ValueError(f"Expected [time, 120] chroma, received {chroma.shape}")
    if chroma.shape[0] < target_frames:
        raise ValueError(
            f"Not enough chroma frames ({chroma.shape[0]}) for {target_frames} targets"
        )
    edges = np.linspace(0, chroma.shape[0], target_frames + 1).round().astype(int)
    pooled = np.empty((target_frames, CHROMA_BINS), dtype=np.float32)
    for index in range(target_frames):
        start, end = int(edges[index]), int(edges[index + 1])
        if end <= start:
            end = min(chroma.shape[0], start + 1)
        pooled[index] = chroma[start:end].mean(axis=0)
    return pooled


def load_sequences(
    input_dir: Path,
    duration: int,
    frames_per_second: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    table = pd.read_csv(input_dir / "feature_table.csv")
    required = {"recording_id", "raga_name", "split", "common_eligible"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Missing required feature-table columns: {missing}")
    if table.duplicated(["recording_id", "requested_duration_sec"]).any():
        raise ValueError("Duplicate recording-duration rows found")

    rows = table[
        table["requested_duration_sec"].eq(duration)
        & table["common_eligible"].astype(int).astype(bool)
    ].copy()
    rows = rows.sort_values("recording_id").reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"No eligible rows for {duration} seconds")

    target_frames = duration * frames_per_second
    sequences: list[np.ndarray] = []
    for recording_id in rows["recording_id"]:
        cache_path = input_dir / "recordings" / f"{recording_id}.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing recording cache: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cache:
            chroma = np.asarray(cache["chroma120"], dtype=np.float32)
            frame_times = np.asarray(cache["frame_times_sec"], dtype=np.float32)
        chroma = chroma[frame_times < duration]
        chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
        sequences.append(temporal_pool(chroma, target_frames))

    X = np.stack(sequences).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Chroma sequences contain nonfinite values")
    class_names = sorted(table["raga_name"].dropna().unique().tolist())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    y = rows["raga_name"].map(class_to_index).to_numpy(dtype=np.int64)
    return rows, X, y, class_names


def normalize_sequences(
    X: np.ndarray,
    training_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logged = np.log1p(np.maximum(X, 0.0)).astype(np.float32)
    mean = logged[training_indices].mean(axis=(0, 1), keepdims=True)
    std = logged[training_indices].std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return ((logged - mean) / std).astype(np.float32), mean, std


class SmallChromaCNN(nn.Module):
    def __init__(self, class_count: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(CHROMA_BINS, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(64, class_count)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.features(inputs.transpose(1, 2))
        values = self.pool(values).squeeze(-1)
        return self.classifier(self.dropout(values))


class CircularPitchConv2d(nn.Module):
    """2D convolution with circular padding across the pitch axis only."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=(7, 7),
            padding=(3, 0),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padded = F.pad(inputs, (3, 3, 0, 0), mode="circular")
        return self.conv(padded)


class SmallChromaCNN2D(nn.Module):
    """Small time-by-pitch CNN that preserves pitch locality."""

    def __init__(self, class_count: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            CircularPitchConv2d(1, 16),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            CircularPitchConv2d(16, 32),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 12))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(32 * 12, class_count)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the convolutional feature map before temporal pooling."""

        return self.features(inputs.unsqueeze(1))

    def classify_features(self, feature_map: torch.Tensor) -> torch.Tensor:
        values = self.pool(feature_map).flatten(start_dim=1)
        return self.classifier(self.dropout(values))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.encode(inputs))


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def metrics_from_logits(
    logits: np.ndarray,
    y_true: np.ndarray,
    class_count: int,
) -> tuple[dict[str, float], np.ndarray]:
    predictions = np.argmax(logits, axis=1)
    top_indices = np.argsort(logits, axis=1)[:, -min(3, class_count):]
    labels = np.arange(class_count)
    metrics = {
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "top1_accuracy": float(accuracy_score(y_true, predictions)),
        "top3_accuracy": float(
            np.mean([truth in set(row) for truth, row in zip(y_true, top_indices)])
        ),
    }
    return metrics, predictions


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_count: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_logits = model(batch_X.to(device))
            logits.append(batch_logits.detach().cpu().numpy())
            labels.append(batch_y.numpy())
    all_logits = np.concatenate(logits)
    all_labels = np.concatenate(labels)
    metrics, predictions = metrics_from_logits(all_logits, all_labels, class_count)
    return metrics, predictions, all_labels


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    for batch_X, batch_y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(batch_X.to(device)), batch_y.to(device))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def make_model(
    class_count: int,
    device: torch.device,
    architecture: str,
    dropout: float,
) -> nn.Module:
    if architecture == "1d":
        return SmallChromaCNN(class_count, dropout).to(device)
    return SmallChromaCNN2D(class_count, dropout).to(device)


def train_with_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    class_count: int,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
    architecture: str,
    dropout: float,
    patience: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], float]:
    seed_everything(seed)
    model = make_model(class_count, device, architecture, dropout)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    train_loader = make_loader(X_train, y_train, BATCH_SIZE, True, seed)
    validation_loader = make_loader(
        X_validation, y_validation, BATCH_SIZE, False, seed
    )
    best_key: tuple[float, float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    stale_epochs = 0
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(model, train_loader, optimizer, device)
        validation_metrics, _, _ = evaluate_model(
            model, validation_loader, device, class_count
        )
        key = (
            validation_metrics["macro_f1"],
            validation_metrics["top1_accuracy"],
            validation_metrics["top3_accuracy"],
        )
        if best_key is None or key > best_key:
            best_key = key
            best_metrics = validation_metrics
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None or best_metrics is None:
        raise RuntimeError("CNN training did not produce a validation state")
    model.load_state_dict(best_state)
    train_metrics, _, _ = evaluate_model(
        model, train_loader, device, class_count
    )
    best_metrics, _, _ = evaluate_model(
        model, validation_loader, device, class_count
    )
    elapsed = time.perf_counter() - start
    return (
        {
            **config,
            "dropout": dropout,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": patience,
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
        train_metrics,
        best_metrics,
        elapsed,
    )


def train_final(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_count: int,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
    architecture: str,
    dropout: float,
) -> nn.Module:
    seed_everything(seed)
    model = make_model(class_count, device, architecture, dropout)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    loader = make_loader(X_train, y_train, BATCH_SIZE, True, seed)
    for _ in range(max(1, int(config["best_epoch"]))):
        train_epoch(model, loader, optimizer, device)
    return model


def json_config(config: dict[str, Any]) -> str:
    visible = {
        key: value
        for key, value in config.items()
        if key != "state_dict"
    }
    return json.dumps(visible, sort_keys=True)


def plot_confusion(
    output_dir: Path,
    matrices: dict[int, np.ndarray],
    class_names: list[str],
    corpus: str,
    baseline_label: str,
) -> None:
    figure, axes = plt.subplots(
        1,
        len(matrices),
        figsize=(22, 6),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    image = None
    for axis, duration in zip(axes, sorted(matrices)):
        image = axis.imshow(matrices[duration], cmap="Blues", vmin=0, vmax=2)
        axis.set_title(f"{duration}s")
        axis.set_xticks(np.arange(len(class_names)))
        axis.set_yticks(np.arange(len(class_names)))
        axis.set_xticklabels(class_names, rotation=90, fontsize=5)
        axis.set_yticklabels(class_names, fontsize=5)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
    assert image is not None
    figure.colorbar(image, ax=axes.tolist(), label="Test examples", shrink=0.8)
    figure.suptitle(f"{corpus} {baseline_label} CNN confusion matrices")
    figure.savefig(output_dir / "confusion_matrix_cnn.png", dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    durations = tuple(sorted(set(args.durations)))
    invalid = set(durations) - set(DURATIONS)
    if invalid:
        raise ValueError(f"Unsupported durations: {sorted(invalid)}")
    if args.frames_per_second <= 0:
        raise ValueError("--frames-per-second must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.patience < 1:
        raise ValueError("--patience must be positive")
    baseline_label = human_baseline_name(args.baseline_name)
    model_name = "cnn" if args.architecture == "1d" else "cnn2d"
    model_description = (
        "a small two-layer 1D CNN with 32 and 64 channels"
        if args.architecture == "1d"
        else "a small two-layer 2D CNN with 16 and 32 channels, circular pitch padding, and temporal-only pooling"
    )
    feature_group = (
        "chroma120_sequence"
        if args.frames_per_second == TARGET_FRAMES_PER_SECOND
        else f"chroma120_sequence_{args.frames_per_second}fps"
    )
    if args.architecture == "2d":
        feature_group += "_cnn2d"
    input_dir = args.input_dir or (
        PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_context_v2"
    )
    output_dir = args.output_dir or (
        PROJECT_ROOT / "results" / "final" / args.baseline_name / args.corpus
    )
    device = choose_device(args.device)
    seed_everything(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or (
        PROJECT_ROOT / "checkpoints" / args.baseline_name / args.corpus
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    split_metric_rows: list[dict[str, Any]] = []
    matrices: dict[int, np.ndarray] = {}
    class_names: list[str] | None = None

    for duration in durations:
        table, raw_X, y, duration_classes = load_sequences(
            input_dir, duration, args.frames_per_second
        )
        if class_names is None:
            class_names = duration_classes
        elif class_names != duration_classes:
            raise ValueError("Class names changed between duration tables")
        class_to_index = {name: index for index, name in enumerate(class_names)}
        y = table["raga_name"].map(class_to_index).to_numpy(dtype=np.int64)
        train_indices = np.flatnonzero(table["split"].eq("train").to_numpy())
        validation_indices = np.flatnonzero(
            table["split"].eq("validation").to_numpy()
        )
        test_indices = np.flatnonzero(table["split"].eq("test").to_numpy())
        X, normalization_mean, normalization_std = normalize_sequences(
            raw_X, train_indices
        )
        del raw_X
        X_train, y_train = X[train_indices], y[train_indices]
        X_validation, y_validation = X[validation_indices], y[validation_indices]
        X_test, y_test = X[test_indices], y[test_indices]

        selected_config: dict[str, Any] | None = None
        selected_train_metrics: dict[str, float] | None = None
        selected_metrics: dict[str, float] | None = None
        selected_fit_time = 0.0
        for candidate_index, candidate in enumerate(CANDIDATE_CONFIGS):
            config, train_metrics, validation_metrics, fit_time = train_with_validation(
                X_train,
                y_train,
                X_validation,
                y_validation,
                len(class_names),
                candidate,
                args.seed + duration + candidate_index,
                device,
                args.architecture,
                args.dropout,
                args.patience,
            )
            tuning_rows.append(
                {
                    "duration_sec": duration,
                    "model": model_name,
                    "candidate_index": candidate_index,
                    "config": json_config(config),
                    "train_macro_f1": train_metrics["macro_f1"],
                    "train_macro_precision": train_metrics["macro_precision"],
                    "train_macro_recall": train_metrics["macro_recall"],
                    "train_top1_accuracy": train_metrics["top1_accuracy"],
                    "train_top3_accuracy": train_metrics["top3_accuracy"],
                    "validation_macro_f1": validation_metrics["macro_f1"],
                    "validation_macro_precision": validation_metrics["macro_precision"],
                    "validation_macro_recall": validation_metrics["macro_recall"],
                    "validation_top1_accuracy": validation_metrics["top1_accuracy"],
                    "validation_top3_accuracy": validation_metrics["top3_accuracy"],
                    "fit_time_sec": fit_time,
                    "selected": 0,
                }
            )
            key = (
                validation_metrics["macro_f1"],
                validation_metrics["top1_accuracy"],
                validation_metrics["top3_accuracy"],
                -candidate_index,
            )
            if selected_metrics is None or key > (
                selected_metrics["macro_f1"],
                selected_metrics["top1_accuracy"],
                selected_metrics["top3_accuracy"],
                -int(selected_config["candidate_index"]),
            ):
                selected_config = {
                    **config,
                    "candidate_index": candidate_index,
                }
                selected_train_metrics = train_metrics
                selected_metrics = validation_metrics
                selected_fit_time = fit_time
        assert (
            selected_config is not None
            and selected_train_metrics is not None
            and selected_metrics is not None
        )
        for row in tuning_rows:
            if row["duration_sec"] == duration and row["model"] == model_name:
                row["selected"] = int(
                    row["candidate_index"] == selected_config["candidate_index"]
                )

        combined_indices = np.concatenate([train_indices, validation_indices])
        final_model = train_final(
            X[combined_indices],
            y[combined_indices],
            len(class_names),
            selected_config,
            args.seed + duration,
            device,
            args.architecture,
            args.dropout,
        )
        checkpoint_path = checkpoint_dir / f"duration_{duration}s.pt"
        checkpoint_config = {
            key: value for key, value in selected_config.items() if key != "state_dict"
        }
        torch.save(
            {
                "model_state_dict": {
                    name: value.detach().cpu()
                    for name, value in final_model.state_dict().items()
                },
                "architecture": args.architecture,
                "class_names": class_names,
                "duration_sec": duration,
                "frames_per_second": args.frames_per_second,
                "normalization_mean": normalization_mean,
                "normalization_std": normalization_std,
                "selected_config": checkpoint_config,
                "seed": args.seed,
            },
            checkpoint_path,
        )
        test_loader = make_loader(X_test, y_test, BATCH_SIZE, False, args.seed)
        start = time.perf_counter()
        test_metrics, test_predictions, test_true = evaluate_model(
            final_model, test_loader, device, len(class_names)
        )
        inference_time = time.perf_counter() - start
        matrix = confusion_matrix(
            test_true,
            test_predictions,
            labels=np.arange(len(class_names)),
        )
        recalls = recall_score(
            test_true,
            test_predictions,
            labels=np.arange(len(class_names)),
            average=None,
            zero_division=0,
        )
        summary_rows.append(
            {
                "feature_group": feature_group,
                "model": model_name,
                "duration_sec": duration,
                "n_features": CHROMA_BINS,
                "input_frames": duration * args.frames_per_second,
                "n_train": len(train_indices),
                "n_validation": len(validation_indices),
                "n_test": len(test_indices),
                "selected_config": json_config(selected_config),
                "selected_tuning_fit_time_sec": selected_fit_time,
                "test_inference_time_sec": inference_time,
                "test_inference_ms_per_excerpt": 1000.0
                * inference_time
                / max(1, len(test_indices)),
                "test_macro_f1": test_metrics["macro_f1"],
                "test_macro_precision": test_metrics["macro_precision"],
                "test_macro_recall": test_metrics["macro_recall"],
                "test_top1_accuracy": test_metrics["top1_accuracy"],
                "test_top3_accuracy": test_metrics["top3_accuracy"],
                "train_macro_f1": selected_train_metrics["macro_f1"],
                "train_macro_precision": selected_train_metrics["macro_precision"],
                "train_macro_recall": selected_train_metrics["macro_recall"],
                "train_top1_accuracy": selected_train_metrics["top1_accuracy"],
                "train_top3_accuracy": selected_train_metrics["top3_accuracy"],
                "validation_macro_f1": selected_metrics["macro_f1"],
                "validation_macro_precision": selected_metrics["macro_precision"],
                "validation_macro_recall": selected_metrics["macro_recall"],
                "validation_top1_accuracy": selected_metrics["top1_accuracy"],
                "validation_top3_accuracy": selected_metrics["top3_accuracy"],
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
            }
        )
        for split_name, metrics in (
            ("train", selected_train_metrics),
            ("validation", selected_metrics),
            ("test", test_metrics),
        ):
            split_metric_rows.append(
                {
                    "corpus": args.corpus,
                    "feature_group": feature_group,
                    "model": model_name,
                    "duration_sec": duration,
                    "split": split_name,
                    "n_samples": {
                        "train": len(train_indices),
                        "validation": len(validation_indices),
                        "test": len(test_indices),
                    }[split_name],
                    "macro_f1": metrics["macro_f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "top1_accuracy": metrics["top1_accuracy"],
                    "top3_accuracy": metrics["top3_accuracy"],
                }
            )
        recall_rows.extend(
            {
                "model": model_name,
                "duration_sec": duration,
                "raga_name": class_names[index],
                "recall": float(value),
            }
            for index, value in enumerate(recalls)
        )
        matrix_rows.extend(
            {
                "model": model_name,
                "duration_sec": duration,
                "true_raga": class_names[true_index],
                "predicted_raga": class_names[pred_index],
                "count": int(matrix[true_index, pred_index]),
            }
            for true_index in range(len(class_names))
            for pred_index in range(len(class_names))
            if matrix[true_index, pred_index] != 0
        )
        matrices[duration] = matrix
        LOGGER.info(
            "%s %ss: selected %s; test Macro-F1 %.3f",
            args.corpus,
            duration,
            json_config(selected_config),
            test_metrics["macro_f1"],
        )

    assert class_names is not None
    summary_frame = merge_existing_results(
        output_dir,
        "baseline_summary.csv",
        pd.DataFrame(summary_rows),
        ["model", "duration_sec"],
        args.append_results,
    ).sort_values(["model", "duration_sec"])
    tuning_frame = merge_existing_results(
        output_dir,
        "validation_tuning.csv",
        pd.DataFrame(tuning_rows),
        ["model", "duration_sec", "candidate_index"],
        args.append_results,
    ).sort_values(["model", "duration_sec", "candidate_index"])
    recall_frame = merge_existing_results(
        output_dir,
        "per_raga_recall.csv",
        pd.DataFrame(recall_rows),
        ["model", "duration_sec", "raga_name"],
        args.append_results,
    ).sort_values(["model", "duration_sec", "raga_name"])
    matrix_frame = merge_existing_results(
        output_dir,
        "confusion_matrices.csv",
        pd.DataFrame(matrix_rows),
        ["model", "duration_sec", "true_raga", "predicted_raga"],
        args.append_results,
    ).sort_values(["model", "duration_sec", "true_raga", "predicted_raga"])
    split_frame = merge_existing_results(
        output_dir,
        "metrics_by_split.csv",
        pd.DataFrame(split_metric_rows),
        ["model", "duration_sec", "split"],
        args.append_results,
    ).sort_values(["model", "duration_sec", "split"])
    summary_frame.to_csv(output_dir / "baseline_summary.csv", index=False)
    tuning_frame.to_csv(output_dir / "validation_tuning.csv", index=False)
    recall_frame.to_csv(output_dir / "per_raga_recall.csv", index=False)
    matrix_frame.to_csv(output_dir / "confusion_matrices.csv", index=False)
    split_frame.to_csv(output_dir / "metrics_by_split.csv", index=False)
    write_combined_metrics_table(output_dir, args.baseline_name)
    matrices = matrices_from_frame(matrix_frame, class_names)
    plot_confusion(
        output_dir, matrices, class_names, args.corpus, baseline_label
    )

    run_config = {
        "corpus": args.corpus,
        "baseline_name": args.baseline_name,
        "architecture": args.architecture,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "feature_group": f"frame-level raw-audio tonic-relative chroma120 at {args.frames_per_second} fps",
        "model": model_description,
        "dropout": args.dropout,
        "patience": args.patience,
        "durations_sec": sorted(summary_frame["duration_sec"].astype(int).unique().tolist()),
        "append_results": args.append_results,
        "seed": args.seed,
        "device": str(device),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "temporal_pooling": f"mean-pool to {args.frames_per_second} frames per second",
        "log_transform": "log1p applied before normalization",
        "normalization": "per-bin mean/std fitted on training recordings only",
        "validation_selection": "validation Macro-F1, then validation Top-1, then validation Top-3",
        "final_fit": "selected configuration refit on train plus validation for the selected validation epoch count",
        "test_used_for_selection": False,
        "checkpoint_policy": "one local .pt checkpoint per completed duration; checkpoints are ignored by Git",
        "runtime_definition": "test_inference_time_sec and test_inference_ms_per_excerpt measure CNN prediction on already-loaded test sequences; preprocessing and training are excluded",
        "candidate_configs": [dict(config) for config in CANDIDATE_CONFIGS],
        "outputs": [
            "baseline_summary.csv",
            "validation_tuning.csv",
            "per_raga_recall.csv",
            "confusion_matrices.csv",
            "metrics_by_split.csv",
            f"results/final/{args.baseline_name}_metrics_by_split.csv",
            "confusion_matrix_cnn.png",
        ],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        f"# {args.corpus} {baseline_label} CNN\n\n"
        f"This result uses {model_description} on frame-level raw-audio "
        "tonic-relative 120-bin chromagrams. Sequences were mean-pooled to "
        f"{args.frames_per_second} frames per second. Hyperparameters were selected on validation "
        "recordings; the selected model was refit on train plus validation "
        "before one final test evaluation.\n\n"
        "- `baseline_summary.csv`: one row for the CNN at each duration.\n"
        "  It includes test inference time in seconds and milliseconds per excerpt.\n"
        "  It also includes train, validation, and test metrics.\n"
        "- `validation_tuning.csv`: candidate settings and validation scores.\n"
        "- `metrics_by_split.csv`: readable train/validation/test metric table.\n"
        "- `per_raga_recall.csv`: final test recall by raga.\n"
        "- `confusion_matrices.csv`: nonzero final test confusion counts.\n"
        "- `confusion_matrix_cnn.png`: four-duration confusion-matrix figure.\n"
        "- `run_config.json`: preprocessing and evaluation protocol.\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
