"""Train Baseline 2.5 on multiple windows per recording.

The primary evaluation unit is the complete recording. Segment probabilities
are averaged within each recording before Macro-F1, accuracy, and Top-3 are
computed. Segment-level metrics are saved separately for application-oriented
context. Training samples are drawn with inverse-segment-count weights so a
long recording does not dominate simply because it yields more windows.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .train_context_cnn import (
    CANDIDATE_CONFIGS,
    SmallChromaCNN2D,
    choose_device,
    human_baseline_name,
    plot_confusion,
    seed_everything,
    write_combined_metrics_table,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (15, 30, 60, 120)
FPS = 5
CHROMA_BINS = 120
DEFAULT_DROPOUT = 0.25
DEFAULT_PATIENCE = 5
SEGMENTS_PER_RECORDING_PER_EPOCH = 4
MULTI_SEGMENT_BATCH_SIZE = 32
# Multi-segment training is intentionally bounded for the limited-compute
# baseline. Validation still selects the optimizer configuration and epoch.
MULTI_SEGMENT_MAX_EPOCHS = 10
MULTI_SEGMENT_CANDIDATE_CONFIGS = CANDIDATE_CONFIGS[:2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--durations", type=int, nargs="+", default=list(DURATIONS))
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--baseline-name", default="baseline_2_5")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Local ignored directory for model checkpoints.",
    )
    return parser.parse_args()


def metrics_from_probabilities(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    class_count: int,
) -> dict[str, float]:
    predictions = np.argmax(probabilities, axis=1)
    top_indices = np.argsort(probabilities, axis=1)[:, -min(3, class_count):]
    labels = np.arange(class_count)
    return {
        "macro_f1": float(f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "top1_accuracy": float(accuracy_score(y_true, predictions)),
        "top3_accuracy": float(
            np.mean([truth in set(row) for truth, row in zip(y_true, top_indices)])
        ),
    }


class SegmentDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        table: pd.DataFrame,
        caches: dict[str, np.ndarray],
        mean: np.ndarray,
        std: np.ndarray,
        class_to_index: dict[str, int],
        duration: int,
    ) -> None:
        self.table = table.reset_index(drop=True)
        self.caches = caches
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.labels = self.table["raga_name"].map(class_to_index).to_numpy(np.int64)
        self.recording_ids = self.table["recording_id"].astype(str).to_numpy()
        self.starts = np.rint(self.table["start_sec"].to_numpy(float) * FPS).astype(int)
        self.frames = duration * FPS

    def __len__(self) -> int:
        return len(self.table)

    def raw(self, index: int) -> np.ndarray:
        recording_id = self.recording_ids[index]
        values = self.caches[recording_id][self.starts[index] : self.starts[index] + self.frames]
        if values.shape != (self.frames, CHROMA_BINS):
            raise ValueError(f"Invalid segment shape for {recording_id}: {values.shape}")
        logged = np.log1p(np.maximum(values.astype(np.float32), 0.0))
        return (logged - self.mean) / self.std

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.raw(index).astype(np.float32)),
            torch.tensor(self.labels[index], dtype=torch.long),
            torch.tensor(index, dtype=torch.long),
        )


def load_table_and_caches(
    input_dir: Path,
    duration: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    table = pd.read_csv(input_dir / "segments_manifest.csv")
    table = table[table["duration_sec"].eq(duration)].copy()
    table = table.sort_values(["recording_id", "segment_index"]).reset_index(drop=True)
    if table.empty:
        raise ValueError(f"No segments found for {duration} seconds")
    recording_ids = sorted(table["recording_id"].astype(str).unique())
    caches: dict[str, np.ndarray] = {}
    for recording_id in recording_ids:
        path = input_dir / "recordings" / f"{recording_id}.npz"
        with np.load(path, allow_pickle=False) as cache:
            values = np.asarray(cache["chroma120_5fps"], dtype=np.float32)
        caches[recording_id] = values
    class_names = sorted(table["raga_name"].dropna().unique().tolist())
    return table, caches, class_names


def training_stats(
    table: pd.DataFrame,
    caches: dict[str, np.ndarray],
    train_indices: np.ndarray,
    duration: int,
) -> tuple[np.ndarray, np.ndarray]:
    frames = duration * FPS
    total = np.zeros(CHROMA_BINS, dtype=np.float64)
    squared = np.zeros(CHROMA_BINS, dtype=np.float64)
    count = 0
    for index in train_indices:
        row = table.iloc[int(index)]
        start = int(round(float(row["start_sec"]) * FPS))
        values = caches[str(row["recording_id"])][start : start + frames].astype(np.float32)
        logged = np.log1p(np.maximum(values, 0.0))
        total += logged.sum(axis=0, dtype=np.float64)
        squared += np.square(logged, dtype=np.float32).sum(axis=0, dtype=np.float64)
        count += logged.shape[0]
    mean = total / max(count, 1)
    variance = np.maximum(squared / max(count, 1) - np.square(mean), 0.0)
    std = np.where(variance < 1e-6, 1.0, np.sqrt(variance))
    return mean.astype(np.float32), std.astype(np.float32)


def make_loader(
    dataset: SegmentDataset,
    indices: np.ndarray,
    recording_ids: np.ndarray,
    batch_size: int,
    seed: int,
    balanced: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    if balanced:
        counts = pd.Series(recording_ids[indices]).value_counts()
        weights = np.array(
            [1.0 / float(counts[recording_ids[index]]) for index in indices],
            dtype=np.float64,
        )
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=max(1, len(counts) * SEGMENTS_PER_RECORDING_PER_EPOCH),
            replacement=True,
            generator=generator,
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    sampler = torch.utils.data.SubsetRandomSampler(indices.tolist(), generator=generator)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)


def representative_indices(
    indices: np.ndarray,
    recording_ids: np.ndarray,
    max_segments_per_recording: int = SEGMENTS_PER_RECORDING_PER_EPOCH,
) -> np.ndarray:
    """Select a deterministic small validation/tuning subset per recording."""

    selected: list[int] = []
    for recording_id in sorted(set(recording_ids[indices])):
        recording_indices = indices[recording_ids[indices] == recording_id]
        selected.extend(recording_indices[:max_segments_per_recording].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    dataset: SegmentDataset,
    device: torch.device,
    class_count: int,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y, batch_indices in loader:
            logits = model(batch_x.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch_y.numpy())
            indices.append(batch_indices.numpy())
    probs = np.concatenate(probabilities)
    y_true = np.concatenate(labels)
    row_indices = np.concatenate(indices)
    segment_metrics = metrics_from_probabilities(probs, y_true, class_count)

    recording_ids = dataset.recording_ids[row_indices]
    aggregated_probs: list[np.ndarray] = []
    aggregated_labels: list[int] = []
    aggregated_ids: list[str] = []
    for recording_id in sorted(set(recording_ids)):
        mask = recording_ids == recording_id
        aggregated_probs.append(probs[mask].mean(axis=0))
        aggregated_labels.append(int(y_true[mask][0]))
        aggregated_ids.append(recording_id)
    recording_probs = np.stack(aggregated_probs)
    recording_labels = np.asarray(aggregated_labels, dtype=np.int64)
    recording_metrics = metrics_from_probabilities(recording_probs, recording_labels, class_count)
    return recording_metrics, segment_metrics, recording_probs, recording_labels, np.asarray(aggregated_ids)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    model.train()
    criterion = nn.CrossEntropyLoss()
    for batch_x, batch_y, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(batch_x.to(device)), batch_y.to(device))
        loss.backward()
        optimizer.step()


def fit_validation(
    dataset: SegmentDataset,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    class_count: int,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
    dropout: float,
    patience: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], float]:
    seed_everything(seed)
    model = SmallChromaCNN2D(class_count, dropout).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    train_loader = make_loader(
        dataset,
        train_indices,
        dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed,
        balanced=True,
    )
    validation_loader = make_loader(
        dataset,
        validation_indices,
        dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed,
        balanced=False,
    )
    best_key: tuple[float, float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    start = time.perf_counter()
    for epoch in range(1, MULTI_SEGMENT_MAX_EPOCHS + 1):
        train_epoch(model, train_loader, optimizer, device)
        validation_metrics, _, _, _, _ = evaluate(
            model, validation_loader, dataset, device, class_count
        )
        key = (
            validation_metrics["macro_f1"],
            validation_metrics["top1_accuracy"],
            validation_metrics["top3_accuracy"],
        )
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("No validation state was saved")
    model.load_state_dict(best_state)
    train_eval = evaluate(model, make_loader(dataset, train_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, seed, False), dataset, device, class_count)[0]
    validation_eval = evaluate(model, validation_loader, dataset, device, class_count)[0]
    elapsed = time.perf_counter() - start
    selected = {
        **config,
        "dropout": dropout,
        "batch_size": MULTI_SEGMENT_BATCH_SIZE,
        "max_epochs": MULTI_SEGMENT_MAX_EPOCHS,
        "patience": patience,
        "best_epoch": best_epoch,
        "state_dict": best_state,
    }
    return selected, train_eval, validation_eval, elapsed


def train_final(
    dataset: SegmentDataset,
    indices: np.ndarray,
    class_count: int,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
) -> nn.Module:
    seed_everything(seed)
    model = SmallChromaCNN2D(class_count, float(config["dropout"])).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    loader = make_loader(
        dataset,
        indices,
        dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed,
        balanced=True,
    )
    for _ in range(max(1, int(config["best_epoch"]))):
        train_epoch(model, loader, optimizer, device)
    return model


def json_config(config: dict[str, Any]) -> str:
    return json.dumps(
        {key: value for key, value in config.items() if key != "state_dict"},
        sort_keys=True,
    )


def run(args: argparse.Namespace) -> None:
    durations = tuple(sorted(set(args.durations)))
    if set(durations) - set(DURATIONS):
        raise ValueError(f"Supported durations are {DURATIONS}")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.patience < 1:
        raise ValueError("--patience must be positive")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_multi_segment_v1"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / args.baseline_name / args.corpus
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or (
        PROJECT_ROOT / "checkpoints" / args.baseline_name / args.corpus
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    seed_everything(args.seed)
    class_names: list[str] | None = None
    summary_rows: list[dict[str, Any]] = []
    recording_metric_rows: list[dict[str, Any]] = []
    segment_metric_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    matrices: dict[int, np.ndarray] = {}

    for duration in durations:
        table, caches, duration_classes = load_table_and_caches(input_dir, duration)
        if class_names is None:
            class_names = duration_classes
        elif class_names != duration_classes:
            raise ValueError("Class names changed between durations")
        class_to_index = {name: index for index, name in enumerate(class_names)}
        train_indices = np.flatnonzero(table["split"].eq("train").to_numpy())
        validation_indices = np.flatnonzero(table["split"].eq("validation").to_numpy())
        test_indices = np.flatnonzero(table["split"].eq("test").to_numpy())
        table_recording_ids = table["recording_id"].astype(str).to_numpy()
        tuning_train_indices = representative_indices(train_indices, table_recording_ids)
        tuning_validation_indices = representative_indices(validation_indices, table_recording_ids)
        mean, std = training_stats(table, caches, train_indices, duration)
        dataset = SegmentDataset(table, caches, mean, std, class_to_index, duration)

        selected_config: dict[str, Any] | None = None
        selected_train: dict[str, float] | None = None
        selected_validation: dict[str, float] | None = None
        selected_fit_time = 0.0
        for candidate_index, candidate in enumerate(MULTI_SEGMENT_CANDIDATE_CONFIGS):
            config, train_metrics, validation_metrics, fit_time = fit_validation(
                dataset,
                tuning_train_indices,
                tuning_validation_indices,
                len(class_names),
                candidate,
                args.seed + duration + candidate_index,
                device,
                args.dropout,
                args.patience,
            )
            tuning_rows.append(
                {
                    "duration_sec": duration,
                    "candidate_index": candidate_index,
                    "config": json_config(config),
                    "train_recording_macro_f1": train_metrics["macro_f1"],
                    "validation_recording_macro_f1": validation_metrics["macro_f1"],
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
            if selected_validation is None or key > (
                selected_validation["macro_f1"],
                selected_validation["top1_accuracy"],
                selected_validation["top3_accuracy"],
                -int(selected_config["candidate_index"]),
            ):
                selected_config = {**config, "candidate_index": candidate_index}
                selected_train = train_metrics
                selected_validation = validation_metrics
                selected_fit_time = fit_time
        assert selected_config is not None and selected_train is not None and selected_validation is not None
        for row in tuning_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["candidate_index"] == selected_config["candidate_index"])

        combined_indices = np.concatenate([train_indices, validation_indices])
        final_model = train_final(
            dataset,
            combined_indices,
            len(class_names),
            selected_config,
            args.seed + duration,
            device,
        )
        checkpoint_path = checkpoint_dir / f"duration_{duration}s.pt"
        torch.save(
            {
                "model_state_dict": {
                    name: value.detach().cpu()
                    for name, value in final_model.state_dict().items()
                },
                "architecture": "2d",
                "class_names": class_names,
                "duration_sec": duration,
                "frames_per_second": FPS,
                "normalization_mean": mean,
                "normalization_std": std,
                "selected_config": {
                    key: value for key, value in selected_config.items()
                    if key != "state_dict"
                },
                "seed": args.seed,
            },
            checkpoint_path,
        )
        test_loader = make_loader(dataset, test_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, args.seed, False)
        start = time.perf_counter()
        test_recording, test_segment, recording_probs, recording_true, recording_ids = evaluate(
            final_model, test_loader, dataset, device, len(class_names)
        )
        inference_time = time.perf_counter() - start
        matrix = confusion_matrix(
            recording_true,
            np.argmax(recording_probs, axis=1),
            labels=np.arange(len(class_names)),
        )
        matrices[duration] = matrix
        for true_index, true_name in enumerate(class_names):
            for predicted_index, predicted_name in enumerate(class_names):
                if matrix[true_index, predicted_index]:
                    matrix_rows.append(
                        {
                            "duration_sec": duration,
                            "true_raga": true_name,
                            "predicted_raga": predicted_name,
                            "count": int(matrix[true_index, predicted_index]),
                        }
                    )
        recalls = recall_score(
            recording_true,
            np.argmax(recording_probs, axis=1),
            labels=np.arange(len(class_names)),
            average=None,
            zero_division=0,
        )
        for name, value in zip(class_names, recalls):
            recall_rows.append({"duration_sec": duration, "raga_name": name, "recall": float(value)})

        train_loader = make_loader(dataset, train_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, args.seed, False)
        validation_loader = make_loader(dataset, validation_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, args.seed, False)
        train_recording, train_segment, _, _, _ = evaluate(final_model, train_loader, dataset, device, len(class_names))
        validation_recording, validation_segment, _, _, _ = evaluate(final_model, validation_loader, dataset, device, len(class_names))
        for split_name, metrics, segment_metrics, n_segments, n_recordings in (
            ("train", train_recording, train_segment, len(train_indices), table.iloc[train_indices]["recording_id"].nunique()),
            ("validation", validation_recording, validation_segment, len(validation_indices), table.iloc[validation_indices]["recording_id"].nunique()),
            ("test", test_recording, test_segment, len(test_indices), table.iloc[test_indices]["recording_id"].nunique()),
        ):
            recording_metric_rows.append(
                {
                    "baseline": args.baseline_name,
                    "corpus": args.corpus,
                    "model": "cnn2d",
                    "duration_sec": duration,
                    "split": split_name,
                    "evaluation_unit": "recording",
                    "n_segments": n_segments,
                    "n_recordings": n_recordings,
                    **metrics,
                }
            )
            segment_metric_rows.append(
                {
                    "baseline": args.baseline_name,
                    "corpus": args.corpus,
                    "model": "cnn2d",
                    "duration_sec": duration,
                    "split": split_name,
                    "evaluation_unit": "segment",
                    "n_segments": n_segments,
                    "n_recordings": n_recordings,
                    **segment_metrics,
                }
            )
        summary_rows.append(
            {
                "feature_group": "full_recording_nonoverlap_chroma120_5fps",
                "model": "cnn2d",
                "duration_sec": duration,
                "dropout": args.dropout,
                "patience": args.patience,
                "n_train_recordings": table.iloc[train_indices]["recording_id"].nunique(),
                "n_validation_recordings": table.iloc[validation_indices]["recording_id"].nunique(),
                "n_test_recordings": table.iloc[test_indices]["recording_id"].nunique(),
                "n_train_segments": len(train_indices),
                "n_validation_segments": len(validation_indices),
                "n_test_segments": len(test_indices),
                "selected_config": json_config(selected_config),
                "selected_tuning_fit_time_sec": selected_fit_time,
                "test_inference_time_sec": inference_time,
                "test_inference_ms_per_segment": inference_time / max(len(test_indices), 1) * 1000.0,
                "test_macro_f1": test_recording["macro_f1"],
                "test_top1_accuracy": test_recording["top1_accuracy"],
                "test_top3_accuracy": test_recording["top3_accuracy"],
                "test_segment_macro_f1": test_segment["macro_f1"],
                "test_segment_top1_accuracy": test_segment["top1_accuracy"],
                "test_segment_top3_accuracy": test_segment["top3_accuracy"],
                "train_macro_f1": train_recording["macro_f1"],
                "validation_macro_f1": validation_recording["macro_f1"],
                "device": str(device),
                "checkpoint_path": str(checkpoint_path),
            }
        )
        LOGGER.info(
            "%s %ds: %d train segments / %d test segments; recording-level test Macro-F1 %.3f",
            args.corpus,
            duration,
            len(train_indices),
            len(test_indices),
            test_recording["macro_f1"],
        )

    assert class_names is not None
    pd.DataFrame(summary_rows).to_csv(output_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(recording_metric_rows).to_csv(output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(segment_metric_rows).to_csv(output_dir / "segment_metrics_by_split.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "validation_tuning.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    plot_confusion(output_dir, matrices, class_names, args.corpus, human_baseline_name(args.baseline_name))
    write_combined_metrics_table(output_dir, args.baseline_name)
    run_config = {
        "corpus": args.corpus,
        "baseline_name": args.baseline_name,
        "architecture": "2d",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "feature_group": "full-recording non-overlapping 120-bin tonic-relative chroma at 5 fps",
        "window_policy": "non-overlapping windows from the beginning; trailing remainder omitted",
        "recording_split_policy": "all segments inherit the complete recording split",
        "training_sampling": "inverse segment-count weighted sampling per recording",
        "segments_per_recording_per_epoch": SEGMENTS_PER_RECORDING_PER_EPOCH,
        "batch_size": MULTI_SEGMENT_BATCH_SIZE,
        "evaluation_primary": "recording-level mean probability across segments",
        "checkpoint_policy": "one local .pt checkpoint per completed duration; checkpoints are ignored by Git",
        "dropout": args.dropout,
        "patience": args.patience,
        "durations_sec": list(durations),
        "seed": args.seed,
        "device": str(device),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "candidate_configs": [dict(config) for config in MULTI_SEGMENT_CANDIDATE_CONFIGS],
        "outputs": [
            "baseline_summary.csv",
            "metrics_by_split.csv",
            "segment_metrics_by_split.csv",
            "validation_tuning.csv",
            "per_raga_recall.csv",
            "confusion_matrices.csv",
            "confusion_matrix_cnn.png",
        ],
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        f"# {args.corpus} {human_baseline_name(args.baseline_name)}\n\n"
        "This run uses non-overlapping windows throughout each recording. "
        "All windows from a recording inherit its recording-level split. "
        "The primary metrics aggregate segment probabilities per recording; "
        "segment-level metrics are saved separately.\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
