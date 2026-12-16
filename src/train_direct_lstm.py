"""Train a direct LSTM on frame-level tonic-relative pitch sequences.

This is a temporal control model: it receives the [time, 120-bin] sequence
directly and does not use a CNN front end. The recording split and window
sampling policy match the multi-window CNN experiments.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, recall_score
from torch import nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train_context_cnn import choose_device, seed_everything
from .train_multi_segment_cnn import (
    CHROMA_BINS,
    FPS,
    MULTI_SEGMENT_BATCH_SIZE,
    MULTI_SEGMENT_MAX_EPOCHS,
    SEGMENTS_PER_RECORDING_PER_EPOCH,
    SegmentDataset,
    evaluate,
    evaluate_loss,
    load_table_and_caches,
    make_loader,
    metrics_from_probabilities,
    optimizer_state_on_cpu,
    representative_indices,
    training_stats,
)
from .train_temporal_heads import prediction_rows, recording_prediction_rows


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HIDDEN_SIZE = 64
DROPOUT = 0.25
CANDIDATE_CONFIGS = (
    {"learning_rate": 0.001, "weight_decay": 0.0001},
    {"learning_rate": 0.001, "weight_decay": 0.001},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani",), default="Hindustani")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--durations", type=int, nargs="+", default=[60])
    parser.add_argument("--segments-per-recording-per-epoch", type=int, default=SEGMENTS_PER_RECORDING_PER_EPOCH)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


class DirectLSTM(nn.Module):
    """One-layer LSTM directly over the 120-bin sequence."""

    def __init__(self, class_count: int, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=CHROMA_BINS,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(HIDDEN_SIZE, class_count)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(inputs)
        pooled = outputs.mean(dim=1)
        return self.classifier(self.dropout(pooled))


def train_epoch(
    model: DirectLSTM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    for batch_x, batch_y, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(batch_x.to(device)), batch_y.to(device))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def fit_candidate(
    model: DirectLSTM,
    dataset: SegmentDataset,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    class_count: int,
    config: dict[str, float],
    seed: int,
    device: torch.device,
    segments_per_recording_per_epoch: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], float, list[dict[str, Any]]]:
    seed_everything(seed)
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
        segments_per_recording_per_epoch=segments_per_recording_per_epoch,
    )
    train_eval_loader = make_loader(
        dataset,
        train_indices,
        dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed,
        balanced=False,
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
    best_optimizer_state: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    start = time.perf_counter()
    for epoch in range(1, MULTI_SEGMENT_MAX_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_recording, train_segment, _, _, _, _, _, _ = evaluate(
            model, train_eval_loader, dataset, device, class_count
        )
        validation_recording, validation_segment, _, _, _, _, _, _ = evaluate(
            model, validation_loader, dataset, device, class_count
        )
        validation_loss = evaluate_loss(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_macro_f1": train_recording["macro_f1"],
                "validation_macro_f1": validation_recording["macro_f1"],
                "train_segment_macro_f1": train_segment["macro_f1"],
                "validation_segment_macro_f1": validation_segment["macro_f1"],
                "train_top1_accuracy": train_recording["top1_accuracy"],
                "validation_top1_accuracy": validation_recording["top1_accuracy"],
                "train_top3_accuracy": train_recording["top3_accuracy"],
                "validation_top3_accuracy": validation_recording["top3_accuracy"],
            }
        )
        key = (
            validation_recording["macro_f1"],
            validation_recording["top1_accuracy"],
            validation_recording["top3_accuracy"],
        )
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_optimizer_state = optimizer_state_on_cpu(optimizer.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break
    if best_state is None or best_optimizer_state is None:
        raise RuntimeError("No validation checkpoint was saved")
    model.load_state_dict(best_state)
    train_metrics = evaluate(model, train_eval_loader, dataset, device, class_count)[0]
    validation_metrics = evaluate(model, validation_loader, dataset, device, class_count)[0]
    selected = {
        **config,
        "best_epoch": best_epoch,
        "max_epochs": MULTI_SEGMENT_MAX_EPOCHS,
        "patience": 5,
        "batch_size": MULTI_SEGMENT_BATCH_SIZE,
        "dropout": DROPOUT,
        "state_dict": best_state,
        "optimizer_state_dict": best_optimizer_state,
    }
    return selected, train_metrics, validation_metrics, time.perf_counter() - start, history


def plot_confusion(output_dir: Path, matrix: np.ndarray, class_names: list[str]) -> None:
    figure, axis = plt.subplots(figsize=(12, 10), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=2)
    axis.set_title("Hindustani direct LSTM test confusion matrix")
    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=90, fontsize=5)
    axis.set_yticklabels(class_names, fontsize=5)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    figure.colorbar(image, ax=axis, label="Test recordings")
    figure.savefig(output_dir / "confusion_matrix_direct_lstm.png", dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    if args.segments_per_recording_per_epoch < 1:
        raise ValueError("--segments-per-recording-per-epoch must be positive")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / "Hindustani_multi_segment_v1"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / "direct_lstm" / "Hindustani"
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / "direct_lstm" / "Hindustani"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    seed_everything(args.seed)

    summary_rows: list[dict[str, Any]] = []
    recording_metric_rows: list[dict[str, Any]] = []
    segment_metric_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    test_prediction_rows: list[dict[str, Any]] = []
    test_recording_prediction_rows: list[dict[str, Any]] = []
    matrices: dict[int, np.ndarray] = {}
    class_names: list[str] | None = None

    for duration in sorted(set(args.durations)):
        table, caches, duration_classes = load_table_and_caches(input_dir, duration)
        if class_names is None:
            class_names = duration_classes
        elif duration_classes != class_names:
            raise ValueError("Class names changed between durations")
        class_to_index = {name: index for index, name in enumerate(class_names)}
        train_indices = np.flatnonzero(table["split"].eq("train").to_numpy())
        validation_indices = np.flatnonzero(table["split"].eq("validation").to_numpy())
        test_indices = np.flatnonzero(table["split"].eq("test").to_numpy())
        recording_ids = table["recording_id"].astype(str).to_numpy()
        selection_train_indices = representative_indices(
            train_indices,
            recording_ids,
            max_segments_per_recording=args.segments_per_recording_per_epoch,
        )
        selection_validation_indices = representative_indices(
            validation_indices,
            recording_ids,
            max_segments_per_recording=args.segments_per_recording_per_epoch,
        )
        mean, std = training_stats(table, caches, train_indices, duration)
        dataset = SegmentDataset(table, caches, mean, std, class_to_index, duration)

        selected: dict[str, Any] | None = None
        selected_train: dict[str, float] | None = None
        selected_validation: dict[str, float] | None = None
        selected_fit_time = 0.0
        for candidate_index, candidate in enumerate(CANDIDATE_CONFIGS):
            model = DirectLSTM(len(class_names)).to(device)
            config, train_metrics, validation_metrics, fit_time, history = fit_candidate(
                model,
                dataset,
                selection_train_indices,
                selection_validation_indices,
                len(class_names),
                candidate,
                args.seed + duration + candidate_index,
                device,
                args.segments_per_recording_per_epoch,
            )
            history_rows.extend(
                {"duration_sec": duration, "candidate_index": candidate_index, "selected": 0, **row}
                for row in history
            )
            tuning_rows.append(
                {
                    "duration_sec": duration,
                    "candidate_index": candidate_index,
                    "learning_rate": candidate["learning_rate"],
                    "weight_decay": candidate["weight_decay"],
                    "best_epoch": config["best_epoch"],
                    "train_macro_f1": train_metrics["macro_f1"],
                    "validation_macro_f1": validation_metrics["macro_f1"],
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
            if selected is None or key > (
                selected_validation["macro_f1"],
                selected_validation["top1_accuracy"],
                selected_validation["top3_accuracy"],
                -int(selected["candidate_index"]),
            ):
                selected = {**config, "candidate_index": candidate_index}
                selected_train = train_metrics
                selected_validation = validation_metrics
                selected_fit_time = fit_time
        assert selected is not None and selected_train is not None and selected_validation is not None
        for row in tuning_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["candidate_index"] == selected["candidate_index"])
        for row in history_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["candidate_index"] == selected["candidate_index"])

        model = DirectLSTM(len(class_names)).to(device)
        model.load_state_dict(selected["state_dict"])
        test_loader = make_loader(
            dataset,
            test_indices,
            dataset.recording_ids,
            MULTI_SEGMENT_BATCH_SIZE,
            args.seed,
            balanced=False,
        )
        start = time.perf_counter()
        test_recording, test_segment, recording_probs, recording_true, recording_names, segment_probs, segment_true, segment_rows = evaluate(
            model, test_loader, dataset, device, len(class_names)
        )
        inference_time = time.perf_counter() - start
        test_prediction_rows.extend(prediction_rows(table, segment_rows, segment_probs, segment_true, class_names))
        test_recording_prediction_rows.extend(recording_prediction_rows(table, recording_names, recording_probs, recording_true, class_names, duration))
        matrix = confusion_matrix(recording_true, np.argmax(recording_probs, axis=1), labels=np.arange(len(class_names)))
        matrices[duration] = matrix
        for true_index, true_name in enumerate(class_names):
            for predicted_index, predicted_name in enumerate(class_names):
                if matrix[true_index, predicted_index]:
                    matrix_rows.append({"duration_sec": duration, "true_raga": true_name, "predicted_raga": predicted_name, "count": int(matrix[true_index, predicted_index])})
        recalls = recall_score(recording_true, np.argmax(recording_probs, axis=1), labels=np.arange(len(class_names)), average=None, zero_division=0)
        recall_rows.extend({"duration_sec": duration, "raga_name": name, "recall": float(value)} for name, value in zip(class_names, recalls))

        train_loader = make_loader(dataset, selection_train_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, args.seed, balanced=False)
        validation_loader = make_loader(dataset, selection_validation_indices, dataset.recording_ids, MULTI_SEGMENT_BATCH_SIZE, args.seed, balanced=False)
        train_recording, train_segment, _, _, _, _, _, _ = evaluate(model, train_loader, dataset, device, len(class_names))
        validation_recording, validation_segment, _, _, _, _, _, _ = evaluate(model, validation_loader, dataset, device, len(class_names))
        for split_name, metrics, segment_metrics, n_segments, n_recordings in (
            ("train", train_recording, train_segment, len(selection_train_indices), table.iloc[selection_train_indices]["recording_id"].nunique()),
            ("validation", validation_recording, validation_segment, len(selection_validation_indices), table.iloc[selection_validation_indices]["recording_id"].nunique()),
            ("test", test_recording, test_segment, len(test_indices), table.iloc[test_indices]["recording_id"].nunique()),
        ):
            recording_metric_rows.append({"baseline": "direct_lstm", "corpus": args.corpus, "model": "direct_lstm", "duration_sec": duration, "split": split_name, "evaluation_unit": "recording", "n_segments": n_segments, "n_recordings": n_recordings, **metrics})
            segment_metric_rows.append({"baseline": "direct_lstm", "corpus": args.corpus, "model": "direct_lstm", "duration_sec": duration, "split": split_name, "evaluation_unit": "segment", "n_segments": n_segments, "n_recordings": n_recordings, **segment_metrics})

        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        summary_rows.append(
            {
                "model": "direct_lstm",
                "corpus": args.corpus,
                "duration_sec": duration,
                "input_features": CHROMA_BINS,
                "hidden_size": HIDDEN_SIZE,
                "best_epoch": selected["best_epoch"],
                "selected_learning_rate": selected["learning_rate"],
                "selected_weight_decay": selected["weight_decay"],
                "total_parameters": total_parameters,
                "trainable_parameters": total_parameters,
                "selected_fit_time_sec": selected_fit_time,
                "inference_time_sec": inference_time,
                "inference_ms_per_segment": inference_time / max(len(test_indices), 1) * 1000.0,
                "test_macro_f1": test_recording["macro_f1"],
                "test_top1_accuracy": test_recording["top1_accuracy"],
                "test_top3_accuracy": test_recording["top3_accuracy"],
                "test_segment_macro_f1": test_segment["macro_f1"],
                "test_segment_top1_accuracy": test_segment["top1_accuracy"],
                "test_segment_top3_accuracy": test_segment["top3_accuracy"],
            }
        )
        checkpoint_path = checkpoint_dir / f"duration_{duration}s.pt"
        torch.save(
            {
                "model_state_dict": {name: value.detach().cpu() for name, value in selected["state_dict"].items()},
                "optimizer_state_dict": selected["optimizer_state_dict"],
                "epoch": int(selected["best_epoch"]),
                "validation_macro_f1": float(selected_validation["macro_f1"]),
                "duration": duration,
                "seed": args.seed,
                "class_to_index": class_to_index,
                "model_config": {
                    "model_name": "direct_lstm",
                    "input_features": "chroma120_5fps",
                    "input_size": CHROMA_BINS,
                    "hidden_size": HIDDEN_SIZE,
                    "layers": 1,
                    "bidirectional": False,
                    "pooling": "mean over LSTM outputs",
                    "dropout": DROPOUT,
                    "classifier": f"Linear({HIDDEN_SIZE}, {len(class_names)})",
                    "total_parameters": total_parameters,
                },
                "feature_config": {
                    "feature_name": "chroma120_5fps",
                    "frames_per_second": FPS,
                    "transform": "log1p followed by training-only per-bin mean/std normalization",
                },
                "split_path": str(input_dir / "segments_manifest.csv"),
                "selected_config": {key: value for key, value in selected.items() if key not in {"state_dict", "optimizer_state_dict"}},
                "training_history": [row for row in history_rows if row["duration_sec"] == duration and row["candidate_index"] == selected["candidate_index"]],
            },
            checkpoint_path,
        )
        LOGGER.info("direct LSTM %ds: recording Macro-F1 %.3f; Top-1 %.3f; Top-3 %.3f", duration, test_recording["macro_f1"], test_recording["top1_accuracy"], test_recording["top3_accuracy"])

    assert class_names is not None
    pd.DataFrame(summary_rows).to_csv(output_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(recording_metric_rows).to_csv(output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(segment_metric_rows).to_csv(output_dir / "segment_metrics_by_split.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "validation_tuning.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(test_prediction_rows).to_csv(output_dir / "test_predictions.csv", index=False)
    pd.DataFrame(test_recording_prediction_rows).to_csv(output_dir / "test_recording_predictions.csv", index=False)
    for duration, matrix in matrices.items():
        plot_confusion(output_dir, matrix, class_names)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model": "direct_lstm",
                "corpus": args.corpus,
                "input_dir": str(input_dir),
                "output_dir": str(output_dir),
                "checkpoint_dir": str(checkpoint_dir),
                "feature_name": "chroma120_5fps",
                "window_policy": "non-overlapping windows from the beginning; trailing remainder omitted",
                "recording_split_policy": "all windows inherit the complete recording split",
                "selection_policy": "eight representative windows per recording for validation tuning; all windows for test evaluation and recording aggregation" if args.segments_per_recording_per_epoch == 8 else f"{args.segments_per_recording_per_epoch} representative windows per recording for validation tuning; all windows for test evaluation and recording aggregation",
                "segments_per_recording_per_epoch": args.segments_per_recording_per_epoch,
                "seed": args.seed,
                "device": str(device),
                "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__},
                "durations_sec": sorted(set(args.durations)),
                "outputs": ["baseline_summary.csv", "metrics_by_split.csv", "segment_metrics_by_split.csv", "training_history.csv", "validation_tuning.csv", "confusion_matrices.csv", "confusion_matrix_direct_lstm.png", "per_raga_recall.csv", "test_predictions.csv", "test_recording_predictions.csv"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if args.self_test:
        model = DirectLSTM(30)
        logits = model(torch.randn(2, 60 * FPS, CHROMA_BINS))
        if tuple(logits.shape) != (2, 30):
            raise AssertionError(f"Unexpected output shape: {logits.shape}")
        print("direct_lstm: shape check passed")
        return
    run(args)


if __name__ == "__main__":
    main()
