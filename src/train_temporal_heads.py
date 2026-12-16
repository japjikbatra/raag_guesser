"""Train frozen-CNN temporal heads for the Hindustani short-context study.

The CNN encoder is loaded from a multi-segment CNN best-validation checkpoint and
remains frozen. This module compares small LSTM, TCN, and attention temporal
heads without changing the raw-audio preprocessing, window manifest, or
recording splits.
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train_context_cnn import CANDIDATE_CONFIGS, SmallChromaCNN2D, choose_device, seed_everything
from .train_multi_segment_cnn import (
    CHROMA_BINS,
    FPS,
    MULTI_SEGMENT_BATCH_SIZE,
    MULTI_SEGMENT_MAX_EPOCHS,
    SEGMENTS_PER_RECORDING_PER_EPOCH,
    SegmentDataset,
    evaluate_loss,
    load_table_and_caches,
    make_loader as make_raw_loader,
    metrics_from_probabilities,
    representative_indices,
    training_stats,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPORAL_WIDTH = 64
PITCH_POOL_BINS = 12
HEAD_DROPOUT = 0.25
SUPPORTED_MODELS = ("lstm", "tcn", "attention")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, required=False, default="lstm")
    parser.add_argument("--corpus", choices=("Hindustani",), default="Hindustani")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--encoder-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--durations", type=int, nargs="+", default=[60])
    parser.add_argument(
        "--segments-per-recording-per-epoch",
        type=int,
        default=SEGMENTS_PER_RECORDING_PER_EPOCH,
        help="Number of recording-balanced training draws per recording per epoch.",
    )
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


class EncodedSegmentDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Frozen CNN feature sequences with original manifest row IDs."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        row_indices: np.ndarray,
        recording_ids: np.ndarray,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.row_indices = row_indices.astype(np.int64)
        self.recording_ids = recording_ids.astype(str)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[index]),
            torch.tensor(self.labels[index], dtype=torch.long),
            torch.tensor(self.row_indices[index], dtype=torch.long),
        )


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
        )
        self.norm = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.conv(inputs)
        values = self.norm(values)
        values = F.relu(values)
        values = self.dropout(values)
        return F.relu(values + inputs)


class FrozenCNNTemporalModel(nn.Module):
    """Baseline CNN encoder plus one trainable temporal classification head."""

    def __init__(
        self,
        encoder: SmallChromaCNN2D,
        model_name: str,
        class_count: int,
        dropout: float = HEAD_DROPOUT,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        self.model_name = model_name
        self.projection: nn.Module | None
        if model_name == "attention":
            self.projection = None
            self.attention = nn.Linear(32 * PITCH_POOL_BINS, 1)
            self.temporal = None
            self.tcn_blocks = None
            self.classifier = nn.Linear(32 * PITCH_POOL_BINS, class_count)
        else:
            self.projection = nn.Sequential(
                nn.Linear(32 * PITCH_POOL_BINS, TEMPORAL_WIDTH),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.attention = None
            if model_name == "lstm":
                self.temporal = nn.LSTM(
                    input_size=TEMPORAL_WIDTH,
                    hidden_size=TEMPORAL_WIDTH,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=False,
                )
                self.tcn_blocks = None
            else:
                self.temporal = None
                self.tcn_blocks = nn.ModuleList(
                    ResidualTCNBlock(TEMPORAL_WIDTH, dilation, dropout)
                    for dilation in (1, 2, 4, 8)
                )
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(TEMPORAL_WIDTH, class_count)
        self.dropout = nn.Dropout(dropout)

    def cnn_feature_map(self, inputs: torch.Tensor) -> torch.Tensor:
        self.encoder.eval()
        with torch.no_grad():
            return self.encoder.encode(inputs)

    def cnn_sequence(self, inputs: torch.Tensor) -> torch.Tensor:
        feature_map = self.cnn_feature_map(inputs)
        pooled = F.adaptive_avg_pool2d(
            feature_map,
            (feature_map.shape[2], PITCH_POOL_BINS),
        )
        return pooled.permute(0, 2, 1, 3).flatten(start_dim=2)

    def forward_encoded(self, encoded: torch.Tensor) -> torch.Tensor:
        if self.model_name == "attention":
            weights = self.attention_weights_encoded(encoded)
            pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
            return self.classifier(self.dropout(pooled))

        assert self.projection is not None
        sequence = self.projection(encoded)
        if self.model_name == "lstm":
            assert self.temporal is not None
            outputs, _ = self.temporal(sequence)
        else:
            assert self.tcn_blocks is not None
            outputs = sequence.transpose(1, 2)
            for block in self.tcn_blocks:
                outputs = block(outputs)
            outputs = outputs.transpose(1, 2)
        pooled = outputs.mean(dim=1)
        return self.classifier(self.dropout(pooled))

    def attention_weights_encoded(self, encoded: torch.Tensor) -> torch.Tensor:
        """Return normalized temporal weights for the attention head."""

        if self.model_name != "attention" or self.attention is None:
            raise ValueError("Attention weights are only available for the attention head")
        scores = self.attention(encoded).squeeze(-1)
        return torch.softmax(scores, dim=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_encoded(self.cnn_sequence(inputs))


def make_encoded_loader(
    dataset: EncodedSegmentDataset,
    seed: int,
    balanced: bool,
    segments_per_recording_per_epoch: int = SEGMENTS_PER_RECORDING_PER_EPOCH,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    indices = np.arange(len(dataset), dtype=np.int64)
    if balanced:
        counts = pd.Series(dataset.recording_ids).value_counts()
        weights = np.asarray(
            [1.0 / float(counts[dataset.recording_ids[index]]) for index in indices],
            dtype=np.float64,
        )
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=max(1, len(counts) * segments_per_recording_per_epoch),
            replacement=True,
            generator=generator,
        )
        return DataLoader(dataset, batch_size=MULTI_SEGMENT_BATCH_SIZE, sampler=sampler)
    sampler = torch.utils.data.SubsetRandomSampler(indices.tolist(), generator=generator)
    return DataLoader(dataset, batch_size=MULTI_SEGMENT_BATCH_SIZE, sampler=sampler)


def encode_segments(
    encoder: SmallChromaCNN2D,
    raw_dataset: SegmentDataset,
    indices: np.ndarray,
    seed: int,
    device: torch.device,
) -> EncodedSegmentDataset:
    loader = make_raw_loader(
        raw_dataset,
        indices,
        raw_dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed,
        balanced=False,
    )
    encoder.eval()
    feature_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    index_rows: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y, batch_indices in loader:
            feature_map = encoder.encode(batch_x.to(device))
            pooled = F.adaptive_avg_pool2d(
                feature_map,
                (feature_map.shape[2], PITCH_POOL_BINS),
            )
            sequence = pooled.permute(0, 2, 1, 3).flatten(start_dim=2)
            feature_rows.append(sequence.cpu().numpy().astype(np.float32))
            label_rows.append(batch_y.numpy())
            index_rows.append(batch_indices.numpy())
    features = np.concatenate(feature_rows)
    labels = np.concatenate(label_rows)
    row_indices = np.concatenate(index_rows)
    order = np.argsort(row_indices)
    return EncodedSegmentDataset(
        features[order],
        labels[order],
        row_indices[order],
        raw_dataset.recording_ids[row_indices[order]],
    )


def evaluate_encoded(
    model: FrozenCNNTemporalModel,
    loader: DataLoader,
    table: pd.DataFrame,
    class_names: list[str],
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y, batch_indices in loader:
            logits = model.forward_encoded(batch_x.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch_y.numpy())
            row_indices.append(batch_indices.numpy())
    probs = np.concatenate(probabilities)
    y_true = np.concatenate(labels)
    rows = np.concatenate(row_indices)
    segment_metrics = metrics_from_probabilities(probs, y_true, len(class_names))
    recording_ids = table["recording_id"].astype(str).to_numpy()[rows]
    recording_probs: list[np.ndarray] = []
    recording_labels: list[int] = []
    recording_names: list[str] = []
    for recording_id in sorted(set(recording_ids)):
        mask = recording_ids == recording_id
        recording_probs.append(probs[mask].mean(axis=0))
        recording_labels.append(int(y_true[mask][0]))
        recording_names.append(recording_id)
    rec_probs = np.stack(recording_probs)
    rec_labels = np.asarray(recording_labels, dtype=np.int64)
    recording_metrics = metrics_from_probabilities(rec_probs, rec_labels, len(class_names))
    return recording_metrics, segment_metrics, rec_probs, rec_labels, np.asarray(recording_names)


def train_epoch(
    model: FrozenCNNTemporalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    model.encoder.eval()
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    for batch_x, batch_y, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model.forward_encoded(batch_x.to(device)), batch_y.to(device))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def optimizer_state_on_cpu(state: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    for values in result.get("state", {}).values():
        for key, value in list(values.items()):
            if isinstance(value, torch.Tensor):
                values[key] = value.detach().cpu()
    return result


def fit_candidate(
    model: FrozenCNNTemporalModel,
    train_data: EncodedSegmentDataset,
    validation_data: EncodedSegmentDataset,
    table: pd.DataFrame,
    class_names: list[str],
    config: dict[str, float],
    seed: int,
    device: torch.device,
    segments_per_recording_per_epoch: int = SEGMENTS_PER_RECORDING_PER_EPOCH,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], float, list[dict[str, Any]]]:
    seed_everything(seed)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    train_loader = make_encoded_loader(
        train_data,
        seed,
        balanced=True,
        segments_per_recording_per_epoch=segments_per_recording_per_epoch,
    )
    train_eval_loader = make_encoded_loader(train_data, seed, balanced=False)
    validation_loader = make_encoded_loader(validation_data, seed, balanced=False)
    best_key: tuple[float, float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_optimizer_state: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    start = time.perf_counter()
    for epoch in range(1, MULTI_SEGMENT_MAX_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        train_recording, train_segment, _, _, _ = evaluate_encoded(
            model, train_eval_loader, table, class_names, device
        )
        validation_recording, validation_segment, _, _, _ = evaluate_encoded(
            model, validation_loader, table, class_names, device
        )
        validation_loss = evaluate_loss_encoded(model, validation_loader, device)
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
        raise RuntimeError("No temporal-head validation checkpoint was saved")
    model.load_state_dict(best_state)
    train_metrics = evaluate_encoded(model, train_eval_loader, table, class_names, device)[0]
    validation_metrics = evaluate_encoded(model, validation_loader, table, class_names, device)[0]
    selected = {
        **config,
        "best_epoch": best_epoch,
        "max_epochs": MULTI_SEGMENT_MAX_EPOCHS,
        "patience": 5,
        "batch_size": MULTI_SEGMENT_BATCH_SIZE,
        "dropout": HEAD_DROPOUT,
        "state_dict": best_state,
        "optimizer_state_dict": best_optimizer_state,
    }
    return selected, train_metrics, validation_metrics, time.perf_counter() - start, history


def evaluate_loss_encoded(
    model: FrozenCNNTemporalModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch_x, batch_y, _ in loader:
            total += float(criterion(model.forward_encoded(batch_x.to(device)), batch_y.to(device)).cpu())
            count += int(batch_y.shape[0])
    return total / max(count, 1)


def prediction_rows(
    table: pd.DataFrame,
    row_indices: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> list[dict[str, Any]]:
    ordered = np.argsort(probabilities, axis=1)[:, ::-1][:, :3]
    rows: list[dict[str, Any]] = []
    for position, row_index in enumerate(row_indices):
        source = table.iloc[int(row_index)]
        top = ordered[position]
        values = probabilities[position]
        rows.append(
            {
                "segment_id": str(source["segment_id"]),
                "recording_id": str(source["recording_id"]),
                "window_index": int(source["segment_index"]),
                "start_sec": float(source["start_sec"]),
                "duration_sec": int(source["duration_sec"]),
                "recording_duration_sec": float(source["recording_duration_sec"]),
                "true_raga": class_names[int(labels[position])],
                "predicted_raga": class_names[int(top[0])],
                "predicted_confidence": float(values[top[0]]),
                "top1_raga": class_names[int(top[0])],
                "top1_probability": float(values[top[0]]),
                "top2_raga": class_names[int(top[1])],
                "top2_probability": float(values[top[1]]),
                "top3_raga": class_names[int(top[2])],
                "top3_probability": float(values[top[2]]),
            }
        )
    return rows


def recording_prediction_rows(
    table: pd.DataFrame,
    recording_ids: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    duration: int,
) -> list[dict[str, Any]]:
    ordered = np.argsort(probabilities, axis=1)[:, ::-1][:, :3]
    rows: list[dict[str, Any]] = []
    for position, recording_id in enumerate(recording_ids):
        top = ordered[position]
        values = probabilities[position]
        rows.append(
            {
                "recording_id": str(recording_id),
                "duration_sec": duration,
                "true_raga": class_names[int(labels[position])],
                "predicted_raga": class_names[int(top[0])],
                "predicted_confidence": float(values[top[0]]),
                "top1_raga": class_names[int(top[0])],
                "top1_probability": float(values[top[0]]),
                "top2_raga": class_names[int(top[1])],
                "top2_probability": float(values[top[1]]),
                "top3_raga": class_names[int(top[2])],
                "top3_probability": float(values[top[2]]),
            }
        )
    return rows


def plot_confusion(
    output_dir: Path,
    matrices: dict[int, np.ndarray],
    class_names: list[str],
    model_name: str,
) -> None:
    figure, axes = plt.subplots(1, len(matrices), figsize=(22, 6), constrained_layout=True)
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
    figure.colorbar(image, ax=axes.tolist(), label="Test recordings", shrink=0.8)
    figure.suptitle(f"Hindustani CNN-{model_name.upper()} confusion matrices")
    figure.savefig(output_dir / f"confusion_matrix_{model_name}.png", dpi=180)
    plt.close(figure)


def load_encoder(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SmallChromaCNN2D, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    encoder = SmallChromaCNN2D(config["num_classes"], float(config["dropout"])).to(device)
    encoder.load_state_dict(checkpoint["model_state_dict"], strict=True)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder, checkpoint


def run_self_tests() -> None:
    for model_name in SUPPORTED_MODELS:
        encoder = SmallChromaCNN2D(30, HEAD_DROPOUT)
        model = FrozenCNNTemporalModel(encoder, model_name, 30).cpu()
        inputs = torch.randn(2, 60 * FPS, CHROMA_BINS)
        logits = model(inputs)
        if tuple(logits.shape) != (2, 30):
            raise AssertionError(f"Unexpected {model_name} output shape: {logits.shape}")
        loss = logits.square().mean()
        loss.backward()
        if any(parameter.grad is not None for parameter in model.encoder.parameters()):
            raise AssertionError(f"Frozen encoder received gradients for {model_name}")
        if not any(
            parameter.grad is not None
            for name, parameter in model.named_parameters()
            if not name.startswith("encoder.") and parameter.requires_grad
        ):
            raise AssertionError(f"Trainable temporal head received no gradients for {model_name}")
        print(f"{model_name}: shape and frozen-gradient checks passed")


def run(args: argparse.Namespace) -> None:
    if args.self_test:
        run_self_tests()
        return
    if set(args.durations) - {15, 30, 60, 120}:
        raise ValueError("Supported durations are 15, 30, 60, and 120 seconds")
    if args.segments_per_recording_per_epoch < 1:
        raise ValueError("--segments-per-recording-per-epoch must be positive")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / "Hindustani_multi_segment_v1"
    encoder_checkpoint_dir = args.encoder_checkpoint_dir or PROJECT_ROOT / "checkpoints" / "multi_segment_cnn" / "Hindustani"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / f"cnn_{args.model}" / "Hindustani"
    checkpoint_dir = args.checkpoint_dir or PROJECT_ROOT / "checkpoints" / f"cnn_{args.model}" / "Hindustani"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    seed_everything(args.seed)
    summary_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    recording_metric_rows: list[dict[str, Any]] = []
    segment_metric_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    test_segment_predictions: list[dict[str, Any]] = []
    test_recording_predictions: list[dict[str, Any]] = []
    matrices: dict[int, np.ndarray] = {}
    class_names: list[str] | None = None

    for duration in sorted(set(args.durations)):
        table, caches, duration_classes = load_table_and_caches(input_dir, duration)
        checkpoint_path = encoder_checkpoint_dir / f"duration_{duration}s.pt"
        encoder, encoder_checkpoint = load_encoder(checkpoint_path, device)
        duration_class_names = encoder_checkpoint["model_config"]["class_names"]
        if class_names is None:
            class_names = duration_class_names
        if duration_classes != class_names:
            raise ValueError("Manifest classes do not match encoder checkpoint classes")
        class_to_index = {name: index for index, name in enumerate(class_names)}
        train_indices = np.flatnonzero(table["split"].eq("train").to_numpy())
        validation_indices = np.flatnonzero(table["split"].eq("validation").to_numpy())
        test_indices = np.flatnonzero(table["split"].eq("test").to_numpy())
        table_recording_ids = table["recording_id"].astype(str).to_numpy()
        selection_train_indices = representative_indices(
            train_indices,
            table_recording_ids,
            max_segments_per_recording=args.segments_per_recording_per_epoch,
        )
        selection_validation_indices = representative_indices(
            validation_indices,
            table_recording_ids,
            max_segments_per_recording=args.segments_per_recording_per_epoch,
        )
        mean = np.asarray(encoder_checkpoint["normalization_mean"], dtype=np.float32)
        std = np.asarray(encoder_checkpoint["normalization_std"], dtype=np.float32)
        raw_dataset = SegmentDataset(table, caches, mean, std, class_to_index, duration)
        LOGGER.info("%s %ds: encoding frozen CNN features", args.model, duration)
        selected_train = encode_segments(encoder, raw_dataset, selection_train_indices, args.seed, device)
        selected_validation = encode_segments(encoder, raw_dataset, selection_validation_indices, args.seed, device)
        test_data = encode_segments(encoder, raw_dataset, test_indices, args.seed, device)

        selected_model: FrozenCNNTemporalModel | None = None
        selected_config: dict[str, Any] | None = None
        selected_train_metrics: dict[str, float] | None = None
        selected_validation_metrics: dict[str, float] | None = None
        selected_fit_time = 0.0
        for candidate_index, candidate in enumerate(CANDIDATE_CONFIGS[:2]):
            model_encoder = SmallChromaCNN2D(len(class_names), HEAD_DROPOUT).to(device)
            model_encoder.load_state_dict(encoder.state_dict())
            model = FrozenCNNTemporalModel(model_encoder, args.model, len(class_names)).to(device)
            config, train_metrics, validation_metrics, fit_time, history = fit_candidate(
                model,
                selected_train,
                selected_validation,
                table,
                class_names,
                candidate,
                args.seed + duration + candidate_index,
                device,
                args.segments_per_recording_per_epoch,
            )
            for row in history:
                history_rows.append({"duration_sec": duration, "candidate_index": candidate_index, "selected": 0, **row})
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
            if selected_config is None or key > (
                selected_validation_metrics["macro_f1"],
                selected_validation_metrics["top1_accuracy"],
                selected_validation_metrics["top3_accuracy"],
                -int(selected_config["candidate_index"]),
            ):
                selected_model = model
                selected_config = {**config, "candidate_index": candidate_index}
                selected_train_metrics = train_metrics
                selected_validation_metrics = validation_metrics
                selected_fit_time = fit_time
        assert selected_model is not None
        assert selected_config is not None
        assert selected_train_metrics is not None and selected_validation_metrics is not None
        for row in tuning_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["candidate_index"] == selected_config["candidate_index"])
        for row in history_rows:
            if row["duration_sec"] == duration:
                row["selected"] = int(row["candidate_index"] == selected_config["candidate_index"])

        test_loader = make_encoded_loader(test_data, args.seed, balanced=False)
        start = time.perf_counter()
        test_recording, test_segment, recording_probs, recording_true, recording_ids = evaluate_encoded(
            selected_model, test_loader, table, class_names, device
        )
        head_inference_time = time.perf_counter() - start
        raw_test_loader = make_raw_loader(
            raw_dataset,
            test_indices,
            raw_dataset.recording_ids,
            MULTI_SEGMENT_BATCH_SIZE,
            args.seed,
            balanced=False,
        )
        selected_model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            for batch_x, _, _ in raw_test_loader:
                _ = selected_model(batch_x.to(device))
        end_to_end_inference_time = time.perf_counter() - start
        prediction_loader = make_encoded_loader(test_data, args.seed, balanced=False)
        selected_model.eval()
        probabilities: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        row_indices: list[np.ndarray] = []
        with torch.no_grad():
            for batch_x, batch_y, batch_indices in prediction_loader:
                probabilities.append(torch.softmax(selected_model.forward_encoded(batch_x.to(device)), dim=1).cpu().numpy())
                labels.append(batch_y.numpy())
                row_indices.append(batch_indices.numpy())
        segment_probs = np.concatenate(probabilities)
        segment_labels = np.concatenate(labels)
        segment_rows = np.concatenate(row_indices)
        test_segment_predictions.extend(prediction_rows(table, segment_rows, segment_probs, segment_labels, class_names))
        test_recording_predictions.extend(recording_prediction_rows(table, recording_ids, recording_probs, recording_true, class_names, duration))
        matrix = confusion_matrix(recording_true, np.argmax(recording_probs, axis=1), labels=np.arange(len(class_names)))
        matrices[duration] = matrix
        for true_index, true_name in enumerate(class_names):
            for predicted_index, predicted_name in enumerate(class_names):
                if matrix[true_index, predicted_index]:
                    matrix_rows.append({"duration_sec": duration, "true_raga": true_name, "predicted_raga": predicted_name, "count": int(matrix[true_index, predicted_index])})
        recalls = recall_score(recording_true, np.argmax(recording_probs, axis=1), labels=np.arange(len(class_names)), average=None, zero_division=0)
        for name, value in zip(class_names, recalls):
            recall_rows.append({"duration_sec": duration, "raga_name": name, "recall": float(value)})
        train_loader = make_encoded_loader(selected_train, args.seed, balanced=False)
        validation_loader = make_encoded_loader(selected_validation, args.seed, balanced=False)
        train_recording, train_segment, _, _, _ = evaluate_encoded(selected_model, train_loader, table, class_names, device)
        validation_recording, validation_segment, _, _, _ = evaluate_encoded(selected_model, validation_loader, table, class_names, device)
        for split_name, metrics, segment_metrics, n_segments, n_recordings in (
            ("train", train_recording, train_segment, len(selection_train_indices), table.iloc[selection_train_indices]["recording_id"].nunique()),
            ("validation", validation_recording, validation_segment, len(selection_validation_indices), table.iloc[selection_validation_indices]["recording_id"].nunique()),
            ("test", test_recording, test_segment, len(test_indices), table.iloc[test_indices]["recording_id"].nunique()),
        ):
            recording_metric_rows.append({"baseline": f"cnn_{args.model}", "corpus": args.corpus, "model": f"cnn_{args.model}", "duration_sec": duration, "split": split_name, "evaluation_unit": "recording", "n_segments": n_segments, "n_recordings": n_recordings, **metrics})
            segment_metric_rows.append({"baseline": f"cnn_{args.model}", "corpus": args.corpus, "model": f"cnn_{args.model}", "duration_sec": duration, "split": split_name, "evaluation_unit": "segment", "n_segments": n_segments, "n_recordings": n_recordings, **segment_metrics})
        total_parameters = sum(parameter.numel() for parameter in selected_model.parameters())
        trainable_parameters = sum(parameter.numel() for parameter in selected_model.parameters() if parameter.requires_grad)
        summary_rows.append({
            "model": f"cnn_{args.model}",
            "corpus": args.corpus,
            "duration_sec": duration,
            "encoder_checkpoint": str(checkpoint_path),
            "selected_learning_rate": selected_config["learning_rate"],
            "selected_weight_decay": selected_config["weight_decay"],
            "best_epoch": selected_config["best_epoch"],
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "selected_fit_time_sec": selected_fit_time,
            "head_inference_time_sec": head_inference_time,
            "end_to_end_inference_time_sec": end_to_end_inference_time,
            "inference_ms_per_segment": end_to_end_inference_time / max(len(test_indices), 1) * 1000.0,
            "test_macro_f1": test_recording["macro_f1"],
            "test_top1_accuracy": test_recording["top1_accuracy"],
            "test_top3_accuracy": test_recording["top3_accuracy"],
            "test_segment_macro_f1": test_segment["macro_f1"],
            "test_segment_top1_accuracy": test_segment["top1_accuracy"],
            "test_segment_top3_accuracy": test_segment["top3_accuracy"],
        })
        if args.model == "attention":
            projection_config = "none; attention operates on 384-d per-timestep features"
            temporal_head_config = "Linear(384,1) scalar scorer with softmax over time"
            pooling_config = "attention-weighted temporal average"
            classifier_config = "Linear(384, 30)"
        else:
            projection_config = "Linear(384, 64) -> ReLU -> Dropout(0.25)"
            temporal_head_config = (
                "LSTM(64,64,batch_first=True)"
                if args.model == "lstm"
                else "four residual Conv1d blocks, channels=64, kernel=3, dilations=1,2,4,8"
            )
            pooling_config = "mean over temporal outputs"
            classifier_config = "Linear(64, 30)"
        temporal_model_config = {
            "model_name": args.model,
            "encoder": "SmallChromaCNN2D",
            "encoder_is_frozen": True,
            "encoder_feature_method": "model.encoder.encode(x)",
            "pitch_pool_bins": PITCH_POOL_BINS,
            "projection": projection_config,
            "temporal_head": temporal_head_config,
            "pooling": pooling_config,
            "classifier": classifier_config,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
        }
        torch.save({
            "model_state_dict": {name: value.detach().cpu() for name, value in selected_config["state_dict"].items()},
            "optimizer_state_dict": selected_config["optimizer_state_dict"],
            "epoch": int(selected_config["best_epoch"]),
            "validation_macro_f1": float(selected_validation_metrics["macro_f1"]),
            "duration": duration,
            "seed": args.seed,
            "class_to_index": class_to_index,
            "model_config": temporal_model_config,
            "feature_config": encoder_checkpoint["feature_config"],
            "split_path": str(input_dir / "segments_manifest.csv"),
            "encoder_checkpoint_path": str(checkpoint_path),
            "encoder_state_source": "model_state_dict",
            "selected_config": {
                key: value
                for key, value in selected_config.items()
                if key not in {"state_dict", "optimizer_state_dict"}
            },
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "training_history": [row for row in history_rows if row["duration_sec"] == duration and row["candidate_index"] == selected_config["candidate_index"]],
        }, checkpoint_dir / f"duration_{duration}s.pt")
        LOGGER.info("%s %ds: recording Macro-F1 %.3f; Top-1 %.3f; Top-3 %.3f", args.model, duration, test_recording["macro_f1"], test_recording["top1_accuracy"], test_recording["top3_accuracy"])

    assert class_names is not None
    pd.DataFrame(summary_rows).to_csv(output_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(recording_metric_rows).to_csv(output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(segment_metric_rows).to_csv(output_dir / "segment_metrics_by_split.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output_dir / "validation_tuning.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(output_dir / "per_raga_recall.csv", index=False)
    pd.DataFrame(test_segment_predictions).to_csv(output_dir / "test_predictions.csv", index=False)
    pd.DataFrame(test_recording_predictions).to_csv(output_dir / "test_recording_predictions.csv", index=False)
    plot_confusion(output_dir, matrices, class_names, args.model)
    run_config = {
        "model": args.model,
        "corpus": args.corpus,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "encoder_checkpoint_dir": str(encoder_checkpoint_dir),
        "encoder_state_source": "model_state_dict (best validation CNN state)",
        "encoder_frozen": True,
        "selection_policy": "four representative windows per recording for validation tuning; all windows for test evaluation and recording aggregation",
        "segments_per_recording_per_epoch": args.segments_per_recording_per_epoch,
        "batch_size": MULTI_SEGMENT_BATCH_SIZE,
        "seed": args.seed,
        "device": str(device),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__},
        "durations_sec": sorted(set(args.durations)),
        "outputs": ["baseline_summary.csv", "metrics_by_split.csv", "segment_metrics_by_split.csv", "training_history.csv", "validation_tuning.csv", "confusion_matrices.csv", f"confusion_matrix_{args.model}.png", "per_raga_recall.csv", "test_predictions.csv", "test_recording_predictions.csv"],
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
