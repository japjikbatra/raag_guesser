"""Export temporal attention weights from a saved Hindustani attention checkpoint.

This is an evaluation-only diagnostic. It does not retrain the model or alter
the existing attention results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .train_context_cnn import SmallChromaCNN2D, choose_device, seed_everything
from .train_multi_segment_cnn import (
    CHROMA_BINS,
    FPS,
    MULTI_SEGMENT_BATCH_SIZE,
    SegmentDataset,
    load_table_and_caches,
    make_loader as make_raw_loader,
)
from .train_temporal_heads import FrozenCNNTemporalModel, load_encoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--encoder-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def encode_test_features(
    encoder: SmallChromaCNN2D,
    dataset: SegmentDataset,
    indices: np.ndarray,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    loader = make_raw_loader(
        dataset,
        indices,
        dataset.recording_ids,
        MULTI_SEGMENT_BATCH_SIZE,
        seed=seed,
        balanced=False,
    )
    feature_rows: list[np.ndarray] = []
    index_rows: list[np.ndarray] = []
    encoder.eval()
    with torch.no_grad():
        for batch_x, _, batch_indices in loader:
            feature_map = encoder.encode(batch_x.to(device))
            pooled = torch.nn.functional.adaptive_avg_pool2d(
                feature_map,
                (feature_map.shape[2], 12),
            )
            sequence = pooled.permute(0, 2, 1, 3).flatten(start_dim=2)
            feature_rows.append(sequence.cpu().numpy().astype(np.float32))
            index_rows.append(batch_indices.numpy())
    features = np.concatenate(feature_rows)
    row_indices = np.concatenate(index_rows)
    order = np.argsort(row_indices)
    return features[order], row_indices[order]


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    input_dir = args.input_dir or PROJECT_ROOT / "data" / "processed" / "Hindustani_multi_segment_v1"
    encoder_checkpoint_dir = args.encoder_checkpoint_dir or PROJECT_ROOT / "checkpoints" / "multi_segment_cnn" / "Hindustani"
    checkpoint_path = args.checkpoint or PROJECT_ROOT / "checkpoints" / "cnn_attention" / "Hindustani" / f"duration_{args.duration}s.pt"
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "final" / "cnn_attention" / "Hindustani"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    seed_everything(args.seed)

    table, caches, class_names = load_table_and_caches(input_dir, args.duration)
    test_indices = np.flatnonzero(table["split"].eq("test").to_numpy())
    encoder_checkpoint_path = encoder_checkpoint_dir / f"duration_{args.duration}s.pt"
    encoder, encoder_checkpoint = load_encoder(encoder_checkpoint_path, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = FrozenCNNTemporalModel(encoder, "attention", len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    mean = np.asarray(encoder_checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(encoder_checkpoint["normalization_std"], dtype=np.float32)
    dataset = SegmentDataset(
        table,
        caches,
        mean,
        std,
        {name: index for index, name in enumerate(class_names)},
        args.duration,
    )
    features, row_indices = encode_test_features(encoder, dataset, test_indices, device, args.seed)
    encoded_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(row_indices),
    )
    loader = DataLoader(encoded_dataset, batch_size=MULTI_SEGMENT_BATCH_SIZE, shuffle=False)
    weights_rows: list[np.ndarray] = []
    with torch.no_grad():
        for batch_features, _ in loader:
            weights_rows.append(model.attention_weights_encoded(batch_features.to(device)).cpu().numpy())
    weights = np.concatenate(weights_rows).astype(np.float32)

    relative_times = (np.arange(weights.shape[1], dtype=np.float32) + 0.5) * (
        float(args.duration) / weights.shape[1]
    )
    np.savez_compressed(
        output_dir / "test_attention_weights.npz",
        row_indices=row_indices.astype(np.int64),
        weights=weights,
        relative_time_sec=relative_times,
    )

    top_k = min(args.top_k, weights.shape[1])
    summary_rows: list[dict[str, object]] = []
    for position, row_index in enumerate(row_indices):
        source = table.iloc[int(row_index)]
        top_indices = np.argsort(weights[position])[::-1][:top_k]
        for rank, timestep in enumerate(top_indices, start=1):
            summary_rows.append(
                {
                    "segment_id": str(source["segment_id"]),
                    "recording_id": str(source["recording_id"]),
                    "window_index": int(source["segment_index"]),
                    "start_sec": float(source["start_sec"]),
                    "duration_sec": int(source["duration_sec"]),
                    "attention_rank": rank,
                    "relative_time_sec": float(relative_times[timestep]),
                    "absolute_time_sec": float(source["start_sec"] + relative_times[timestep]),
                    "attention_weight": float(weights[position, timestep]),
                }
            )
    pd.DataFrame(summary_rows).to_csv(output_dir / "attention_top_times.csv", index=False)
    (output_dir / "attention_export_config.json").write_text(
        json.dumps(
            {
                "duration_sec": args.duration,
                "checkpoint": str(checkpoint_path),
                "encoder_checkpoint": str(encoder_checkpoint_path),
                "encoder_state_source": "multi_segment_cnn model_state_dict",
                "n_test_segments": int(len(row_indices)),
                "n_attention_steps": int(weights.shape[1]),
                "device": str(device),
                "seed": args.seed,
                "outputs": ["test_attention_weights.npz", "attention_top_times.csv"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Exported attention weights for {len(row_indices)} test windows to {output_dir}")


if __name__ == "__main__":
    main()
