"""Create representative chromagram heatmaps from a context-v2 cache.

This script reads existing NPZ feature caches. It does not decode audio or
recompute any features.

Run from the repository root::

    ./.venv/bin/python -m src.plot_context_chromagrams
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "processed" / "Hindustani_context_v2"
SAMPLE_RATE = 22_050
HOP_LENGTH = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seconds", type=int, default=60)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_samples(rows: list[dict[str, str]], per_split: int = 2) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for split in ("train", "validation", "test"):
        seen_ragas: set[str] = set()
        candidates = sorted(
            (
                row
                for row in rows
                if row["split"] == split
                and row["requested_duration_sec"] == "120"
                and row["common_eligible"] == "1"
            ),
            key=lambda row: (row["raga_name"], row["recording_id"]),
        )
        for row in candidates:
            if row["raga_name"] in seen_ragas:
                continue
            selected.append(row)
            seen_ragas.add(row["raga_name"])
            if len(seen_ragas) >= per_split:
                break
    return selected


def load_chroma(root: Path, recording_id: str, seconds: int) -> tuple[np.ndarray, np.ndarray]:
    path = root / "recordings" / f"{recording_id}.npz"
    with np.load(path, allow_pickle=False) as cache:
        times = cache["frame_times_sec"]
        frame_mask = times < seconds
        chroma = cache["chroma120"][frame_mask].T
        selected_times = times[frame_mask]
    display = librosa.power_to_db(chroma, ref=np.max, top_db=60)
    return display, selected_times


def plot_samples(root: Path, rows: list[dict[str, str]], seconds: int) -> Path:
    figure, axes = plt.subplots(
        2, 3, figsize=(18, 8), sharey=True, constrained_layout=True
    )
    for axis, row in zip(axes.flat, rows):
        chroma, times = load_chroma(root, row["recording_id"], seconds)
        image = axis.imshow(
            chroma,
            origin="lower",
            aspect="auto",
            extent=[0, seconds, 0, 120],
            vmin=-60,
            vmax=0,
            cmap="magma",
        )
        axis.set_title(
            f"{row['raga_name']} | {row['split']}\n{row['recording_id'][:8]}"
        )
        axis.set_xlabel("Seconds from anchor")
        axis.set_xlim(0, max(seconds, float(times[-1])))
        axis.set_ylim(0, 120)
    for axis in axes[:, 0]:
        axis.set_ylabel("10-cent bin relative to tonic")
    figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Chroma energy (dB)",
        location="right",
        shrink=0.9,
    )
    figure.suptitle(f"Representative tonic-relative 120-bin chromagrams ({seconds}s)")
    path = root / "chromagram_samples.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_nested(root: Path, row: dict[str, str]) -> Path:
    durations = (15, 30, 60, 120)
    figure, axes = plt.subplots(
        2, 2, figsize=(16, 8), sharey=True, constrained_layout=True
    )
    for axis, seconds in zip(axes.flat, durations):
        chroma, times = load_chroma(root, row["recording_id"], seconds)
        image = axis.imshow(
            chroma,
            origin="lower",
            aspect="auto",
            extent=[0, seconds, 0, 120],
            vmin=-60,
            vmax=0,
            cmap="magma",
        )
        axis.set_title(f"{seconds} seconds")
        axis.set_xlabel("Seconds from anchor")
        axis.set_xlim(0, seconds)
        axis.set_ylim(0, 120)
    for axis in axes[:, 0]:
        axis.set_ylabel("10-cent bin relative to tonic")
    figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Chroma energy (dB)",
        location="right",
        shrink=0.9,
    )
    figure.suptitle(
        f"Nested chromagrams: {row['raga_name']} | {row['recording_id']}"
    )
    path = root / "chromagram_nested_example.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main() -> None:
    args = parse_args()
    rows = read_rows(args.root / "manifest.csv")
    samples = choose_samples(rows)
    if len(samples) != 6:
        raise RuntimeError(f"Expected six eligible sample recordings, found {len(samples)}")
    sample_path = plot_samples(args.root, samples, args.seconds)
    nested_path = plot_nested(args.root, samples[0])
    print(f"Wrote {sample_path}")
    print(f"Wrote {nested_path}")
    print("Samples:")
    for row in samples:
        print(f"  {row['raga_name']} | {row['split']} | {row['recording_id']}")


if __name__ == "__main__":
    main()
