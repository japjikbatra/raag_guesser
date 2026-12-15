"""Prepare up to four fixed pitch12 windows per recording.

This is the multi-window control for Baseline 1. It uses the official pitch
and fine-tuned tonic sidecars, preserves the existing recording-level split,
and writes a small human-readable feature table.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from .prepare_baseline import normalized_histogram, read_pitch_file, read_tonic
from .prepare_context_v2 import PROJECT_ROOT


LOGGER = logging.getLogger(__name__)
DURATIONS = (15, 30, 60, 120)
MAX_WINDOWS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--max-windows", type=int, default=MAX_WINDOWS)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "example_id", "recording_id", "corpus", "raga_id", "raga_name", "split",
        "duration_sec", "window_index", "start_sec", "recording_duration_sec",
        "voiced_fraction", "voiced_frames", "status",
    ] + [f"pitch12_{index:03d}" for index in range(12)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    if args.max_windows < 1:
        raise ValueError("--max-windows must be positive")
    output_dir = args.output_dir or PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_baseline_1_1"
    context_dir = PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_context_v2"
    manifest = read_manifest(context_dir / "manifest.csv")
    recordings: dict[str, dict[str, str]] = {}
    for row in manifest:
        recordings.setdefault(row["recording_id"], row)

    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    ordered = sorted(recordings.values(), key=lambda row: row["recording_id"])
    for number, recording in enumerate(ordered, 1):
        recording_id = recording["recording_id"]
        available = float(recording["available_duration_sec"])
        try:
            times, pitches = read_pitch_file(PROJECT_ROOT / recording["pitch_path"])
            tonic_hz = read_tonic(PROJECT_ROOT / recording["tonic_path"])
            for duration in DURATIONS:
                count = min(args.max_windows, int(available // duration))
                for window_index in range(count):
                    start_sec = float(window_index * duration)
                    histogram, voiced_fraction, voiced_frames = normalized_histogram(
                        times, pitches, tonic_hz, start_sec, duration
                    )
                    status = "ok" if voiced_frames > 0 else "no_voiced_pitch"
                    row: dict[str, object] = {
                        "example_id": f"{recording_id}_{duration}_{window_index:02d}",
                        "recording_id": recording_id,
                        "corpus": recording["corpus"],
                        "raga_id": recording["raga_id"],
                        "raga_name": recording["raga_name"],
                        "split": recording["split"],
                        "duration_sec": duration,
                        "window_index": window_index,
                        "start_sec": f"{start_sec:.6f}",
                        "recording_duration_sec": f"{available:.6f}",
                        "voiced_fraction": f"{voiced_fraction:.6f}",
                        "voiced_frames": voiced_frames,
                        "status": status,
                    }
                    row.update({f"pitch12_{index:03d}": float(value) for index, value in enumerate(histogram)})
                    rows.append(row)
        except Exception as error:
            errors.append({"recording_id": recording_id, "error": repr(error)})
        if number % 25 == 0 or number == len(ordered):
            LOGGER.info("[%d/%d] %s", number, len(ordered), recording_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_table(output_dir / "feature_table.csv", rows)
    with (output_dir / "errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["recording_id", "error"])
        writer.writeheader()
        writer.writerows(errors)
    metadata = {
        "corpus": args.corpus,
        "seed": args.seed,
        "durations_sec": list(DURATIONS),
        "max_windows_per_recording": args.max_windows,
        "window_policy": "first non-overlapping windows from the beginning of each recording",
        "feature_group": "12-bin tonic-relative pitch histogram",
        "pitch_source": "official .pitch sidecar",
        "tonic_source": "official .tonicFine sidecar",
        "recording_split_policy": "all windows inherit the complete recording split",
        "n_rows": len(rows),
        "n_recordings": len(recordings),
        "n_errors": len(errors),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d windows and %d errors to %s", len(rows), len(errors), output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
