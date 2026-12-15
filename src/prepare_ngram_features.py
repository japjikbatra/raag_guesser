"""Prepare tonic-relative pitch-event sequences for the n-gram baseline.

The sequence is built from the official pitch and fine-tuned tonic sidecars.
Pitch is quantized to 10-cent bins within the tonic-relative octave, and
consecutive equal pitch bins are represented as one event. Unvoiced gaps are
represented by ``REST``. The first four non-overlapping windows are kept for
each recording and duration; all windows inherit the recording-level split.

This is a compact phrase-like representation, not an attempt to reproduce a
paper's unspecified feature schema exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from .prepare_baseline import read_pitch_file, read_tonic
from .prepare_context_v2 import PROJECT_ROOT, pitch_excerpt


LOGGER = logging.getLogger(__name__)
DURATIONS = (15, 30, 60, 120)
MAX_WINDOWS = 4
PITCH_BINS_PER_OCTAVE = 120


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


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "example_id",
        "recording_id",
        "corpus",
        "raga_id",
        "raga_name",
        "split",
        "duration_sec",
        "window_index",
        "start_sec",
        "recording_duration_sec",
        "n_events",
        "n_ngrams",
        "status",
        "sequence",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def event_tokens(
    times: np.ndarray,
    pitches: np.ndarray,
    tonic_hz: float,
    start_sec: float,
    duration_sec: int,
) -> list[str]:
    excerpt = pitch_excerpt(times, pitches, tonic_hz, start_sec, duration_sec)
    tokens: list[str] = []
    for value in excerpt["event_token_bin"]:
        value = int(value)
        if value < 0:
            tokens.append("REST")
        else:
            tokens.append(f"P{value % PITCH_BINS_PER_OCTAVE:03d}")
    return tokens


def run(args: argparse.Namespace) -> None:
    if args.max_windows < 1:
        raise ValueError("--max-windows must be positive")
    output_dir = args.output_dir or PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_ngram_v1"
    context_dir = PROJECT_ROOT / "data" / "processed" / f"{args.corpus}_context_v2"
    manifest = read_manifest(context_dir / "manifest.csv")

    recordings: dict[str, dict[str, str]] = {}
    for row in manifest:
        recordings.setdefault(row["recording_id"], row)

    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    for number, recording in enumerate(sorted(recordings.values(), key=lambda row: row["recording_id"]), 1):
        recording_id = recording["recording_id"]
        available = float(recording["available_duration_sec"])
        try:
            times, pitches = read_pitch_file(PROJECT_ROOT / recording["pitch_path"])
            tonic_hz = read_tonic(PROJECT_ROOT / recording["tonic_path"])
            for duration in DURATIONS:
                count = min(args.max_windows, int(available // duration))
                for window_index in range(count):
                    start_sec = float(window_index * duration)
                    tokens = event_tokens(times, pitches, tonic_hz, start_sec, duration)
                    n_ngrams = max(0, len(tokens) - 3 + 1)
                    rows.append(
                        {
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
                            "n_events": len(tokens),
                            "n_ngrams": n_ngrams,
                            "status": "ok" if n_ngrams > 0 else "no_ngrams",
                            "sequence": " ".join(tokens),
                        }
                    )
        except Exception as error:  # preserve all failures for inspection
            errors.append({"recording_id": recording_id, "error": repr(error)})
        if number % 25 == 0 or number == len(recordings):
            LOGGER.info("[%d/%d] %s", number, len(recordings), recording_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "feature_table.csv", rows)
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
        "pitch_source": "official .pitch sidecar",
        "tonic_source": "official .tonicFine sidecar",
        "tokenization": "10-cent tonic-relative pitch-event bins folded into one octave; REST for unvoiced gaps",
        "n_gram_size": 3,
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
