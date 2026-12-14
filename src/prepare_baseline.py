"""Build recording-level splits and tonic-relative 12-bin pitch features.

This module deliberately uses the official pitch and tonic sidecars instead
of decoding the raw audio.  It creates one reproducible anchor per recording
and derives nested 5-, 10-, 20-, 30-, and 60-second examples from that anchor.

Run from the repository root with::

    python -m src.prepare_baseline --corpus Hindustani

Generated files are written below ``data/processed`` which is ignored by the
repository's existing data ignore rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_ROOT = PROJECT_ROOT / "data" / "raw" / "RagaDatasetFeatures"
AUDIO_ROOT = PROJECT_ROOT / "data" / "raw" / "RagaDatasetAudio"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed"

DURATIONS_SECONDS = (5, 10, 20, 30, 60)
MAX_CONTEXT_SECONDS = max(DURATIONS_SECONDS)
PITCH_SUFFIX = ".pitch"
TONIC_SUFFIX = ".tonicFine"


@dataclass(frozen=True)
class Recording:
    """Metadata and source paths for one complete recording."""

    corpus: str
    mbid: str
    raga_id: str
    raga_name: str
    relative_stem: str
    pitch_path: Path
    tonic_path: Path
    audio_path: Path | None
    duration_sec: float
    split: str
    anchor_sec: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        choices=("Hindustani", "Carnatic"),
        default="Hindustani",
        help="Dataset partition to process.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=271,
        help="Seed used for deterministic recording splits and anchors.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the processed-data output directory.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of skipping recordings shorter than 30 seconds.",
    )
    return parser.parse_args()


def stable_unit_interval(key: str) -> float:
    """Return a deterministic value in [0, 1) for a string key."""

    digest = hashlib.sha256(key.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer / float(2**64)


def relative_to_project(path: Path) -> str:
    """Store portable repository-relative paths in generated manifests."""

    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_raga_names(corpus: str) -> dict[str, str]:
    mapping_path = (
        FEATURE_ROOT / corpus / "_info_" / "ragaId_to_ragaName_mapping.json"
    )
    with mapping_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_file_index(root: Path, suffix: str) -> dict[str, list[Path]]:
    """Index files by basename, used only for known archive-layout anomalies."""

    index: dict[str, list[Path]] = defaultdict(list)
    for path in root.rglob(f"*{suffix}"):
        if path.is_file():
            index[path.name].append(path)
    return index


def sidecar_path(
    feature_partition: Path,
    relative_stem: str,
    suffix: str,
    fallback_index: dict[str, list[Path]],
) -> Path:
    """Resolve a sidecar using the official relative path, then a unique fallback."""

    direct = feature_partition / Path(f"{relative_stem}{suffix}")
    if direct.is_file():
        return direct

    basename = f"{Path(relative_stem).name}{suffix}"
    matches = fallback_index.get(basename, [])
    if len(matches) == 1:
        LOGGER.debug("Using fallback sidecar path for %s", relative_stem)
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Missing sidecar: {direct}")
    raise RuntimeError(f"Ambiguous sidecar basename {basename}: {matches}")


def resolve_audio_path(
    audio_partition: Path,
    relative_stem: str,
    audio_index: dict[str, list[Path]],
) -> Path | None:
    direct = audio_partition / Path(f"{relative_stem}.mp3")
    if direct.is_file():
        return direct

    matches = audio_index.get(f"{Path(relative_stem).name}.mp3", [])
    if len(matches) == 1:
        LOGGER.debug("Using fallback audio path for %s", relative_stem)
        return matches[0]
    if len(matches) > 1:
        LOGGER.warning("Ambiguous audio basename for %s", relative_stem)
    return None


def read_pitch_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, delimiter="\t", dtype=np.float64, ndmin=2)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"Expected two columns in pitch file: {path}")

    times = values[:, 0]
    pitches = values[:, 1]
    finite_times = np.isfinite(times)
    if not finite_times.all():
        times = times[finite_times]
        pitches = pitches[finite_times]
    if times.size == 0:
        raise ValueError(f"Pitch file contains no finite timestamps: {path}")
    return times, pitches


def estimate_duration(times: np.ndarray) -> float:
    if times.size == 1:
        return float(times[-1])
    steps = np.diff(times)
    positive_steps = steps[np.isfinite(steps) & (steps > 0)]
    frame_step = float(np.median(positive_steps)) if positive_steps.size else 0.0
    return float(times[-1] + frame_step)


def read_tonic(path: Path) -> float:
    values = np.loadtxt(path, dtype=np.float64, ndmin=1)
    if values.size != 1 or not np.isfinite(values[0]) or values[0] <= 0:
        raise ValueError(f"Expected one positive tonic value: {path}")
    return float(values[0])


def choose_anchor(
    duration_sec: float,
    key: str,
    max_context_seconds: int = MAX_CONTEXT_SECONDS,
) -> float:
    available = max(0.0, duration_sec - max_context_seconds)
    return stable_unit_interval(key) * available


def normalized_histogram(
    times: np.ndarray,
    pitches: np.ndarray,
    tonic_hz: float,
    start_sec: float,
    duration_sec: int,
) -> tuple[np.ndarray, float, int]:
    """Return a normalized 12-bin pitch-class histogram and voicing stats."""

    in_window = (times >= start_sec) & (times < start_sec + duration_sec)
    window_pitches = pitches[in_window]
    finite = np.isfinite(window_pitches)
    voiced = finite & (window_pitches > 0)
    voiced_pitches = window_pitches[voiced]

    total_frames = int(in_window.sum())
    voiced_frames = int(voiced.sum())
    voiced_fraction = voiced_frames / total_frames if total_frames else 0.0

    histogram = np.zeros(12, dtype=np.float32)
    if voiced_frames == 0:
        return histogram, voiced_fraction, voiced_frames

    relative_cents = 1200.0 * np.log2(voiced_pitches / tonic_hz)
    pitch_classes = np.floor(np.mod(relative_cents, 1200.0) / 100.0).astype(int)
    pitch_classes = np.clip(pitch_classes, 0, 11)
    counts = np.bincount(pitch_classes, minlength=12).astype(np.float32)
    histogram = counts / counts.sum()
    return histogram, voiced_fraction, voiced_frames


def read_recording_rows(corpus: str) -> list[dict[str, str]]:
    mapping_path = FEATURE_ROOT / corpus / "_info_" / "path_mbid_ragaid.txt"
    rows: list[dict[str, str]] = []
    with mapping_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3:
                raise ValueError(
                    f"Expected three tab-separated fields at {mapping_path}:{line_number}"
                )
            relative_path, mbid, raga_id = fields
            marker = f"RagaDataset/{corpus}/audio/"
            if marker not in relative_path:
                raise ValueError(f"Unexpected source path at line {line_number}: {relative_path}")
            relative_stem = relative_path.split(marker, maxsplit=1)[1]
            rows.append(
                {
                    "relative_stem": relative_stem,
                    "mbid": mbid,
                    "raga_id": raga_id,
                }
            )
    return rows


def assign_splits(rows: Iterable[dict[str, str]], seed: int) -> dict[str, str]:
    """Assign two validation and two test recordings per class when possible."""

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["raga_id"]].append(row)

    assignments: dict[str, str] = {}
    for raga_id, group in sorted(grouped.items()):
        ordered = sorted(
            group,
            key=lambda row: stable_unit_interval(f"split:{seed}:{row['mbid']}"),
        )
        n_test = min(2, max(1, len(ordered) // 5))
        n_validation = min(2, max(1, len(ordered) // 5))
        if len(ordered) - n_test - n_validation < 1:
            raise ValueError(f"Not enough recordings to split class {raga_id}")
        for row in ordered[:n_test]:
            assignments[row["mbid"]] = "test"
        for row in ordered[n_test : n_test + n_validation]:
            assignments[row["mbid"]] = "validation"
        for row in ordered[n_test + n_validation :]:
            assignments[row["mbid"]] = "train"
    return assignments


def make_recordings(
    corpus: str,
    seed: int,
    max_context_seconds: int = MAX_CONTEXT_SECONDS,
    allow_shorter: bool = False,
) -> tuple[list[Recording], list[dict[str, str]]]:
    names = load_raga_names(corpus)
    rows = read_recording_rows(corpus)
    split_by_mbid = assign_splits(rows, seed)

    feature_partition = FEATURE_ROOT / corpus / "features"
    audio_partition = AUDIO_ROOT / corpus / "audio"
    pitch_index = build_file_index(feature_partition, PITCH_SUFFIX)
    tonic_index = build_file_index(feature_partition, TONIC_SUFFIX)
    audio_index = build_file_index(audio_partition, ".mp3")

    recordings: list[Recording] = []
    skipped: list[dict[str, str]] = []
    for row in rows:
        relative_stem = row["relative_stem"]
        pitch_path = sidecar_path(feature_partition, relative_stem, PITCH_SUFFIX, pitch_index)
        tonic_path = sidecar_path(feature_partition, relative_stem, TONIC_SUFFIX, tonic_index)
        times, _ = read_pitch_file(pitch_path)
        duration_sec = estimate_duration(times)
        if duration_sec < max_context_seconds and not allow_shorter:
            skipped.append(
                {
                    "mbid": row["mbid"],
                    "raga_id": row["raga_id"],
                    "duration_sec": f"{duration_sec:.6f}",
                    "reason": f"shorter_than_{max_context_seconds}_seconds",
                }
            )
            continue

        audio_path = resolve_audio_path(audio_partition, relative_stem, audio_index)
        anchor_sec = choose_anchor(
            duration_sec,
            key=f"anchor:{seed}:{row['mbid']}:{split_by_mbid[row['mbid']]}",
            max_context_seconds=max_context_seconds,
        )
        recordings.append(
            Recording(
                corpus=corpus,
                mbid=row["mbid"],
                raga_id=row["raga_id"],
                raga_name=names.get(row["raga_id"], ""),
                relative_stem=relative_stem,
                pitch_path=pitch_path,
                tonic_path=tonic_path,
                audio_path=audio_path,
                duration_sec=duration_sec,
                split=split_by_mbid[row["mbid"]],
                anchor_sec=anchor_sec,
            )
        )

    if skipped:
        LOGGER.warning("Skipped %d recordings shorter than 30 seconds", len(skipped))
    return recordings, skipped


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(corpus: str, seed: int, output_dir: Path, strict: bool) -> None:
    recordings, skipped = make_recordings(corpus, seed)
    if skipped and strict:
        raise RuntimeError("One or more recordings are shorter than the required 30 seconds")
    if not recordings:
        raise RuntimeError("No eligible recordings found")

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_rows: list[dict[str, object]] = []
    feature_vectors: list[np.ndarray] = []

    for recording in recordings:
        times, pitches = read_pitch_file(recording.pitch_path)
        tonic_hz = read_tonic(recording.tonic_path)
        for duration_sec in DURATIONS_SECONDS:
            histogram, voiced_fraction, voiced_frames = normalized_histogram(
                times,
                pitches,
                tonic_hz,
                recording.anchor_sec,
                duration_sec,
            )
            feature_vectors.append(histogram)
            feature_rows.append(
                {
                    "row_index": len(feature_rows),
                    "corpus": recording.corpus,
                    "mbid": recording.mbid,
                    "raga_id": recording.raga_id,
                    "raga_name": recording.raga_name,
                    "split": recording.split,
                    "duration_sec": duration_sec,
                    "recording_duration_sec": f"{recording.duration_sec:.6f}",
                    "start_sec": f"{recording.anchor_sec:.6f}",
                    "voiced_fraction": f"{voiced_fraction:.6f}",
                    "voiced_frames": voiced_frames,
                    "pitch_path": relative_to_project(recording.pitch_path),
                    "tonic_path": relative_to_project(recording.tonic_path),
                    "audio_path": (
                        relative_to_project(recording.audio_path)
                        if recording.audio_path is not None
                        else ""
                    ),
                }
            )

    features = np.vstack(feature_vectors).astype(np.float32)
    np.savez_compressed(
        output_dir / "features.npz",
        X=features,
        feature_names=np.array([f"pitch_class_{i:02d}" for i in range(12)]),
    )

    fieldnames = list(feature_rows[0].keys())
    write_csv(output_dir / "manifest.csv", feature_rows, fieldnames)
    write_csv(
        output_dir / "skipped_recordings.csv",
        skipped,
        ["mbid", "raga_id", "duration_sec", "reason"],
    )
    metadata = {
        "corpus": corpus,
        "seed": seed,
        "durations_sec": list(DURATIONS_SECONDS),
        "representation": "normalized tonic-relative 12-bin pitch-class histogram",
        "pitch_suffix": PITCH_SUFFIX,
        "tonic_suffix": TONIC_SUFFIX,
        "anchor_policy": "one deterministic hash-based anchor per recording; nested durations share it",
        "recordings_included": len(recordings),
        "examples_created": len(feature_rows),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Wrote %d recordings and %d examples to %s", len(recordings), len(feature_rows), output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    output_dir = args.output_dir or OUTPUT_ROOT / args.corpus
    build_dataset(args.corpus, args.seed, output_dir, args.strict)


if __name__ == "__main__":
    main()
