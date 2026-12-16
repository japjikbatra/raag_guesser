"""Build a full-recording, multi-segment 120-bin chroma cache.

The multi-segment CNN experiment uses non-overlapping windows throughout each recording.  Every
window inherits the split of its complete source recording.  One compact
5-fps chroma cache is stored per recording; the segment manifest stores the
window offsets instead of creating one file per segment.

Run from the repository root::

    ./.venv/bin/python -m src.prepare_multi_segment --corpus Hindustani --full

Generated files are written below ``data/processed`` and are ignored by Git.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import librosa
import numpy as np

from .extract_audio_features import STREAM_BLOCK_SAMPLES, load_audio_stream
from .prepare_context_v2 import (
    HOP_LENGTH,
    N_FFT,
    PROJECT_ROOT,
    SAMPLE_RATE,
    stft_chroma_120,
)


LOGGER = logging.getLogger(__name__)
FPS = 5
DURATIONS = (15, 30, 60, 120)
DEFAULT_CONTEXT_ROOT = PROJECT_ROOT / "data" / "processed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("Hindustani", "Carnatic"), required=True)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--full", action="store_true", help="Process every recording.")
    parser.add_argument("--recording-id", action="append", dest="recording_ids")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_recordings(corpus: str) -> list[dict[str, object]]:
    context_dir = DEFAULT_CONTEXT_ROOT / f"{corpus}_context_v2"
    rows = read_csv(context_dir / "manifest.csv")
    recordings: dict[str, dict[str, object]] = {}
    for row in rows:
        recording_id = row["recording_id"]
        if recording_id in recordings:
            continue
        audio_duration = float(row["audio_duration_sec"] or 0.0)
        pitch_duration = float(row["pitch_duration_sec"] or 0.0)
        recordings[recording_id] = {
            "recording_id": recording_id,
            "corpus": row["corpus"],
            "raga_id": row["raga_id"],
            "raga_name": row["raga_name"],
            "split": row["split"],
            "audio_path": row["audio_path"],
            "tonic_path": row["tonic_path"],
            "audio_duration_sec": audio_duration,
            "pitch_duration_sec": pitch_duration,
            "available_duration_sec": min(audio_duration, pitch_duration),
        }
    return sorted(recordings.values(), key=lambda row: str(row["recording_id"]))


def make_segment_rows(
    recordings: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for recording in recordings:
        available = float(recording["available_duration_sec"])
        for duration in DURATIONS:
            count = int(available // duration)
            for segment_index in range(count):
                start_sec = segment_index * duration
                rows.append(
                    {
                        "segment_id": f"{recording['recording_id']}_{duration}_{segment_index:04d}",
                        "recording_id": recording["recording_id"],
                        "corpus": recording["corpus"],
                        "raga_id": recording["raga_id"],
                        "raga_name": recording["raga_name"],
                        "split": recording["split"],
                        "duration_sec": duration,
                        "segment_index": segment_index,
                        "start_sec": f"{start_sec:.6f}",
                        "recording_duration_sec": f"{available:.6f}",
                        "feature_cache_path": (
                            f"data/processed/{recording['corpus']}_multi_segment_v1/"
                            f"recordings/{recording['recording_id']}.npz"
                        ),
                    }
                )
    return rows


def chroma_block(audio_block: np.ndarray, tonic_hz: float) -> np.ndarray:
    if audio_block.size < N_FFT:
        audio_block = np.pad(audio_block, (0, N_FFT - audio_block.size))
    spectrum = librosa.stft(
        audio_block,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        center=False,
    )
    power = np.abs(spectrum) ** 2
    return np.nan_to_num(stft_chroma_120(power, tonic_hz), copy=False).astype(np.float32)


def pool_full_recording(path: Path, tonic_hz: float) -> np.ndarray:
    """Stream audio once and average high-rate chroma into five fps frames."""

    pooled_rows: list[np.ndarray] = []
    current_bucket = -1
    current_sum: np.ndarray | None = None
    current_count = 0
    block_start_sample = 0

    for audio_block in load_audio_stream(path):
        chroma = chroma_block(audio_block, tonic_hz)
        frame_count = chroma.shape[1]
        frame_times = (
            block_start_sample / SAMPLE_RATE
            + np.arange(frame_count, dtype=np.float64) * HOP_LENGTH / SAMPLE_RATE
        )
        bucket_indices = np.floor(frame_times * FPS).astype(np.int64)
        for bucket in np.unique(bucket_indices):
            values = chroma[:, bucket_indices == bucket]
            if current_bucket == -1:
                current_bucket = int(bucket)
                current_sum = np.zeros(chroma.shape[0], dtype=np.float64)
            if int(bucket) != current_bucket:
                assert current_sum is not None and current_count > 0
                pooled_rows.append((current_sum / current_count).astype(np.float32))
                current_bucket = int(bucket)
                current_sum = np.zeros(chroma.shape[0], dtype=np.float64)
                current_count = 0
            assert current_sum is not None
            current_sum += values.astype(np.float64).sum(axis=1)
            current_count += values.shape[1]
        block_start_sample += STREAM_BLOCK_SAMPLES

    if current_sum is None or current_count == 0:
        raise RuntimeError("Audio decoder returned no usable chroma frames")
    pooled_rows.append((current_sum / current_count).astype(np.float32))
    return np.stack(pooled_rows).astype(np.float32)


def read_tonic(path: Path) -> float:
    values = np.loadtxt(path, dtype=np.float64, ndmin=1)
    if values.size != 1 or not np.isfinite(values[0]) or values[0] <= 0:
        raise ValueError(f"Expected one positive tonic value: {path}")
    return float(values[0])


def cache_is_valid(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as cache:
            values = cache["chroma120_5fps"]
            return (
                values.dtype == np.float32
                and values.ndim == 2
                and values.shape[1] == 120
                and values.shape[0] > 0
                and np.isfinite(values).all()
            )
    except (OSError, ValueError, KeyError):
        return False


def process_recording(recording: dict[str, object], output_dir: Path, overwrite: bool) -> dict[str, object]:
    recording_id = str(recording["recording_id"])
    cache_path = output_dir / "recordings" / f"{recording_id}.npz"
    start = time.perf_counter()
    if cache_path.exists() and not overwrite and cache_is_valid(cache_path):
        with np.load(cache_path, allow_pickle=False) as cache:
            frame_count = int(cache["chroma120_5fps"].shape[0])
        return {
            **recording,
            "cache_path": cache_path,
            "feature_frames_5fps": frame_count,
            "processing_time_sec": 0.0,
            "status": "cached",
        }

    audio_path = project_path(str(recording["audio_path"]))
    tonic_path = project_path(str(recording["tonic_path"]))
    tonic_hz = read_tonic(tonic_path)
    chroma = pool_full_recording(audio_path, tonic_hz)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        # Chroma values are raw STFT power and can exceed float16's range.
        chroma120_5fps=chroma.astype(np.float32),
        tonic_fine_hz=np.array([tonic_hz], dtype=np.float32),
        fps=np.array([FPS], dtype=np.int32),
    )
    return {
        **recording,
        "cache_path": cache_path,
        "feature_frames_5fps": int(chroma.shape[0]),
        "processing_time_sec": time.perf_counter() - start,
        "status": "extracted",
    }


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or (
        DEFAULT_CONTEXT_ROOT / f"{args.corpus}_multi_segment_v1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    recordings = load_recordings(args.corpus)
    available_ids = {str(row["recording_id"]) for row in recordings}
    if args.full:
        selected_ids = available_ids
    elif args.recording_ids:
        selected_ids = set(args.recording_ids)
    else:
        selected_ids = set(sorted(available_ids)[:2])
    missing = sorted(selected_ids - available_ids)
    if missing:
        raise ValueError(f"Recording IDs are not in the context manifest: {missing}")
    selected = [row for row in recordings if str(row["recording_id"]) in selected_ids]

    segment_rows = [row for row in make_segment_rows(recordings) if row["recording_id"] in selected_ids]
    segment_fields = list(segment_rows[0]) if segment_rows else []
    write_csv(output_dir / "segments_manifest.csv", segment_rows, segment_fields)
    write_csv(
        output_dir / "recordings_manifest.csv",
        [
            {
                **row,
                "cache_path": f"data/processed/{args.corpus}_multi_segment_v1/recordings/{row['recording_id']}.npz",
            }
            for row in selected
        ],
        [
            "recording_id", "corpus", "raga_id", "raga_name", "split",
            "audio_path", "tonic_path", "audio_duration_sec", "pitch_duration_sec",
            "available_duration_sec", "cache_path",
        ],
    )

    errors: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    for index, recording in enumerate(selected, start=1):
        LOGGER.info("[%d/%d] processing %s", index, len(selected), recording["recording_id"])
        try:
            report = process_recording(recording, output_dir, args.overwrite)
            reports.append(report)
            LOGGER.info(
                "[%d/%d] %s %s in %.1fs",
                index,
                len(selected),
                recording["recording_id"],
                report["status"],
                report["processing_time_sec"],
            )
        except Exception as exc:  # noqa: BLE001 - preserve overnight progress
            LOGGER.exception("Failed to process %s", recording["recording_id"])
            errors.append(
                {
                    "recording_id": recording["recording_id"],
                    "audio_path": recording["audio_path"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        write_csv(
            output_dir / "errors.csv",
            errors,
            ["recording_id", "audio_path", "error_type", "error"],
        )
        (output_dir / "progress.json").write_text(
            json.dumps(
                {
                    "corpus": args.corpus,
                    "seed": args.seed,
                    "selected_recordings": len(selected),
                    "completed_recordings": len(reports),
                    "errors": len(errors),
                    "last_recording_id": recording["recording_id"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    metadata = {
        "baseline": "multi_segment_cnn",
        "corpus": args.corpus,
        "seed": args.seed,
        "fps": FPS,
        "durations_sec": list(DURATIONS),
        "window_policy": "non-overlapping windows from the beginning of each recording; trailing remainder omitted",
        "recording_split_policy": "all windows inherit the split of their complete source recording",
        "training_policy": "recording-balanced segment sampling in the CNN trainer",
        "recordings_selected": len(selected),
        "recordings_processed": len(reports),
        "segments_selected": len(segment_rows),
        "errors": len(errors),
        "reports": reports,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "Finished: %d recordings, %d segments, %d errors",
        len(reports),
        len(segment_rows),
        len(errors),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run(parse_args())


if __name__ == "__main__":
    main()
