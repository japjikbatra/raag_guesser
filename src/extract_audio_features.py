"""Extract a resumable raw-audio feature cache.

The cache is deliberately separate from the official pitch-feature baseline.
It stores reusable frame-level audio representations once per complete
recording, then creates fixed-duration summaries from the same recording-level
anchor.  Recording splits are assigned before any excerpts are generated.

Run from the repository root, for example:

    ./.venv/bin/python -m src.extract_audio_features \
        --corpus Hindustani --durations 5 10 20 30 60 120

Large generated files are written below ``data/processed``; that directory is
ignored by Git.  Existing per-recording caches are reused unless
``--overwrite`` is supplied.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import time
from typing import Iterator
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np

from .prepare_baseline import (
    AUDIO_ROOT,
    FEATURE_ROOT,
    PROJECT_ROOT,
    Recording,
    build_file_index,
    load_raga_names,
    make_recordings,
    read_pitch_file,
    read_tonic,
    relative_to_project,
    resolve_audio_path,
    sidecar_path,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_DURATIONS = (5, 10, 20, 30, 60)
SAMPLE_RATE = 22_050
N_FFT = 2_048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 13
STREAM_BLOCK_LENGTH = 256

FRAME_FEATURE_NAMES = (
    "rms",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    "spectral_flux",
    "spectral_contrast_00",
    "spectral_contrast_01",
    "spectral_contrast_02",
    "spectral_contrast_03",
    "spectral_contrast_04",
    "spectral_contrast_05",
    "spectral_contrast_06",
)
MATRIX_FEATURE_NAMES = (
    "mel_db",
    "chroma_absolute",
    "chroma_tonic_relative",
    "mfcc",
    "mfcc_delta",
    "mfcc_delta2",
    "scalar",
)
RECORDING_MANIFEST_FIELDS = [
    "corpus",
    "mbid",
    "raga_id",
    "raga_name",
    "split",
    "recording_duration_sec",
    "anchor_sec",
    "cache_path",
    "pitch_path",
    "tonic_path",
    "audio_path",
    "audio_size_bytes",
    "tonic_fine_hz",
    "feature_frames",
    "feature_duration_sec",
    "blocks",
    "processing_time_sec",
    "status",
]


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
        help="Seed used for recording-level splits and anchors.",
    )
    parser.add_argument(
        "--durations",
        type=int,
        nargs="+",
        default=list(DEFAULT_DURATIONS),
        help="Excerpt durations in seconds. 120 is supported as an optional comparison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the raw-audio cache output directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing per-recording cache files.",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate_durations(durations: Iterable[int]) -> tuple[int, ...]:
    values = tuple(sorted(set(int(value) for value in durations)))
    if not values or any(value <= 0 for value in values):
        raise ValueError("Durations must contain positive integers")
    if any(value > 3600 for value in values):
        raise ValueError("Durations above one hour are not supported by this cache")
    return values


def config_for(durations: tuple[int, ...]) -> dict[str, object]:
    return {
        "durations_sec": list(durations),
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "n_mfcc": N_MFCC,
        "stream_block_length": STREAM_BLOCK_LENGTH,
        "audio_preprocessing": [
            "decode to mono float32",
            "resample to 22050 Hz",
            "no trimming or silence removal",
            "frame-level features retained before segment summaries",
        ],
        "tonic_normalization": (
            "official tonicFine sidecar used for tonic-relative chroma; "
            "automatic tonic estimation is a separate future condition"
        ),
        "summary_statistics": ["mean", "std"],
    }


STREAM_BLOCK_SAMPLES = (STREAM_BLOCK_LENGTH - 1) * HOP_LENGTH + N_FFT


def _read_block(stream, byte_count: int) -> bytes:
    """Read up to byte_count bytes, handling short pipe reads."""

    chunks: list[bytes] = []
    remaining = byte_count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def load_audio_stream(path: Path) -> Iterator[np.ndarray]:
    """Yield fixed-size 22050-Hz mono blocks through an ffmpeg pipe.

    Resampling before block formation avoids librosa's fractional original
    sample advance error for sources such as 48-kHz MP3 files.
    """

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for resampling raw audio")

    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-sn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    assert process.stderr is not None
    try:
        block_bytes = STREAM_BLOCK_SAMPLES * np.dtype(np.float32).itemsize
        while True:
            raw = _read_block(process.stdout, block_bytes)
            if not raw:
                break
            if len(raw) % np.dtype(np.float32).itemsize:
                raise RuntimeError("ffmpeg returned an incomplete float32 audio sample")
            block = np.frombuffer(raw, dtype=np.float32)
            if block.size < STREAM_BLOCK_SAMPLES:
                block = np.pad(block, (0, STREAM_BLOCK_SAMPLES - block.size))
            yield block

        error_output = process.stderr.read().decode("utf-8", errors="replace").strip()
        return_code = process.wait()
        if return_code != 0:
            detail = f": {error_output}" if error_output else ""
            raise RuntimeError(f"ffmpeg exited with status {return_code}{detail}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()


def aligned_feature_block(y: np.ndarray, tonic_hz: float) -> dict[str, np.ndarray]:
    """Compute time-aligned feature matrices for one streamed audio block."""

    if y.size == 0:
        raise ValueError("Audio block is empty")

    spectrum = librosa.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        center=False,
    )
    power = np.abs(spectrum) ** 2
    mel = librosa.feature.melspectrogram(
        S=power,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        fmax=SAMPLE_RATE / 2,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0)
    chroma = librosa.feature.chroma_stft(
        S=power,
        sr=SAMPLE_RATE,
        n_chroma=12,
    )
    tonic_pitch_class = int(
        np.round(12.0 * np.log2(tonic_hz / 440.0) + 69.0)
    ) % 12
    tonic_relative_chroma = np.roll(chroma, -tonic_pitch_class, axis=0)

    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    spectral_contrast = librosa.feature.spectral_contrast(
        S=power,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
    )
    previous = np.concatenate(
        [power[:, :1], power[:, :-1]],
        axis=1,
    )
    spectral_flux = np.sqrt(np.maximum(power - previous, 0.0).sum(axis=0))
    scalar = np.vstack(
        [
            librosa.feature.rms(S=power)[0],
            librosa.feature.spectral_centroid(S=power, sr=SAMPLE_RATE)[0],
            librosa.feature.spectral_bandwidth(S=power, sr=SAMPLE_RATE)[0],
            librosa.feature.spectral_rolloff(S=power, sr=SAMPLE_RATE)[0],
            librosa.feature.spectral_flatness(S=power)[0],
            spectral_flux,
            spectral_contrast,
        ]
    )

    matrices = {
        "mel_db": mel_db,
        "chroma_absolute": chroma,
        "chroma_tonic_relative": tonic_relative_chroma,
        "mfcc": mfcc,
        "mfcc_delta": mfcc_delta,
        "mfcc_delta2": mfcc_delta2,
        "scalar": scalar,
    }
    frame_count = min(matrix.shape[1] for matrix in matrices.values())
    return {
        name: np.nan_to_num(matrix[:, :frame_count], copy=False).astype(np.float16)
        for name, matrix in matrices.items()
    }


def extract_recording(
    recording: Recording,
    cache_path: Path,
) -> dict[str, object]:
    if recording.audio_path is None:
        raise FileNotFoundError("No matching audio file")

    tonic_hz = read_tonic(recording.tonic_path)
    block_features: dict[str, list[np.ndarray]] = {
        name: [] for name in MATRIX_FEATURE_NAMES
    }
    block_count = 0
    frame_count = 0
    start_time = time.perf_counter()

    for audio_block in load_audio_stream(recording.audio_path):
        features = aligned_feature_block(audio_block, tonic_hz)
        for name, matrix in features.items():
            block_features[name].append(matrix)
        frame_count += next(iter(features.values())).shape[1]
        block_count += 1

    if block_count == 0:
        raise ValueError("Audio decoder returned no blocks")

    arrays = {
        name: np.concatenate(chunks, axis=1)
        for name, chunks in block_features.items()
    }
    frame_count = arrays["mel_db"].shape[1]
    arrays["frame_times_sec"] = (
        np.arange(frame_count, dtype=np.float32) * HOP_LENGTH / SAMPLE_RATE
    )
    pitch_times, pitch_hz = read_pitch_file(recording.pitch_path)
    arrays["official_pitch_times_sec"] = pitch_times.astype(np.float32)
    arrays["official_pitch_hz"] = pitch_hz.astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        **arrays,
        tonic_fine_hz=np.array([tonic_hz], dtype=np.float32),
        matrix_feature_names=np.array(MATRIX_FEATURE_NAMES),
        scalar_feature_names=np.array(FRAME_FEATURE_NAMES),
    )
    return {
        "mbid": recording.mbid,
        "audio_path": relative_to_project(recording.audio_path),
        "audio_size_bytes": recording.audio_path.stat().st_size,
        "tonic_fine_hz": tonic_hz,
        "feature_frames": frame_count,
        "feature_duration_sec": frame_count * HOP_LENGTH / SAMPLE_RATE,
        "blocks": block_count,
        "processing_time_sec": time.perf_counter() - start_time,
        "status": "extracted",
    }


def read_cache_metadata(cache_path: Path) -> dict[str, object]:
    with np.load(cache_path, allow_pickle=False) as cache:
        frame_count = int(cache["frame_times_sec"].shape[0])
        tonic_hz = float(cache["tonic_fine_hz"][0])
    return {
        "feature_frames": frame_count,
        "feature_duration_sec": frame_count * HOP_LENGTH / SAMPLE_RATE,
        "tonic_fine_hz": tonic_hz,
        "status": "cached",
    }


def summary_feature_names() -> list[str]:
    names: list[str] = []
    dimensions = {
        "mel_db": N_MELS,
        "chroma_absolute": 12,
        "chroma_tonic_relative": 12,
        "mfcc": N_MFCC,
        "mfcc_delta": N_MFCC,
        "mfcc_delta2": N_MFCC,
        "scalar": len(FRAME_FEATURE_NAMES),
    }
    for matrix_name in MATRIX_FEATURE_NAMES:
        for statistic in ("mean", "std"):
            for index in range(dimensions[matrix_name]):
                names.append(f"{matrix_name}_{statistic}_{index:03d}")
    return names


def summarize_segment(
    cache_path: Path,
    start_sec: float,
    duration_sec: int,
) -> np.ndarray:
    with np.load(cache_path, allow_pickle=False) as cache:
        frame_times = cache["frame_times_sec"]
        mask = (frame_times >= start_sec) & (frame_times < start_sec + duration_sec)
        if not mask.any():
            raise ValueError("Segment contains no extracted feature frames")
        values: list[np.ndarray] = []
        for matrix_name in MATRIX_FEATURE_NAMES:
            matrix = cache[matrix_name][:, mask].astype(np.float32)
            values.extend((matrix.mean(axis=1), matrix.std(axis=1)))
    return np.concatenate(values).astype(np.float32)


def resolve_recordings(corpus: str, seed: int, max_duration: int) -> list[Recording]:
    """Resolve all recordings, retaining short recordings for shorter contexts."""

    recordings, _ = make_recordings(
        corpus,
        seed,
        max_context_seconds=max_duration,
        allow_shorter=True,
    )
    return recordings


def build_cache(args: argparse.Namespace) -> None:
    durations = validate_durations(args.durations)
    output_dir = args.output_dir or PROJECT_ROOT / "data" / "processed" / "raw_audio" / args.corpus
    cache_dir = output_dir / "recordings"
    config = config_for(durations)
    config_path = output_dir / "config.json"
    if config_path.exists() and not args.overwrite:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise RuntimeError(
                f"Existing configuration differs at {config_path}; use --overwrite "
                "or choose a different --output-dir."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    recordings = resolve_recordings(args.corpus, args.seed, max(durations))
    if not recordings:
        raise RuntimeError("No recordings were resolved")

    recording_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    segment_vectors: list[np.ndarray] = []
    errors: list[dict[str, object]] = []
    feature_names = summary_feature_names()

    for index, recording in enumerate(recordings, start=1):
        cache_path = cache_dir / f"{recording.mbid}.npz"
        LOGGER.info("[%d/%d] %s", index, len(recordings), recording.mbid)
        try:
            if cache_path.exists() and not args.overwrite:
                try:
                    cache_info = read_cache_metadata(cache_path)
                except Exception as exc:  # noqa: BLE001 - partial files are recoverable
                    LOGGER.warning(
                        "Existing cache is unreadable for %s; recomputing it (%s)",
                        recording.mbid,
                        exc,
                    )
                    cache_info = extract_recording(recording, cache_path)
            else:
                cache_info = extract_recording(recording, cache_path)

            recording_row = {
                "corpus": recording.corpus,
                "mbid": recording.mbid,
                "raga_id": recording.raga_id,
                "raga_name": recording.raga_name,
                "split": recording.split,
                "recording_duration_sec": f"{recording.duration_sec:.6f}",
                "anchor_sec": f"{recording.anchor_sec:.6f}",
                "cache_path": relative_to_project(cache_path),
                "pitch_path": relative_to_project(recording.pitch_path),
                "tonic_path": relative_to_project(recording.tonic_path),
                "audio_path": (
                    relative_to_project(recording.audio_path)
                    if recording.audio_path is not None
                    else ""
                ),
                "audio_size_bytes": (
                    recording.audio_path.stat().st_size
                    if recording.audio_path is not None
                    else ""
                ),
                **cache_info,
            }
            recording_rows.append(recording_row)

            for duration_sec in durations:
                if recording.duration_sec < duration_sec:
                    continue
                vector = summarize_segment(cache_path, recording.anchor_sec, duration_sec)
                segment_vectors.append(vector)
                segment_rows.append(
                    {
                        "row_index": len(segment_rows),
                        "corpus": recording.corpus,
                        "mbid": recording.mbid,
                        "raga_id": recording.raga_id,
                        "raga_name": recording.raga_name,
                        "split": recording.split,
                        "duration_sec": duration_sec,
                        "start_sec": f"{recording.anchor_sec:.6f}",
                        "recording_duration_sec": f"{recording.duration_sec:.6f}",
                        "cache_path": relative_to_project(cache_path),
                    }
                )
        except Exception as exc:  # noqa: BLE001 - continue overnight batch
            LOGGER.exception("Failed to process %s", recording.mbid)
            errors.append(
                {
                    "mbid": recording.mbid,
                    "audio_path": (
                        relative_to_project(recording.audio_path)
                        if recording.audio_path is not None
                        else ""
                    ),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

        write_csv(
            output_dir / "recordings_manifest.csv",
            recording_rows,
            RECORDING_MANIFEST_FIELDS,
        )
        write_csv(
            output_dir / "segments_manifest.csv",
            segment_rows,
            [
                "row_index",
                "corpus",
                "mbid",
                "raga_id",
                "raga_name",
                "split",
                "duration_sec",
                "start_sec",
                "recording_duration_sec",
                "cache_path",
            ],
        )
        write_csv(
            output_dir / "errors.csv",
            errors,
            ["mbid", "audio_path", "error_type", "error"],
        )

    if segment_vectors:
        np.savez_compressed(
            output_dir / "segment_summaries.npz",
            X=np.vstack(segment_vectors).astype(np.float32),
            feature_names=np.array(feature_names),
        )
    metadata = {
        "corpus": args.corpus,
        "seed": args.seed,
        "config": config,
        "recordings_requested": len(recordings),
        "recordings_cached_or_extracted": len(recording_rows),
        "segments_created": len(segment_rows),
        "errors": len(errors),
        "recording_split_policy": "complete recordings assigned before segment generation",
        "anchor_policy": "one deterministic anchor per recording; nested durations share it",
        "automatic_tonic": "not estimated in this pass; official tonicFine is retained separately",
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "Finished: %d recordings, %d segments, %d errors",
        len(recording_rows),
        len(segment_rows),
        len(errors),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    build_cache(parse_args())


if __name__ == "__main__":
    main()
