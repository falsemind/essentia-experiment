"""Resumable extraction and immutable run snapshots."""

from __future__ import annotations

import csv
import json
import os
import re
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .core import (
    MANIFEST_FIELDS, PROJECT_ROOT, Config, MertEncoder, Track, atomic_json,
    decode_audio, digest_json, environment_info, read_jsonl, read_manifest,
    select_windows, sha256_file, source_audio_info, validate_inputs, whole_track_features,
    window_grid, write_csv, write_jsonl,
)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def run_directory(run_id: str) -> Path:
    """Resolve a safe output path for a user-visible run ID."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run-id must contain only letters, digits, underscore, or hyphen")
    return PROJECT_ROOT / "outputs" / "similarity" / run_id


def snapshot_rows(tracks: list[Track]) -> list[dict[str, Any]]:
    """Capture exact file identities before extraction."""
    return [
        {
            **asdict(track), "resolved_path": str(track.resolved_path()),
            "file_sha256": sha256_file(track.resolved_path()),
            "file_bytes": track.resolved_path().stat().st_size,
        }
        for track in tracks
    ]


def prepare_run(
    manifest_path: Path, config_path: Path, run_id: str,
) -> tuple[Path, Config, list[dict[str, Any]], str]:
    """Create or verify a run snapshot without mixing changed inputs."""
    tracks = read_manifest(manifest_path)
    config = Config.from_json(config_path)
    validate_inputs(tracks, config)
    run_dir = run_directory(run_id)
    config_dict = asdict(config)
    rows = snapshot_rows(tracks)
    config_hash = digest_json(config_dict)
    manifest_hash = digest_json(rows)
    meta = {"config_sha256": config_hash, "manifest_sha256": manifest_hash}
    meta_path = run_dir / "run-meta.json"
    if meta_path.exists():
        prior = json.loads(meta_path.read_text(encoding="utf-8"))
        if prior != meta:
            raise ValueError(f"run {run_id} already exists with different inputs or config")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(run_dir / "run-config.json", config_dict)
        write_csv(
            run_dir / "manifest-snapshot.csv",
            (*MANIFEST_FIELDS, "resolved_path", "file_sha256", "file_bytes"), rows,
        )
        atomic_json(meta_path, meta)
        atomic_json(run_dir / "environment.json", environment_info(config.model_sha256))
    return run_dir, config, rows, config_hash


def load_run(run_id: str) -> tuple[Path, Config, list[dict[str, str]]]:
    """Load an existing run, including its fixed manifest."""
    run_dir = run_directory(run_id)
    if not (run_dir / "run-meta.json").is_file():
        raise FileNotFoundError(f"run does not exist: {run_id}")
    config = Config.from_json(run_dir / "run-config.json")
    with (run_dir / "manifest-snapshot.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return run_dir, config, rows


def _file_name(track_id: str) -> str:
    """Map any track ID to a stable, filesystem-safe cache name."""
    import hashlib

    return hashlib.sha256(track_id.encode("utf-8")).hexdigest()[:24]


def extract_one(
    row: dict[str, Any], config: Config, config_hash: str,
    encoder: MertEncoder, run_dir: Path,
) -> dict[str, Any]:
    """Extract one track and persist its vectors before moving on."""
    track = Track(**{field: row[field] for field in MANIFEST_FIELDS})
    cache_name = _file_name(track.track_id)
    cache_path = run_dir / "cache" / f"{cache_name}.json"
    embedding_path = run_dir / "embeddings" / f"{cache_name}.npz"
    if cache_path.is_file() and embedding_path.is_file():
        previous = json.loads(cache_path.read_text(encoding="utf-8"))
        if previous.get("file_sha256") == row["file_sha256"] and previous.get("config_sha256") == config_hash:
            return previous

    began = time.perf_counter()
    source_info = source_audio_info(track)
    audio = decode_audio(track, config.analysis_sample_rate)
    grid = window_grid(audio, config)
    uniform = select_windows(grid, config.selected_windows, "uniform")
    guided = select_windows(grid, config.selected_windows, "guided")
    window_size = round(config.window_seconds * config.analysis_sample_rate)
    vectors: list[np.ndarray] = []
    indices = sorted(set(uniform + guided))
    for index in indices:
        # Use the grid's integer position to avoid timestamp rounding drift.
        start = round(index * config.hop_seconds * config.analysis_sample_rate)
        vectors.append(encoder.encode(audio[start:start + window_size]))
    matrix = np.stack(vectors).astype(np.float32)
    vector_by_index = dict(zip(indices, matrix, strict=True))
    pooled: dict[str, np.ndarray] = {}
    for name, selected in (("uniform", uniform), ("guided", guided)):
        mean = np.mean([vector_by_index[index] for index in selected], axis=0)
        magnitude = float(np.linalg.norm(mean))
        if not np.isfinite(mean).all() or magnitude <= 1e-12:
            raise ValueError(f"{name} pooled embedding has invalid magnitude")
        pooled[name] = (mean / magnitude).astype(np.float32)
    embedding_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = embedding_path.with_name(embedding_path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, indices=np.asarray(indices, dtype=np.int32), vectors=matrix,
            pooled_uniform=pooled["uniform"], pooled_guided=pooled["guided"],
        )
    os.replace(temporary, embedding_path)

    result = {
        "track_id": track.track_id,
        "recording_group_id": track.recording_group_id,
        "file_sha256": row["file_sha256"],
        "config_sha256": config_hash,
        "status": "ok",
        "duration_seconds": round(audio.size / config.analysis_sample_rate, 4),
        **source_info,
        "elapsed_seconds": round(time.perf_counter() - began, 4),
        "whole": whole_track_features(audio, grid),
        "windows": grid,
        "uniform_indices": uniform,
        "guided_indices": guided,
        "embedding_file": str(embedding_path.relative_to(run_dir)),
    }
    atomic_json(cache_path, result)
    return result


def extract_run(manifest_path: Path, config_path: Path, run_id: str) -> dict[str, Any]:
    """Extract every valid track, record individual failures, and resume safely."""
    run_dir, config, rows, config_hash = prepare_run(manifest_path, config_path, run_id)
    encoder = MertEncoder(config) if rows else None
    if encoder is not None:
        current_environment = environment_info(config.model_sha256)
        environment_path = run_dir / "environment.json"
        recorded_environment = json.loads(environment_path.read_text(encoding="utf-8"))
        comparable_record = {
            key: value for key, value in recorded_environment.items() if key != "device"
        }
        if comparable_record != current_environment or (
            "device" in recorded_environment and recorded_environment["device"] != encoder.device
        ):
            raise ValueError("runtime differs from the recorded extraction environment; use a new run ID")
        if "device" not in recorded_environment:
            current_environment["device"] = encoder.device
            atomic_json(environment_path, current_environment)
    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            if sha256_file(Path(row["resolved_path"])) != row["file_sha256"]:
                raise ValueError("source file changed since run snapshot")
            assert encoder is not None
            result = extract_one(row, config, config_hash, encoder, run_dir)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            result = {
                "track_id": row["track_id"],
                "recording_group_id": row["recording_group_id"],
                "file_sha256": row["file_sha256"],
                "config_sha256": config_hash,
                "status": "error", "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(result)
    write_jsonl(run_dir / "features.jsonl", [
        {key: value for key, value in result.items() if key != "windows"}
        for result in results
    ])
    write_jsonl(run_dir / "windows.jsonl", [
        {"track_id": result["track_id"], **window}
        for result in results if result["status"] == "ok"
        for window in result["windows"]
    ])
    summary = {
        "run_id": run_id, "tracks": len(rows),
        "ok": sum(result["status"] == "ok" for result in results),
        "errors": sum(result["status"] == "error" for result in results),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        ),
        "run_directory": str(run_dir),
    }
    atomic_json(run_dir / "extraction-summary.json", summary)
    return summary


def load_features(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Load successful extraction results keyed by stable track ID."""
    return {
        row["track_id"]: row
        for row in read_jsonl(run_dir / "features.jsonl")
        if row["status"] == "ok"
    }


def load_embedding(run_dir: Path, feature: dict[str, Any]) -> dict[int, np.ndarray]:
    """Read only the selected vectors for one track."""
    path = run_dir / feature["embedding_file"]
    with np.load(path, allow_pickle=False) as archive:
        indices = archive["indices"]
        vectors = archive["vectors"]
    return {int(index): vector for index, vector in zip(indices, vectors, strict=True)}
