"""Contract and end-to-end checks for the separate similarity workflow."""

from __future__ import annotations

import csv
import json
import math
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from similarity_experiment import run
from similarity_experiment.core import (
    MANIFEST_FIELDS, Config, MertEncoder, Track, local_features, read_manifest,
    select_windows, source_audio_info, validate_inputs, window_grid, write_csv, write_jsonl,
)
from similarity_experiment.ranking import local_match_score, rank_run
from similarity_experiment.report import report_run
from similarity_experiment.review import _verified_source


def _config(**overrides: object) -> Config:
    data = json.loads((Path(__file__).resolve().parents[1] / "config/similarity.example.json").read_text())
    data.update(overrides)
    data["development_anchor_ids"] = tuple(data["development_anchor_ids"])
    data["heldout_anchor_ids"] = tuple(data["heldout_anchor_ids"])
    return Config(**data)


def _write_wave(path: Path, frequency: float, duration: float = 6.0) -> None:
    samples = np.arange(round(44_100 * duration), dtype=np.float64)
    carrier = 0.18 * np.sin(2 * np.pi * frequency * samples / 44_100)
    pulse = ((samples.astype(int) // 11_025) % 2) * 0.12
    pcm = np.clip(carrier + pulse, -1, 1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44_100)
        handle.writeframes((pcm * 32767).astype("<i2").tobytes())


def test_manifest_is_separate_and_rejects_duplicate_ids(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    _write_wave(audio, 220)
    row = {
        "track_id": "a", "file_path": str(audio), "recording_group_id": "g1",
        "artist": "", "title": "", "audio_source": "local", "usage_basis": "owned",
        "source_version_or_edit": "", "vinyl_release_reference": "",
    }
    manifest = tmp_path / "similarity.csv"
    write_csv(manifest, MANIFEST_FIELDS, [row])
    assert validate_inputs(read_manifest(manifest), _config())["recording_groups"] == 1
    write_csv(manifest, MANIFEST_FIELDS, [row, row])
    with pytest.raises(ValueError, match="duplicate track_id"):
        read_manifest(manifest)


def test_window_selection_and_local_match_are_deterministic() -> None:
    config = _config(selected_windows=3)
    seconds = np.arange(44_100 * 13) / 44_100
    audio = (0.1 * np.sin(2 * np.pi * 220 * seconds)).astype(np.float32)
    grid = window_grid(audio, config)
    uniform = select_windows(grid, 3, "uniform")
    guided = select_windows(grid, 3, "guided")
    assert len(uniform) == len(guided) == 3
    assert guided == select_windows(grid, 3, "guided")
    assert local_features(audio[:44_100 * 5], 44_100)["rms"] > 0
    vectors = {index: np.eye(3, dtype=np.float32)[position] for position, index in enumerate(uniform)}
    score, query_index, candidate_index = local_match_score(vectors, uniform, vectors, uniform)
    assert score == pytest.approx(1.0)
    assert query_index == candidate_index


def test_review_rejects_source_changed_after_snapshot(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    _write_wave(audio, 220)
    files = {"query_track_id": "query", "query_path": str(audio)}
    snapshot = {"query": {"resolved_path": str(audio), "file_sha256": run.sha256_file(audio)}}
    assert _verified_source(files, "query", snapshot) == audio
    _write_wave(audio, 330)
    with pytest.raises(ValueError, match="source audio changed"):
        _verified_source(files, "query", snapshot)


def test_source_metadata_parse_error_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mutagen

    audio = tmp_path / "track.wav"
    _write_wave(audio, 220)
    track = Track("query", str(audio), "g1", "", "", "local", "owned", "", "")

    def malformed(_path: Path) -> None:
        raise mutagen.MutagenError("bad header")

    monkeypatch.setattr(mutagen, "File", malformed)
    assert source_audio_info(track)["source_metadata_status"] == "unavailable"


def test_rank_and_report_use_blinded_pairs_and_complete_judgments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run, "PROJECT_ROOT", tmp_path)
    run_dir = run.run_directory("unit-run")
    run_dir.mkdir(parents=True)
    config = _config(development_anchor_ids=("t01",), heldout_anchor_ids=("t00",))
    (run_dir / "run-config.json").write_text(json.dumps(asdict(config)))
    (run_dir / "run-meta.json").write_text("{}")
    manifest = []
    features = []
    for index in range(12):
        track_id = f"t{index:02d}"
        manifest.append({
            **{field: "" for field in MANIFEST_FIELDS},
            "track_id": track_id, "file_path": f"/tmp/{track_id}.wav",
            "resolved_path": f"/tmp/{track_id}.wav", "recording_group_id": track_id,
        })
        embedding_file = f"embeddings/{track_id}.npz"
        (run_dir / "embeddings").mkdir(exist_ok=True)
        vector = np.asarray([math.cos(index / 12), math.sin(index / 12)], dtype=np.float32)
        with (run_dir / embedding_file).open("wb") as handle:
            np.savez_compressed(handle, indices=np.asarray([0]), vectors=np.asarray([vector]))
        features.append({
            "track_id": track_id, "status": "ok", "embedding_file": embedding_file,
            "uniform_indices": [0], "guided_indices": [0],
            "whole": {"onset_rate_per_second": float(index), "loudness_db": float(-index)},
            "elapsed_seconds": 0.1,
        })
    write_csv(
        run_dir / "manifest-snapshot.csv",
        (*MANIFEST_FIELDS, "resolved_path", "file_sha256", "file_bytes"), manifest,
    )
    write_jsonl(run_dir / "features.jsonl", features)
    ranking_summary = rank_run("unit-run")
    assert ranking_summary["candidate_groups"] == 12
    assert ranking_summary["blinded_pairs"] >= 10
    assert ranking_summary["development_pairs"] >= 10
    assert ranking_summary["repeat_pairs"] >= 1
    with (run_dir / "rankings.csv").open(newline="") as handle:
        ranking_rows = list(csv.DictReader(handle))
    assert {row["method"] for row in ranking_rows} == {
        "descriptor", "mert_uniform", "mert_local", "mert_guided", "mert_guided_local", "hybrid",
    }
    with (run_dir / "judgment-sheet.csv").open(newline="") as handle:
        judgments = list(csv.DictReader(handle))
    for judgment in judgments:
        judgment["rating"] = "2"
        judgment["keeper"] = "1"
    write_csv(run_dir / "judgments.csv", tuple(judgments[0]), judgments)
    with (run_dir / "judgment-sheet-repeats.csv").open(newline="") as handle:
        repeat_judgments = list(csv.DictReader(handle))
    assert all(len(row["query_code"]) == 7 and len(row["candidate_code"]) == 7 for row in repeat_judgments)
    for judgment in repeat_judgments:
        judgment["rating"] = "2"
        judgment["keeper"] = "1"
    write_csv(run_dir / "judgments-repeats.csv", tuple(repeat_judgments[0]), repeat_judgments)
    result = report_run("unit-run")
    assert result["complete_anchor_method_pairs"] == 6
    report = (run_dir / "report.md").read_text()
    assert "| mert_uniform | 1 | 10.0 | 10.0 | 1.0 |" in report
    assert "Exact rating agreement: 1/1" in report
    with (run_dir / "judgment-sheet-development.csv").open(newline="") as handle:
        development = list(csv.DictReader(handle))
    for judgment in development:
        judgment["rating"] = "1"
        judgment["keeper"] = "0"
    write_csv(run_dir / "judgments-development.csv", tuple(development[0]), development)
    report_run("unit-run", split="development")
    assert "Use these development results" in (run_dir / "report-development.md").read_text()


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "models/MERT-v1-95M/pytorch_model.bin").is_file(),
    reason="local MERT checkpoint is not installed",
)
def test_real_model_extracts_new_synthetic_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the pinned model and Essentia without using reference tracks."""
    monkeypatch.setattr(run, "PROJECT_ROOT", tmp_path)
    audio = tmp_path / "synthetic.wav"
    _write_wave(audio, 220)
    manifest = tmp_path / "manifest.csv"
    row = {
        "track_id": "synthetic", "file_path": str(audio), "recording_group_id": "synthetic",
        "artist": "", "title": "", "audio_source": "generated-test",
        "usage_basis": "local-test", "source_version_or_edit": "", "vinyl_release_reference": "",
    }
    write_csv(manifest, MANIFEST_FIELDS, [row])
    config_data = json.loads((Path(__file__).resolve().parents[1] / "config/similarity.example.json").read_text())
    config_data["model_path"] = str(Path(__file__).resolve().parents[1] / "models/MERT-v1-95M")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))
    summary = run.extract_run(manifest, config_path, "synthetic-run")
    assert summary["ok"] == 1, (tmp_path / "outputs/similarity/synthetic-run/features.jsonl").read_text()
    environment_path = tmp_path / "outputs/similarity/synthetic-run/environment.json"
    initial_environment_inode = environment_path.stat().st_ino
    assert run.extract_run(manifest, config_path, "synthetic-run")["ok"] == 1
    assert environment_path.stat().st_ino == initial_environment_inode
    feature = run.load_features(tmp_path / "outputs/similarity/synthetic-run")["synthetic"]
    assert feature["source_sample_rate"] == 44_100
    assert feature["source_channels"] == 1
    with np.load(tmp_path / "outputs/similarity/synthetic-run" / feature["embedding_file"]) as vectors:
        assert vectors["pooled_uniform"].shape == (768,)
        assert np.linalg.norm(vectors["pooled_uniform"]) == pytest.approx(1, abs=1e-5)
    wrong_hashes = {**config_data["model_files_sha256"], "modeling_MERT.py": "0" * 64}
    config_data["model_files_sha256"] = wrong_hashes
    with pytest.raises(ValueError, match="model artifact SHA-256 mismatch"):
        MertEncoder(Config(**{**config_data, "development_anchor_ids": (), "heldout_anchor_ids": ()}))
