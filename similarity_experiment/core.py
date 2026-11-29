"""Manifest, audio, and feature extraction for the local similarity study."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.signal import find_peaks, resample_poly, stft

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FIELDS = (
    "track_id", "file_path", "recording_group_id", "artist", "title",
    "audio_source", "usage_basis", "source_version_or_edit",
    "vinyl_release_reference",
)
REQUIRED_FIELDS = ("track_id", "file_path", "recording_group_id", "audio_source", "usage_basis")
SCORE_FEATURES = {
    "rhythm": ("onset_rate_per_second", "beat_interval_cv", "bpm_confidence"),
    "dynamics": ("loudness_db", "dynamic_complexity_db", "rms_dbfs"),
    "spectral": (
        "spectral_centroid_hz", "spectral_rolloff_hz",
        "spectral_flatness_db", "zero_crossing_rate",
        "low_ratio", "mid_ratio", "high_ratio", "spectral_flux",
    ),
}


@dataclass(frozen=True)
class Track:
    """One physical audio file and its recording identity."""

    track_id: str
    file_path: str
    recording_group_id: str
    artist: str
    title: str
    audio_source: str
    usage_basis: str
    source_version_or_edit: str
    vinyl_release_reference: str

    def resolved_path(self) -> Path:
        """Resolve relative input paths from the repository root."""
        path = Path(self.file_path).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Config:
    """Frozen analysis settings; fields are intentionally explicit."""

    schema_version: int
    model_id: str
    model_revision: str
    model_sha256: str
    model_files_sha256: dict[str, str]
    model_path: str
    model_license: str
    model_layer: int
    device: str
    analysis_sample_rate: int
    model_sample_rate: int
    window_seconds: float
    hop_seconds: float
    selected_windows: int
    hybrid_embedding_weight: float
    seed: int
    development_anchor_ids: tuple[str, ...]
    heldout_anchor_ids: tuple[str, ...]

    @classmethod
    def from_json(cls, path: Path) -> Config:
        """Load and validate a run configuration."""
        data = json.loads(path.read_text(encoding="utf-8"))
        expected = set(cls.__dataclass_fields__)
        if set(data) != expected:
            raise ValueError(f"config fields differ: missing={sorted(expected-set(data))}, extra={sorted(set(data)-expected)}")
        data["development_anchor_ids"] = tuple(data["development_anchor_ids"])
        data["heldout_anchor_ids"] = tuple(data["heldout_anchor_ids"])
        config = cls(**data)
        if config.schema_version != 1:
            raise ValueError("config schema_version must be 1")
        if config.analysis_sample_rate != 44_100 or config.model_sample_rate != 24_000:
            raise ValueError("this implementation requires 44100 Hz analysis and 24000 Hz MERT audio")
        if not 0 <= config.model_layer <= 12:
            raise ValueError("model_layer must be between 0 and 12")
        if config.window_seconds <= 0 or config.hop_seconds <= 0 or config.selected_windows < 1:
            raise ValueError("window_seconds, hop_seconds, and selected_windows must be positive")
        if not 0 <= config.hybrid_embedding_weight <= 1:
            raise ValueError("hybrid_embedding_weight must be between 0 and 1")
        if config.device not in {"auto", "cpu", "mps"}:
            raise ValueError("device must be auto, cpu, or mps")
        if set(config.model_files_sha256) != {
            "config.json", "preprocessor_config.json",
            "configuration_MERT.py", "modeling_MERT.py",
        } or any(len(value) != 64 for value in config.model_files_sha256.values()):
            raise ValueError("model_files_sha256 must contain four pinned model artifact hashes")
        if len(set(config.development_anchor_ids + config.heldout_anchor_ids)) != len(
            config.development_anchor_ids + config.heldout_anchor_ids
        ):
            raise ValueError("anchor IDs must be unique across both splits")
        return config

    def resolved_model_path(self) -> Path:
        """Resolve the downloaded model directory."""
        path = Path(self.model_path).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path


def read_manifest(path: Path) -> list[Track]:
    """Read a dedicated similarity manifest; accept a header-only file."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or set(reader.fieldnames) != set(MANIFEST_FIELDS):
            raise ValueError(f"manifest needs exactly these columns: {', '.join(MANIFEST_FIELDS)}")
        tracks: list[Track] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"manifest row {row_number} has extra fields")
            values = {field: (row.get(field) or "").strip() for field in MANIFEST_FIELDS}
            missing = [field for field in REQUIRED_FIELDS if not values[field]]
            if missing:
                raise ValueError(f"manifest row {row_number} is missing {', '.join(missing)}")
            if values["track_id"] in seen:
                raise ValueError(f"duplicate track_id: {values['track_id']}")
            seen.add(values["track_id"])
            tracks.append(Track(**values))
    return tracks


def validate_inputs(tracks: list[Track], config: Config) -> dict[str, Any]:
    """Check file paths and split IDs before expensive extraction."""
    missing = [track.track_id for track in tracks if not track.resolved_path().is_file()]
    ids = {track.track_id for track in tracks}
    unknown_anchors = sorted(set(config.development_anchor_ids + config.heldout_anchor_ids) - ids)
    if missing or unknown_anchors:
        raise ValueError(f"missing audio for {missing}; unknown anchor IDs {unknown_anchors}")
    groups = {track.recording_group_id for track in tracks}
    return {
        "tracks": len(tracks), "recording_groups": len(groups),
        "development_anchors": len(config.development_anchor_ids),
        "heldout_anchors": len(config.heldout_anchor_ids),
        "empty": not tracks,
    }


def sha256_file(path: Path) -> str:
    """Hash the exact source bytes without loading the file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    """Hash a JSON-compatible value with stable key ordering."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    """Replace a JSON file only after a complete write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Write deterministic UTF-8 CSV, including a header for empty rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write structured rows without a second in-memory serialization copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a run JSONL file, accepting an empty file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def environment_info(model_hash: str | None = None) -> dict[str, Any]:
    """Record the runtime that produced this run."""
    packages: dict[str, str | None] = {}
    for name in ("essentia", "numpy", "scipy", "torch", "transformers", "huggingface-hub", "mutagen"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": packages, "model_sha256": model_hash,
    }


def _get_algorithm(name: str) -> Any:
    """Resolve Essentia algorithms at runtime for its generated bindings."""
    import essentia.standard as standard

    algorithm = getattr(standard, name, None)
    if algorithm is None:
        raise RuntimeError(f"Essentia algorithm unavailable: {name}")
    return algorithm


def decode_audio(track: Track, sample_rate: int) -> np.ndarray:
    """Decode to mono with Essentia's documented mix downmix policy."""
    loader = _get_algorithm("MonoLoader")(
        filename=str(track.resolved_path()), sampleRate=sample_rate, downmix="mix",
    )
    audio = np.asarray(loader(), dtype=np.float32)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("decoded audio is empty or non-finite")
    return audio


def source_audio_info(track: Track) -> dict[str, Any]:
    """Read source format fields without decoding the full recording twice."""
    from mutagen import File, MutagenError

    try:
        inspected = File(track.resolved_path())
    except MutagenError:
        inspected = None
    info = getattr(inspected, "info", None)
    if info is None:
        return {
            "source_sample_rate": None, "source_channels": None,
            "source_bitrate": None, "source_metadata_status": "unavailable",
        }
    return {
        "source_sample_rate": getattr(info, "sample_rate", None),
        "source_channels": getattr(info, "channels", None),
        "source_bitrate": getattr(info, "bitrate", None),
        "source_metadata_status": "ok",
    }


def window_grid(audio: np.ndarray, config: Config) -> list[dict[str, Any]]:
    """Calculate local features on a fixed five-second candidate grid."""
    size = round(config.window_seconds * config.analysis_sample_rate)
    hop = round(config.hop_seconds * config.analysis_sample_rate)
    if audio.size < size:
        raise ValueError("track is shorter than one full analysis window")
    starts = list(range(0, audio.size - size + 1, hop))
    features = [local_features(audio[start:start + size], config.analysis_sample_rate) for start in starts]
    rms_values = np.asarray([item["rms"] for item in features])
    positive = rms_values[rms_values > 0]
    reference = float(np.median(positive)) if positive.size else 0.0
    minimum_rms = max(1e-5, reference * 0.05)
    grid: list[dict[str, Any]] = []
    for index, (start, feature) in enumerate(zip(starts, features, strict=True)):
        reason = None
        if feature["rms"] < minimum_rms:
            reason = "near_silence"
        # Clipping is recorded, not rejected: old masters can contain limited peaks.
        feature["clipped_fraction"] = float(np.mean(np.abs(audio[start:start + size]) >= 0.999))
        grid.append({
            "index": index, "start_seconds": round(start / config.analysis_sample_rate, 4),
            "end_seconds": round((start + size) / config.analysis_sample_rate, 4),
            "quality_reason": reason, "features": feature,
        })
    if all(item["quality_reason"] for item in grid):
        raise ValueError("no usable windows after near-silence screening")
    return grid


@lru_cache(maxsize=8)
def _mel_filterbank(sample_rate: int, fft_size: int, bands: int = 24) -> np.ndarray:
    """Construct a deterministic triangular mel filterbank for MFCC summaries."""
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10 ** (mel / 2595.0) - 1.0)
    points = mel_to_hz(np.linspace(hz_to_mel(40.0), hz_to_mel(sample_rate / 2), bands + 2))
    bins = np.floor((fft_size + 1) * points / sample_rate).astype(int)
    filters = np.zeros((bands, fft_size // 2 + 1), dtype=np.float32)
    for index in range(bands):
        left, center, right = bins[index:index + 3]
        if left < center:
            filters[index, left:center] = np.linspace(0, 1, center - left, endpoint=False)
        if center < right:
            filters[index, center:right] = np.linspace(1, 0, right - center, endpoint=False)
    return filters


def local_features(audio: np.ndarray, sample_rate: int) -> dict[str, float | list[float]]:
    """Measure energy, attack activity, frequency balance, and timbre."""
    fft_size, hop = 2048, 1024
    _, _, complex_spectrum = stft(
        audio, fs=sample_rate, nperseg=fft_size, noverlap=fft_size - hop,
        boundary=None, padded=False,
    )
    magnitudes = np.abs(complex_spectrum).T.astype(np.float32)
    power = magnitudes ** 2
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)
    total_power = float(power.sum()) + 1e-12
    ratios = [
        float(power[:, (frequencies >= low) & (frequencies < high)].sum() / total_power)
        for low, high in ((20, 250), (250, 4000), (4000, sample_rate / 2 + 1))
    ]
    unit_spectrum = magnitudes / (np.linalg.norm(magnitudes, axis=1, keepdims=True) + 1e-12)
    flux = np.maximum(np.diff(unit_spectrum, axis=0), 0).sum(axis=1)
    flux_median = float(np.median(flux)) if flux.size else 0.0
    flux_mad = float(np.median(np.abs(flux - flux_median))) if flux.size else 0.0
    peaks, _ = find_peaks(flux, height=flux_median + 2 * flux_mad)
    mel_power = power @ _mel_filterbank(sample_rate, fft_size).T
    mfcc = dct(np.log(mel_power + 1e-10), type=2, norm="ortho", axis=1)[:, 1:9]
    return {
        "rms": float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
        "onset_rate_per_second": float(peaks.size / (audio.size / sample_rate)),
        "spectral_flux": float(np.mean(flux)) if flux.size else 0.0,
        "low_ratio": ratios[0], "mid_ratio": ratios[1], "high_ratio": ratios[2],
        "mfcc_mean": [float(item) for item in np.mean(mfcc, axis=0)],
    }


def _selection_vector(window: dict[str, Any]) -> np.ndarray:
    """Flatten local features into a vector for diversity selection."""
    feature = window["features"]
    return np.asarray([
        math.log10(float(feature["rms"]) + 1e-9),
        float(feature["onset_rate_per_second"]), float(feature["spectral_flux"]),
        float(feature["low_ratio"]), float(feature["mid_ratio"]), float(feature["high_ratio"]),
        *feature["mfcc_mean"],
    ], dtype=np.float64)


def select_windows(grid: list[dict[str, Any]], count: int, policy: str) -> list[int]:
    """Select uniform or temporally spread, feature-diverse window indices."""
    usable = [item for item in grid if item["quality_reason"] is None]
    if not usable:
        return []
    target = min(count, len(usable))
    if policy == "uniform":
        positions = np.linspace(0, len(usable) - 1, target)
        return [usable[round(float(position))]["index"] for position in positions]
    if policy != "guided":
        raise ValueError(f"unknown selection policy: {policy}")
    values = np.stack([_selection_vector(item) for item in usable])
    center = np.median(values, axis=0)
    scale = np.maximum(np.median(np.abs(values - center), axis=0), 1e-6)
    normalized = np.clip((values - center) / scale, -8, 8)
    chosen: list[int] = []
    quarters = np.array_split(np.arange(len(usable)), min(4, target))
    quarter_by_position = {
        int(position): quarter_number
        for quarter_number, quarter in enumerate(quarters)
        for position in quarter
    }
    for quarter in quarters:
        if quarter.size:
            local_center = np.median(normalized[quarter], axis=0)
            best = int(quarter[np.argmin(np.linalg.norm(normalized[quarter] - local_center, axis=1))])
            chosen.append(best)
    while len(chosen) < target:
        remaining = [index for index in range(len(usable)) if index not in chosen]
        cap = math.ceil(target / len(quarters)) + 1
        counts = {quarter: sum(quarter_by_position[index] == quarter for index in chosen) for quarter in range(len(quarters))}
        spread_remaining = [index for index in remaining if counts[quarter_by_position[index]] < cap]
        if spread_remaining:
            remaining = spread_remaining
        novelty = np.asarray([
            np.linalg.norm(normalized[index] - normalized[max(0, index - 1)])
            for index in remaining
        ])
        diversity = np.asarray([
            min(np.linalg.norm(normalized[index] - normalized[prior]) for prior in chosen)
            for index in remaining
        ])
        separation = np.asarray([
            min(abs(index - prior) for prior in chosen) for index in remaining
        ])
        scores = diversity + 0.25 * novelty + 0.1 * np.minimum(separation, 4)
        chosen.append(remaining[int(np.argmax(scores))])
    return sorted(usable[index]["index"] for index in chosen)


def whole_track_features(audio: np.ndarray, grid: list[dict[str, Any]]) -> dict[str, float | None]:
    """Compute the existing Essentia profile plus local feature summaries."""
    from scripts.essentia_experiment import extract_similarity_descriptors

    bpm: float | None = None
    confidence: float | None = None
    beats: Any = np.asarray([], dtype=np.float32)
    try:
        detected_bpm, beats, detected_confidence, _, _ = _get_algorithm("RhythmExtractor2013")(
            method="multifeature"
        )(audio)
        bpm, confidence = float(detected_bpm), float(detected_confidence)
    except (RuntimeError, ValueError):
        pass
    result = extract_similarity_descriptors(audio, beats)
    result["bpm"] = bpm if bpm and math.isfinite(bpm) and bpm > 0 else None
    result["bpm_confidence"] = confidence if confidence and math.isfinite(confidence) else None
    usable = [item["features"] for item in grid if item["quality_reason"] is None]
    for key in ("low_ratio", "mid_ratio", "high_ratio", "spectral_flux"):
        result[key] = float(np.median([float(item[key]) for item in usable])) if usable else None
    return result


class MertEncoder:
    """Frozen local MERT encoder loaded from checked local artifacts."""

    def __init__(self, config: Config) -> None:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        model_path = config.resolved_model_path()
        weights = model_path / "pytorch_model.bin"
        if not weights.is_file():
            raise FileNotFoundError(f"MERT weights missing: {weights}")
        actual_hash = sha256_file(weights)
        if actual_hash != config.model_sha256:
            raise ValueError(f"MERT checkpoint SHA-256 mismatch: {actual_hash}")
        for name, expected_hash in config.model_files_sha256.items():
            artifact = model_path / name
            if not artifact.is_file() or sha256_file(artifact) != expected_hash:
                raise ValueError(f"MERT model artifact SHA-256 mismatch: {name}")
        self.torch = torch
        self.config = config
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            str(model_path), local_files_only=True,
        )
        if self.processor.sampling_rate != config.model_sample_rate:
            raise ValueError("model processor sample rate does not match config")
        self.model = AutoModel.from_pretrained(
            str(model_path), trust_remote_code=True, local_files_only=True,
            use_safetensors=False,
        ).eval()
        self.device = "mps" if config.device == "auto" and torch.backends.mps.is_available() else config.device
        if self.device == "auto":
            self.device = "cpu"
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")
        self.model.to(self.device)
        torch.manual_seed(config.seed)

    def encode(self, audio: np.ndarray) -> np.ndarray:
        """Mean-pool the selected hidden layer over time, then unit-normalize."""
        source_rate = self.config.analysis_sample_rate
        target_rate = self.config.model_sample_rate
        gcd = math.gcd(source_rate, target_rate)
        resampled = resample_poly(audio, target_rate // gcd, source_rate // gcd).astype(np.float32)
        inputs = self.processor(resampled, sampling_rate=target_rate, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model(**inputs, output_hidden_states=True)
        vector = output.hidden_states[self.config.model_layer].mean(dim=1).squeeze(0)
        array = vector.detach().cpu().numpy().astype(np.float32)
        magnitude = float(np.linalg.norm(array))
        if not np.isfinite(array).all() or magnitude <= 1e-12:
            raise ValueError("MERT returned a non-finite or zero vector")
        return array / magnitude
