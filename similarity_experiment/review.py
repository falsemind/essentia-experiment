"""Blind, terminal-based listening review on macOS."""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .core import sha256_file, write_csv
from .ranking import JUDGMENT_FIELDS
from .run import load_run


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _verified_source(
    files: dict[str, str], side: str, source_by_id: dict[str, dict[str, str]],
) -> Path:
    """Require the exact snapshotted bytes immediately before playback."""
    source = Path(files[f"{side}_path"])
    snapshot = source_by_id[files[f"{side}_track_id"]]
    if source != Path(snapshot["resolved_path"]) or sha256_file(source) != snapshot["file_sha256"]:
        raise ValueError("source audio changed since extraction; create a new run")
    return source


def _write_clip(source: Path, destination: Path, sample_rate: int = 44_100) -> str:
    """Decode a centered 60-second mono audition clip without exposing its name."""
    import essentia.standard as standard

    audio = np.asarray(standard.MonoLoader(
        filename=str(source), sampleRate=sample_rate, downmix="mix",
    )(), dtype=np.float32)
    duration = audio.size / sample_rate
    start_seconds = max(0.0, (duration - 60.0) / 2)
    start = round(start_seconds * sample_rate)
    clip = np.clip(audio[start:start + 60 * sample_rate], -1, 1)
    pcm = (clip * 32767).astype("<i2")
    with wave.open(str(destination), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return f"{start_seconds:.1f}-{min(duration, start_seconds + 60):.1f}s"


def review_run(
    run_id: str, judgments_path: Path | None = None, split: str = "heldout",
) -> dict[str, Any]:
    """Play anonymous query/candidate clips and save each judgment immediately."""
    if split not in {"development", "heldout", "repeats"}:
        raise ValueError("review split must be development, heldout, or repeats")
    if shutil.which("afplay") is None:
        raise RuntimeError("blind terminal review currently needs macOS afplay")
    run_dir, _, manifest = load_run(run_id)
    source_by_id = {item["track_id"]: item for item in manifest}
    suffix = "" if split == "heldout" else f"-{split}"
    template = run_dir / f"judgment-sheet{suffix}.csv"
    if not template.is_file():
        raise FileNotFoundError("run rank before starting listening review")
    destination = judgments_path or run_dir / f"judgments{suffix}.csv"
    sheet = _read_rows(template)
    prior = {row["pair_id"]: row for row in _read_rows(destination)} if destination.is_file() else {}
    mapping = {row["pair_id"]: row for row in _read_rows(run_dir / f"review-map{suffix}.csv")}
    answers = [prior.get(row["pair_id"], row) for row in sheet]
    with tempfile.TemporaryDirectory(prefix="similarity-review-") as directory:
        temporary = Path(directory)
        for index, row in enumerate(answers):
            if row.get("rating") or row.get("uncertain"):
                continue
            files = mapping[row["pair_id"]]
            print(f"\n{row['review_order']}/{len(answers)}  {row['query_code']} → {row['candidate_code']}")
            clips: dict[str, tuple[Path, str]] = {}
            listened: list[str] = []
            while True:
                action = input("q/c: 60s clip, Q/C: full track, 0–3: rate, u: uncertain, s: skip, x: stop > ").strip()
                if action in {"q", "c"}:
                    side = "query" if action == "q" else "candidate"
                    source = _verified_source(files, side, source_by_id)
                    if side not in clips:
                        output = temporary / f"{side}.wav"
                        interval = _write_clip(source, output)
                        clips[side] = (output, interval)
                    subprocess.run(["afplay", str(clips[side][0])], check=True)
                    listened.append(f"{side}:{clips[side][1]}")
                elif action in {"Q", "C"}:
                    side = "query" if action == "Q" else "candidate"
                    source = _verified_source(files, side, source_by_id)
                    subprocess.run(["afplay", str(source)], check=True)
                    listened.append(f"{side}:full")
                elif action in {"0", "1", "2", "3"}:
                    if not any(item.startswith("query:") for item in listened) or not any(
                        item.startswith("candidate:") for item in listened
                    ):
                        print("Listen to both the query and candidate before rating.")
                        continue
                    keeper = input("Would you audition/save/hunt it? (y/n) > ").strip().lower()
                    if keeper not in {"y", "n"}:
                        print("Enter y or n; rating not saved.")
                        continue
                    row["rating"] = action
                    row["keeper"] = "1" if keeper == "y" else "0"
                    row["uncertain"] = ""
                    row["reasons"] = input("Sound reasons (optional) > ").strip()
                    row["notes"] = input("Notes (optional) > ").strip()
                    row["listened_timestamps"] = "; ".join(listened)
                    break
                elif action == "u":
                    row["uncertain"] = "1"
                    row["notes"] = input("Why uncertain? (optional) > ").strip()
                    row["listened_timestamps"] = "; ".join(listened)
                    break
                elif action == "s":
                    break
                elif action == "x":
                    write_csv(destination, JUDGMENT_FIELDS, answers)
                    return {"judgments": str(destination), "completed": sum(bool(item.get("rating")) for item in answers)}
                else:
                    print("Unknown action.")
            write_csv(destination, JUDGMENT_FIELDS, answers)
    return {"judgments": str(destination), "completed": sum(bool(item.get("rating")) for item in answers)}
