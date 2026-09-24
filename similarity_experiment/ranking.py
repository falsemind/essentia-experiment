"""Exact local retrieval, method ablations, and blind judgment export."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from typing import Any

import numpy as np

from .core import SCORE_FEATURES, atomic_json, write_csv
from .run import load_embedding, load_features, load_run

METHODS = (
    "descriptor", "mert_uniform", "mert_local", "mert_guided",
    "mert_guided_local", "hybrid",
)
RANKING_FIELDS = (
    "query_track_id", "candidate_track_id", "candidate_recording_group_id",
    "method", "rank", "score", "descriptor_score", "mert_uniform_score",
    "mert_local_score", "mert_guided_score", "mert_guided_local_score", "match_query_start_s",
    "match_candidate_start_s",
)
JUDGMENT_FIELDS = (
    "review_order", "query_code", "candidate_code", "pair_id", "rating",
    "keeper", "uncertain", "reasons", "notes", "listened_timestamps",
)
REVIEW_MAP_FIELDS = (
    "pair_id", "repeat_of_pair_id", "query_track_id", "candidate_track_id", "query_path",
    "candidate_path", "query_artist", "query_title", "candidate_artist",
    "candidate_title",
)


def _number(value: Any) -> float | None:
    """Return only usable finite descriptor values."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fit_scaler(features: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Fit robust center and scale for each descriptor on the frozen corpus."""
    names = {name for group in SCORE_FEATURES.values() for name in group}
    scaler: dict[str, dict[str, float]] = {}
    for name in sorted(names):
        values = [
            number for feature in features.values()
            if (number := _number(feature["whole"].get(name))) is not None
        ]
        if values:
            array = np.asarray(values)
            median = float(np.median(array))
            mad = float(np.median(np.abs(array - median)))
            scaler[name] = {"center": median, "scale": max(1e-6, 1.4826 * mad)}
    return scaler


def _tempo_distance(first: Any, second: Any) -> float | None:
    """Measure log-tempo distance allowing half and double time."""
    a, b = _number(first), _number(second)
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    ratio = abs(math.log2(a / b))
    return min(abs(ratio - octave) for octave in (0, 1, 2)) / 0.25


def descriptor_score(
    first: dict[str, Any], second: dict[str, Any],
    scaler: dict[str, dict[str, float]],
) -> float:
    """Compare groups equally while ignoring unavailable measurements."""
    family_distances: list[float] = []
    for family, names in SCORE_FEATURES.items():
        distances = []
        for name in names:
            a, b = _number(first.get(name)), _number(second.get(name))
            if a is not None and b is not None and name in scaler:
                distances.append(min(abs(a - b) / scaler[name]["scale"], 8.0))
        if family == "rhythm":
            tempo = _tempo_distance(first.get("bpm"), second.get("bpm"))
            if tempo is not None:
                distances.append(min(tempo, 8.0))
        if distances:
            family_distances.append(float(np.mean(distances)))
    return -float(np.mean(family_distances)) if family_distances else -1e6


def pooled_vector(vectors: dict[int, np.ndarray], indices: list[int]) -> np.ndarray:
    """Pool selected normalized local vectors and normalize again."""
    matrix = np.stack([vectors[index] for index in indices])
    pooled = np.mean(matrix, axis=0)
    magnitude = float(np.linalg.norm(pooled))
    if magnitude <= 1e-12:
        raise ValueError("pooled embedding has zero magnitude")
    return pooled / magnitude


def local_match_score(
    first: dict[int, np.ndarray], first_indices: list[int],
    second: dict[int, np.ndarray], second_indices: list[int],
) -> tuple[float, int, int]:
    """Score mutual window coverage and return one illustrative match."""
    matrix = np.stack([first[index] for index in first_indices]) @ np.stack(
        [second[index] for index in second_indices]
    ).T
    query_best = np.sort(np.max(matrix, axis=1))
    candidate_best = np.sort(np.max(matrix, axis=0))
    if query_best.size > 2:
        query_best = query_best[:-1]
    if candidate_best.size > 2:
        candidate_best = candidate_best[:-1]
    query_index, candidate_index = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
    return (
        float((np.mean(query_best) + np.mean(candidate_best)) / 2),
        first_indices[int(query_index)], second_indices[int(candidate_index)],
    )


def _rank_percentiles(scores: dict[str, float]) -> dict[str, float]:
    """Convert scores to 0..1 percentiles with deterministic ties."""
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    denominator = max(1, len(ordered) - 1)
    return {candidate: 1 - index / denominator for index, candidate in enumerate(ordered)}


def _pair_id(run_id: str, query_id: str, candidate_id: str) -> str:
    payload = f"{run_id}\0{query_id}\0{candidate_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def rank_run(run_id: str) -> dict[str, Any]:
    """Rank all eligible recording groups and export a blinded review pool."""
    run_dir, config, manifest = load_run(run_id)
    if not (run_dir / "features.jsonl").is_file():
        raise FileNotFoundError("run has no extracted features; run extract first")
    features = load_features(run_dir)
    manifest_by_id = {row["track_id"]: row for row in manifest}
    groups: dict[str, str] = {}
    for row in manifest:
        if row["track_id"] in features:
            groups.setdefault(row["recording_group_id"], row["track_id"])
    canonical_ids = list(groups.values())
    requested_queries = list(config.development_anchor_ids + config.heldout_anchor_ids)
    query_ids = requested_queries or canonical_ids
    missing = [query_id for query_id in query_ids if query_id not in features]
    if missing:
        raise ValueError(f"anchors failed extraction: {missing}")

    scaler = fit_scaler(features)
    atomic_json(run_dir / "descriptor-scaler.json", scaler)
    vectors = {track_id: load_embedding(run_dir, features[track_id]) for track_id in set(canonical_ids + query_ids)}
    uniform = {
        track_id: pooled_vector(vectors[track_id], features[track_id]["uniform_indices"])
        for track_id in vectors
    }
    guided = {
        track_id: pooled_vector(vectors[track_id], features[track_id]["guided_indices"])
        for track_id in vectors
    }
    rankings: list[dict[str, Any]] = []
    top_by_query: dict[str, set[str]] = defaultdict(set)
    for query_id in query_ids:
        per_candidate: dict[str, dict[str, Any]] = {}
        for candidate_id in canonical_ids:
            candidate = manifest_by_id[candidate_id]
            if candidate["recording_group_id"] == manifest_by_id[query_id]["recording_group_id"]:
                continue
            local, query_index, candidate_index = local_match_score(
                vectors[query_id], features[query_id]["uniform_indices"],
                vectors[candidate_id], features[candidate_id]["uniform_indices"],
            )
            guided_local, guided_query_index, guided_candidate_index = local_match_score(
                vectors[query_id], features[query_id]["guided_indices"],
                vectors[candidate_id], features[candidate_id]["guided_indices"],
            )
            per_candidate[candidate_id] = {
                "descriptor": descriptor_score(
                    features[query_id]["whole"], features[candidate_id]["whole"], scaler,
                ),
                "mert_uniform": float(uniform[query_id] @ uniform[candidate_id]),
                "mert_local": local,
                "mert_guided": float(guided[query_id] @ guided[candidate_id]),
                "mert_guided_local": guided_local,
                "match_query_start_s": round(query_index * config.hop_seconds, 4),
                "match_candidate_start_s": round(candidate_index * config.hop_seconds, 4),
                "guided_match_query_start_s": round(guided_query_index * config.hop_seconds, 4),
                "guided_match_candidate_start_s": round(guided_candidate_index * config.hop_seconds, 4),
            }
        descriptor_ranks = _rank_percentiles({key: value["descriptor"] for key, value in per_candidate.items()})
        embedding_ranks = _rank_percentiles({key: value["mert_uniform"] for key, value in per_candidate.items()})
        for candidate_id, scores in per_candidate.items():
            scores["hybrid"] = (
                config.hybrid_embedding_weight * embedding_ranks[candidate_id]
                + (1 - config.hybrid_embedding_weight) * descriptor_ranks[candidate_id]
            )
        for method in METHODS:
            ordered = sorted(per_candidate, key=lambda candidate_id: (-per_candidate[candidate_id][method], candidate_id))
            for position, candidate_id in enumerate(ordered, start=1):
                scores = per_candidate[candidate_id]
                rankings.append({
                    "query_track_id": query_id,
                    "candidate_track_id": candidate_id,
                    "candidate_recording_group_id": manifest_by_id[candidate_id]["recording_group_id"],
                    "method": method, "rank": position, "score": round(scores[method], 8),
                    "descriptor_score": round(scores["descriptor"], 8),
                    "mert_uniform_score": round(scores["mert_uniform"], 8),
                    "mert_local_score": round(scores["mert_local"], 8),
                    "mert_guided_score": round(scores["mert_guided"], 8),
                    "mert_guided_local_score": round(scores["mert_guided_local"], 8),
                    "match_query_start_s": (
                        scores["guided_match_query_start_s"] if method == "mert_guided_local"
                        else scores["match_query_start_s"] if method == "mert_local" else ""
                    ),
                    "match_candidate_start_s": (
                        scores["guided_match_candidate_start_s"] if method == "mert_guided_local"
                        else scores["match_candidate_start_s"] if method == "mert_local" else ""
                    ),
                })
                if query_id in requested_queries and position <= 10:
                    top_by_query[query_id].add(candidate_id)
    write_csv(run_dir / "rankings.csv", RANKING_FIELDS, rankings)

    def export_sheet(anchor_ids: tuple[str, ...], suffix: str) -> tuple[int, int]:
        rng = random.Random(config.seed)
        sheet: list[dict[str, Any]] = []
        review_map: list[dict[str, Any]] = []
        for query_number, query_id in enumerate(anchor_ids, start=1):
            candidates = sorted(top_by_query[query_id])
            rng.shuffle(candidates)
            for candidate_number, candidate_id in enumerate(candidates, start=1):
                pair_id = _pair_id(run_id, query_id, candidate_id)
                sheet.append({
                    "review_order": len(sheet) + 1, "query_code": f"Q{query_number:03d}",
                    "candidate_code": f"C{candidate_number:03d}", "pair_id": pair_id,
                    "rating": "", "keeper": "", "uncertain": "", "reasons": "",
                    "notes": "", "listened_timestamps": "",
                })
                query, candidate = manifest_by_id[query_id], manifest_by_id[candidate_id]
                review_map.append({
                    "pair_id": pair_id, "repeat_of_pair_id": "", "query_track_id": query_id,
                    "candidate_track_id": candidate_id,
                    "query_path": query["resolved_path"], "candidate_path": candidate["resolved_path"],
                    "query_artist": query["artist"], "query_title": query["title"],
                    "candidate_artist": candidate["artist"], "candidate_title": candidate["title"],
                })
        write_csv(run_dir / f"judgment-sheet{suffix}.csv", JUDGMENT_FIELDS, sheet)
        write_csv(run_dir / f"review-map{suffix}.csv", REVIEW_MAP_FIELDS, review_map)
        repeat_count = 0
        if not suffix:
            repeat_count = min(len(sheet), max(1, round(len(sheet) * 0.05))) if sheet else 0
            source_by_pair = {item["pair_id"]: item for item in review_map}
            repeated = rng.sample(sheet, repeat_count)
            new_codes = rng.sample(range(100_000, 1_000_000), repeat_count * 2)
            repeat_sheet: list[dict[str, Any]] = []
            repeat_map: list[dict[str, Any]] = []
            for order, original in enumerate(repeated, start=1):
                original_pair_id = original["pair_id"]
                repeat_pair_id = hashlib.sha256(f"{original_pair_id}:repeat".encode()).hexdigest()[:20]
                repeat_sheet.append({
                    **original, "pair_id": repeat_pair_id, "review_order": order,
                    "query_code": f"Q{new_codes[2 * (order - 1)]}",
                    "candidate_code": f"C{new_codes[2 * (order - 1) + 1]}",
                })
                repeat_map.append({
                    **source_by_pair[original_pair_id], "pair_id": repeat_pair_id,
                    "repeat_of_pair_id": original_pair_id,
                })
            write_csv(run_dir / "judgment-sheet-repeats.csv", JUDGMENT_FIELDS, repeat_sheet)
            write_csv(run_dir / "review-map-repeats.csv", REVIEW_MAP_FIELDS, repeat_map)
        return len(sheet), repeat_count

    development_pairs, _ = export_sheet(config.development_anchor_ids, "-development")
    heldout_pairs, repeat_pairs = export_sheet(config.heldout_anchor_ids, "")
    summary = {
        "run_id": run_id, "ranked_queries": len(query_ids),
        "candidate_groups": len(canonical_ids), "ranking_rows": len(rankings),
        "blinded_pairs": heldout_pairs, "development_pairs": development_pairs,
        "repeat_pairs": repeat_pairs,
    }
    atomic_json(run_dir / "ranking-summary.json", summary)
    return summary
