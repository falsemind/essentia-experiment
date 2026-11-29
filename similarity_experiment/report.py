"""Human-judgment validation and held-out retrieval reports."""

from __future__ import annotations

import csv
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .core import read_jsonl, write_csv
from .ranking import METHODS
from .run import load_run

METRIC_FIELDS = (
    "method", "complete_anchors", "mean_keepers_at_10", "mean_similar_at_10",
    "mean_ndcg_at_10", "mean_unique_artists_at_10",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read UTF-8 CSV rows, returning an empty list for a missing optional file."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_judgments(path: Path) -> dict[str, dict[str, Any]]:
    """Parse ratings while keeping uncertain and unfilled pairs separate."""
    parsed: dict[str, dict[str, Any]] = {}
    for number, row in enumerate(_read_csv(path), start=2):
        pair_id = (row.get("pair_id") or "").strip()
        if not pair_id or pair_id in parsed:
            raise ValueError(f"invalid or duplicate pair_id at judgment row {number}")
        uncertain_text = (row.get("uncertain") or "").strip().lower()
        if uncertain_text not in {"", "0", "1", "no", "yes", "false", "true", "n", "y"}:
            raise ValueError(f"invalid uncertain flag at judgment row {number}")
        uncertain = uncertain_text in {"1", "yes", "true", "y"}
        rating_text = (row.get("rating") or "").strip()
        keeper_text = (row.get("keeper") or "").strip().lower()
        if uncertain:
            parsed[pair_id] = {"uncertain": True, "notes": row.get("notes") or ""}
            continue
        if not rating_text and not keeper_text:
            continue
        if rating_text not in {"0", "1", "2", "3"} or keeper_text not in {"0", "1", "no", "yes", "false", "true"}:
            raise ValueError(f"invalid rating/keeper at judgment row {number}")
        parsed[pair_id] = {
            "uncertain": False, "rating": int(rating_text),
            "keeper": keeper_text in {"1", "yes", "true"},
            "notes": row.get("notes") or "",
        }
    return parsed


def _dcg(ratings: list[int]) -> float:
    return sum((2 ** rating - 1) / math.log2(index + 2) for index, rating in enumerate(ratings))


def _interval(values: list[float], seed: int) -> tuple[float, float] | None:
    """Bootstrap a paired mean over anchors, not over retrieved tracks."""
    if len(values) < 2:
        return None
    array = np.asarray(values, dtype=float)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(2000, len(array)))
    means = np.mean(array[indices], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _display(value: float | str) -> str:
    """Preserve meaningful zeros in Markdown tables."""
    return "n/a" if value == "" else str(value)


def _expected_recall(
    expected_path: Path | None, rankings: list[dict[str, str]],
    manifest: list[dict[str, str]],
) -> list[str]:
    """Report handpicked-pair recall as a secondary, incomplete check."""
    if expected_path is None:
        return []
    if not expected_path.is_file():
        raise FileNotFoundError(f"expected-pairs file does not exist: {expected_path}")
    expected_rows = _read_csv(expected_path)
    group_by_track = {row["track_id"]: row["recording_group_id"] for row in manifest}
    expected: dict[str, set[str]] = defaultdict(set)
    for number, row in enumerate(expected_rows, start=2):
        query_id = (row.get("query_track_id") or "").strip()
        candidate_id = (row.get("candidate_track_id") or "").strip()
        if query_id not in group_by_track or candidate_id not in group_by_track:
            raise ValueError(f"unknown expected-pair track ID at row {number}")
        if group_by_track[query_id] != group_by_track[candidate_id]:
            expected[query_id].add(group_by_track[candidate_id])
    found: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rankings:
        if int(row["rank"]) <= 10:
            found[row["method"], row["query_track_id"]].add(row["candidate_recording_group_id"])
    lines = ["### Handpicked match check", "", "These pairs are examples, not exhaustive ground truth.", ""]
    for method in METHODS:
        matched = sum(len(groups & found[method, query_id]) for query_id, groups in expected.items())
        total = sum(len(groups) for groups in expected.values())
        lines.append(f"- {method}: {matched}/{total} expected recording groups in top 10" if total else f"- {method}: no expected pairs supplied")
    return lines + [""]


def report_run(
    run_id: str, judgments_path: Path | None = None,
    expected_pairs_path: Path | None = None,
    split: str = "heldout",
) -> dict[str, Any]:
    """Build a report from frozen rankings and independently collected ratings."""
    if split not in {"development", "heldout"}:
        raise ValueError("report split must be development or heldout")
    run_dir, config, manifest = load_run(run_id)
    suffix = "-development" if split == "development" else ""
    anchor_ids = config.development_anchor_ids if split == "development" else config.heldout_anchor_ids
    ranking_path = run_dir / "rankings.csv"
    if not ranking_path.is_file():
        raise FileNotFoundError("run has no rankings; run rank first")
    rankings = _read_csv(ranking_path)
    judgment_file = judgments_path or run_dir / f"judgments{suffix}.csv"
    judgments = read_judgments(judgment_file)
    map_rows = _read_csv(run_dir / f"review-map{suffix}.csv")
    pair_by_tracks = {
        (row["query_track_id"], row["candidate_track_id"]): row["pair_id"]
        for row in map_rows
    }
    unknown_pairs = set(judgments) - {row["pair_id"] for row in map_rows}
    if unknown_pairs:
        raise ValueError(f"judgments contain unknown pair IDs: {sorted(unknown_pairs)[:3]}")
    rows_by_method: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rankings:
        if row["query_track_id"] in anchor_ids:
            rows_by_method[row["method"], row["query_track_id"]].append(row)
    for rows in rows_by_method.values():
        rows.sort(key=lambda row: int(row["rank"]))
    manifest_by_id = {row["track_id"]: row for row in manifest}

    anchor_metrics: dict[tuple[str, str], dict[str, float]] = {}
    incomplete: list[str] = []
    for method in METHODS:
        for query_id in anchor_ids:
            top = rows_by_method[method, query_id][:10]
            if len(top) < 10:
                incomplete.append(f"{method}/{query_id}: fewer than 10 eligible candidates")
                continue
            resolved: list[dict[str, Any]] = []
            for row in top:
                pair_id = pair_by_tracks.get((query_id, row["candidate_track_id"]))
                judgment = judgments.get(pair_id or "")
                if judgment is None or judgment.get("uncertain"):
                    incomplete.append(f"{method}/{query_id}: unjudged or uncertain top-10 pair")
                    break
                resolved.append(judgment)
            if len(resolved) != 10:
                continue
            pooled_ratings = [
                int(judgments[row["pair_id"]]["rating"])
                for row in map_rows if row["query_track_id"] == query_id
                and row["pair_id"] in judgments and not judgments[row["pair_id"]].get("uncertain")
            ]
            ideal = _dcg(sorted(pooled_ratings, reverse=True)[:10])
            actual = _dcg([item["rating"] for item in resolved])
            anchor_metrics[method, query_id] = {
                "keepers": float(sum(item["keeper"] for item in resolved)),
                "similar": float(sum(item["rating"] >= 2 for item in resolved)),
                "ndcg": actual / ideal if ideal > 0 else 0.0,
                "unique_artists": float(len({
                    manifest_by_id[row["candidate_track_id"]]["artist"].strip().casefold()
                    for row in top if manifest_by_id[row["candidate_track_id"]]["artist"].strip()
                })),
            }

    metric_rows: list[dict[str, Any]] = []
    lines = [
        f"# Sound similarity report: {run_id}", "",
        f"- Manifest recordings: {len(manifest)}",
        f"- {split.title()} anchors: {len(anchor_ids)}",
        f"- Completed judgment pairs: {sum(not item.get('uncertain') for item in judgments.values())}",
        f"- Uncertain pairs: {sum(item.get('uncertain', False) for item in judgments.values())}",
        "", f"## {split.title()} listening results", "",
        "Missing or uncertain top-10 judgments exclude that anchor from the corresponding method mean.\n",
        "| Method | Complete anchors | Keepers@10 | Similar@10 | nDCG@10 | Unique artists@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        values = [anchor_metrics[method, query_id] for query_id in anchor_ids if (method, query_id) in anchor_metrics]
        row: dict[str, Any] = {"method": method, "complete_anchors": len(values)}
        for name, field in (
            ("keepers", "mean_keepers_at_10"), ("similar", "mean_similar_at_10"),
            ("ndcg", "mean_ndcg_at_10"), ("unique_artists", "mean_unique_artists_at_10"),
        ):
            row[field] = round(float(np.mean([item[name] for item in values])), 4) if values else ""
        metric_rows.append(row)
        lines.append(
            f"| {method} | {len(values)} | {_display(row['mean_keepers_at_10'])} | "
            f"{_display(row['mean_similar_at_10'])} | {_display(row['mean_ndcg_at_10'])} | "
            f"{_display(row['mean_unique_artists_at_10'])} |"
        )
    lines.extend(["", "### Keepers@10 by anchor", ""])
    lines.append("| Anchor | " + " | ".join(METHODS) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in METHODS) + " |")
    for query_id in anchor_ids:
        cells = [
            str(int(anchor_metrics[method, query_id]["keepers"]))
            if (method, query_id) in anchor_metrics else "n/a"
            for method in METHODS
        ]
        lines.append(f"| {html.escape(query_id).replace('|', '&#124;')} | " + " | ".join(cells) + " |")
    lines.extend(["", "### Paired keeper differences from uniform MERT", ""])
    for method in METHODS:
        if method == "mert_uniform":
            continue
        differences = [
            anchor_metrics[method, query_id]["keepers"] - anchor_metrics["mert_uniform", query_id]["keepers"]
            for query_id in anchor_ids
            if (method, query_id) in anchor_metrics and ("mert_uniform", query_id) in anchor_metrics
        ]
        interval = _interval(differences, config.seed)
        if differences:
            confidence = f"; bootstrap 95% interval [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else ""
            lines.append(f"- {method}: {np.mean(differences):+.2f} keepers@10 over {len(differences)} paired anchors{confidence}")
        else:
            lines.append(f"- {method}: no complete paired anchors")
    lines.extend(["", "## Extraction and review status", ""])
    features_path = run_dir / "features.jsonl"
    feature_rows = read_jsonl(features_path) if features_path.is_file() else []
    failures = [row for row in feature_rows if row["status"] == "error"]
    complete = [row for row in feature_rows if row["status"] == "ok"]
    lines.append(f"- Extraction: {len(complete)} succeeded; {len(failures)} failed")
    lines.append(f"- Total extraction time: {sum(float(row.get('elapsed_seconds', 0)) for row in complete):.1f} seconds")
    extraction_summary = run_dir / "extraction-summary.json"
    if extraction_summary.is_file():
        peak_bytes = json.loads(extraction_summary.read_text(encoding="utf-8")).get("peak_rss_bytes")
        if peak_bytes is not None:
            lines.append(f"- Extraction peak resident memory: {peak_bytes / (1024 ** 3):.2f} GiB")
    windows_path = run_dir / "windows.jsonl"
    windows = read_jsonl(windows_path) if windows_path.is_file() else []
    quality = Counter(row["quality_reason"] for row in windows if row.get("quality_reason"))
    lines.append(f"- Window quality exclusions: {dict(sorted(quality.items()))}")
    lines.append(f"- Windows with at least 1% clipped samples: {sum(row['features'].get('clipped_fraction', 0) >= 0.01 for row in windows)}")
    lines.append(f"- Incomplete method/anchor combinations: {len(set(incomplete))}")
    for issue in sorted(set(incomplete))[:15]:
        lines.append(f"  - {issue}")
    for failure in failures[:15]:
        lines.append(f"- Failed {failure['track_id']}: {failure.get('error', 'unknown error')}")
    if split == "heldout":
        repeat_map = _read_csv(run_dir / "review-map-repeats.csv")
        repeat_judgments = read_judgments(run_dir / "judgments-repeats.csv")
        unknown_repeats = set(repeat_judgments) - {row["pair_id"] for row in repeat_map}
        if unknown_repeats:
            raise ValueError(f"repeat judgments contain unknown pair IDs: {sorted(unknown_repeats)[:3]}")
        paired_repeats = [
            (judgments.get(row["repeat_of_pair_id"]), repeat_judgments.get(row["pair_id"]))
            for row in repeat_map
        ]
        complete_repeats = [
            (first, second) for first, second in paired_repeats
            if first is not None and second is not None
            and not first.get("uncertain") and not second.get("uncertain")
        ]
        lines.extend(["", "## Judgment stability", ""])
        lines.append(f"- Complete blind repeats: {len(complete_repeats)}/{len(repeat_map)}")
        if complete_repeats:
            rating_agreement = sum(first["rating"] == second["rating"] for first, second in complete_repeats)
            keeper_agreement = sum(first["keeper"] == second["keeper"] for first, second in complete_repeats)
            lines.append(f"- Exact rating agreement: {rating_agreement}/{len(complete_repeats)}")
            lines.append(f"- Keeper agreement: {keeper_agreement}/{len(complete_repeats)}")
        else:
            lines.append("- Repeat judgments are pending.")
    lines.extend(["", "## Noted failure cases", ""])
    notes = [
        (row["pair_id"], judgments[row["pair_id"]].get("notes", ""))
        for row in map_rows if row["pair_id"] in judgments and judgments[row["pair_id"]].get("notes")
    ]
    lines.extend(
        f"- {pair_id}: {html.escape(note).replace(chr(10), ' ').replace(chr(13), ' ')}"
        for pair_id, note in notes[:20]
    )
    if not notes:
        lines.append("No reviewer notes yet.")
    lines.extend(["", *_expected_recall(expected_pairs_path, rankings, manifest)])
    lines.extend(["## Decision", ""])
    fully_judged = all((method, query_id) in anchor_metrics for method in METHODS for query_id in anchor_ids)
    if split == "development":
        lines.append("Use these development results to choose and freeze settings. Do not apply the held-out decision threshold here.")
    elif not anchor_ids or not fully_judged:
        lines.append("Pending: complete all held-out top-10 judgments before applying the decision threshold.")
    else:
        contenders = []
        for method in METHODS:
            if method == "mert_uniform":
                continue
            differences = [
                anchor_metrics[method, query_id]["keepers"] - anchor_metrics["mert_uniform", query_id]["keepers"]
                for query_id in anchor_ids
            ]
            severe = sum(value <= -3 for value in differences)
            if float(np.mean(differences)) >= 1 and severe <= len(differences) / 4:
                contenders.append(method)
        lines.append(
            "Candidate for a second pilot, subject to runtime review: " + ", ".join(contenders)
            if contenders else "No added method meets the predeclared keeper improvement and regression threshold."
        )
    lines.extend(["", "This local study does not establish general product performance.", ""])
    write_csv(run_dir / f"metrics{suffix}.csv", METRIC_FIELDS, metric_rows)
    report_path = run_dir / f"report{suffix}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "run_id": run_id, "complete_anchor_method_pairs": len(anchor_metrics),
        "extraction_errors": len(failures), "report": str(report_path),
    }
