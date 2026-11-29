#!/usr/bin/env python3
"""Run the separate, local Dig sound-similarity experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from similarity_experiment.core import Config, read_manifest, validate_inputs  # noqa: E402
from similarity_experiment.ranking import rank_run  # noqa: E402
from similarity_experiment.report import report_run  # noqa: E402
from similarity_experiment.review import review_run  # noqa: E402
from similarity_experiment.run import extract_run  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the stable experiment command interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    default_manifest = PROJECT_ROOT / "data/metadata/similarity-tracks.csv"
    default_config = PROJECT_ROOT / "config/similarity.example.json"

    validate = commands.add_parser("validate", help="Check the separate manifest and config.")
    validate.add_argument("--manifest", type=Path, default=default_manifest)
    validate.add_argument("--config", type=Path, default=default_config)

    extract = commands.add_parser("extract", help="Decode, measure, and embed each track.")
    extract.add_argument("--manifest", type=Path, default=default_manifest)
    extract.add_argument("--config", type=Path, default=default_config)
    extract.add_argument("--run-id", required=True)

    rank = commands.add_parser("rank", help="Rank all candidates and export blinded pairs.")
    rank.add_argument("--run-id", required=True)

    review = commands.add_parser("review", help="Collect blind ratings with local audio playback.")
    review.add_argument("--run-id", required=True)
    review.add_argument("--judgments", type=Path)
    review.add_argument("--split", choices=("development", "heldout", "repeats"), default="heldout")

    report = commands.add_parser("report", help="Summarize held-out listener judgments.")
    report.add_argument("--run-id", required=True)
    report.add_argument("--judgments", type=Path)
    report.add_argument("--expected-pairs", type=Path)
    report.add_argument("--split", choices=("development", "heldout"), default="heldout")
    return parser


def main() -> int:
    """Dispatch a command and print only a compact JSON summary."""
    args = build_parser().parse_args()
    try:
        if args.command == "validate":
            result = validate_inputs(read_manifest(args.manifest), Config.from_json(args.config))
        elif args.command == "extract":
            result = extract_run(args.manifest, args.config, args.run_id)
        elif args.command == "rank":
            result = rank_run(args.run_id)
        elif args.command == "review":
            result = review_run(args.run_id, args.judgments, args.split)
        else:
            result = report_run(args.run_id, args.judgments, args.expected_pairs, args.split)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
