"""Unit tests for similarity descriptor helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "essentia_experiment.py"
SPEC = importlib.util.spec_from_file_location("essentia_experiment", SCRIPT_PATH)
assert SPEC and SPEC.loader
EXPERIMENT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = EXPERIMENT
SPEC.loader.exec_module(EXPERIMENT)


class SimilarityDescriptorTests(unittest.TestCase):
    """Verify descriptor calculations that do not require an audio fixture."""

    def test_beat_interval_cv_is_zero_for_a_steady_grid(self) -> None:
        self.assertEqual(EXPERIMENT.beat_interval_coefficient_of_variation([0.0, 0.5, 1.0, 1.5]), 0.0)

    def test_beat_interval_cv_is_missing_without_an_interval(self) -> None:
        self.assertIsNone(EXPERIMENT.beat_interval_coefficient_of_variation([0.0]))
