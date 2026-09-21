"""Regression tests for collection-aware key comparison."""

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


class KeyComparisonTests(unittest.TestCase):
    """Verify the hierarchy used in experiment reports."""

    def test_matches_enharmonic_tonic_and_mode(self) -> None:
        self.assertEqual(EXPERIMENT.compare_keys("Dbm", "C#", "minor"), "exact-tonic-mode")

    def test_identifies_same_tonic_with_different_mode(self) -> None:
        self.assertEqual(EXPERIMENT.compare_keys("C", "C", "minor"), "same-tonic-different-mode")

    def test_identifies_relative_major_minor_collection(self) -> None:
        self.assertEqual(EXPERIMENT.compare_keys("F#", "Eb", "minor"), "same-pitch-collection")

    def test_identifies_modal_rotation_collection(self) -> None:
        self.assertEqual(EXPERIMENT.compare_keys("Eb Dorian", "Bb", "minor"), "same-pitch-collection")

    def test_identifies_different_collection(self) -> None:
        self.assertEqual(EXPERIMENT.compare_keys("D", "A", "minor"), "different-collection")
