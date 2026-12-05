"""Serving thresholds must come from a validation-only config.

Regression guard for the G4 change: the default serving source moved from the
tracked test-evaluation report to ``configs/mark3_serving_thresholds.json``.
The threshold values must be identical before and after that move.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.inference.mark3 import (
    DEFAULT_REPORT_PATH,
    EMOTION_NAMES,
    Mark3Inference,
)

ROOT = Path(__file__).resolve().parents[1]
SERVING_CONFIG = ROOT / "configs" / "mark3_serving_thresholds.json"

# The shape the serving layer read before this change (validation block of the
# tracked evaluation report).
LEGACY_REPORT = {
    "validation": {
        "fixed_0_5": {"thresholds": {name: 0.5 for name in EMOTION_NAMES}}
    }
}


def thresholds_from(path: Path) -> dict[str, float]:
    """Call _load_thresholds without loading checkpoints."""
    loader = Mark3Inference.__new__(Mark3Inference)
    loader.report_path = Path(path)
    return loader._load_thresholds()


def all_keys(payload) -> set[str]:
    if isinstance(payload, dict):
        keys = set(payload)
        for value in payload.values():
            keys |= all_keys(value)
        return keys
    if isinstance(payload, list):
        keys: set[str] = set()
        for value in payload:
            keys |= all_keys(value)
        return keys
    return set()


class ServingThresholdSourceTests(unittest.TestCase):
    def test_default_source_is_the_validation_only_config(self):
        self.assertEqual(Path(DEFAULT_REPORT_PATH).resolve(), SERVING_CONFIG.resolve())

    def test_threshold_array_is_identical_before_and_after(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "legacy_report.json"
            legacy.write_text(json.dumps(LEGACY_REPORT), encoding="utf-8")
            before = thresholds_from(legacy)

        after = thresholds_from(SERVING_CONFIG)

        self.assertEqual(before, after)
        self.assertEqual(
            [before[name] for name in EMOTION_NAMES],
            [after[name] for name in EMOTION_NAMES],
        )
        self.assertEqual(after, {name: 0.5 for name in EMOTION_NAMES})

    def test_config_carries_no_test_reference_or_metrics(self):
        payload = json.loads(SERVING_CONFIG.read_text(encoding="utf-8"))
        keys = all_keys(payload)

        self.assertNotIn("test", keys)
        self.assertFalse({"macro_f1", "micro_f1", "subset_accuracy"} & keys)
        self.assertEqual(payload["policy"], "fixed_0.5")
        self.assertEqual(payload["thresholds"], {name: 0.5 for name in EMOTION_NAMES})

    def test_missing_config_raises(self):
        with self.assertRaises(FileNotFoundError):
            thresholds_from(ROOT / "configs" / "does_not_exist.json")


if __name__ == "__main__":
    unittest.main()
