"""Read-only access to the versioned Mark 3 baseline pin.

The pin carries the only versioned record of the frozen weights (the
checkpoint files themselves are gitignored) and the SHA-256 of each split's
video-ID set. Nothing in this module opens the protected test split: the
test video-ID hash is read from JSON, never recomputed from
``test_windows.pt``.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_PATH = ROOT / "audit-results" / "baseline_pin" / "mark3_baseline_pin.json"


def load_pin(path: Path = PIN_PATH) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Mark 3 baseline pin: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_video_id_set_sha256(path: Path = PIN_PATH) -> str:
    """Return the pinned test video-ID-set hash without reading test data."""
    pin = load_pin(path)
    try:
        digest = pin["split"]["video_id_set_sha256"]["test"]
    except (KeyError, TypeError) as exc:  # pragma: no cover - defensive
        raise ValueError("Baseline pin has no pinned test video-ID hash.") from exc
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Pinned test video-ID hash is malformed.")
    return digest


def validation_video_id_set_sha256(path: Path = PIN_PATH) -> str:
    pin = load_pin(path)
    return pin["split"]["video_id_set_sha256"]["val"]
