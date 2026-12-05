"""Hashing helpers shared by the baseline pin, the guard, and the harness.

``sha256_payload`` must stay byte-identical to the implementation in
``scripts/pin_baseline_manifest.py``: the pinned ``video_id_set_sha256``
values were produced with it, and the guard reads those pinned values instead
of recomputing them from the protected split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_payload(payload: object) -> str:
    """Hash a canonical JSON encoding, so ordering cannot change the digest."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
