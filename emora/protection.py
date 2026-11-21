"""Sealed-path guard for the protected Mark 3 test split.

The test split is sealed from the Mark 4 session forward. Reading either

* ``data/processed/mark3_temporal/test_windows.pt``, or
* any ``reports/mark3_step3_final_*.json`` (test-evaluation report)

requires the explicit environment variable ``EMORA_ALLOW_TEST_SPLIT=1``. Any
other read raises :class:`SealedSplitError`, whose message names the path, the
variable, and the pinned split anchor.

The anchor is the test video-ID-set SHA-256 already recorded in
``audit-results/baseline_pin/mark3_baseline_pin.json``
(``b376f40c8579dbebec13f8509004bc2eb2ef2dd6daa49e5614d1870044ed5593``).
It is read from the pin, never recomputed from the split itself, so the guard
does not need to open what it protects.

Usage
-----
    python -m emora.protection --self-test   # prove blocked + allowed paths
    python -m emora.protection --probe blocked
    python -m emora.protection --probe allowed

``enforce_sealed_paths()`` additionally installs a process-wide audit hook so
that even an accidental ``open()`` of a sealed path fails, and can forbid extra
paths entirely (the harness uses it to prove ``train_windows.pt`` is never
opened).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

from emora.pin import PIN_PATH, test_video_id_set_sha256

ROOT = Path(__file__).resolve().parents[1]

ENV_VAR = "EMORA_ALLOW_TEST_SPLIT"

TEST_WINDOWS = ROOT / "data" / "processed" / "mark3_temporal" / "test_windows.pt"

SEALED_PATTERNS: tuple[str, ...] = (
    "data/processed/mark3_temporal/test_windows.pt",
    "reports/mark3_step3_final_*.json",
)


class SealedSplitError(RuntimeError):
    """Raised when a sealed test-split path is read without authorisation."""


class ForbiddenPathError(RuntimeError):
    """Raised when a path that must never be opened in a run is opened."""


def test_split_allowed() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def _relative_posix(path: os.PathLike[str] | str) -> str | None:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        resolved = candidate.resolve()
    except OSError:  # pragma: no cover - defensive
        return None
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return None


def is_sealed(path: os.PathLike[str] | str) -> bool:
    """True when *path* is one of the sealed test-split artifacts."""
    relative = _relative_posix(path)
    if relative is None:
        return False
    return any(
        fnmatch.fnmatchcase(relative.lower(), pattern.lower())
        for pattern in SEALED_PATTERNS
    )


def sealed_paths() -> tuple[Path, ...]:
    """Existing files currently covered by the guard."""
    found: list[Path] = []
    for pattern in SEALED_PATTERNS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and path not in found:
                found.append(path)
    return tuple(found)


def _blocked_message(path: Path) -> str:
    try:
        anchor = test_video_id_set_sha256()
    except (FileNotFoundError, ValueError) as exc:  # pragma: no cover
        anchor = f"unavailable ({exc})"
    return (
        f"Sealed test split: refusing to read {path}.\n"
        f"The Mark 3 test split is protected. Set {ENV_VAR}=1 only for an "
        "explicitly authorised locked test evaluation.\n"
        f"Pinned test video-ID-set SHA-256 (from {PIN_PATH.name}): {anchor}"
    )


def sealed_open(path: os.PathLike[str] | str, mode: str = "rb"):
    """Open *path*, refusing sealed test-split artifacts without authorisation."""
    candidate = Path(path)
    if is_sealed(candidate) and not test_split_allowed():
        raise SealedSplitError(_blocked_message(candidate))
    return candidate.open(mode)


_FORBIDDEN: list[str] = []
_HOOK_INSTALLED = False


def _normalised(path: os.PathLike[str] | str) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return os.path.normcase(os.path.abspath(candidate))


def _audit(event: str, args: tuple) -> None:
    if event != "open" or not args:
        return
    raw = args[0]
    try:
        value = os.fspath(raw)
    except TypeError:
        return
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if not isinstance(value, str):
        return

    current = _normalised(value)
    for forbidden in _FORBIDDEN:
        if current == forbidden:
            raise ForbiddenPathError(
                f"Forbidden path opened during a validation-only run: {value}"
            )
    if not test_split_allowed() and is_sealed(value):
        raise SealedSplitError(_blocked_message(Path(value)))


def enforce_sealed_paths(also_forbid: Iterable[os.PathLike[str] | str] = ()) -> None:
    """Install the process-wide audit hook (idempotent).

    ``also_forbid`` paths are refused even when ``EMORA_ALLOW_TEST_SPLIT`` is
    set; the harness uses this for ``train_windows.pt``.
    """
    global _HOOK_INSTALLED
    for path in also_forbid:
        _FORBIDDEN.append(_normalised(path))
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit)
        _HOOK_INSTALLED = True


def _probe(expect: str) -> int:
    targets = sealed_paths()
    if not targets:
        print("FAIL: no sealed paths exist on disk, nothing was tested.")
        return 1
    failures = 0
    for target in targets:
        try:
            with sealed_open(target, "rb") as handle:
                header = handle.read(4)
        except SealedSplitError as exc:
            outcome = "blocked"
            detail = str(exc).splitlines()[0]
        else:
            outcome = "allowed"
            detail = f"read {len(header)} header bytes"
        ok = outcome == expect
        failures += 0 if ok else 1
        label = "PASS" if ok else "FAIL"
        print(f"{label} [{expect:>7}] {target.relative_to(ROOT).as_posix()}: {outcome} ({detail})")
    return 0 if failures == 0 else 1


def _self_test() -> int:
    base_env = {key: value for key, value in os.environ.items() if key != ENV_VAR}
    allowed_env = dict(base_env)
    allowed_env[ENV_VAR] = "1"

    status = 0
    for expectation, env in (("blocked", base_env), ("allowed", allowed_env)):
        print(f"--- probe expecting: {expectation} (env {ENV_VAR}={'1' if expectation == 'allowed' else 'unset'})")
        completed = subprocess.run(
            [sys.executable, "-m", "emora.protection", "--probe", expectation],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        sys.stdout.write(completed.stdout)
        if completed.stderr.strip():
            sys.stdout.write(completed.stderr)
        status = status or completed.returncode
    print("GUARD SELF-TEST: " + ("PASS" if status == 0 else "FAIL"))
    return status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="run both probes in subprocesses")
    group.add_argument("--probe", choices=("blocked", "allowed"), help="single-process probe")
    group.add_argument(
        "--check-pin",
        action="store_true",
        help="print the pinned test anchor without reading the split",
    )
    args = parser.parse_args(argv)

    if args.check_pin:
        print(f"test video-ID-set SHA-256: {test_video_id_set_sha256()}")
        print(f"pin: {PIN_PATH}")
        return 0
    if args.probe:
        return _probe(args.probe)
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())
