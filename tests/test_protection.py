"""The sealed test-split guard must block without the env var and allow with it."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from emora.pin import PIN_PATH
from emora.pin import test_video_id_set_sha256 as pinned_test_anchor
from emora.protection import (
    ENV_VAR,
    TEST_WINDOWS,
    SealedSplitError,
    is_sealed,
    sealed_open,
    sealed_paths,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_WINDOWS = ROOT / "data" / "processed" / "mark3_temporal" / "train_windows.pt"
TRACKED_TEST_REPORT = ROOT / "reports" / "mark3_step3_final_20261027_151500.json"

# data/processed/ is gitignored and there is no DVC remote, so a clean CI
# checkout has no test_windows.pt. The two tests below need the real bytes.
TEST_WINDOWS_PRESENT = TEST_WINDOWS.is_file()


def blocked_environment():
    """os.environ with the authorisation variable removed."""
    environment = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    return mock.patch.dict(os.environ, environment, clear=True)


class SealedSplitGuardTests(unittest.TestCase):
    def test_anchor_is_read_from_the_pin_not_from_test_data(self):
        self.assertTrue(PIN_PATH.is_file())
        self.assertEqual(
            pinned_test_anchor(),
            "b376f40c8579dbebec13f8509004bc2eb2ef2dd6daa49e5614d1870044ed5593",
        )

    def test_test_windows_is_sealed(self):
        self.assertTrue(is_sealed(TEST_WINDOWS))
        self.assertTrue(is_sealed(TRACKED_TEST_REPORT))
        self.assertFalse(is_sealed(TRAIN_WINDOWS))
        self.assertFalse(
            is_sealed(ROOT / "data" / "processed" / "mark3_temporal" / "val_windows.pt")
        )

    @unittest.skipUnless(
        TEST_WINDOWS_PRESENT,
        "sealed test split absent on a clean checkout (no DVC remote configured)",
    )
    def test_sealed_paths_cover_both_artifacts(self):
        paths = sealed_paths()
        self.assertIn(TEST_WINDOWS.resolve(), {p.resolve() for p in paths})
        self.assertIn(TRACKED_TEST_REPORT.resolve(), {p.resolve() for p in paths})

    def test_read_is_blocked_without_env_var(self):
        with blocked_environment():
            with self.assertRaises(SealedSplitError) as context:
                sealed_open(TEST_WINDOWS, "rb")
        message = str(context.exception)
        self.assertIn(ENV_VAR, message)
        self.assertIn("b376f40c", message)

    def test_test_report_read_is_blocked_without_env_var(self):
        with blocked_environment():
            with self.assertRaises(SealedSplitError):
                sealed_open(TRACKED_TEST_REPORT, "r")

    @unittest.skipUnless(
        TEST_WINDOWS_PRESENT,
        "sealed test split absent on a clean checkout (no DVC remote configured)",
    )
    def test_read_is_allowed_with_env_var(self):
        with mock.patch.dict(os.environ, {ENV_VAR: "1"}):
            with sealed_open(TEST_WINDOWS, "rb") as handle:
                header = handle.read(4)
        self.assertEqual(len(header), 4)


class AuditHookTests(unittest.TestCase):
    def test_hook_blocks_forbidden_path_and_sealed_reads(self):
        # Run in a child process: audit hooks cannot be removed once installed.
        script = "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from emora.protection import (enforce_sealed_paths,",
                "    ForbiddenPathError, SealedSplitError, TEST_WINDOWS)",
                "root = Path('.').resolve()",
                "enforce_sealed_paths(also_forbid=[root / 'data' / 'processed' /",
                "    'mark3_temporal' / 'train_windows.pt'])",
                "try:",
                "    open(root / 'data' / 'processed' / 'mark3_temporal' / 'train_windows.pt', 'rb')",
                "except ForbiddenPathError:",
                "    pass",
                "else:",
                "    raise SystemExit('train_windows.pt was not blocked')",
                "try:",
                "    open(TEST_WINDOWS, 'rb')",
                "except SealedSplitError:",
                "    pass",
                "else:",
                "    raise SystemExit('sealed test split was not blocked')",
                "print('hook-ok')",
            ]
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("hook-ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
