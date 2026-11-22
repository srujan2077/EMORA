import subprocess, sys
from pathlib import Path
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_mark3_ablation.py"


@pytest.mark.parametrize("arm", ["transformer_2x8_d256", "gru_2x256_mlp2"])
def test_primary_arm_fails_cleanly_on_absent_data(arm, tmp_path):
    # Primary arms no longer refuse: they run, but fail cleanly when the
    # validation windows are absent (the only state a clean clone is in).
    absent = tmp_path / "does_not_exist" / "val_windows.pt"
    out_dir = tmp_path / "out"
    p = subprocess.run(
        [sys.executable, str(SCRIPT), "--arm", arm,
         "--val-windows", str(absent),
         "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    )
    assert p.returncode != 0, f"{arm} did not fail: {p.stdout}{p.stderr}"
    combined = (p.stdout + p.stderr).lower()
    assert "val_windows.pt absent" in combined, (
        f"{arm} missing absence message: {p.stdout}{p.stderr}"
    )
    # Nothing may be written under the output dir on the absence path.
    assert not out_dir.exists() or not any(out_dir.iterdir()), (
        f"{arm} wrote under {out_dir}: {list(out_dir.iterdir()) if out_dir.exists() else []}"
    )


def test_sensitivity_arm_refuses(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPT), "--arm",
                        "sensitivity_param_matched",
                        "--output-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 2, f"sensitivity did not refuse: {p.stdout}{p.stderr}"
    assert "not enabled" in (p.stdout + p.stderr).lower()
    assert "conditional and not enabled" in (p.stdout + p.stderr).lower()


def test_sensitivity_strategy_refuses(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPT), "--arm",
                        "sensitivity_param_matched",
                        "--sensitivity-strategy", "shrink-gru",
                        "--output-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 2
    assert "not a decision" in (p.stdout + p.stderr).lower()


def test_scaffold_never_imports_torch_at_module_scope():
    src = SCRIPT.read_text()
    # Torch may be imported inside functions (lazy), but never at module scope.
    for line in src.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Only top-level (unindented) statements count as module scope.
        if line[:1].isspace():
            continue
        assert "import torch" not in stripped, f"module-scope torch import: {line}"
        assert "from torch" not in stripped, f"module-scope torch import: {line}"
