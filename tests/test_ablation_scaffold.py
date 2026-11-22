import subprocess, sys
from pathlib import Path
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_mark3_ablation.py"


@pytest.mark.parametrize("arm", ["transformer_2x8_d256", "gru_2x256_mlp2",
                                 "sensitivity_param_matched"])
def test_every_arm_refuses(arm, tmp_path):
    # --output-dir is a required argument on the scaffold's surface, so it must
    # be supplied even for a run that is expected to refuse. Without it argparse
    # exits 2 with "the following arguments are required: --output-dir" and the
    # refusal branch is never reached - a passing exit code for the wrong reason.
    p = subprocess.run([sys.executable, str(SCRIPT), "--arm", arm,
                        "--output-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 2, f"{arm} did not refuse: {p.stdout}{p.stderr}"
    assert "not enabled" in (p.stdout + p.stderr).lower()


def test_sensitivity_strategy_refuses(tmp_path):
    p = subprocess.run([sys.executable, str(SCRIPT), "--arm",
                        "sensitivity_param_matched",
                        "--sensitivity-strategy", "shrink-gru",
                        "--output-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 2
    assert "not a decision" in (p.stdout + p.stderr).lower()


def test_scaffold_never_imports_torch():
    src = SCRIPT.read_text()
    assert "import torch" not in src and "from torch" not in src
