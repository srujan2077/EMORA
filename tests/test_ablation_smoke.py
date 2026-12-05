import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_mark3_ablation.py"
ROOT = SCRIPT.resolve().parents[1]
REPORTS_MARK4 = ROOT / "reports" / "mark4"


def _make_windows(path: Path, n: int, video_prefix: str) -> None:
    samples = []
    for i in range(n):
        T = 3
        emb = torch.randn(T, 768)
        labels = torch.zeros(6)
        labels[i % 6] = 1.0
        if i % 2 == 0:
            labels[(i + 1) % 6] = 1.0
        samples.append({
            "text_embedding": emb.clone(),
            "audio_embedding": emb.clone(),
            "video_embedding": emb.clone(),
            "context_segment_numbers": list(range(1, T + 1)),
            "target_segment_number": T,
            "labels": labels,
            "video_id": f"{video_prefix}_{i}",
            "context_length": T,
            "has_numbering_gap": False,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, path)


EMOTIONS = ["happy", "sad", "anger", "surprise", "disgust", "fear"]


def _snapshot(root: Path) -> set[Path]:
    """Files currently under ``root``; the directory may legitimately exist
    because the real Mark 4 ablation results are committed there."""
    if not root.exists():
        return set()
    return {p for p in root.rglob("*") if p.is_file()}


@pytest.mark.skipif(torch is None, reason="torch unavailable")
def test_ablation_smoke_both_primary_arms(tmp_path):
    data_dir = tmp_path / "data" / "mark3_temporal"
    _make_windows(data_dir / "train_windows.pt", 6, "train")
    _make_windows(data_dir / "val_windows.pt", 4, "val")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    reports_before = _snapshot(REPORTS_MARK4)

    for arm in ("transformer_2x8_d256", "gru_2x256_mlp2"):
        out_dir = tmp_path / "out" / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(SCRIPT),
            "--arm", arm,
            "--candidate", "metadata_aware",
            "--seed", "42",
            "--val-windows", str(data_dir / "val_windows.pt"),
            "--output-dir", str(out_dir),
            "--max-epochs", "1",
            "--patience", "1",
        ]
        t0 = time.monotonic()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
        elapsed = time.monotonic() - t0
        assert p.returncode == 0, (
            f"{arm} failed (exit {p.returncode}) in {elapsed:.1f}s:\n{p.stdout}\n{p.stderr}"
        )
        out_file = out_dir / "seed_42.json"
        assert out_file.exists(), f"{arm} did not write {out_file}"
        result = json.loads(out_file.read_text())
        # Schema keys exactly.
        expected_keys = {
            "arm", "seed", "params", "candidate", "data", "threshold",
            "epochs_run", "macro_f1", "micro_f1", "subset_accuracy",
            "per_emotion_f1", "git_commit", "timestamp_utc",
        }
        assert set(result.keys()) == expected_keys, (
            f"{arm} key set mismatch: {set(result.keys()) ^ expected_keys}"
        )
        assert result["arm"] == arm
        assert result["seed"] == 42
        assert isinstance(result["params"], int) and result["params"] > 0
        assert isinstance(result["macro_f1"], float)
        assert 0.0 <= result["macro_f1"] <= 1.0
        assert isinstance(result["subset_accuracy"], float)
        assert 0.0 <= result["subset_accuracy"] <= 1.0
        assert set(result["per_emotion_f1"].keys()) == set(EMOTIONS)
        for v in result["per_emotion_f1"].values():
            assert isinstance(v, float) and 0.0 <= v <= 1.0
        assert result["threshold"] == 0.5
        # Value-agnostic: no assertion on macro_f1 magnitude.

    # outputs went to tmp_path, not reports/mark4/
        assert _snapshot(REPORTS_MARK4) == reports_before, (
            "smoke run wrote under reports/mark4/"
        )
