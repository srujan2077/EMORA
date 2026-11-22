import json
from pathlib import Path

import scripts.train_mark3_ablation as ablation

ROOT = Path(__file__).resolve().parents[1]
SEEDS_PATH = ROOT / "configs" / "seeds.json"
DOC_PATH = ROOT / "docs" / "mark4" / "gru_vs_transformer_ablation.md"

FROZEN_SEEDS = [42, 123, 456, 789, 2026]
FROZEN_THRESHOLD = 0.4629447664

EXPECTED_SCHEMA_KEYS = {
    "arm", "seed", "params", "candidate", "data", "threshold", "epochs_run",
    "macro_f1", "micro_f1", "subset_accuracy", "per_emotion_f1", "git_commit",
    "timestamp_utc",
}

EXPECTED_EMOTIONS = ["happy", "sad", "anger", "surprise", "disgust", "fear"]


def test_seeds_json_matches_frozen_set():
    data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    assert data["seeds"] == FROZEN_SEEDS
    assert data["count"] == len(FROZEN_SEEDS)


def test_frozen_threshold_in_doc():
    text = DOC_PATH.read_text(encoding="utf-8")
    assert str(FROZEN_THRESHOLD) in text


def test_output_schema_keys_match_entrypoint():
    assert set(ablation.OUTPUT_SCHEMA_KEYS) == EXPECTED_SCHEMA_KEYS


def test_output_schema_keys_present_in_doc():
    text = DOC_PATH.read_text(encoding="utf-8")
    for key in EXPECTED_SCHEMA_KEYS:
        assert f'"{key}"' in text, f"schema key {key!r} missing from doc"


def test_per_emotion_keys_present_in_doc():
    text = DOC_PATH.read_text(encoding="utf-8")
    for emotion in EXPECTED_EMOTIONS:
        assert f'"{emotion}"' in text


def test_emotion_names_match_entrypoint():
    # The harness's emotion list is the doc's six emotions.
        assert list(ablation.EMOTION_NAMES) == EXPECTED_EMOTIONS
