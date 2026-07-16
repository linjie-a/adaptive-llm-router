import json

import pytest

from adaptive_router.data import PredictionRecord, load_jsonl, save_jsonl


def test_jsonl_round_trip_and_split_filter(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = [
        PredictionRecord("1", "train", "A", "A", "A", 0.9, 0.1, 10, 2, 3, 4.0, 8.0),
        PredictionRecord("2", "test", "B", "C", "B", 0.2, 1.0, 20, 3, 4, 5.0, 9.0),
    ]
    save_jsonl(rows, str(path))
    loaded = load_jsonl(str(path), split="test")
    assert loaded == [rows[1]]


def test_invalid_confidence_is_rejected():
    value = {
        "sample_id": "x",
        "split": "test",
        "gold_label": "A",
        "small_prediction": "A",
        "large_prediction": "A",
        "small_confidence": 1.2,
        "small_entropy": 0.1,
        "question_length": 10,
        "small_output_tokens": 1,
        "large_output_tokens": 1,
        "small_latency_ms": 1,
        "large_latency_ms": 1,
    }
    with pytest.raises(ValueError):
        PredictionRecord.from_mapping(value)

