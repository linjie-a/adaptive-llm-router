"""Prediction-cache schema and JSONL input/output utilities."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


@dataclass(frozen=True)
class PredictionRecord:
    sample_id: str
    split: str
    gold_label: str
    small_prediction: str
    large_prediction: str
    small_confidence: float
    small_entropy: float
    question_length: int
    small_output_tokens: int
    large_output_tokens: int
    small_latency_ms: float
    large_latency_ms: float
    task_type: str = "multiple_choice"
    num_choices: int = 4

    @property
    def small_correct(self) -> bool:
        return self.small_prediction == self.gold_label

    @property
    def large_correct(self) -> bool:
        return self.large_prediction == self.gold_label

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PredictionRecord":
        required = {
            "sample_id",
            "split",
            "gold_label",
            "small_prediction",
            "large_prediction",
            "small_confidence",
            "small_entropy",
            "question_length",
            "small_output_tokens",
            "large_output_tokens",
            "small_latency_ms",
            "large_latency_ms",
        }
        missing = sorted(required.difference(value.keys()))
        if missing:
            raise ValueError("Missing prediction fields: {}".format(", ".join(missing)))

        record = cls(
            sample_id=str(value["sample_id"]),
            split=str(value["split"]),
            gold_label=str(value["gold_label"]),
            small_prediction=str(value["small_prediction"]),
            large_prediction=str(value["large_prediction"]),
            small_confidence=float(value["small_confidence"]),
            small_entropy=float(value["small_entropy"]),
            question_length=int(value["question_length"]),
            small_output_tokens=int(value["small_output_tokens"]),
            large_output_tokens=int(value["large_output_tokens"]),
            small_latency_ms=float(value["small_latency_ms"]),
            large_latency_ms=float(value["large_latency_ms"]),
            task_type=str(value.get("task_type", "multiple_choice")),
            num_choices=int(value.get("num_choices", 4)),
        )
        record.validate()
        return record

    def validate(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id cannot be empty")
        if not 0.0 <= self.small_confidence <= 1.0:
            raise ValueError("small_confidence must be in [0, 1]")
        if self.small_entropy < 0.0:
            raise ValueError("small_entropy must be non-negative")
        if self.question_length < 0:
            raise ValueError("question_length must be non-negative")
        if self.small_output_tokens < 0 or self.large_output_tokens < 0:
            raise ValueError("output token counts must be non-negative")
        if self.small_latency_ms < 0.0 or self.large_latency_ms < 0.0:
            raise ValueError("latencies must be non-negative")
        if self.num_choices < 2:
            raise ValueError("num_choices must be at least 2")


def load_jsonl(path: str, split: Optional[str] = None) -> List[PredictionRecord]:
    records = []
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError("Prediction cache not found: {}".format(input_path))
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = PredictionRecord.from_mapping(json.loads(line))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid JSONL record at line {}: {}".format(line_number, exc))
            if split is None or record.split == split:
                records.append(record)
    if not records:
        suffix = " for split '{}'".format(split) if split is not None else ""
        raise ValueError("No prediction records found{}".format(suffix))
    return records


def save_jsonl(records: Iterable[PredictionRecord], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            record.validate()
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
