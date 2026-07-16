"""Schema for automatically scored multiple-choice source data."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional


@dataclass(frozen=True)
class MultipleChoiceSample:
    sample_id: str
    split: str
    question: str
    choices: Dict[str, str]
    gold_label: str
    source: str
    category: str = "general"

    def validate(self) -> None:
        if not self.sample_id or not self.question.strip():
            raise ValueError("sample_id and question are required")
        if len(self.choices) < 2:
            raise ValueError("multiple-choice samples require at least two choices")
        if self.gold_label not in self.choices:
            raise ValueError("gold_label must exist in choices")
        if any(not str(label).strip() or not str(text).strip() for label, text in self.choices.items()):
            raise ValueError("choice labels and text cannot be empty")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "MultipleChoiceSample":
        required = {"sample_id", "split", "question", "choices", "gold_label", "source"}
        missing = sorted(required.difference(value.keys()))
        if missing:
            raise ValueError("Missing task fields: {}".format(", ".join(missing)))
        choices_value = value["choices"]
        if not isinstance(choices_value, Mapping):
            raise ValueError("choices must be a mapping")
        sample = cls(
            sample_id=str(value["sample_id"]),
            split=str(value["split"]),
            question=str(value["question"]),
            choices={str(key): str(text) for key, text in choices_value.items()},
            gold_label=str(value["gold_label"]),
            source=str(value["source"]),
            category=str(value.get("category", "general")),
        )
        sample.validate()
        return sample


def save_task_jsonl(samples: Iterable[MultipleChoiceSample], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            sample.validate()
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_task_jsonl(path: str, split: Optional[str] = None) -> List[MultipleChoiceSample]:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError("Task data not found: {}".format(input_path))
    samples = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                sample = MultipleChoiceSample.from_mapping(json.loads(line))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid task JSONL at line {}: {}".format(line_number, exc))
            if split is None or sample.split == split:
                samples.append(sample)
    if not samples:
        raise ValueError("No task samples found{}".format(" for split '{}'".format(split) if split else ""))
    return samples

