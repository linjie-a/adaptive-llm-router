"""Hugging Face causal-LM multiple-choice scoring with calibrated cache fields."""

import math
import time
from typing import Dict, Iterable, Iterator, List, Sequence

from .task_data import MultipleChoiceSample


def probabilities_from_log_scores(scores: Sequence[float]) -> List[float]:
    if not scores:
        raise ValueError("At least one score is required")
    maximum = max(scores)
    exponentials = [math.exp(score - maximum) for score in scores]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def entropy_from_probabilities(probabilities: Sequence[float]) -> float:
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities)


class HuggingFaceMultipleChoiceScorer:
    """Score choice labels by conditional log likelihood under a causal LM."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 1,
        max_length: int = 512,
    ) -> None:
        if batch_size <= 0 or max_length < 64:
            raise ValueError("batch_size must be positive and max_length must be at least 64")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the llm dependency group before running inference") from exc

        self.torch = torch
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available to PyTorch")
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self._warmed_up = False

    def _prompt(self, sample: MultipleChoiceSample) -> str:
        choice_lines = ["{}. {}".format(label, text) for label, text in sample.choices.items()]
        user_text = (
            "Question:\n{}\n\nChoices:\n{}\n\n"
            "Return only the label of the correct choice."
        ).format(sample.question.strip(), "\n".join(choice_lines))
        messages = [
            {"role": "system", "content": "You solve multiple-choice questions accurately."},
            {"role": "user", "content": user_text},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return "System: {}\nUser: {}\nAssistant:".format(messages[0]["content"], user_text)

    def _encode_batch(self, samples: Sequence[MultipleChoiceSample]):
        sequence_ids = []
        candidate_spans = []
        sample_groups = []
        question_tokens = []
        for sample in samples:
            prompt_ids = self.tokenizer.encode(self._prompt(sample), add_special_tokens=False)
            start_index = len(sequence_ids)
            labels = list(sample.choices.keys())
            per_sample_prompt_length = None
            for label in labels:
                candidate_ids = self.tokenizer.encode(str(label), add_special_tokens=False)
                if not candidate_ids:
                    raise ValueError("Choice label '{}' produced no tokens".format(label))
                allowed_prompt = self.max_length - len(candidate_ids)
                truncated_prompt = prompt_ids[-allowed_prompt:]
                per_sample_prompt_length = len(truncated_prompt)
                sequence_ids.append(truncated_prompt + candidate_ids)
                candidate_spans.append((len(truncated_prompt), len(truncated_prompt) + len(candidate_ids)))
            question_tokens.append(int(per_sample_prompt_length or 0))
            sample_groups.append((start_index, len(sequence_ids), labels))

        maximum = max(len(ids) for ids in sequence_ids)
        pad_id = int(self.tokenizer.pad_token_id)
        padded = []
        attention = []
        for ids in sequence_ids:
            pad_count = maximum - len(ids)
            padded.append(ids + [pad_id] * pad_count)
            attention.append([1] * len(ids) + [0] * pad_count)
        return (
            self.torch.tensor(padded, dtype=self.torch.long, device=self.device),
            self.torch.tensor(attention, dtype=self.torch.long, device=self.device),
            candidate_spans,
            sample_groups,
            question_tokens,
        )

    def _forward_scores(self, input_ids, attention_mask, spans):
        with self.torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits
        scores = []
        token_counts = []
        for row_index, (start, end) in enumerate(spans):
            score = self.torch.zeros((), dtype=self.torch.float32, device=self.device)
            for token_position in range(start, end):
                token_logits = logits[row_index, token_position - 1].float()
                target = input_ids[row_index, token_position]
                score = score + token_logits[target] - self.torch.logsumexp(token_logits, dim=-1)
            scores.append(float(score.detach().cpu()))
            token_counts.append(end - start)
        return scores, token_counts

    def score_batch(self, samples: Sequence[MultipleChoiceSample]) -> List[Dict[str, object]]:
        input_ids, attention_mask, spans, groups, question_tokens = self._encode_batch(samples)
        if not self._warmed_up:
            self._forward_scores(input_ids, attention_mask, spans)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize()
            self._warmed_up = True
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        started = time.perf_counter()
        scores, token_counts = self._forward_scores(input_ids, attention_mask, spans)
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        per_sample_latency_ms = (time.perf_counter() - started) * 1000.0 / len(samples)

        results = []
        for sample_index, (start, end, labels) in enumerate(groups):
            probabilities = probabilities_from_log_scores(scores[start:end])
            best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
            results.append(
                {
                    "sample_id": samples[sample_index].sample_id,
                    "model_name": self.model_name,
                    "prediction": labels[best_index],
                    "confidence": probabilities[best_index],
                    "entropy": entropy_from_probabilities(probabilities),
                    "question_tokens": question_tokens[sample_index],
                    "output_tokens": token_counts[start + best_index],
                    "latency_ms": per_sample_latency_ms,
                    "choice_probabilities": {
                        label: probability for label, probability in zip(labels, probabilities)
                    },
                }
            )
        return results

    def iter_score(self, samples: Iterable[MultipleChoiceSample]) -> Iterator[Dict[str, object]]:
        rows = list(samples)
        for start in range(0, len(rows), self.batch_size):
            for result in self.score_batch(rows[start : start + self.batch_size]):
                yield result
