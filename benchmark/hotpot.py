"""HotpotQA distractor validation, in source order, with answer-only token F1."""

import json
import re
import string
from collections import Counter
from pathlib import Path


def encode(row, tokenizer):
    documents = "\n\n".join(
        f"{title}\n{' '.join(s.strip() for s in sentences)}"
        for title, sentences in row["context"]
    )
    prompt = (
        "<|im_start|>system\nAnswer using the supplied passages. Return only "
        "the shortest correct answer, with no explanation. For yes/no "
        "questions, reply yes or no.<|im_end|>\n"
        f"<|im_start|>user\n{documents}\n\nQuestion: {row['question']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    return encoded if isinstance(encoded, list) else encoded.ids


def load(path, tokenizer, count=64) -> list[tuple[list[int], list[str]]]:
    """Read JSONL rows with HotpotQA's original [title, sentences] contexts."""
    if count < 1:
        raise ValueError("count must be positive")
    samples = []
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            ids = encode(row, tokenizer)
            if len(ids) <= 8000:
                samples.append((ids, [row["answer"]]))
                if len(samples) == count:
                    return samples
    raise ValueError(f"Only {len(samples)} of {count} requested HotpotQA samples fit")


def _normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(pred: str, answers: list[str]) -> float:
    """HotpotQA gives no partial credit for an incorrect yes/no/noanswer."""
    tokens = _normalize(pred)
    special = (["yes"], ["no"], ["noanswer"])
    best = 0.0
    for answer in answers:
        gold = _normalize(answer)
        if tokens != gold and (tokens in special or gold in special):
            continue
        overlap = (Counter(tokens) & Counter(gold)).total()
        if overlap:
            best = max(best, 2 * overlap / (len(tokens) + len(gold)))
    return best
