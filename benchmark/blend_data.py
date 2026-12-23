"""Paired HotpotQA prompts for full prefill and non-prefix reuse."""

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

from benchmark.hotpot import encode


@dataclass
class Sample:
    group: str
    index: int
    source: list[int]
    target: list[int]
    answers: list[str]


def _width(doc, tokenizer):
    title, sentences = doc
    text = title + "\n" + " ".join(s.strip() for s in sentences) + "\n\n"
    result = tokenizer.encode(text, add_special_tokens=False)
    return len(result if isinstance(result, list) else result.ids)


def _long_pair(row, tokenizer, pool, index, size, count, fresh):
    rng = Random(size + index)
    originals = {doc[0].casefold() for doc in row["context"]}
    extras = [(doc, n) for doc, n in pool if doc[0].casefold() not in originals]
    rng.shuffle(extras)

    def fill(tokens):
        # Take whole articles with up to 32 tokens of slack per group.
        docs = []
        while tokens > 32:
            pos = next((j for j, (_, n) in enumerate(extras) if n <= tokens + 32), None)
            if pos is None:
                raise ValueError("Insufficient distinct HotpotQA articles for this prompt")
            doc, n = extras.pop(pos)
            docs.append(doc)
            tokens -= n
        return docs

    overhead = len(encode(dict(row, context=[]), tokenizer))
    groups = [[] for _ in range(count)]
    room = [(size - overhead) // count] * count
    room[-1] -= fresh
    # Keep every original passage. Never consult gold answers or supporting facts.
    for doc in row["context"]:
        j = max(range(count), key=room.__getitem__)
        groups[j].append(doc)
        room[j] -= _width(doc, tokenizer)
    for group, available in zip(groups, room, strict=True):
        group.extend(fill(available))
        rng.shuffle(group)

    # Move the last group to the front with a different set of new articles.
    source = [doc for group in groups for doc in group] + fill(fresh)
    target = groups[-1] + fill(fresh) + [doc for group in groups[-2::-1] for doc in group]
    return encode(dict(row, context=source), tokenizer), encode(dict(row, context=target), tokenizer)


def generate(path, tokenizer):
    """Use the probe's 64 questions and extend its first 16 at both lengths."""
    with Path(path).open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    chosen = []
    remaining = iter(rows)
    for row in remaining:
        source = encode(row, tokenizer)
        if len(source) > 8000:
            continue
        docs = row["context"]
        cut = len(docs) // 2
        target = encode(dict(row, context=docs[cut:] + docs[:cut]), tokenizer)
        yield Sample("hotpot", len(chosen), source, target, [row["answer"]])
        chosen.append(row)
        if len(chosen) == 64:
            break
    if len(chosen) != 64:
        raise ValueError("Expected 64 eligible HotpotQA questions")

    # Draw extra passages from the remaining rows of phase1_hotpot.jsonl.
    articles = {doc[0].casefold(): doc for row in remaining for doc in row["context"]}
    pool = [(doc, _width(doc, tokenizer)) for doc in articles.values()]
    # Each move can also lose a 256-token chunk at the document-group boundary.
    for name, size, count, fresh in (("8k", 8192, 4, 448), ("12k", 12288, 5, 960)):
        for index, row in enumerate(chosen[:16]):
            source, target = _long_pair(row, tokenizer, pool, index, size, count, fresh)
            if source[:256] == target[:256]:
                raise ValueError(f"Unexpected common first chunk at {name}/{index}")
            yield Sample(name, index, source, target, [row["answer"]])


def generate_long(path, tokenizer):
    """One fixed, interleaved request per question for all three serving modes."""
    with Path(path).open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    if len({row["question"] for row in rows[:64]}) != 64:
        raise ValueError("Expected 64 distinct questions in the first 64 rows")

    # _long_pair excludes the current question's own articles by title.
    articles = {doc[0].casefold(): doc for row in rows for doc in row["context"]}
    pool = [(doc, _width(doc, tokenizer)) for doc in articles.values()]
    # Two 2K groups at 4K leave roughly 12–13 reusable full chunks after
    # accounting for the header, the moved boundary and 192 new tokens.
    plans = (("4k", 4096, 2, 192), ("8k", 8192, 4, 448), ("12k", 12288, 5, 960))
    for index, row in enumerate(rows[:64]):
        name, size, count, fresh = plans[index % len(plans)]
        source, target = _long_pair(row, tokenizer, pool, index, size, count, fresh)
        if source[:256] == target[:256]:
            raise ValueError(f"Unexpected common first chunk at {name}/{index}")
        yield Sample(name, index, source, target, [row["answer"]])
