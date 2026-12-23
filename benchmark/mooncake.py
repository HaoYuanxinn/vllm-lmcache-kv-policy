"""Deterministic single-GPU replay of Mooncake FAST'25 Tool and Agent metadata."""

import hashlib
import json
import math
import struct
from itertools import groupby
from pathlib import Path

BLOCK = 512
WINDOW = 512


def _tokens(key, n):
    # Keep all synthetic IDs in Qwen's regular vocabulary, away from special tokens.
    raw = hashlib.shake_128(key.encode("ascii")).digest(2 * n)
    return [1000 + x for x in struct.unpack(f"<{n}H", raw)]


def _prompt(row, index):
    blocks, tail = divmod(row["input_length"], BLOCK)
    ids = row["hash_ids"]
    if len(ids) < blocks:
        raise ValueError("Missing full prefix hashes")
    prompt, prefix = [], ""
    for block_id in ids[:blocks]:
        prefix += f"/{block_id}"
        prompt.extend(_tokens(prefix, BLOCK))
    # A partial block cannot establish cache identity, even if its hash is repeated.
    prompt.extend(_tokens(f"tail/{index}", tail))
    return prompt


def load(path, warm=128, count=WINDOW, rate=1.0) -> list[tuple[float, list[int], int]]:
    """Return (arrival seconds from start, prompt IDs, output length), including warmup."""
    if warm < 0 or count < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid replay window or request rate")
    with Path(path).open(encoding="utf-8") as source:
        rows = [
            r for r in map(json.loads, source)
            if r["input_length"] > 0 and r["output_length"] > 0
            and r["input_length"] + r["output_length"] <= 16384
        ]
    rows.sort(key=lambda r: r["timestamp"])
    if len(rows) < warm + max(count, WINDOW):
        raise ValueError("Need a complete 512-request reference window after warmup")

    # Some 3 s boundaries are encoded one ms early. Spread the entire eligible
    # bucket before slicing so a short run uses the same arrivals as a full run.
    times = []
    for bucket, group in groupby(rows, lambda r: (r["timestamp"] + 1500) // 3000):
        n = sum(1 for _ in group)
        times.extend(3 * (bucket + (j + 0.5) / n) for j in range(n))
    scale = (WINDOW - 1) / (rate * (times[warm + WINDOW - 1] - times[warm]))
    return [
        ((times[i] - times[0]) * scale, _prompt(r, i), r["output_length"])
        for i, r in enumerate(rows[: warm + count])
    ]
