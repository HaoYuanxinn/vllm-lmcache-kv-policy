"""Pure decisions. 'memory' preserves the L1 prefix. 'none' declines external KV."""

import math
import random
from dataclasses import dataclass
from statistics import median

ACTIONS = ("full", "memory", "none")


@dataclass(frozen=True)
class Features:
    searched: int
    memory: int
    full: int
    disk: int

    def __post_init__(self):
        values = self.searched, self.memory, self.full, self.disk
        if not all(type(v) is int for v in values):
            raise TypeError("Use integer chunk counts")
        if not 0 <= self.memory <= self.full <= self.searched:
            raise ValueError("Invalid prefix lengths")
        if not 0 <= self.disk <= self.extra or (self.disk == 0) != (self.extra == 0):
            raise ValueError("Disk cells cannot exceed incremental reusable cells")

    @property
    def extra(self):
        return self.full - self.memory

    @property
    def key(self):
        """No future information, request identifier or prompt length in the decision."""

        def band(x):
            return (x - 1).bit_length() if x else -1

        if self.disk == 0:
            ratio = "none"
        elif self.disk == self.extra:
            ratio = "all"
        elif self.disk * 8 <= self.extra:
            ratio = "sparse"
        elif self.disk * 4 <= self.extra:
            ratio = "quarter"
        elif self.disk * 2 <= self.extra:
            ratio = "half"
        else:
            ratio = "most"
        return f"{band(self.searched)}/{band(self.memory)}/{band(self.extra)}/{ratio}"


def reference(l1, l2):
    """Independent oracle for one full-attention group. True means read-locked."""
    if len(l1) != len(l2):
        raise ValueError("Mismatched masks")
    memory = next((i for i, hit in enumerate(l1) if not hit), len(l1))
    full = next(
        (i for i, (a, b) in enumerate(zip(l1, l2, strict=True)) if not a and not b), len(l1)
    )
    return Features(len(l1), memory, full, sum(not x for x in l1[:full]))


def fit(pairs, min_pairs=8, seed=173, draws=1200):
    """One paired delta per document/condition. Call only with held-out training traces."""
    if min_pairs < 2 or draws < 100:
        raise ValueError("Too few training pairs or bootstrap replicates")
    buckets, docs = {}, set()
    for doc, x, times in pairs:
        if doc in docs:
            raise ValueError(f"Repeated training unit {doc}")
        docs.add(doc)
        if "full" not in times or not set(times).issubset(ACTIONS):
            raise ValueError("Each pair needs a default replay")
        if not all(math.isfinite(t) and t > 0 for t in times.values()):
            raise ValueError("Invalid TTFT")
        for action in times:
            if action == "full" or (action == "memory" and not x.disk):
                continue
            if action == "none" and not x.memory and "memory" in times:
                continue  # the same empty plan must not get a second chance
            cell = buckets.setdefault((x.key, action), [])
            cell.append(times["full"] - times[action])
    rng = random.Random(seed)
    table = {}
    for (key, action), samples in sorted(buckets.items()):
        n = len(samples)
        estimates = sorted(median(rng.choices(samples, k=n)) for _ in range(draws))
        table.setdefault(key, {})[action] = {
            "n": n,
            "gain_ms": median(samples),
            "lower_ms": estimates[int(draws * 0.05)],
            "upper_ms": estimates[int(draws * 0.95)],
        }
    return {"schema": 1, "min_pairs": min_pairs, "seed": seed, "draws": draws, "buckets": table}


class Selector:
    def __init__(self, mode="full", *, threshold=1, table=None, margin_ms=0.5, allow_none=False):
        if mode not in (*ACTIONS, "threshold", "bridge", "cost"):
            raise ValueError(f"Unknown mode {mode}")
        if (
            type(threshold) is not int
            or threshold < 1
            or not math.isfinite(margin_ms)
            or margin_ms < 0
        ):
            raise ValueError("Invalid threshold or decision margin")
        if mode == "cost":
            if not table or table.get("schema") != 1 or table["min_pairs"] < 2:
                raise ValueError("Invalid table")
            for actions in table["buckets"].values():
                for name, stats in actions.items():
                    if (
                        name not in ("memory", "none")
                        or stats["n"] < 1
                        or not all(
                            math.isfinite(stats[k]) for k in ("gain_ms", "lower_ms", "upper_ms")
                        )
                    ):
                        raise ValueError("Invalid decision row")
                    if not stats["lower_ms"] <= stats["gain_ms"] <= stats["upper_ms"]:
                        raise ValueError("Invalid confidence interval")
        self.mode, self.threshold, self.table = mode, threshold, table
        self.margin_ms, self.allow_none = margin_ms, allow_none

    def choose(self, x):
        if not x.full:
            return "full", "miss"
        if self.mode == "none":
            return "none", "forced"
        if self.mode == "full":
            return "full", "baseline"
        if not x.disk and not (self.mode == "cost" and self.allow_none):
            return "full", "no_disk"
        if self.mode == "memory":
            return "memory", "forced"
        if self.mode == "threshold":
            return ("full" if x.extra >= self.threshold else "memory"), "threshold"
        if self.mode == "bridge":
            # A one-line challenger suggested by the training pairs, frozen before validation.
            return ("full" if x.disk < x.extra else "memory"), "bridge"
        cell = self.table["buckets"].get(x.key, {})
        if not cell:
            return "full", "unknown"
        best, best_lower = "full", self.margin_ms
        for name in ("memory", "none") if self.allow_none else ("memory",):
            stats = cell.get(name)
            if not stats or stats["n"] < self.table["min_pairs"]:
                continue
            if stats["lower_ms"] > best_lower:
                best = name
                best_lower = stats["lower_ms"]
        return best, "gain" if best != "full" else "conservative"
