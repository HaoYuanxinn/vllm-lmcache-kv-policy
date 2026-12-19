"""Conservative small-prefix policy with exact count support, independent of request IDs."""

import math

from policy.core import Features

LIMIT = 4
MARGIN = 5.0
SEEDS = 4
REPEATS = 4
SCHEMA = "exact-short-v1"


def state(x):
    """Do not alias three and four blocks or extrapolate from a complete search."""
    return f"{x.searched}/{x.memory}/{x.full}/{x.disk}"


class Exact:
    """Check once at startup. The MP hot path is bounded and uses no runtime observations."""

    def __init__(self, *, table, threshold=1, margin_ms=MARGIN, allow_none=False):
        if (
            not isinstance(table, dict)
            or table.get("schema") != SCHEMA
            or table.get("margin_ms") != margin_ms
            or margin_ms != MARGIN
            or table.get("max_extra") != LIMIT
            or allow_none
            or threshold != 1
            or not isinstance(table.get("rows"), dict)
            or not table["rows"]
        ):
            raise ValueError("Invalid exact calibration")
        self.votes = {}
        for key, row in table["rows"].items():
            x = Features(*map(int, key.split("/")))
            gains = row["seed_medians_ms"]
            counts = row["pairs_per_seed"]
            if (
                key != state(x)
                or not x.disk
                or x.full != x.searched
                or x.extra > LIMIT
                or len(gains) != SEEDS
                or len(counts) != SEEDS
                or not all(type(v) in (int, float) and math.isfinite(v) for v in gains)
                or not all(type(n) is int and n >= 0 for n in counts)
            ):
                raise ValueError("Invalid exact calibration row")
            self.votes[key] = (
                ("memory", "supported")
                if min(counts) >= REPEATS and min(gains) > MARGIN
                else ("full", "insufficient")
            )

    def choose(self, x):
        if not x.full:
            return "full", "miss"
        if not x.disk:
            return "full", "no_disk"
        if x.extra > LIMIT:
            return "full", "long"
        return self.votes.get(state(x), ("full", "unseen"))
