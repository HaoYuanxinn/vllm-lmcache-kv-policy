"""Small, explicit statistics. Do not infer stable high-percentile wins from smoke tests."""

import csv
import math
import random
from pathlib import Path
from statistics import median


def quantile(xs, p):
    values = sorted(xs)
    if not values or not 0 <= p <= 1 or any(not math.isfinite(x) for x in values):
        raise ValueError("Expected nonempty finite values and p in [0,1]")
    rank = (len(values) - 1) * p
    a = int(rank)
    return values[a] + (rank - a) * (values[math.ceil(rank)] - values[a])


def describe(xs):
    return dict(
        n=len(xs),
        p25=quantile(xs, 0.25),
        p50=median(xs),
        p75=quantile(xs, 0.75),
        p95=quantile(xs, 0.95),
        p99=quantile(xs, 0.99),
    )


def paired_median(a, b, seed=907, draws=2000):
    """Positive when B is faster, in the same units as A/B. Resampling unit = document."""
    if set(a) != set(b) or len(a) < 2:
        raise ValueError("Expected paired data with at least 2 documents")
    delta = [a[k] - b[k] for k in sorted(a)]
    rng = random.Random(seed)
    samples = [median(rng.choices(delta, k=len(delta))) for _ in range(draws)]
    return dict(
        n=len(delta),
        median=median(delta),
        low=quantile(samples, 0.025),
        high=quantile(samples, 0.975),
        b_wins=sum(x > 0 for x in delta),
    )


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows")
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
