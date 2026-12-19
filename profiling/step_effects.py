"""Pair the *same* prompt across budgets before comparing the two forced actions.

These explanatory contrasts are computed after the grid. They never select
a policy or set an offered rate. Calendar time and GPU work can also change
with the scheduling budget, so this is not a per-step causal cost estimate.
"""

import csv
from collections import defaultdict
from statistics import fmean, median

from profiling.stats import write_csv


def matched(rows):
    pairs = defaultdict(dict)
    for row in rows:
        budget = int(row["budget"])
        side = pairs[int(row["seed"]), row["doc"]]
        if budget not in (512, 768) or budget in side:
            raise ValueError("Unexpected or repeated budget for a grid document")
        side[budget] = row

    for (seed, doc), pair in sorted(pairs.items()):
        if set(pair) != {512, 768}:
            raise ValueError("Unpaired grid budget")
        a, b = pair[512], pair[768]
        if any(a[k] != b[k] for k in ("blocks", "suffix", "read_bytes")):
            raise ValueError("Layout or completed read size differs between budgets")
        n = int(a["blocks"])
        if n not in (1, 2):
            continue
        shift = int(a["observed"]) - int(b["observed"])
        pred = int(a["predicted"]) - int(b["predicted"])
        small, large = float(a["gain_ms"]), float(b["gain_ms"])
        yield dict(
            seed=seed,
            doc=doc,
            blocks=n,
            suffix=int(a["suffix"]),
            extra_512=int(a["observed"]),
            extra_768=int(b["observed"]),
            predicted_reduction=pred,
            observed_reduction=shift,
            C_minus_D_512_ms=small,
            C_minus_D_768_ms=large,
            relative_gain_ms=large - small,
            signed_reversal=(int(small < 0 < large) - int(large < 0 < small)),
        )


def summarize(rows):
    """Group by the prediction alone. Retain disagreements and shifts of zero."""
    groups = defaultdict(list)
    for row in rows:
        for seed in (row["seed"], "all"):
            groups[row["blocks"], row["predicted_reduction"], seed].append(row)
    for (n, change, seed), group in sorted(groups.items(), key=lambda item: str(item[0])):
        gain = [r["relative_gain_ms"] for r in group]
        yield dict(
            blocks=n,
            predicted_reduction=change,
            seed=seed,
            n=len(group),
            errors=sum(r["observed_reduction"] != change for r in group),
            C_minus_D_512_ms=median(r["C_minus_D_512_ms"] for r in group),
            C_minus_D_768_ms=median(r["C_minus_D_768_ms"] for r in group),
            median_relative_gain_ms=median(gain),
            mean_relative_gain_ms=fmean(gain),
            D_relative_improved=sum(v > 0 for v in gain),
            C_to_D=sum(r["signed_reversal"] == 1 for r in group),
            D_to_C=sum(r["signed_reversal"] == -1 for r in group),
        )


def render(report, out):
    with (report / "pairs.csv").open(encoding="utf8", newline="") as f:
        rows = list(matched(csv.DictReader(f)))
    write_csv(out / "steps-matched.csv", rows)
    write_csv(out / "steps-shift.csv", list(summarize(rows)))
