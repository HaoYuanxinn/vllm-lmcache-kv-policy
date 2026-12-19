"""A new isolated replication of a rare-event hypothesis. No service selection."""

from collections import defaultdict
from statistics import fmean

from benchmark.depth import SEEDS, TAIL
from ops.batch import dump
from profiling.stats import quantile, write_csv

LIMIT = 200


def pairs(rows):
    grouped = defaultdict(dict)
    for r in rows:
        pair = grouped[r["seed"], r["doc"]]
        if r["arm"] not in ("C", "two") or r["arm"] in pair:
            raise ValueError("Unexpected or duplicate read cap")
        pair[r["arm"]] = r
    for (seed, doc), pair in sorted(grouped.items()):
        if set(pair) != {"C", "two"}:
            raise ValueError("Incomplete isolated read pair")
        c, t = pair["C"], pair["two"]
        n = c["blocks"]
        if n != t["blocks"] or c["read_cells"] != n or t["read_cells"] != n:
            raise ValueError("Changing the byte budget changed the requested work")
        yield dict(
            seed=seed,
            doc=doc,
            blocks=n,
            C_ms=c["ttft_ms"],
            two_ms=t["ttft_ms"],
            C_task_ms=c["task_ms"],
            two_task_ms=t["task_ms"],
            C_over=c["ttft_ms"] > LIMIT,
            two_over=t["ttft_ms"] > LIMIT,
        )


def summarize(group):
    before = sum(r["C_over"] for r in group)
    after = sum(r["two_over"] for r in group)
    both = sum(r["C_over"] and r["two_over"] for r in group)
    c = [r["C_ms"] for r in group]
    t = [r["two_ms"] for r in group]
    return dict(
        n=len(group),
        C_over=before,
        two_over=after,
        both=both,
        avoided=before - both,
        added=after - both,
        neither=len(group) - before - after + both,
        count_ratio=after / before if before else None,
        delta_pp=100 * (after - before) / len(group),
        mean_ratio=fmean(t) / fmean(c),
        p95_ratio=quantile(t, 0.95) / quantile(c, 0.95),
        C_p99_ms=quantile(c, 0.99),
        two_p99_ms=quantile(t, 0.99),
    )


def strata(rows):
    for seed in (*sorted({r["seed"] for r in rows}), "all"):
        selected = [r for r in rows if seed == "all" or r["seed"] == seed]
        for n in ("2-4", 1, 2, 3, 4, 8, 16):
            q = [r for r in selected if (2 <= r["blocks"] <= 4 if n == "2-4" else r["blocks"] == n)]
            yield dict(seed=seed, blocks=n, **summarize(q))


def verdict(stats, table):
    per = {r["seed"]: r for r in stats if r["blocks"] == "2-4"}
    if set(per) != {*SEEDS[TAIL], "all"}:
        raise ValueError("Unexpected replication seed set")
    pooled = per["all"]
    wins = sum(per[s]["two_over"] < per[s]["C_over"] for s in SEEDS[TAIL])
    ratio = pooled["count_ratio"]
    idx = {(r["seed"], r["arm"], r["blocks"]): r for r in table}

    def p95(n, seed="all"):
        return idx[seed, "two", n]["p95_ms"] / idx[seed, "C", n]["p95_ms"]

    if p95("2-4") != pooled["p95_ratio"]:
        raise ValueError("Report and isolated pair P95 differ")
    return dict(
        limit_ms=LIMIT,
        lower_seeds=wins,
        **pooled,
        replicated=ratio is not None
        and ratio <= 2 / 3
        and wins >= 5
        and pooled["mean_ratio"] <= 1.05,
        p95_le_090=p95("2-4") <= 0.90,
        p95_lower_seeds=sum(p95("2-4", s) < 1 for s in SEEDS[TAIL]),
        eight_p95_ratio=p95("8"),
        sixteen_p95_ratio=p95("16"),
        changes_default=False,
        supersedes_grid=False,
    )


def report(rows, table, out):
    paired = list(pairs(rows))
    summary = list(strata(paired))
    write_csv(out / "pairs.csv", paired)
    write_csv(out / "tails.csv", summary)
    dump(out / "decision.json", verdict(summary, table))
