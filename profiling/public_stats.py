"""Paired whole-window sensitivity for trace replays. Avoid resampling individual requests."""

from functools import lru_cache
from itertools import product

from profiling.branches import linear_quantiles
from profiling.confirm_report import guard
from profiling.public_plan import METRICS, TESTS
from profiling.stats import quantile


def point(items):
    """Re-pool counts, elapsed time and every latency sample in selected order."""
    seconds = sum(x.seconds for x in items)
    timings = [r for x in items for r in x.rows]
    if seconds <= 0 or not timings:
        raise ValueError("Missing group duration or requests")
    return dict(
        loaded_gib=sum(x.counts["loaded"] for x in items) / (1 << 30),
        ttft_ms_p95=linear_quantiles([r[0] for r in timings], [0.95])[0],
        tpot_ms_p95=linear_quantiles([r[1] for r in timings], [0.95])[0],
        goodput=sum(r[3] for r in timings) / seconds,
        errors=sum(x.counts["errors"] for x in items),
    )


def paired(arms, service, limits, *, reference="C", windows=TESTS):
    """A combination can have multiple ordered representations, all counted in the range."""
    if set(arms) == {reference} or reference not in arms or len(windows) != 4:
        raise ValueError("Missing public comparison")
    for arm, items in arms.items():
        if len(items) != len(windows) or [r.seed for r in items] != [
            r.seed for r in arms[reference]
        ]:
            raise ValueError("Public windows must be paired and in source order")
        p = point(items)
        if any(p[k] != service[arm][k] for k in METRICS):
            raise ValueError("Metrics changed between pooling and resampling")
    indices = tuple(range(len(windows)))

    @lru_cache(maxsize=256)
    def pooled(name, which):
        return point([arms[name][j] for j in which])

    for arm in sorted(set(arms) - {reference}):

        def ratios(which, arm=arm):
            key = tuple(sorted(which))
            return guard(pooled(arm, key), pooled(reference, key), limits, allow_undefined=True)[
                "ratios"
            ]

        all_rows = [ratios(indices), *[ratios([j for j in indices if j != i]) for i in indices]]
        draws = [ratios(q) for q in product(indices, repeat=len(indices))]
        for metric in METRICS:
            values = [r[metric] for r in draws if r[metric] is not None]
            yield dict(
                arm=arm,
                reference=reference,
                metric=metric,
                ratio=all_rows[0][metric],
                **{f"without_{name}": all_rows[k + 1][metric] for k, name in enumerate(windows)},
                draws=len(draws),
                defined=len(values),
                low=quantile(values, 0.025) if values else None,
                high=quantile(values, 0.975) if values else None,
            )


def verdict(service, bounds, limits):
    rows = {}
    for arm, r in service.items():
        if arm == "C":
            continue
        result = guard(r, service["C"], limits, allow_undefined=True)
        margin = {}
        for w in TESTS:
            by = {}
            for b in bounds:
                if b["window"] != w or b["limit_ms"] != 100:
                    continue
                if b["arm"] in by:
                    raise ValueError("Duplicate streaming bounds")
                by[b["arm"]] = b
            if set(by) != set(service):
                raise ValueError("Missing streaming bounds")
            margin[w] = by[arm]["goodput_lo"] - by["C"]["goodput_hi"]
        gap = all(v > 0 for v in margin.values())
        rows[arm] = dict(
            **result,
            primary=arm == "T",
            margins=margin,
            stream_pass=gap,
            joint_pass=result["passed"] and gap,
        )
    return rows
