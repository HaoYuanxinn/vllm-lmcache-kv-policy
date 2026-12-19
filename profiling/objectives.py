"""Rescore fixed traces. No workload, planner, or registered decision changes."""

import math
from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise

from profiling.figures import BLUE, INK, LINE, MUTED, ORANGE, SVG, TEAL, nice_scale
from profiling.stats import write_csv


def sweep(times, c_seconds, f_seconds):
    """Test every possible finite threshold, treating ties as a single step.

    Each side contributes TPOT observations for its own TTFT-eligible requests.
    Below the first observation both sides have zero goodput. At and above
    the last observation the final values remain constant.
    """
    if not all(math.isfinite(x) and x > 0 for x in (c_seconds, f_seconds)):
        raise ValueError("Need positive observation windows")
    points = sorted((v, k) for k in "CF" for v in times[k])
    counts = {"C": 0, "F": 0}
    for limit, entries in groupby(points, key=lambda x: x[0]):
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("Invalid TPOT")
        for _, arm in entries:
            counts[arm] += 1
        yield (limit, counts["C"], counts["F"], counts["F"] / f_seconds - counts["C"] / c_seconds)


def sensitivity(load, rows, arms, merged, slo):
    """Match by (seed, scheduled index). Never move the window edges or refit a policy."""
    keys = "CFG"
    first, step = slo["ttft_ms"], slo["tpot_ms"]
    order = [(r["seed"], r["index"]) for r in rows["C"]]
    if not order or len(set(order)) != len(order) or not merged.issubset(set(order)):
        raise ValueError("Missing or duplicate observations")
    for k in keys:
        if order != [(r["seed"], r["index"]) for r in rows[k]]:
            raise ValueError("Unpaired requests in deadline sweep")
    seeds = sorted({k[0] for k in order})
    seconds = {k: {s.seed: s.seconds for s in arms[k]} for k in keys}
    if any(
        set(sec) != set(seeds) or any(v <= 0 or not math.isfinite(v) for v in sec.values())
        for sec in seconds.values()
    ):
        raise ValueError("Missing per-seed windows")
    all_rows = list(range(len(order)))
    views = [("pooled", all_rows, seeds)]
    for seed in seeds:
        views.append((str(seed), [i for i, key in enumerate(order) if key[0] == seed], [seed]))
    views.append(
        ("matched_unmerged", [i for i, key in enumerate(order) if key not in merged], seeds)
    )
    grids, proof = [], []
    for scope, indices, selected in views:
        secs = {k: sum(seconds[k][s] for s in selected) for k in keys}
        tpot = {
            k: sorted(rows[k][i]["tpot_ms"] for i in indices if rows[k][i]["ttft_ms"] <= first)
            for k in keys
        }
        steps = list(sweep(tpot, secs["C"], secs["F"]))
        proof.append(
            dict(
                load=load,
                ttft_ms=first,
                scope=scope,
                n=len(indices),
                C_seconds=secs["C"],
                F_seconds=secs["F"],
                eligible_C=len(tpot["C"]),
                eligible_F=len(tpot["F"]),
                distinct_limits=len(steps),
                F_more_passes=any(f > c for _, c, f, _ in steps),
                F_higher_goodput=any(diff > 0 for *_, diff in steps),
                unrestricted_delta_per_s=len(tpot["F"]) / secs["F"] - len(tpot["C"]) / secs["C"],
            )
        )
        if scope != "pooled":
            continue
        if not 30 <= step <= 90 or not float(step).is_integer():
            raise ValueError("The display would omit the registered objective")
        for limit in [*range(30, 91), math.inf]:
            counts = {k: bisect_right(tpot[k], limit) for k in keys}
            goodput = {k: counts[k] / secs[k] for k in keys}
            both = sum(
                a["ttft_ms"] <= first
                and b["ttft_ms"] <= first
                and a["tpot_ms"] <= limit
                and b["tpot_ms"] <= limit
                for a, b in zip(rows["C"], rows["F"], strict=True)
            )
            if limit == step and any(
                counts[k] != sum(o.counts["good"] for o in arms[k]) for k in keys
            ):
                raise ValueError("Sweep disagrees with the primary good count")
            grids.append(
                dict(
                    load=load,
                    n=len(order),
                    ttft_ms=first,
                    tpot_ms=limit if math.isfinite(limit) else "all",
                    both=both,
                    only_C=counts["C"] - both,
                    only_F=counts["F"] - both,
                    neither=len(order) - counts["C"] - counts["F"] + both,
                    **{f"{k}_pass": counts[k] for k in keys},
                    **{f"{k}_per_s": goodput[k] for k in keys},
                    delta_per_s=goodput["F"] - goodput["C"],
                )
            )
    return grids, proof


def joint_sweep(times, window_ns):
    """Bound F's advantage when both deadlines can be chosen after seeing the data.

    If F wins, it passes at least one request. Tighten each deadline to the maximum
    value among those passes. F retains them all and its opponents can only lose.
    Thus only F's coordinates need to be tested for either extremum. For each TTFT
    threshold, scan cumulative TPOT histograms. O(n²) time and O(n) auxiliary space.
    """
    arms = "CFG"
    n = len(times["F"])
    if not n or any(len(times[k]) != n for k in arms):
        raise ValueError("Need equally sized, nonempty response sets")
    if any(type(window_ns[k]) is not int or window_ns[k] < 1 for k in arms):
        raise ValueError("Need positive integer nanosecond windows")
    points = sorted((a, b, k) for k in arms for a, b in times[k])
    if not all(math.isfinite(x) and x >= 0 for a, b, _ in points for x in (a, b)):
        raise ValueError("Invalid latency coordinate")
    first, step = (sorted(set(axis)) for axis in zip(*times["F"], strict=True))
    counts = {k: [0] * (len(step) + 1) for k in arms}
    tc, tf, tg = (window_ns[k] for k in arms)
    # Use a common denominator tc * tf * tg. Even tiny differences in window
    # length matter when the counts tie. Python integers avoid overflow.
    records = {(r, goal): None for r in ("C", "C+G") for goal in ("most_passes", "largest_gain")}
    i = 0
    for a in first:
        while i < len(points) and points[i][0] <= a:
            _, b, k = points[i]
            counts[k][bisect_left(step, b)] += 1
            i += 1
        c = f = g = 0
        for j, b in enumerate(step):
            c += counts["C"][j]
            f += counts["F"][j]
            g += counts["G"][j]
            over_c = f * tc - c * tf
            if over_c <= 0:
                continue
            for ref, gain in (
                ("C", over_c * tg),
                ("C+G", min(over_c * tg, (f * tg - g * tf) * tc)),
            ):
                if gain <= 0:
                    continue
                for goal, rank in (("most_passes", (f, gain)), ("largest_gain", (gain, f))):
                    prev = records[ref, goal]
                    if prev is None or rank > prev[0]:
                        records[ref, goal] = (rank, a, b, c, f, g, gain)
    rows = []
    for (ref, goal), result in records.items():
        _, a, b, c, f, g, gain = result or (None, None, None, None, None, None, 0)
        rows.append(
            dict(
                against=ref,
                objective=goal,
                n=n,
                ttft_steps=len(first),
                tpot_steps=len(step),
                F_ahead=result is not None,
                ttft_ms=a,
                tpot_ms=b,
                C_pass=c,
                F_pass=f,
                G_pass=g,
                C_window_ns=tc,
                F_window_ns=tf,
                G_window_ns=tg,
                gain_per_s=gain * 1_000_000_000 / (tc * tf * tg),
            )
        )
    return rows


def save(out, grid, proof, slo):
    write_csv(out / "slo_sensitivity.csv", proof)
    write_csv(out / "slo_curve.csv", grid)
    loads = sorted({r["load"] for r in grid})
    if loads != [50, 80, 95]:
        return
    step, first = slo["tpot_ms"], slo["ttft_ms"]
    chart = SVG(
        1200,
        622,
        "放宽解码目标，哪种加载方式能让更多请求达标？",
        f"固定 TTFT ≤ {first} ms。横轴为允许的 TPOT 上限，纵轴为达标请求/秒。各档使用同一纵轴，每组 3000 条。",
    )
    top, stride = nice_scale(max(r[f"{k}_per_s"] for r in grid for k in "CF"), 5)

    def y(v):
        return 433 - 239 * v / top

    for i, load in enumerate(loads):
        rows = [r for r in grid if r["load"] == load and r["tpot_ms"] != "all"]
        corner = 89 + i * 380

        def x(limit, start=corner):
            return start + 300 * (limit - 30) / 60

        chart.text(corner - 40, 151, f"{load}% 到达率", 20, weight=700)
        for j in range(6):
            val = stride * j
            chart.text(corner - 9, y(val) + 5, f"{val:g}", 13, MUTED, "end")
            chart.line(corner, y(val), x(90), y(val))
        for t in (30, 45, 60, 75, 90):
            chart.text(x(t), 457, str(t), 14, ORANGE if t == step else MUTED, "middle", 600)
        chart.line(x(step), 186, x(step), 433, ORANGE, 1.4)
        chart.text(x(step), 179, "原目标", 13, ORANGE, "middle")
        for key, col in [("C", BLUE), ("F", TEAL)]:
            series = [(x(r["tpot_ms"]), y(r[f"{key}_per_s"])) for r in rows]
            for a, b in pairwise(series):
                chart.line(*a, *b, col, 3.4)
            for t in (step, 75):
                sample = next(r for r in rows if r["tpot_ms"] == t)
                chart.dot(x(t), y(sample[f"{key}_per_s"]), col, 5)
        for j, t in enumerate((step, 75)):
            r = next(r for r in rows if r["tpot_ms"] == t)
            base = 491 + j * 27
            chart.text(corner - 38, base, f"{t} ms", 14, MUTED)
            chart.text(corner + 33, base, f"C   {r['C_per_s']:.3f}", 15, BLUE, weight=650)
            chart.text(corner + 140, base, f"F   {r['F_per_s']:.3f}", 15, TEAL, weight=650)
            chart.text(corner + 299, base, f"{r['delta_per_s']:+.3f}", 14, INK, "end", 600)
    chart.line(48, 540, 1156, 540, LINE)
    chart.text(
        48,
        568,
        "蓝线为 C 完整加载，绿线为 F 代价表。右列为 F 减 C。折线按整数毫秒采样，表中另对所有可改变计数的实测值做过检查。",
        15,
        INK,
    )
    chart.text(
        48,
        595,
        "同一批响应只改变计分门槛，未重跑服务，也未改变原判据。曲线用于解释取舍，不能给出换一批输入后的性能保证。",
        15,
        MUTED,
    )
    chart.save(out / "slo.svg")
