"""Secondary measurements. Neither the admission nor the resource gate reads these tables."""

from collections import defaultdict
from statistics import fmean

from profiling.admission_split import covered
from profiling.branches import linear_quantiles
from profiling.dynamics import opportunity
from profiling.evidence import raw
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL, nice_scale
from profiling.refinement_figures import records, save
from profiling.resource_trial import CAP, EXTRA_SEEDS, OLD, SEEDS, STAGE, SWEEP
from profiling.stats import write_csv


def pct(data, p=0.95):
    return linear_quantiles(data, [p])[0] if data else None


def paired_calls(left, right):
    """One first plan per request. Separate real service-wide costs from like-for-like offers."""
    if left.keys() != right.keys():
        raise ValueError("Different input keys for the planner comparison")
    for k, a in left.items():
        b = right[k]
        if a["prompt_sha256"] != b["prompt_sha256"] or a["output_ids"] != b["output_ids"]:
            raise ValueError("Unmatched planner request or response")
        if not a["jobs"] or not b["jobs"]:
            continue
        old, new = a["jobs"][0], b["jobs"][0]
        state = opportunity(old)
        if state is None or state != opportunity(new):
            continue
        x, y = old["plans"][0], new["plans"][0]
        if x["action"] != y["action"]:
            raise ValueError("Different action on the same threshold input")
        yield x["elapsed_ns"] / 1000, y["elapsed_ns"] / 1000


def planners(folder):
    """The old planner ran on four seeds. Recompute percentiles over the same four for both."""
    service = {(s["cell"], s["seed"]): s for s in records(folder / "report", "service.csv")}
    source = folder / "raw" / folder.name
    cells = (OLD, "T512")
    requests, costs, times = defaultdict(list), defaultdict(list), defaultdict(list)
    for seed in SEEDS[:4]:
        rows = []
        for name in cells:
            measure = service[name, str(seed)]
            sample = raw(source / f"{name}-{seed}", "samples.jsonl")
            by_key = {s["key"]: s for s in sample}
            if len(by_key) != len(sample) or len(sample) != int(measure["n"]):
                raise ValueError("Missing or duplicate planner request")
            rows.append(by_key)
            for k in (seed, "paired"):
                requests[name, k].extend(sample)
                times[name, k].append(measure)
        for pair in paired_calls(*rows):
            for name, us in zip(cells, pair, strict=True):
                for k in (seed, "paired"):
                    costs[name, k].append(us)
    for (name, k), samples in requests.items():
        runs, same = times[name, k], costs[name, k]
        calls = [
            p["elapsed_ns"] / 1000
            for r in samples
            for j in r["jobs"]
            for p in j["plans"]
            if p.get("disk")
        ]
        yield dict(
            seed=k,
            cell=name,
            n=len(samples),
            disk_calls=len(calls),
            disk_p50_us=pct(calls, 0.5),
            matched=len(same),
            matched_p50_us=pct(same, 0.5),
            matched_p95_us=pct(same),
            ttft_p95_ms=pct([r["ttft_ms"] for r in samples]),
            tpot_p95_ms=pct([r["tpot_ms"] for r in samples]),
            goodput=sum(int(r["good"]) for r in runs) / sum(float(r["elapsed_s"]) for r in runs),
            loaded_gib=sum(float(r["loaded_gib"]) for r in runs),
        )


def overlap(sample, jobs):
    """Lower bound inside each TTFT, including requests with no submitted job as zero."""
    intervals = [
        (int(t["publish_end"]), int(t["query_start"]))
        for t in jobs
        if int(t["publish_end"]) < int(t["query_start"])
    ]
    return covered(sample["sent_ns"], sample["first_ns"], intervals) / 1e6


def connector_checks(base, by_id):
    """Where did a long interval fall relative to checks for this particular request?"""
    from profiling.poll_trace import SCHED

    jobs = [t for tasks in by_id.values() for t in tasks if int(t["long"])]
    if not jobs:
        return
    calls = defaultdict(list)
    for r in raw(base, SCHED):
        if r["kind"] == "poll":
            calls[r["id"]].append(r)
    for t in jobs:
        left, right = int(t["publish_end"]), int(t["query_start"])
        inside = [r for r in calls[t["id"]] if left <= r["start"] <= r["end"] <= right]
        if len(inside) != int(t["inside"]):
            raise ValueError("Changed connector call count for the published result")
        first = min(inside, key=lambda r: r["start"], default=None)
        yield dict(
            **{
                k: t[k]
                for k in (
                    "window",
                    "group",
                    "id",
                    "line",
                    "job",
                    "cells",
                    "low_ms",
                    "steps",
                    "full_steps",
                )
            },
            checks=len(inside),
            running_at_check=first["running"] if first else None,
            returned_pending=first["matched"] is None if first else None,
            publish_to_check_ms=(first["start"] - left) / 1e6 if first else None,
            check_duration_ms=(first["end"] - first["start"]) / 1e6 if first else None,
            check_to_query_ms=(right - first["end"]) / 1e6 if first else None,
        )


def waiting(folder, checks):
    tasks = defaultdict(lambda: defaultdict(list))
    for t in records(folder / "report", "jobs.csv"):
        tasks[t["trace"], t["window"], t["group"]][t["id"]].append(t)
    for (trace, window, group), by_id in tasks.items():
        base = folder / "raw" / folder.name / f"{trace}-{window}-{group}"
        checks.extend(connector_checks(base, by_id))
        samples = raw(base, "samples.jsonl")
        _, *assignments = raw(base, "admission.jsonl")
        first = {a["id"]: a for a in assignments}
        waits = [overlap(s, by_id.get(s["id"], [])) for s in samples]
        ttft = [s["ttft_ms"] for s in samples]
        loaded = [t for jobs in by_id.values() for t in jobs if int(t["cells"])]
        yield dict(
            trace=trace,
            window=window,
            group=group,
            n=len(samples),
            with_jobs=len(by_id),
            ttft_p95_ms=pct(ttft),
            wait_p95_ms=pct(
                [(first[s["id"]]["start_ns"] - first[s["id"]]["added_ns"]) / 1e6 for s in samples]
            ),
            ready_wait_mean_ms=fmean(waits),
            ready_wait_p95_ms=pct(waits),
            ready_wait_fraction=sum(waits) / sum(ttft),
            ready_wait_ge_1s=sum(t >= 1000 for t in waits),
            loaded_jobs=len(loaded),
            **{
                f"loaded_{key}_p95": pct([float(t[key]) for t in loaded])
                for key in (
                    "to_load_ms",
                    "load_to_event_ms",
                    "event_to_publish_ms",
                    "low_ms",
                    "high_ms",
                )
            },
            loaded_query_to_assignment_end_p95_ms=pct(
                [(first[t["id"]]["end_ns"] - int(t["query_end"])) / 1e6 for t in loaded]
            ),
        )


def sweep(folder, out):
    service = {
        r["cell"]: r for r in records(folder / "report", "service.csv") if r["seed"] == "all"
    }
    gaps = {
        (r["cell"], int(r["limit_ms"])): r
        for r in records(folder / "report", "continuity.csv")
        if r["seed"] == r["length"] == "all"
    }
    rows = []
    for budget in (256, 512, 1024, 2048):
        for arm in ("C", "T"):
            k = arm + str(budget)
            s, g, h = service[k], gaps[k, 60], gaps[k, 100]
            rows.append(
                dict(
                    budget=budget,
                    arm=arm,
                    n=int(s["n"]),
                    merged=int(g["merged"]),
                    ttft=float(s["ttft_ms_p95"]),
                    tpot=float(s["tpot_ms_p95"]),
                    gap=float(g["gap_p95_ms"]),
                    goodput=float(s["goodput"]),
                    safe60=float(g["goodput_lo"]),
                    safe100=float(h["goodput_lo"]),
                )
            )
    for a in rows:
        a["frontier"] = not any(
            b["ttft"] <= a["ttft"]
            and b["gap"] <= a["gap"]
            and (b["ttft"] < a["ttft"] or b["gap"] < a["gap"])
            for b in rows
        )
    write_csv(out / "budget-sweep.csv", rows)
    (n,) = {r["n"] for r in rows}
    budget_frontier(rows, n, out)
    chart = SVG(
        1280,
        718,
        "缩小调度步能换来更平稳的交付吗？",
        f"两个新种子，顺序反转，每行 {n} 条合成请求。C 完整加载，T 简单限长。各列从零起，前 3 列越低越好，后 3 列越高越好。",
    )
    chart.text(50, 149, "预算", 15, weight=700)
    chart.text(119, 149, "策略", 15, weight=700)
    for i, r in enumerate(rows):
        y = 186 + 51 * i
        if i % 2 == 0:
            chart.line(48, y - 23, 1240, y - 23)
            chart.text(52, y + 28, r["budget"], 17, weight=700)
        chart.text(134, y + 5, r["arm"], 17, TEAL if r["arm"] == "C" else BLUE, "middle", 700)
        if r["frontier"]:
            chart.dot(172, y, INK, 5)
    for j, (k, title, decimals) in enumerate(
        (
            ("ttft", "首响 P95 · ms", 0),
            ("tpot", "TPOT P95 · ms", 2),
            ("gap", "最长间隔 P95 · ms", 1),
            ("goodput", "原达标 · 请求/秒", 3),
            ("safe100", "加 100 ms · 请求/秒", 3),
            ("safe60", "加 60 ms · 请求/秒", 3),
        )
    ):
        x = 198 + j * 175
        chart.text(x, 149, title, 14, weight=700)
        scale = max(r[k] for r in rows) or 1
        for i, r in enumerate(rows):
            y = 186 + 51 * i
            chart.rect(x, y - 6, 88, 12, "#eaf0f3", 3)
            chart.rect(x, y - 6, 88 * r[k] / scale, 12, TEAL if r["arm"] == "C" else BLUE, 3)
            chart.text(x + 151, y + 5, f"{r[k]:.{decimals}f}", 15, INK, "end", 600)
    chart.line(48, 577, 1240, 577)
    chart.dot(56, 610, INK, 5)
    chart.text(
        72,
        615,
        "圆点表示首响与最长间隔两个 P95 的帕累托前沿。没有另一组在两项上都不差且至少一项更低。",
        15,
        INK,
    )
    chart.text(
        48,
        649,
        "最长间隔仅统计能区分相邻 token 的回答。后两列同时要求首响、TPOT 和最长间隔达标，合帧未知按失败计。",
        15,
        MUTED,
    )
    chart.text(
        48,
        682,
        "这是针对 60 ms 差异的补充诊断。仅两个随机种子，用于筛选候选预算，未计入八种子主检验。",
        15,
        MUTED,
    )
    save(chart, out / "budget-sweep.svg")


def budget_frontier(rows, n, out):
    """Show both tail latencies and the *joint* criterion on the same requests."""
    from math import ceil, floor

    chart = SVG(
        1180,
        646,
        "首响更快，回答中途就更顺畅吗？",
        f"每种配置 {n} 条合成请求。左图越靠左下越好，折线只连接实测的帕累托前沿。右图按整窗耗时计算达标吞吐。",
    )
    left, right, base = 102, 686, 514
    minimum = min(r["ttft"] for r in rows)
    maximum = max(r["ttft"] for r in rows)
    unit = max(1, ceil((maximum - minimum) / 200) * 50)
    lo = (floor(minimum / unit) - 1) * unit
    hi = (ceil(maximum / unit) + 1) * unit
    top, step = nice_scale(1.05 * max(r["gap"] for r in rows))

    def pos(r):
        return left + (r["ttft"] - lo) * (right - left) / (hi - lo), base - r["gap"] * 330 / top

    chart.text(48, 148, "每条回答的最长间隔 P95 · ms", 16, weight=700)
    chart.line(451, 142, 480, 142, ORANGE, 2)
    chart.text(490, 148, "前沿", 14, MUTED)
    chart.text(686, 148, "预算单位为 token", 14, MUTED, "end")
    for tick in range(lo, hi + 1, unit):
        x = left + (tick - lo) * (right - left) / (hi - lo)
        chart.line(x, 184, x, base)
        chart.text(x, base + 24, tick, 14, MUTED, "middle")
    for i in range(6):
        y = base - i * 66
        chart.line(left, y, right, y)
        chart.text(left - 13, y + 5, f"{i * step:g}", 14, MUTED, "end")
    chart.text((left + right) / 2, base + 55, "首响 P95 · ms", 15, INK, "middle", 600)
    frontier = sorted((r for r in rows if r["frontier"]), key=lambda r: r["ttft"])
    for a, b in zip(frontier, frontier[1:], strict=False):
        chart.line(*pos(a), *pos(b), ORANGE, 2)

    chart.line(735, 133, 735, 570)
    chart.text(766, 148, "再要求最长间隔 ≤ 60 ms", 16, weight=700)
    chart.text(1138, 148, "请求/秒", 14, MUTED, "end")
    peak = max(r["goodput"] for r in rows)
    for i, r in enumerate(rows):
        x, y = pos(r)
        label = r["arm"] + str(r["budget"])
        c = TEAL if r["arm"] == "C" else BLUE
        chart.dot(x, y, c, 7)
        if r["arm"] == "T" and r["budget"] in (512, 1024):
            # These two points lie beside the near-vertical frontier segment.
            right_label = r["budget"] == 1024
            chart.text(x + (13 if right_label else -13), y + 5, label, 14, c,
                       "start" if right_label else "end", 650)
        else:
            chart.text(x, y + (26 if r["budget"] == 256 else -12), label, 14, c, "middle", 650)
        y = 191 + 43 * i + i // 2 * 7
        chart.text(766, y + 5, label, 15, c, weight=650)
        chart.rect(834, y - 7, 224 * r["goodput"] / peak, 14, "#dae5ec", 3)
        chart.rect(834, y - 7, 224 * r["safe60"] / peak, 14, c, 3)
        chart.text(1138, y + 5, f"{r['safe60']:.3f}", 16, INK, "end", 600)
    chart.text(766, 568, "浅色部分为加上间隔要求后损失的吞吐。", 14, MUTED)
    chart.line(48, 590, 1140, 590)
    chart.text(
        48,
        621,
        "C 完整加载，T 限长。两组新输入使用相反顺序。达标要求首响 ≤ 1150 ms 且 TPOT ≤ 45 ms。点的位置只反映这两组实测。",
        15,
        MUTED,
    )
    save(chart, out / "budget-frontier.svg")


def prefill_candidates(resource_dir):
    """Count potential exposure from unused prompt tokens, not cap activations."""
    source = resource_dir / "raw" / resource_dir.name
    for arm in ("C", "T"):
        counts = defaultdict(int)
        for seed in SEEDS:
            for row in raw(source / f"{arm}2048-{seed}", "samples.jsonl"):
                skipped = any(
                    p["action"] == "memory" and p["full"] > p["memory"]
                    for job in row["jobs"]
                    for p in job["plans"]
                )
                above = row["prompt_n"] - row["cached"] > 512
                counts[skipped, above] += 1
        for skipped in (False, True):
            yield dict(
                arm=arm,
                bypass=skipped,
                uncached_le_512=counts[skipped, False],
                uncached_gt_512=counts[skipped, True],
            )


def prefill_comparison(sweep_dir, cap_dir):
    """Compare the same prompts and outputs across two separately timed batches."""
    signatures = {}
    cells = {"C512", "T512", "C2048", "T2048", "C2048p512", "T2048p512"}
    rows = []
    for folder in (sweep_dir, cap_dir):
        report = folder / "report"
        for p in records(report, "proofs.csv"):
            key = p["trajectory"], p["warm_input_output_sha256"], p["input_output_sha256"]
            if signatures.setdefault(int(p["seed"]), key) != key:
                raise ValueError("Per-request control did not replay the same trajectory")
        gaps = {
            (p["cell"], p["seed"], int(p["limit_ms"])): p
            for p in records(report, "continuity.csv")
            if p["length"] == "all"
        }
        for s in records(report, "service.csv"):
            cell, seed = s["cell"], s["seed"]
            if cell not in cells:
                continue
            a, b = gaps[cell, seed, 60], gaps[cell, seed, 100]
            rows.append(
                dict(
                    cell=cell,
                    seed=seed,
                    n=s["n"],
                    kv_capacity=s["kv_capacity"],
                    ttft_ms=s["ttft_ms_p95"],
                    tpot_ms=s["tpot_ms_p95"],
                    gap_ms=a["gap_p95_ms"],
                    merged=a["merged"],
                    goodput=s["goodput"],
                    goodput60_lo=a["goodput_lo"],
                    goodput60_hi=a["goodput_hi"],
                    goodput100_lo=b["goodput_lo"],
                    goodput100_hi=b["goodput_hi"],
                )
            )
    seeds = {"all", *map(str, EXTRA_SEEDS)}
    if (
        set(signatures) != set(EXTRA_SEEDS)
        or len({r["kv_capacity"] for r in rows}) != 1
        or sorted((r["cell"], r["seed"]) for r in rows)
        != sorted((c, s) for c in cells for s in seeds)
    ):
        raise ValueError("Incomplete or differently sized prefill controls")
    return rows


def render(steps, out):
    if CAP in steps:
        write_csv(out / "prefill-eligibility.csv", list(prefill_candidates(steps[STAGE])))
        write_csv(out / "prefill-cap.csv", prefill_comparison(steps[SWEEP], steps[CAP]))
    if SWEEP in steps:
        sweep(steps[SWEEP], out)
    if STAGE in steps:
        write_csv(out / "planner-control.csv", list(planners(steps[STAGE])))
    if "poll-clock" in steps:
        checks = []
        write_csv(out / "poll-wait.csv", list(waiting(steps["poll-clock"], checks)))
        if checks:
            write_csv(out / "poll-checks.csv", checks)
