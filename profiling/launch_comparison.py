"""Two distinct attribution questions: overlapping host time or submitted from this call?

Derive a secondary, non-selective accounting of the difference from the saved
projection. Do not equate kernels launched on other threads or outside a marked
call with work belonging to any particular request.
"""

import csv
from bisect import bisect_left, bisect_right
from collections import Counter

from ops.batch import read
from profiling.batch_gpu import join, union_ns
from profiling.stats import write_csv


def compare(trace):
    """Keep every kernel row, including duplicate intervals and graph launches."""
    # First validate ordering, process and thread identities and all correlations.
    joined = join(trace)
    ranges = trace["ranges"]
    begin = [a for _, a, b, _ in ranges]
    end = [b for _, a, b, _ in ranges]
    counts = [Counter() for r in ranges]
    owner = {}
    for i, (tag, *_) in enumerate(ranges):
        group = joined.get(tag, [])
        if not group:
            raise ValueError("Empty marked batch")
        for _, _, corr, *_ in group:
            owner[corr] = i
    # Ranges are verified non-overlapping. Compare half-open intervals. An
    # unrelated long kernel may intersect several calls, so counts are incidences.
    for _, corr, a, b, *_ in trace["kernels"]:
        if a == b:
            continue
        for i in range(bisect_right(end, a), bisect_left(begin, b)):
            counts[i]["overlap"] += 1
            counts[i]["both"] += int(owner.get(corr) == i)
            counts[i]["other_mark"] += int(corr in owner and owner[corr] != i)

    for i, (tag, a, b, _) in enumerate(ranges):
        group = joined[tag]
        times = [(p, q) for p, q, *_ in group]
        total = union_ns(times)
        inside = union_ns(times, (a, b))
        yield dict(
            batch=i,
            tag=tag,
            submitted=len(times),
            overlap=counts[i]["overlap"],
            both=counts[i]["both"],
            only_submit=len(times) - counts[i]["both"],
            only_overlap=counts[i]["overlap"] - counts[i]["both"],
            submitted_from_other_mark=counts[i]["other_mark"],
            launched_union_ns=total,
            inside_ns=inside,
            outside_ns=total - inside,
        )


def render(job, out):
    with (job / "report" / "batches.csv").open(encoding="utf8", newline="") as f:
        batches = list(csv.DictReader(f))
    raw = job / "raw" / job.name
    rows = []
    for group in sorted({r["group"] for r in batches}):
        selected = [r for r in batches if r["group"] == group]
        items = compare(read(raw / group / "links.json"))
        for recorded, row in zip(selected, items, strict=True):
            if (
                row["batch"] != int(recorded["batch"])
                or row["submitted"] != int(recorded["kernels"])
                or row["launched_union_ns"] / 1e6 != float(recorded["kernel_union_ms"])
            ):
                raise ValueError("GPU projection differs from linked report")
            rows.append(
                dict(
                    group=group,
                    target_tokens=int(recorded["target_tokens"]),
                    observer_tokens=int(recorded["observer_tokens"]),
                    **row,
                )
            )
    write_csv(out / "launch-overlap.csv", rows)


def launch_timeline(job, out):
    """First connectivity measurement. Fix the case before inspecting the main grid."""
    from math import ceil, floor

    from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL, nice_scale
    from profiling.refinement_figures import records, save

    report = job / "report"
    (summary,) = records(report, "summary.csv")
    group = summary["group"]
    trace = read(job / "raw" / job.name / group / "links.json")
    targets = records(report, "batches.csv")
    counts = list(compare(trace))
    related = join(trace)
    hits = [i for i, row in enumerate(targets) if int(row["target_tokens"])]
    indices = sorted(set(hits) | {i for i in (hits[0] - 1, hits[-1] + 1) if 0 <= i < len(targets)})
    origin = trace["ranges"][hits[0]][1]
    low = min(trace["ranges"][i][1] for i in indices)
    high = max(max(int(targets[i]["last_kernel_ns"]), trace["ranges"][i][2]) for i in indices)
    _, unit = nice_scale((high - low) / 1e6, 7)
    left = floor((low - origin) / 1e6 / unit)
    right = ceil((high - origin) / 1e6 / unit)

    def x(ns):
        return 263 + 690 * ((ns - origin) / 1e6 / unit - left) / (right - left)

    bottom = 200 + 84 * len(indices)
    svg = SVG(
        1340,
        bottom + 141,
        "批次交给 GPU 以后，CPU 就能继续往前走",
        "首次连通检查。D 重算四块，每步 512 个 token，另有一条正在输出的回答。横轴以目标第一次执行调用开始为 0，单位 ms。",
    )
    svg.rect(48, 134, 30, 12, BLUE)
    svg.text(89, 145, "CPU 执行范围", 15)
    svg.rect(243, 134, 30, 12, TEAL)
    svg.text(285, 145, "GPU 上关联的内核", 15)
    svg.text(1291, 145, group, 15, MUTED, anchor="end")
    svg.text(48, 184, "分配给目标 / 旁观", 15, MUTED)
    for k, title in enumerate(("提交关联", "时间相交", "两者共有")):
        svg.text(1026 + 102 * k, 184, title, 15, MUTED, anchor="middle")
    for j, i in enumerate(indices):
        if i in hits:
            svg.rect(35, 200 + j * 84, 1264, 82, "#eef6f6")
    for t in range(left, right + 1):
        xx = 263 + 690 * (t - left) / (right - left)
        svg.text(xx, 184, f"{unit * t:g}", 14, MUTED, anchor="middle")
        svg.line(xx, 196, xx, bottom, "#93afbb" if t == 0 else "#d8e2e9", 1)
    for j, i in enumerate(indices):
        y = 200 + j * 84
        row = targets[i]
        tally = counts[i]
        tag, a, b, _ = trace["ranges"][i]
        svg.text(49, y + 33, f"批次 {i}", 17, INK, weight=700)
        svg.text(49, y + 58, f"{row['target_tokens']} / {row['observer_tokens']} token", 14, MUTED)
        svg.text(230, y + 34, "CPU", 13, BLUE, anchor="end")
        svg.text(230, y + 59, "GPU", 13, TEAL, anchor="end")
        svg.rect(x(a), y + 23, max(x(b) - x(a), 0.01), 12, BLUE)
        for c, d, *_ in related[tag]:
            if c < d:
                svg.rect(x(c), y + 48, x(d) - x(c), 12, TEAL)
        for k, field in enumerate(("submitted", "overlap", "both")):
            svg.text(
                1026 + 102 * k,
                y + 49,
                tally[field],
                18,
                ORANGE if k == 2 else INK,
                anchor="middle",
                weight=700,
            )
    svg.line(40, bottom + 9, 1299, bottom + 9)
    svg.text(
        48,
        bottom + 44,
        "三列均为内核条数。第一列按同一线程内的提交和关联号追踪，第二列只看内核与该 CPU 范围是否相交。",
        16,
    )
    svg.text(
        48,
        bottom + 77,
        "浅色背景是含目标的执行批次。GPU 时间段由实际内核起止画出，短间隙在缩小后可能不可见。",
        15,
        MUTED,
    )
    svg.text(48, bottom + 108, "整批包含旁观请求。共享的运行时间无法分摊给某一个请求。", 15, MUTED)
    save(svg, out / "worker-timeline.svg")
