"""Secondary paired empirical tail frequencies for a predeclared replication."""

from collections import defaultdict
from math import ceil

from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG
from profiling.read_tail import LIMIT
from profiling.refinement_figures import records, save


def prepare(table):
    prompts = defaultdict(dict)
    for row in table:
        if row["arm"] not in ("C", "two") or not 2 <= int(row["blocks"]) <= 4:
            continue
        name = row["arm"]
        key = (row["seed"], row["doc"], row["blocks"])
        if key in prompts[name]:
            raise ValueError("Repeated storage prompt")
        prompts[name][key] = float(row["ttft_ms"])
    if not prompts or prompts["C"].keys() != prompts["two"].keys():
        raise ValueError("Different prompts for tail curves")
    return {name: sorted(values.values()) for name, values in prompts.items()}


def survival(xs, limit):
    return 100 * sum(x > limit for x in xs) / len(xs)


def draw(first, second, out):
    pair = [prepare(records(job / "report", "tasks.csv")) for job in (first, second)]
    start = 160
    end = max(320, 40 * ceil(max(v[-1] for data in pair for v in data.values()) / 40))
    top = max(6, ceil(max(survival(v, start) for data in pair for v in data.values())))
    svg = SVG(
        1300,
        670,
        "缩小在途读取上限，长等待会变少吗？",
        "只看 2 至 4 块。横轴是首响应时间门槛，纵轴是严格超过门槛的回答占该组全部目标的比例。两次测量分开统计。",
    )
    for i, data in enumerate(pair):
        left = 100 + i * 612
        title = ["提出问题的第一轮", "六个新种子的复查"][i]
        n = len(data["C"])

        def x(value, base=left):
            return base + (value - start) / (end - start) * 502

        def y(value):
            return 483 - 278 * value / top

        svg.text(left - 48, 152, title, 19, INK, weight=700)
        svg.text(left + 502, 152, f"每种设置 {n} 个目标", 15, MUTED, anchor="end")
        for k in sorted({0, top // 3, top * 2 // 3, top}):
            svg.text(left - 11, y(k) + 5, f"{k}%", 14, MUTED, anchor="end")
            svg.line(left, y(k), left + 502, y(k))
        step = 40 * max(1, ceil((end - start) / 240))
        for t in sorted(set(range(start, end + 1, step)) | {LIMIT, end}):
            svg.text(x(t), 507, t, 14, INK if t == LIMIT else MUTED, anchor="middle")
        svg.line(x(LIMIT), 188, x(LIMIT), 484, "#607d8b")
        svg.text(x(LIMIT) + 8, 198, f"{LIMIT} ms", 14, MUTED)
        for j, (name, color, label) in enumerate((("C", BLUE, "默认"), ("two", ORANGE, "28 MiB"))):
            values = data[name]
            value = survival(values, start)
            previous = start
            for t in sorted({v for v in values if v > start} | {end}):
                after = survival(values, t)
                svg.line(x(previous), y(value), x(t), y(value), color, 2.7)
                svg.line(x(t), y(value), x(t), y(after), color, 2.7)
                previous, value = t, after
            share = survival(values, LIMIT)
            count = sum(v > LIMIT for v in values)
            svg.dot(x(LIMIT), y(share), color, 5.8)
            pos = left - 26 + j * 266
            svg.dot(pos, 553, color, 5.8)
            svg.text(
                pos + 16, 559, f"{label}   {count} / {n}   ({share:.2f}%)", 16, color, weight=700
            )
    svg.line(48, 591, 1250, 591)
    svg.text(
        48,
        629,
        "曲线从 160 ms 起显示。200 ms 是分析第一轮后提出的复查门槛。原先的 P95 和长前缀条件继续单独报告。",
        16,
        MUTED,
    )
    save(svg, out / "storage-tail.svg")
