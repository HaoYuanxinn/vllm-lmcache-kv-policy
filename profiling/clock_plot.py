"""Compare progress timers and Linux thread samples during one common gap and its control."""

from collections import Counter

from profiling.evidence import raw
from profiling.figures import BLUE, GREY, INK, MUTED, ORANGE, SVG, TEAL
from profiling.loop_health import MIN_NS, overlap
from profiling.refinement_figures import records, save

MS = 1_000_000


def section(row, first_ns, clocks, probes):
    offset = round(float(row["offset_ms"]) * MS)
    start = first_ns + int(row["start_ns"]) + offset
    stop = first_ns + int(row["end_ns"]) + offset
    states = [p for p in probes if start <= p[0] <= p[3] <= stop]
    lanes = []
    for name, column in (("api", 2), ("client", 1)):
        h, *samples = clocks[name]
        points = [(p[0] - start, p[column][0]) for p in states]
        elapsed = []
        for left, right in zip(samples, samples[1:], strict=False):
            a = left[6] + h["period_ns"]
            b = right[1]
            if b - a >= MIN_NS and overlap(a, b, start, stop) > 0:
                elapsed.append((max(a, start) - start, min(b, stop) - start))
        longest = max((b - a for a, b in elapsed), default=0)
        if (
            longest != round(float(row[name + "_overlap_ms"]) * MS)
            or sum(state == "D" for _, state in points) != int(row[name + "_uninterruptible"])
            or len(points) != int(row[name + "_observations"])
        ):
            raise ValueError("Thread observations changed")
        lanes.append((points, elapsed))
    return stop - start, lanes


def draw(job, out):
    pairs = records(job / "report", "overlap.csv")
    # Use the earliest complete pair, selected without looking at thread state or lateness.
    pair = next(
        (
            (a, b)
            for a, b in zip(pairs, pairs[1:], strict=False)
            if a["window"] == "real"
            and b["window"] == "shift"
            and b["offset_ms"]
            and (a["episode"], a["seed"]) == (b["episode"], b["seed"])
        ),
        None,
    )
    if pair is None:
        return
    r = pair[0]
    base = job / "raw" / job.name / ("C-timer-" + r["seed"])
    origin = raw(base, "window.json")["first_ns"]
    clocks = {who: raw(base, f"pulse-{who}.jsonl") for who in ("api", "client")}
    states = raw(base, "states.jsonl")[1:]
    span = int(r["end_ns"]) - int(r["start_ns"])
    left, right = 237, 1020

    def x(dt):
        return left + (right - left) * dt / span

    svg = SVG(
        1320,
        716,
        "多条回答同时安静下来，哪边还在运行？",
        f"种子 {r['seed']} 的第 {r['episode']} 组 · {r['gaps']} 条回答共有 {span / MS:.2f} ms 的空档。两幅图分别从所在时间窗的起点计时。",
    )
    svg.rect(48, 136, 27, 10, BLUE, 3)
    svg.text(85, 146, "定时器迟到至少 20 ms 的区段与当前窗口的交集", 15)
    for pos, color, label in [
        (545, ORANGE, "D　不可中断等待"),
        (784, TEAL, "R　运行或就绪"),
        (1020, GREY, "其他状态"),
    ]:
        svg.dot(pos, 141, color, 6)
        svg.text(pos + 15, 146, label, 15)
    for i, row in enumerate(pair):
        duration, lanes = section(row, origin, clocks, states)
        if duration != span:
            raise ValueError("Mismatched time span")
        title = "共同空档" if i == 0 else f"平移 {float(row['offset_ms']) / 1000:+g} 秒的对照"
        top = 199 + i * 230
        svg.text(48, top, title, 19, INK, weight=700)
        svg.text(right + 65, top, "最长交集 / D 采样", 15, MUTED)
        for k in range(5):
            pos = x(span * k / 4)
            svg.text(pos, top, f"{span * k / (4 * MS):.1f} ms", 14, MUTED, anchor="middle")
            svg.line(pos, top + 15, pos, top + 161)
        for j, (points, elapsed) in enumerate(lanes):
            y = top + 48 + 79 * j
            label = ("API 主线程", "客户端主线程")[j]
            svg.text(48, y + 13, label, 16, INK, weight=700)
            svg.line(left, y, right, y)
            for a, b in elapsed:
                svg.rect(x(a), y - 6, x(b) - x(a), 12, BLUE, 2)
            for at, state in points:
                svg.dot(x(at), y + 21, {"D": ORANGE, "R": TEAL}.get(state, GREY), 5.5)
            tally = Counter(state for _, state in points)
            ms = max((b - a for a, b in elapsed), default=0) / MS
            svg.text(right + 65, y + 13, f"{ms:.2f} ms  /  {tally['D']} 次", 16, INK)
    svg.line(48, 627, 1277, 627)
    svg.text(
        48,
        661,
        "点表示独立观察线程读取进程状态的时刻。只保留从开始到结束都在窗口内的采样。两点之间的状态未知。",
        15,
        MUTED,
    )
    svg.text(
        48,
        688,
        "计时器的延迟取前次回调结束后超过 10 ms 的部分。观察到 D 状态仍需要独立试验定位具体文件。",
        15,
        MUTED,
    )
    save(svg, out / "pulse.svg")
