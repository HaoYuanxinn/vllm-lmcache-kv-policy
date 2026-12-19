"""Replay two client-visible admission signals. This module never changes a serving decision."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from pathlib import Path

from ops.batch import digest, read
from profiling import continuity as flow
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL

MS = flow.MS
CASE_SEED = 93827
CASE = (35, 36, 39)


class AtSend:
    """Fold only events before send. Completion at exactly t is still unobserved."""

    def __init__(self, rows):
        self.events = [sorted(r[key] for r in rows) for key in ("sent_ns", "first_ns", "end_ns")]
        if any(not r["sent_ns"] <= r["first_ns"] <= r["end_ns"] for r in rows):
            raise ValueError("Invalid order")

    def before(self, t):
        sent, started, done = (bisect_left(times, t) for times in self.events)
        return dict(streaming=started - done, pending=sent - started)


def label(snapshot):
    """Only an offline diagnostic. Neither count is the scheduler's Decode batch size."""
    if snapshot["streaming"]:
        return "streaming"
    return "waiting" if snapshot["pending"] else "alone"


def analyze(audit):
    links = Counter(
        (r["seed"], r["arm"], r["peer"])
        for r in audit
        if r["delta_ms"] is not None and abs(r["delta_ms"]) <= 5
    )
    details, example = [], {}
    plan = read(flow.PROTOCOL)
    for seed in plan["seeds"]:
        for arm in flow.ARMS:
            rows, start, _ = flow.load_run(flow.ROOT, seed, arm, plan, digest(flow.PROTOCOL))
            index = AtSend(list(rows.values()))
            for key, r in rows.items():
                answer = flow.measure(r, start, plan["slo"])
                if answer.four_action is None:
                    continue
                snapshot = index.before(r["sent_ns"])
                details.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        key=key,
                        action=answer.four_action,
                        **snapshot,
                        at_send=label(snapshot),
                        coincident_answers=links.pop((seed, arm, key), 0),
                    )
                )
            if seed == CASE_SEED:
                example[arm] = [rows[f"qa-{seed}-{n}"] for n in CASE]
    if links:
        raise ValueError("Missing matched peer")
    summaries = []
    for seed in [*plan["seeds"], "pooled"]:
        for arm in flow.ARMS:
            for state in ("alone", "waiting", "streaming"):
                group = [
                    r
                    for r in details
                    if r["arm"] == arm
                    and r["at_send"] == state
                    and (seed == "pooled" or seed == r["seed"])
                ]
                counts = [r["coincident_answers"] for r in group]
                summaries.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        at_send=state,
                        offers=len(group),
                        linked_peers=sum(v > 0 for v in counts),
                        linked_answers=sum(counts),
                    )
                )
    return {"events.csv": details, "signals.csv": summaries}, example


def ticks(row):
    gap, _ = flow.longest_gap(row)
    if gap is None:
        raise ValueError("Merged case cannot be drawn token by token")
    return list(accumulate((round(v * MS) for v in row["itl_ms"]), initial=row["first_ns"]))


def draw(case, path):
    fig = SVG(
        1240,
        844,
        "新请求的首 token 和两条进行中回答的停顿",
        "确认轮 · 种子 93827 · 各组以请求 39 发出为零点 · 每条短线为一个客户端收到的 token",
    )
    x0, x1 = 212, 1170

    def x(dt):
        return x0 + (dt + 200) * (x1 - x0) / 1000

    labels = {"C": "完整加载", "S": "查表加限长", "T": "仅限长"}
    for i, arm in enumerate(flow.ARMS):
        rows = case[arm]
        new = rows[-1]
        if any(
            (r["key"], r["output_ids"], r["prompt_sha256"])
            != (o["key"], o["output_ids"], o["prompt_sha256"])
            for r, o in zip(rows, case["C"], strict=True)
        ):
            raise ValueError("Unpaired example")
        y = 133 + 210 * i
        origin = new["sent_ns"]
        arrival = (new["first_ns"] - origin) / MS
        fig.text(43, y + 15, f"{arm}  {labels[arm]}", 17, INK, weight=700)
        for t in range(-200, 801, 100):
            xx = x(t)
            fig.line(xx, y + 20, xx, y + 157, MUTED if t == 0 else "#dfe8ee")
            fig.text(xx, y + 178, str(t), 13, MUTED, "middle")
        fig.text(46, y + 52, "39   等待首个输出", 14, MUTED)
        fig.rect(x(0), y + 38, x(arrival) - x(0), 13, TEAL, 3)
        fig.line(x(arrival), y + 29, x(arrival), y + 155, TEAL, 1.4)
        fig.text(x(arrival) + 7, y + 28, f"{arrival:.1f} ms", 14, TEAL, weight=700)
        for j, r in enumerate(rows[:2]):
            yy = y + 93 + j * 51
            fig.text(46, yy + 5, f"{CASE[j]}   已在生成", 14, MUTED)
            times = [(t - origin) / MS for t in ticks(r)]
            a, b = max(zip(times[:-1], times[1:], strict=True), key=lambda t: t[1] - t[0])
            fig.rect(x(a), yy - 10, x(b) - x(a), 20, "#fceddf", 2)
            for t in times:
                if -200 <= t <= 800:
                    fig.line(x(t), yy - 8, x(t), yy + 8, BLUE, 2)
            fig.line(x(a), yy - 9, x(b), yy - 9, ORANGE, 2)
            fig.text((x(a) + x(b)) / 2, yy - 14, f"{b - a:.1f} ms", 13, ORANGE, "middle", 700)
    fig.text(1193, 732, "ms", 13, MUTED)
    fig.line(48, 748, 1192, 748)
    fig.text(
        48, 781, "橙色标注完整回答中最长的间隔。蓝线显示 −200 到 800 ms 范围内的到达事件。", 16, INK
    )
    fig.text(
        48,
        810,
        "三次部署独立运行。客户端事件重合是排查线索，仍需调度事件与设备时间线确认原因。",
        15,
        MUTED,
    )
    fig.save(Path(path))
