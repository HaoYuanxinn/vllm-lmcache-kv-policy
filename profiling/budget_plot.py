"""Plot the two independent-root budgets from the verified mixed replay tables."""

import math
from collections import Counter
from pathlib import Path

from profiling.budget_trial import PROFILE, RATE, SEEDS, N
from profiling.figures import INK, LINE, MUTED, ORANGE, SVG, TEAL, nice_scale
from profiling.stream_service import pool, read_table

BUDGETS = (2048, 512)


def measurements(report):
    services = read_table(report / "service.csv")
    bounds = read_table(report / "bounds.csv")
    pooled = read_table(report / "pooled.csv")
    expected = {(b, a) for b in BUDGETS for a in "CT"}
    recorded = {(int(r["budget"]), r["arm"]): r for r in pooled}
    if len(pooled) != len(expected) or set(recorded) != expected:
        raise ValueError("Expected one pooled C and T result per budget")
    if {int(r["seed"]) for r in services} != set(SEEDS) or any(
        int(r["n"]) != N
        or float(r["load"]) != RATE
        or not 0 < float(r["elapsed_s"]) < math.inf
        or not 0 <= int(r["good"]) <= N
        for r in services
    ):
        raise ValueError("Unexpected budget trial seeds, sample count or rate")
    unknown = Counter()
    limits = set()
    for r in bounds:
        if int(r["limit_ms"]) != 100:
            continue
        limits.add((int(r["ttft_limit_ms"]), int(r["tpot_limit_ms"])))
        missing = int(r["unknown"])
        if (
            missing != int(r["good_hi"]) - int(r["good_lo"])
            or not 0 <= missing <= int(r["merged"]) <= N
        ):
            raise ValueError("Inconsistent number of unobservable passing answers")
        unknown[int(r["batch_tokens"]), r["arm"]] += missing
    if len(limits) != 1 or set(unknown) != expected:
        raise ValueError("Missing 100 ms bounds or different service targets")

    # Recompute ratios as total passes / total seconds. Each seed contributes once.
    cells = {}
    for r in pool(services, bounds):
        key = int(r["budget"]), r["arm"]
        if (
            r["profile"] != PROFILE
            or not 0 <= r["loaded_gib"] < math.inf
            or {k: str(v) for k, v in r.items()} != recorded.get(key)
        ):
            raise ValueError("Budget trial tables disagree")
        cells[key] = dict(**r, unknown=unknown[key])
    if set(cells) != expected:
        raise ValueError("Incomplete budget trial")
    return cells, limits.pop()


def difference(c, t):
    """Enclose every possible T minus C value without assigning missing intervals."""
    return (
        t["goodput_100_lo"] - c["goodput_100_hi"],
        t["goodput_100_hi"] - c["goodput_100_lo"],
    )


def signed(x, precision=3):
    return f"{x:+.{precision}f}".replace("-", "−") if x else "0"


def intervals(fig, deltas):
    fig.text(48, 148, "逐答最大间隔 ≤ 100 ms 时的达标吞吐差（T − C，条/秒）", 19, weight=700)
    fig.text(48, 184, "每批 token 预算", 15, MUTED)
    fig.text(1002, 184, "差值范围（条/秒）", 15, MUTED, "middle")
    fig.text(1210, 184, "同预算比较", 15, MUTED, "end")
    zero, half = 532, 314
    peak = max(abs(x) for pair in deltas.values() for x in pair)
    bound, step = nice_scale(peak)
    fig.rect(zero - half, 198, half, 118, "#fdf5f0")
    fig.rect(zero, 198, half, 118, "#edf8f6")
    for i in range(-5, 6):
        x = zero + half * i / 5
        fig.line(x, 198, x, 316, LINE if i else INK, 1 if i else 2)
        fig.text(x, 339, signed(i * step, 2), 14, MUTED if i else INK, "middle")
    for i, budget in enumerate(BUDGETS):
        y = 227 + 60 * i
        lo, hi = deltas[budget]
        color, label = (ORANGE, "T 较低") if hi < 0 else (TEAL, "T 较高")
        if lo <= 0 <= hi:
            color, label = MUTED, "含零"
        x1, x2 = (zero + half * v / bound for v in (lo, hi))
        fig.line(x1, y, x2, y, color, 10)
        for x in (x1, x2):
            fig.line(x, y - 11, x, y + 11, color, 3)
        fig.text(48, y + 7, f"{budget:,}", 22, weight=700)
        fig.text(1002, y + 6, f"{signed(lo)} ～ {signed(hi)}", 18, color, "middle", 700)
        fig.text(1210, y + 6, label, 18, color, "end", 700)


def details(fig, cells):
    fig.text(433, 388, "原 SLO", 17, INK, "middle", 700)
    fig.line(244, 400, 620, 400)
    fig.text(827, 388, "原 SLO + 最大间隔 ≤ 100 ms", 17, INK, "middle", 700)
    fig.line(650, 400, 1004, 400)
    xs = (48, 183, 344, 470, 602, 839, 990, 1210)
    headers = (
        "预算（token）",
        "策略",
        "达标条数",
        "达标率",
        "吞吐（条/秒）",
        "吞吐范围（条/秒）",
        "合帧未知",
        "L2 加载（GiB）",
    )
    for i, (x, label) in enumerate(zip(xs, headers, strict=True)):
        fig.text(x, 428, label, 15, MUTED, "start" if i == 0 else "middle" if i == 1 else "end")
    fig.line(48, 443, 1212, 443)
    fig.rect(38, 540, 1184, 96, "#f4f8fa")
    for i, budget in enumerate(BUDGETS):
        base = 474 + i * 96
        fig.text(48, base + 22, f"{budget:,}", 18, weight=700)
        for j, arm in enumerate("CT"):
            r = cells[budget, arm]
            y = base + 44 * j
            fig.text(xs[1], y, arm, 18, weight=700, anchor="middle")
            values = (
                f"{r['good']} / {r['requests']}",
                f"{r['good'] / r['requests']:.2%}",
                f"{r['goodput']:.3f}",
                f"{r['goodput_100_lo']:.3f} ～ {r['goodput_100_hi']:.3f}",
                str(r["unknown"]),
                f"{r['loaded_gib']:.2f}",
            )
            for x, value in zip(xs[2:], values, strict=True):
                fig.text(x, y, value, 17, INK, "end", 700 if x == xs[5] else 400)


def draw(report: Path):
    cells, (ttft, tpot) = measurements(report)
    deltas = {b: difference(cells[b, "C"], cells[b, "T"]) for b in BUDGETS}
    title = "不同批次预算下，阈值策略 T 与完整加载 C 的达标吞吐差"
    if deltas[2048][1] < 0 < deltas[512][0]:
        title = "加上 100 ms 间隔限制，阈值策略 T 在 2,048 预算下落后，在 512 下领先"
    fig = SVG(
        1260,
        764,
        title,
        f"独立根前缀  ·  每组 {len(SEEDS)} 个种子 × {N} 条请求  ·  每秒到达 {RATE} 条"
        "  ·  C 完整加载  ·  T 只在读盘能把可复用前缀延长至少 5 块时加载",
    )
    intervals(fig, deltas)
    details(fig, cells)
    fig.line(48, 654, 1212, 654)
    notes = (
        f"原 SLO 要求 TTFT ≤ {ttft:,} ms 且 TPOT ≤ {tpot} ms。逐答最大间隔是每条回答中相邻两个 token 到达时间的最大差值。",
        "合帧未知指已通过原 SLO、但因多个 token 合并到达而无法判断最大间隔的回答。下界将其全部计为失败，上界全部计为通过。",
        "差值下界用 T 下界减 C 上界，上界用 T 上界减 C 下界。区间只反映合帧造成的不确定性，未估计抽样误差。",
    )
    for i, note in enumerate(notes):
        fig.text(48, 683 + 29 * i, note, 15, MUTED)
    path = report / "budget_effect.svg"
    path.write_text("\n".join([*fig.lines, "</svg>", ""]), encoding="utf-8", newline="\n")
    return path
