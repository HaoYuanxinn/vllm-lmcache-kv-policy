"""Pair service outcomes with repeated measurements. No reconstructed GPU timings."""

from collections import Counter
from math import ceil, isfinite, log10

from ops.batch import read
from profiling import admission_plan as active
from profiling.confirm_report import LIMITS
from profiling.figures import BLUE, INK, LINE, MUTED, ORANGE, SVG, TEAL
from profiling.public_plan import API, CHAT, TESTS
from profiling.refinement_figures import records, save


def pilot(out):
    table = records(out, "public-at-send.csv")
    pilots = [r for r in table if r["study"] == "public-pilot"]
    (slots,) = {int(r["slots"]) for r in pilots}
    groups = {
        t: [
            (int(r["pending"]) + int(r["streaming"]), float(r["ttft_ms"]))
            for r in pilots
            if r["trace"] == t
        ]
        for t in "AB"
    }
    if not all(groups.values()) or len(pilots) != sum(map(len, groups.values())):
        raise ValueError("Expected two pilot traces")
    if any((float(r["ttft_ms"]) > 1150) != (r["first_late"] == "True") for r in pilots):
        raise ValueError("Unexpected TTFT limit")
    chart = SVG(
        1220,
        687,
        "发出一条请求前，客户端还有几条没结束？",
        "百炼试跑 · 完整加载 C · 横轴为实际发送前的其他未完成数，纵轴为首响应时间（毫秒，对数刻度）。点沿横轴轻微错开。",
    )
    top, bottom = 196, 462
    peak = max(max(x for x, y in groups[t]) for t in groups)
    cols = max(slots + 2, ceil(peak / 4) * 4)
    ys = [v for g in groups.values() for _, v in g]
    low = log10(min(32, min(ys) * 0.8))
    high = log10(max(32000, max(ys) * 1.25))

    def height(y):
        return bottom - (log10(y) - low) / (high - low) * (bottom - top)

    for i, t in enumerate(groups):
        values = groups[t]
        left = 105 + i * 568
        step = 486 / (cols + 1)

        def x(n, left=left, step=step):
            return left + (n + 0.5) * step

        caption = {"A": "A   对话", "B": "B   API"}[t]
        chart.text(left - 51, 151, caption, 21, weight=700)
        chart.text(left + 486, 150, f"{len(values)} 条", 16, MUTED, "end")
        chart.rect(x(slots - 0.5), top, left + 486 - x(slots - 0.5), bottom - top, "#f2f6fa")
        chart.text(x(slots), top - 10, f"已有 ≥ {slots} 条未完成", 13, BLUE)
        chart.line(x(slots - 0.5), top, x(slots - 0.5), bottom, BLUE, 1.3)
        for mark in (50, 200, 1150, 5000, 20000):
            y = height(mark)
            c = ORANGE if mark == 1150 else MUTED
            chart.line(left, y, left + 486, y, ORANGE if c == ORANGE else LINE, 1.1)
            chart.text(left - 8, y + 5, f"{mark:,}", 14, c, "end")
        chart.line(left, bottom, left + 486, bottom)
        for n in range(0, cols + 1, 4):
            chart.text(x(n), bottom + 22, n, 14, INK, "middle")
        counts = Counter(n for n, y in values)
        ranks = Counter()
        for n, y in values:
            shift = ((ranks[n] + 0.5) / counts[n] - 0.5) * 0.68
            ranks[n] += 1
            px = x(n + shift)
            chart.dot(px, height(y), ORANGE if y > 1150 else TEAL, 3.8)
        for j, large in enumerate((False, True)):
            part = [v for n, v in values if (n >= slots) == large]
            misses = sum(v > 1150 for v in part)
            caption = f"至少 {slots} 条" if large else f"不足 {slots} 条"
            a = left - 50 + j * 280
            chart.rect(a, 512, 253, 75, "#f5f8f8", 8)
            chart.text(a + 13, 536, caption + "未完成", 14, MUTED)
            chart.text(a + 13, 570, f"{misses} / {len(part)} 条首响应超限", 17, INK, weight=650)
    chart.line(48, 608, 1178, 608)
    chart.text(
        48, 641, "橙点超过 1,150 ms 服务目标。两组都保留了全部回答，超限不意味着连接失败。", 16, INK
    )
    chart.text(
        48,
        667,
        "未结束数包含等首响和已开始输出的请求。它与引擎正在运行的序列数口径不同，图中关联无法单独证明因果。",
        14,
        MUTED,
    )
    save(chart, out / "public-pilot.svg")


METRIC_NAMES = {
    "loaded_gib": "L2 完成读量",
    "ttft_ms_p95": "首响应 P95",
    "tpot_ms_p95": "TPOT P95",
    "goodput": "达标吞吐",
}
SCOPES = {
    "public": (CHAT, API, "C", "T", "完整加载 vs. 简单限长", "策略 T 相对 C"),
    "repeat": ("repeat-chat", "repeat-api", "C", "T", "同窗复测", "复测 T 相对复测 C"),
    "active": (
        active.CHAT,
        active.API,
        "C8",
        "C16",
        "准入上限",
        "同为完整加载，允许 16 条相对 8 条",
    ),
}


def observation(row, rule, gate):
    """The decision uses pooled data. Whole-window redraws describe sensitivity only."""
    k = row["metric"]
    n = int(row["defined"])
    estimate = gate["ratios"][k]
    limit = LIMITS[k]
    maximum = limit.startswith("max")
    if (
        int(row["draws"]) != 256
        or not 0 <= n <= 256
        or (float(row["ratio"]) if row["ratio"] else None) != estimate
        or gate["checks"][k]
        != (
            estimate is not None
            and (estimate <= rule[limit] if maximum else estimate >= rule[limit])
        )
    ):
        raise ValueError("Wrong threshold or resampling coverage")
    lo, hi = (float(row[k]) if row[k] else None for k in ("low", "high"))
    if estimate is None:
        if n or lo is not None or hi is not None:
            raise ValueError("Invalid missing baseline")
    elif not (
        n
        and lo is not None
        and hi is not None
        and 0 <= lo <= hi
        and isfinite(hi)
        and isfinite(estimate)
        and estimate >= 0
    ):
        raise ValueError("Unusable redraws")
    return dict(
        estimate=estimate,
        lo=lo,
        hi=hi,
        defined=n,
        passed=gate["checks"][k],
        gate=rule[limit],
        sign="≤" if maximum else "≥",
    )


def panel(name, job, margins, base, candidate):
    report = job / "report"
    context = read(job / "raw" / job.name / "manifest.json")["context"]
    decision = read(report / "decision.json")
    timed = name in (active.CHAT, active.API)
    gate = decision["comparisons"][f"{candidate}/{base}"] if timed else decision[candidate]
    source = context["admission_guard" if timed else "guard"]
    stats = {}
    for r in records(report, "sensitivity.csv"):
        if r["arm"] == candidate and r["reference"] == base:
            if r["metric"] in stats:
                raise ValueError("Duplicate sensitivity estimate")
            stats[r["metric"]] = observation(r, source, gate)
    bounds = {}
    for r in margins:
        if (r["study"], r["metric"], r["reference"], r["arm"]) != (name, "token", base, candidate):
            continue
        window = r["window"]
        lo, hi = float(r["low"]), float(r["high"])
        status = "ahead" if lo > 0 else "cannot_lead" if hi <= 0 else "unresolved"
        if (
            window in bounds
            or not isfinite(lo)
            or not isfinite(hi)
            or lo > hi
            or gate["margins"][window] != lo
            or r["result"] != status
        ):
            raise ValueError("Different continuous delivery bound")
        bounds[window] = (lo, hi, status)
    if (
        not gate["primary"]
        or set(stats) != set(METRIC_NAMES)
        or set(bounds) != set(active.TESTS if timed else TESTS)
        or gate["stream_pass"] != all(lo > 0 for lo, _, _ in bounds.values())
        or gate["passed"] != all(gate["checks"].values())
    ):
        raise ValueError("Wrong primary comparison")
    return dict(stats=stats, bounds=bounds, passed=gate["passed"], joint=gate["joint_pass"])


def percentage(x):
    return f"{(x - 1) * 100:+.2f}%" if x is not None else "未定义"


def summary(scope, data, out):
    """Two separate traces on common per-metric scales, followed by the four strict gates."""
    _, _, base, candidate, title, comparison = SCOPES[scope]
    chart = SVG(
        1280,
        798,
        title + "   ·   哪些指标过了线？",
        comparison
        + "。点是四窗合并后的变化，横线是 256 种整窗配对重抽结果的 2.5% 至 97.5% 分位范围。",
    )
    chart.text(48, 144, "01   四窗合并", 19, weight=700)
    chart.text(220, 144, "门槛", 15, MUTED, "end")
    chart.text(478, 144, "灰线为不变，蓝线为门槛。每行使用独立刻度。", 14, MUTED, "middle")
    chart.text(813, 144, "变化", 15, MUTED, "end")
    chart.text(1035, 144, "重抽范围", 15, MUTED, "middle")
    chart.text(1226, 144, "可算", 15, MUTED, "end")
    top = 167
    for i, k in enumerate(METRIC_NAMES):
        y = top + 79 * i
        rows = [d["stats"][k] for d in data.values()]
        (limit,) = {r["gate"] for r in rows}
        (sign,) = {r["sign"] for r in rows}
        eligible = [r[f] for r in rows for f in ("lo", "hi", "estimate") if r[f] is not None]
        low, high = min([1, limit, *eligible]), max([1, limit, *eligible])

        def px(v, lo=low, hi=high):
            return 300 + 381 * (v - lo) / (hi - lo)

        chart.line(48, y - 5, 1230, y - 5)
        chart.text(48, y + 36, METRIC_NAMES[k], 16, INK, weight=600)
        chart.text(224, y + 36, sign + f"{(limit - 1) * 100:+.0f}%", 16, BLUE, "end", 600)
        chart.line(px(1), y + 3, px(1), y + 66, "#94a7af", 1.5)
        chart.line(px(limit), y + 3, px(limit), y + 66, BLUE, 2)
        for j, (t, r) in enumerate(zip(data, rows, strict=True)):
            center = y + 19 + 30 * j
            color = TEAL if r["passed"] else ORANGE
            chart.text(268, center + 5, t, 16, INK, "middle", 650)
            estimate = r["estimate"]
            if estimate is not None:
                chart.line(px(r["lo"]), center, px(r["hi"]), center, color, 3.4)
                chart.dot(px(estimate), center, color, 6.6)
            chart.text(813, center + 5, percentage(estimate), 16, color, "end", 680)
            span = f"{percentage(r['lo'])}  至  {percentage(r['hi'])}" if r["defined"] else "—"
            chart.text(1035, center + 5, span, 15, INK, "middle")
            chart.text(1226, center + 5, r["defined"], 14, MUTED, "end")
    chart.line(48, 480, 1230, 480)
    chart.text(48, 517, "02   四窗逐一检验", 19, weight=700)
    chart.text(
        261,
        517,
        f"连续交付的达标吞吐差（{candidate} − {base}，每千秒的请求数）。四个下界均大于零才通过。",
        15,
        MUTED,
    )
    words = {
        "ahead": ("领先", TEAL, "#e8f5ef"),
        "cannot_lead": ("无法领先", ORANGE, "#fff2eb"),
        "unresolved": ("无法判定", MUTED, "#eff3f7"),
    }
    for i, (trace, d) in enumerate(data.items()):
        y = 539 + i * 79
        chart.text(49, y + 25, {"A": "A   对话", "B": "B   API"}[trace], 19, INK, weight=700)
        chart.text(
            49,
            y + 50,
            "服务项" + ("通过" if d["passed"] else "未通过"),
            14,
            TEAL if d["passed"] else ORANGE,
        )
        for j, (w, (lo, hi, status)) in enumerate(sorted(d["bounds"].items())):
            x = 204 + 258 * j
            desc, color, bg = words[status]
            chart.rect(x, y, 244, 65, bg, 7)
            chart.text(x + 14, y + 23, w, 14, MUTED)
            chart.text(x + 228, y + 23, desc, 15, color, "end", 650)
            label = f"{lo * 1000:+.3f}" if lo == hi else f"{lo * 1000:+.3f}  至  {hi * 1000:+.3f}"
            chart.text(x + 122, y + 49, label, 16, INK, "middle", 600)
    chart.line(48, 705, 1230, 705)
    chart.text(
        48,
        737,
        "服务项还要求双方请求错误为零。重抽仅描述这四个窗口的敏感性，不构成独立重复，也不代替门槛。",
        15,
        INK,
    )
    detail = (
        "准入还要求无抢占，上限为 16 时实际用过 8 个以上的位置。"
        if scope == "active"
        else "下界取候选最差与基线最好，上界相反。"
    )
    chart.text(
        48,
        769,
        "连续交付在原服务目标上增加最长相邻 token 间隔 ≤ 100 ms。合帧使部分间隔未知。" + detail,
        14,
        MUTED,
    )
    save(chart, out / (scope + "-gates.svg"))


def overlap(row):
    same_good, same_bad, reverse = (int(row[k]) for k in ("both_gain", "both_loss", "reversed"))
    one, two = int(row["first_flips"]), int(row["second_flips"])
    both = same_good + same_bad + reverse
    ever = int(row["ever_changed"])
    if (
        min(same_good, same_bad, reverse) < 0
        or both > min(one, two)
        or one + two - both != ever
        or not 0 <= ever <= int(row["n"])
    ):
        raise ValueError("Invalid overlap of the two paired comparisons")
    return same_good, same_bad, reverse, ever - both


def repeat_figure(out):
    """Rerun variability stays visible alongside the within-round contrast."""
    pairs = [
        ("C1", "T1", "第一轮", "first_flips"),
        ("C2", "T2", "复测", "second_flips"),
        ("C1", "C2", "重跑 C", "c_flips"),
        ("T1", "T2", "重跑 T", "t_flips"),
    ]
    values = {}
    cases = {r["trace"]: r for r in records(out, "repeat-overlap.csv") if r["window"] == "all"}
    counts = {t: overlap(cases[t]) for t in "AB"}
    rows = records(out, "repeat-comparisons.csv")
    for t in "AB":
        for x, y, _, key in pairs:
            (r,) = [
                r
                for r in rows
                if (r["trace"], r["window"], r["before"], r["after"]) == (t, "all", x, y)
            ]
            gain, loss = int(r["gained"]), int(r["lost"])
            if (
                min(gain, loss) < 0
                or gain + loss != int(cases[t][key])
                or gain - loss != int(cases[t][(x + y).lower()])
                or r["n"] != cases[t]["n"]
                or int(r["flips"]) != gain + loss
            ):
                raise ValueError("Inconsistent paired gain and loss")
            values[t, x, y] = (gain, loss)
    largest = max(1, max(max(r) for r in values.values()))
    chart = SVG(
        1280,
        754,
        "同一条请求，换策略和重跑各会改变多少次达标结果？",
        "四个窗口按源行配对。1 为首轮，2 为复测。上两行在同一轮内换策略，下两行固定策略跨轮比较。",
    )
    for i, t in enumerate("AB"):
        start = 49 + i * 611
        center = start + 322
        chart.text(start, 151, {"A": "A   对话", "B": "B   API"}[t], 21, INK, weight=700)
        chart.text(start + 544, 151, f"共 {int(cases[t]['n']):,} 条输入", 16, MUTED, "end")
        chart.text(start, 190, "比较方向", 14, MUTED)
        chart.text(center - 14, 190, "失去达标", 14, ORANGE, "end")
        chart.text(center + 14, 190, "新增达标", 14, TEAL)
        chart.text(start + 544, 190, "净变化", 14, MUTED, "end")
        chart.rect(start - 4, 207, 568, 120, "#f3f7fb", 7)
        chart.line(center, 205, center, 457, "#b1bfc9", 1)
        for j, (x, y, desc, _) in enumerate(pairs):
            mid = 237 + j * 62
            gain, loss = values[t, x, y]
            chart.text(start + 9, mid + 6, desc, 15, INK, weight=600)
            chart.text(start + 89, mid + 6, f"{x} → {y}", 14, MUTED)
            left, right = 118 * loss / largest, 118 * gain / largest
            if loss:
                chart.rect(center - left, mid - 8, left, 16, ORANGE, 2)
            if gain:
                chart.rect(center, mid - 8, right, 16, TEAL, 2)
            chart.text(center - left - 7, mid + 6, loss, 15, ORANGE, "end", 650)
            chart.text(center + right + 7, mid + 6, gain, 15, TEAL, "start", 650)
            chart.text(start + 544, mid + 6, f"{gain - loss:+d}", 17, INK, "end", 680)
    chart.line(48, 470, 1232, 470)
    chart.text(48, 509, "两轮里，究竟有多少次变化落在同一条输入上？", 19, weight=700)
    desc = ["至少一轮变动", "两轮均获益", "两轮均失去", "两轮方向相反", "只在一轮变动"]
    for j, label in enumerate(desc):
        x = 250 + j * 216
        chart.text(x, 550, label, 15, MUTED, "middle")
        for i, t in enumerate("AB"):
            n = (int(cases[t]["ever_changed"]), *counts[t])[j]
            chart.text(x, 589 + i * 39, n, 21, INK if j else BLUE, "middle", 650)
    chart.text(49, 589, "A   对话", 16, INK, weight=650)
    chart.text(49, 628, "B   API", 16, INK, weight=650)
    chart.line(48, 652, 1232, 652)
    chart.text(
        48,
        690,
        "下表只对照 T 与 C。右边四列互斥，合计等于至少一轮变动的请求数。以首响应和 TPOT 同时达标为准。",
        15,
        INK,
    )
    chart.text(
        48,
        721,
        "条数没有除以运行时长。复测调换了两组的先后次序，运行时刻也不同，无法将波动单独归因于顺序。",
        15,
        MUTED,
    )
    save(chart, out / "repeat-pairs.svg")


def render(steps, out):
    for scope, (chat, api, base, candidate, _, _) in SCOPES.items():
        if {chat, api}.issubset(steps):
            margins = records(out, "strict-margins.csv")
            data = {
                t: panel(name, steps[name], margins, base, candidate)
                for t, name in (("A", chat), ("B", api))
            }
            summary(scope, data, out)
            if scope == "repeat":
                repeat_figure(out)
