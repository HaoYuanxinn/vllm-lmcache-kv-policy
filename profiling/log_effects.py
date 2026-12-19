"""Account for changes between paired logging placements. Keep the two studies separate."""

from collections import defaultdict

from ops.batch import read
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.log_study import CHECK, GRID, SEEDS
from profiling.refinement_figures import records, save
from profiling.stats import write_csv

MODES = {"disk": "均在盘上", "api": "仅移 API 日志", "client": "仅移客户端记录", "both": "两份都移"}


def outcomes(rows):
    pairs = {}
    for r in rows:
        key = (r["seed"], r["id"])
        if key in pairs or int(r["events"]) <= 0:
            raise ValueError("Duplicate or empty reply in logging placement")
        observed = bool(r["sse_ms"])
        if observed != (int(r["events"]) > 1):
            raise ValueError("SSE gap and event count disagree")
        bad = float(r["sse_ms"]) > 100 if observed else None
        pairs[key] = (r["key"], int(r["n"]), bad)
    return pairs


def transitions(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Unpaired log locations")
    changed = stayed = saved = unknown = 0
    for k, ref in before.items():
        alt = after[k]
        if ref[:2] != alt[:2]:
            raise ValueError("Different paired output length or request")
        a, b = ref[2], alt[2]
        if a is None or b is None:
            unknown += 1
        elif a and b:
            stayed += 1
        elif a:
            saved += 1
        elif b:
            changed += 1
    return dict(
        n=len(before),
        cleared=saved,
        new_over=changed,
        over_both=stayed,
        missing_pair=unknown,
        neither=len(before) - unknown - saved - changed - stayed,
    )


def study(job, stage):
    by = defaultdict(list)
    for r in records(job / "report", "answers.csv"):
        for seed in (r["seed"], "all"):
            by[r["arm"], r["mode"], seed].append(r)
    cases = {k: outcomes(v) for k, v in by.items()}
    for effect in records(job / "report", "effects.csv"):
        arm, s, x, y = (effect[k] for k in ("arm", "seed", "reference", "mode"))
        base, alt = cases[arm, x, s], cases[arm, y, s]
        result = transitions(base, alt)
        bad = sum(b is True for _, _, b in base.values())
        now = sum(b is True for _, _, b in alt.values())
        missing = sum(b is None for _, _, b in alt.values())
        if (bad, now, missing, result["n"]) != tuple(
            int(effect[k]) for k in ("before", "after", "missing", "n")
        ) or (now + missing < bad) != (effect["fewer"] == "True"):
            raise ValueError("Placement decision differs from paired outcomes")
        yield dict(
            study=stage,
            arm=arm,
            seed=s,
            reference=x,
            mode=y,
            **result,
            observed_before=bad,
            observed_after=now,
            conservative_change=now + missing - bad,
        )


def evidence(steps, out):
    rows = records(out, "quiet-windows.csv")
    by = {
        (r["study"], r["arm"], r["mode"], r["window"]): r
        for r in rows
        if r["study"] in (GRID, CHECK)
    }
    sides = []
    for stage, arm in [(GRID, "C"), (CHECK, "C"), (CHECK, "T")]:
        gate = read(steps[stage] / "report" / "decision.json")["placement"][arm]
        modes = list(MODES) if stage == GRID else ["disk", "both"]
        cells = {}
        for mode in modes:
            data = by[stage, arm, mode, "all"]
            seeds = [by[stage, arm, mode, str(k)] for k in SEEDS[stage]]
            if any(int(data[k]) != sum(int(r[k]) for r in seeds) for k in ("n", "over", "missing")):
                raise ValueError("Inconsistent answer totals")
            cells[mode] = dict(
                n=int(data["n"]),
                over=int(data["over"]),
                missing=int(data["missing"]),
                excess_ms=float(data["excess_ms"]),
                union_ms=float(data["union_ms"]),
                counts=[int(r["over"]) for r in seeds],
                absent=[int(r["missing"]) for r in seeds],
            )
        disk, both = cells["disk"], cells["both"]
        fewer = sum(
            a > b + c
            for a, b, c in zip(disk["counts"], both["counts"], both["absent"], strict=True)
        )
        if (
            gate["better_seeds"] != fewer
            or gate["n"] != both["n"]
            or gate["before"] != disk["over"]
            or gate["after"] != both["over"]
            or gate["missing"] != both["missing"]
        ):
            raise ValueError("Different log intervention gate")
        sides.append((stage, arm, gate, cells))
    return sides


def draw(steps, out):
    sides = evidence(steps, out)
    (size,) = {r["n"] for *_, cells in sides for r in cells.values()}
    high = max(1, max(r["over"] for *_, cells in sides for r in cells.values()))
    chart = SVG(
        1300,
        804,
        "只移动两份日志，长停顿会跟着变吗？",
        f"每行 {size:,} 条回答，统计至少一次相邻含 token 事件间隔 > 100 ms 的回答。KV 数据和 MP 日志始终留在原云盘。",
    )
    for x, s in [
        (48, "日志临时写入位置"),
        (402, "出现过长间隔的回答数"),
        (709, "逐个种子的回答数"),
        (875, "无可测间隔"),
        (1047, "逐条相加 / ms"),
        (1206, "时间并集 / ms"),
    ]:
        chart.text(x, 145, s, 15, MUTED, "start" if x == 48 else "middle")
    y = 166
    for stage, arm, gate, cells in sides:
        chart.rect(45, y, 1214, 42, "#f0f5f8", 6)
        name = (
            ("筛查" if stage == GRID else "新种子复查")
            + "   ·   "
            + {"C": "完整加载 C", "T": "简单限长 T"}[arm]
        )
        chart.text(58, y + 28, name, 17, INK, weight=650)
        chart.text(768, y + 27, f"两份都移后，{gate['better_seeds']} / 4 轮减少", 15, INK, "end")
        chart.text(
            1240,
            y + 27,
            "综合条件" + ("通过" if gate["passed"] else "未通过"),
            16,
            TEAL if gate["passed"] else ORANGE,
            "end",
            650,
        )
        y += 48
        for mode, cell in cells.items():
            mid = y + 19
            chart.text(57, mid + 5, MODES[mode], 15)
            width = cell["over"] * 308 / high
            color = {"disk": BLUE, "both": TEAL}.get(mode, "#7394aa")
            if width:
                chart.rect(224, mid - 8, width, 16, color, 3)
            chart.text(234 + width, mid + 5, cell["over"], 16, color, weight=650)
            for j, value in enumerate(cell["counts"]):
                chart.text(631 + j * 53, mid + 5, value, 15, INK, "middle")
            chart.text(875, mid + 5, cell["missing"], 15, MUTED, "middle")
            for x, key in [(1103, "excess_ms"), (1253, "union_ms")]:
                chart.text(x, mid + 5, f"{cell[key]:,.1f}", 16, INK, "end")
            y += 42
        y += 15
    chart.line(48, 707, 1258, 707)
    chart.text(
        48,
        737,
        "两列时长只计每个间隔超过 100 ms 的部分。先逐回答相加，再把同一时刻重叠的部分只算一次。不同部署分开计时。",
        15,
        INK,
    )
    chart.text(
        48,
        769,
        "综合条件还检查长停顿回答至少减半、四轮中至少三轮减少及服务指标。单帧回答只在判定时计入移动日志一方的最差情况。",
        14,
        MUTED,
    )
    save(chart, out / "log-placement.svg")


def render(steps, out):
    data = []
    for stage in (GRID, CHECK):
        if stage in steps:
            data.extend(study(steps[stage], stage))
    if data:
        write_csv(out / "log-changes.csv", data)
    if {GRID, CHECK}.issubset(steps):
        draw(steps, out)
