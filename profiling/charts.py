"""Re-render the main figures from pooled CSVs. No interpolation across offered rates."""

import argparse
import csv
from pathlib import Path

from ops.batch import read
from profiling.figures import BLUE, INK, MUTED, ORANGE, PURPLE, SVG, TEAL, nice_scale

NAMES = {
    "A": "原生 APC",
    "B": "仅主存",
    "C": "完整加载",
    "D": "只取 L1",
    "E": "长度阈值",
    "F": "代价表",
    "G": "缺口规则",
}
LOAD_COLORS = {50: "#8499ac", 80: TEAL, 95: ORANGE}


def data(folder):
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    table = {(int(row["load"]), row["arm"]): row for row in rows}
    if len(table) != len(rows):
        raise ValueError("Duplicate pooled rows")
    return table


def overview(folder, table, protocol):
    loads = sorted({k[0] for k in table})
    if not all((level, k) in table for level in loads for k in NAMES):
        raise ValueError("Incomplete set of methods")
    primary = protocol["primary"]["load"]
    if primary not in loads:
        raise ValueError("Missing primary comparison")
    n = int(table[primary, "F"]["n"])
    rate = protocol["rates"][str(primary)]
    svg = SVG(
        1430,
        853,
        "混合问答中，首 token、持续解码和达标吞吐如何变化？",
        f"同一开环到达轨迹 · 每组每档 {n:,} 条请求 · {len(protocol['seeds'])} 个种子 · 主场景 {primary}% 负载（{rate:g} 请求/秒）",
    )
    svg.text(48, 149, "配置", 16, INK, weight=700)
    experiments = [
        ("ttft_ms_p95", "首 token 延迟 P95", "ms", "越低越好", 1),
        ("tpot_ms_p95", "每个后续 token 耗时 P95", "ms", "越低越好", 2),
        ("goodput", "达标吞吐", "请求/秒", "越高越好", 3),
    ]
    for i, (field, label, unit, goal, precision) in enumerate(experiments):
        left = 210 + i * 395
        svg.text(left, 149, label, 18, INK, weight=700)
        svg.text(left + 355, 149, goal + " · " + unit, 13, MUTED, "end")
        peak = max(float(r[field]) for r in table.values())
        maxv, tick = nice_scale(peak, 4)
        width = 265
        for t in range(5):
            x = left + t * width / 4
            svg.line(x, 205, x, 693, "#e2e9ed")
            svg.text(x, 190, f"{t * tick:g}", 13, MUTED, "middle")
        svg.text(left + 357, 190, f"{primary}% 数值", 13, TEAL, "end", 600)
        for j, k in enumerate(NAMES):
            y = 238 + j * 70
            if i == 0:
                if k in ("F", "G"):
                    svg.rect(36, y - 24, 143, 46, "#e8f6f3", 6)
                svg.text(49, y + 6, k, 17, TEAL if k in ("F", "G") else INK, weight=700)
                svg.text(79, y + 6, NAMES[k], 16, INK)
            svg.line(left, y + 34, left + 355, y + 34, "#e6edf1")
            for h, level in enumerate(loads):
                cy = y + 15 * (h - (len(loads) - 1) / 2)
                value = float(table[level, k][field])
                svg.rect(left, cy - 4, width * value / maxv, 8, LOAD_COLORS[level], 2)
            val = float(table[primary, k][field])
            svg.text(left + 355, y + 6, f"{val:,.{precision}f}", 16, INK, "end", 650)
    for j, level in enumerate(loads):
        x = 52 + j * 251
        svg.rect(x, 726, 23, 8, LOAD_COLORS[level], 2)
        svg.text(x + 32, 736, f"{level}% · {protocol['rates'][str(level)]:g} 请求/秒", 15)
    slo = protocol["slo"]
    svg.text(
        1382,
        736,
        f"达标要求   TTFT ≤ {slo['ttft_ms']} ms   且   TPOT ≤ {slo['tpot_ms']} ms",
        15,
        INK,
        "end",
        600,
    )
    svg.line(48, 764, 1382, 764)
    svg.text(
        48,
        798,
        "条形按图例顺序自上而下排列。各列刻度独立，右侧数字对应主场景。P95 合并该组全部计时请求后计算。",
        15,
        MUTED,
    )
    svg.text(
        48,
        826,
        "达标吞吐按成功且同时满足两个目标的请求数除以各轮测量总时长。预热不计时，最后一条请求的等待和输出计入。",
        15,
        MUTED,
    )
    svg.save(folder / "mixed.svg")


def tradeoffs(folder, table, protocol, held):
    measured = held["deployed"]
    load = protocol["primary"]["load"]
    trial = {a: table[load, a] for a in measured}
    peak = max(float(r[k]) for r in trial.values() for k in ("loaded_gib", "written_gib"))
    maxv, tick = nice_scale(peak, 4)
    svg = SVG(
        1420,
        730,
        "节省了多少读盘量，做决定和选错各花了多少？",
        f"左侧与中间为 {load}% 负载，每组 {trial['F']['n']} 条请求。右侧为独立缺口测试，每组 {measured['F']['n']} 个文档。",
    )
    svg.text(48, 149, "策略", 17, INK, weight=700)
    svg.text(207, 149, "L2 适配器记账量（GiB）", 17, INK, weight=700)
    svg.rect(221, 175, 22, 8, BLUE, 2)
    svg.text(250, 184, "读", 14)
    svg.rect(294, 175, 22, 8, PURPLE, 2)
    svg.text(323, 184, "新增写入", 14)
    svg.text(721, 149, "附加决策开销（µs）", 17, INK, weight=700)
    svg.text(822, 188, "P50", 14, MUTED, "end")
    svg.text(944, 188, "P99", 14, MUTED, "end")
    svg.text(1063, 149, "误判代价（ms / 请求）", 17, INK, weight=700)
    svg.text(1063, 188, "在成对重放中选择较慢动作的平均损失", 14, MUTED)
    svg.line(681, 132, 681, 585)
    svg.line(1011, 132, 1011, 585)
    peak_regret = max(r["mean_regret_ms"] for r in measured.values())
    for j, a in enumerate(sorted(trial)):
        y = 236 + j * 71
        svg.text(48, y + 6, a, 17, TEAL if a in ("F", "G") else INK, weight=700)
        svg.text(77, y + 6, NAMES[a], 16)
        row = trial[a]
        for i, (k, c) in enumerate([("loaded_gib", BLUE), ("written_gib", PURPLE)]):
            val = float(row[k])
            svg.rect(207, y - 17 + i * 23, 323, 11, "#eaf0f3", 2)
            svg.rect(207, y - 17 + i * 23, 323 * val / maxv, 11, c, 2)
            svg.text(626, y - 5 + i * 23, f"{val:,.2f}", 15, c, "end", 600)
        for i, k in enumerate(("extra_us_p50", "extra_us_p99")):
            svg.text(822 + i * 122, y + 6, f"{float(row[k]):.2f}", 16, INK, "end", 600)
        value = measured[a]["mean_regret_ms"]
        svg.rect(1063, y - 6, 190, 12, "#eaf0f3", 2)
        svg.rect(1063, y - 6, 190 * value / max(peak_regret, 1e-6), 12, TEAL, 2)
        svg.text(1372, y + 6, f"{value:.2f}", 16, INK, "end", 600)
    for i in range(5):
        x = 207 + i * 323 / 4
        svg.text(x, 580, f"{i * tick:g}", 13, MUTED, "middle")
    svg.line(48, 603, 1372, 603)
    svg.text(
        48,
        637,
        "计量边界    读取按成功对象计量，新增写入只计新键。重复键的写入提交和设备读写增量另列在表中，含末尾异步写回。",
        15,
        MUTED,
    )
    svg.text(
        48,
        666,
        "决策开销    每次规划从原生候选返回到选出计划的增量，包括第二次候选生成。原生计时、追踪写入和 RPC 等待分开分析。",
        15,
        MUTED,
    )
    svg.text(
        48,
        695,
        "误判代价    对每条受控样本计算所选强制动作比配对最小耗时多等多久，然后对所有样本取平均。并发请求缺少相同初态的反事实。",
        15,
        MUTED,
    )
    svg.save(folder / "tradeoffs.svg")


def populations(folder, table, protocol):
    """Show the joint deadline result next to latency, partitioning the same cohort twice."""
    load = protocol["primary"]["load"]
    with (folder / "slo_breakdown.csv").open(encoding="utf-8") as f:
        rows = {
            (r["axis"], r["subset"]): r
            for r in csv.DictReader(f)
            if int(r["load"]) == load and r["reference"] == "C"
        }
    sections = (
        (
            "kind",
            "按轨迹预先指定的文档类型",
            (("hot", "热点"), ("tail", "长尾"), ("new", "新文档")),
        ),
        (
            "observed_offer",
            "按回放时是否遇到读盘候选分组",
            (("both", "两边都有"), ("one", "仅一边有"), ("neither", "两边都没有")),
        ),
    )
    n = int(table[load, "C"]["n"])
    for axis, _, labels in sections:
        parts = [rows[axis, k] for k, _ in labels]
        if sum(int(r["n"]) for r in parts) != n or any(
            sum(int(r["both_pass"]) + int(r[field]) for r in parts) != int(table[load, arm]["good"])
            for field, arm in (("reference_only", "C"), ("F_only", "F"))
        ):
            raise ValueError("Population chart cannot reproduce pooled pass counts")
    svg = SVG(
        1370,
        809,
        "哪些请求错过了首 token 或解码目标？",
        f"{load}% 到达率 · 相同的 {n:,} 条问答，从两种角度各分一次组 · 每格上行是 C，下行是 F",
    )
    for x, name, color in ((986, "C  完整加载", BLUE), (1163, "F  代价表", TEAL)):
        svg.rect(x, 73, 18, 9, color, 2)
        svg.text(x + 25, 84, name, 15, color, weight=700)
    svg.text(48, 148, "请求分组", 17, weight=700)
    svg.text(235, 148, "样本数", 16, MUTED, "end")
    for x, title in [(279, "首 token P95（ms）"), (586, "TPOT P95（ms）"), (885, "同时达标的比例")]:
        svg.text(x, 148, title, 17, weight=700)
    svg.text(1318, 148, "达标数 F − C", 16, INK, "end", 650)
    max_ttft, _ = nice_scale(
        max(float(r[k + "_ttft_p95"]) for r in rows.values() for k in ("ref", "F"))
    )
    max_tpot, _ = nice_scale(
        max(float(r[k + "_tpot_p95"]) for r in rows.values() for k in ("ref", "F"))
    )
    for j, (axis, title, labels) in enumerate(sections):
        y0 = 171 + j * 261
        svg.rect(39, y0, 1290, 35, "#edf3f5", 4)
        svg.text(48, y0 + 23, title, 15, INK, weight=650)
        for i, (k, name) in enumerate(labels):
            r = rows[axis, k]
            y = y0 + 69 + i * 69
            num = int(r["n"])
            svg.text(48, y + 5, name, 16, INK, weight=600)
            svg.text(235, y + 5, f"{num:,}", 16, INK, "end")
            for h, (side, only, color) in enumerate(
                (("ref", "reference_only", BLUE), ("F", "F_only", TEAL))
            ):
                rate = (int(r["both_pass"]) + int(r[only])) / num
                for x, val, maximum, fmt in [
                    (279, float(r[side + "_ttft_p95"]), max_ttft, ",.1f"),
                    (586, float(r[side + "_tpot_p95"]), max_tpot, ".2f"),
                    (885, rate, 1, ".1%"),
                ]:
                    v = y - 15 + 21 * h
                    svg.rect(x, v, 170, 10, "#edf2f4", 2)
                    svg.rect(x, v, 170 * val / maximum, 10, color, 2)
                    svg.text(x + 242, v + 10, format(val, fmt), 15, color, "end", 600)
            change = int(r["net_pass_F"])
            svg.text(
                1318, y + 5, format(change, "+,d"), 18, ORANGE if change < 0 else TEAL, "end", 700
            )
            svg.line(48, y + 33, 1320, y + 33)
    svg.text(
        48,
        728,
        f"每列从零开始。首 token 量程 {max_ttft:,.0f} ms，TPOT 量程 {max_tpot:.0f} ms。达标要求同一请求 TTFT ≤ {protocol['slo']['ttft_ms']} ms 且 TPOT ≤ {protocol['slo']['tpot_ms']} ms。",
        15,
        MUTED,
    )
    svg.text(
        48,
        766,
        "下半部分按两次部署中首次规划的实际候选分组。缓存历史和排队会随策略改变，分组只能描述差异，不能单独识别因果。",
        15,
        MUTED,
    )
    svg.save(folder / "populations.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("holdout", type=Path)
    ap.add_argument("--protocol", type=Path, default=Path("configs/protocol.json"))
    a = ap.parse_args()
    stats, protocol = data(a.study), read(a.protocol)
    overview(a.study, stats, protocol)
    tradeoffs(a.study, stats, protocol, read(a.holdout / "holdout.json"))
    populations(a.study, stats, protocol)
