"""Portable vector views of matched decisions. Data come only from audited trial tables."""

import csv
from math import isfinite

from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL


def records(folder, name):
    with (folder / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(svg, path):
    path.write_text("\n".join([*svg.lines, "</svg>", ""]), encoding="utf8", newline="\n")


def field(q, *, count):
    result = {}
    for r in q:
        if r["portion"] != "short":
            continue
        searched, m, full, disk = map(int, r["state"].split("/"))
        extra = full - m
        k = m, extra, disk
        gain = float(r["median_gain_ms"])
        if (
            searched != full
            or k in result
            or int(r["n"]) != count
            or not isfinite(gain)
            or int(r["extra"]) != extra
            or r["U"] not in ("full", "memory")
        ):
            raise ValueError("Unexpected calibration grid")
        result[k] = gain, r["U"]
    if set(result) != {(m, e, d) for m in (0, 1, 4) for e in range(1, 5) for d in range(1, e + 1)}:
        raise ValueError("Missing states in calibration plot")
    return result


def calibration(fit, check, out):
    training = field(records(fit, "layouts.csv"), count=16)
    test = field(records(check, "layouts.csv"), count=8)
    svg = SVG(
        1280,
        704,
        "多读几块盘，能让首个 token 更早吗？",
        "每格为同文档 TTFT 之差的中位数（C 完整读取 − D 只取主存，ms）。上行是校准，粗体是独立留出。每步预算 512 个 token。",
    )
    for i, m in enumerate((0, 1, 4)):
        x = 47 + i * 408
        svg.text(x, 150, f"主存已保留 {m} 块", 19, INK, weight=700)
        svg.text(x + 350, 150, f"{m * 256} token", 14, MUTED, anchor="end")
        svg.text(x, 194, "多用", 14, MUTED)
        for disk in range(1, 5):
            sx = x + 50 + (disk - 1) * 78
            svg.text(sx + 37, 194, f"读 {disk} 块", 14, MUTED, anchor="middle")
        for e in range(1, 5):
            y = 212 + (e - 1) * 85
            svg.text(x, y + 45, f"{e} 块", 15, INK, weight=600)
            for disk in range(1, 5):
                sx = x + 50 + (disk - 1) * 78
                if disk > e:
                    svg.rect(sx, y, 74, 79, "#f5f7fa", 5)
                    continue
                before, selection = training[m, e, disk]
                after, locked = test[m, e, disk]
                if selection != locked:
                    raise ValueError("Policy changed between calibration and holdout")
                color, bg = (
                    (ORANGE, "#fff1e5")
                    if after > 0
                    else (BLUE, "#edf3fe")
                    if after < 0
                    else (INK, "#f4f6f7")
                )
                svg.rect(sx, y, 74, 79, bg, 5)
                svg.text(sx + 37, y + 27, f"{before:+.1f}", 14, MUTED, anchor="middle")
                svg.text(sx + 37, y + 55, f"{after:+.1f}", 18, color, anchor="middle", weight=700)
                if selection == "memory":
                    svg.line(sx + 7, y + 73, sx + 67, y + 73, TEAL, 4)
    svg.line(46, 574, 1234, 574)
    for x, c, label in ((53, BLUE, "负数 · C 更早"), (288, ORANGE, "正数 · D 更早")):
        svg.dot(x, 609, c, 7)
        svg.text(x + 19, 615, label, 16, INK, weight=600)
    svg.line(527, 610, 559, 610, TEAL, 4)
    svg.text(573, 615, "U 选择只取主存", 16, INK, weight=600)
    svg.text(1230, 615, "每格 16 对校准，另有 8 对留出", 15, MUTED, anchor="end")
    svg.text(
        48,
        659,
        "行数表示完整读取能额外复用的块数，列数表示其中要从磁盘读取的块数。只展示连续缺口。每块 256 个 token，14 MiB。",
        16,
        MUTED,
    )
    save(svg, out / "calibration.svg")


def schedule(grid, out):
    """Plots the entire 1- and 2-block grid, not just large differences."""
    rows = records(grid, "cells.csv")
    cells = {
        (int(r["budget"]), int(r["blocks"]), int(r["suffix"])): r
        for r in rows
        if int(r["blocks"]) <= 2
    }
    suffixes = [u * 256 + t for u in range(6) for t in (1, 32, 255)]
    if set(cells) != {(b, n, s) for b in (512, 768) for n in (1, 2) for s in suffixes}:
        raise ValueError("Incomplete step grid")
    peak = max(abs(float(r["paired_gain_ms"])) for r in cells.values())
    scale = max(10, 10 * (int(peak) // 10 + 1))
    svg = SVG(
        1320,
        800,
        "同样多算一段前缀，为什么结果会变？",
        "点为配对 TTFT 差的中位数（C − D，ms）。灰底表示所有实测配对中 D 都比 C 多用调度步。横轴为无法复用的后缀长度。",
    )
    for col, n in enumerate((1, 2)):
        x = 103 + col * 634
        svg.text(x - 52, 155, f"放弃 {n} 块盘读，多算 {n * 256} 个 token", 19, INK, weight=700)
        for row, b in enumerate((512, 768)):
            y = 202 + row * 248
            svg.text(x - 52, y, f"每步 {b} token", 14, MUTED)
            mid = y + 99
            left = x - 9
            width = 29
            for i, s in enumerate(suffixes):
                c = cells[b, n, s]
                center = left + (i + 0.5) * width
                if int(c["observed_min"]) > 0:
                    svg.rect(center - width / 2, mid - 75, width, 150, "#e9eff4")
            for v in [scale, 0, -scale]:
                yy = mid - 75 * v / scale
                svg.line(left, yy, left + width * 18, yy, "#77909f" if not v else "#cfdae2", 1)
                svg.text(left - 10, yy + 5, f"{v:+}" if v else "0", 14, MUTED, anchor="end")
            for i, s in enumerate(suffixes):
                c = cells[b, n, s]
                center = left + (i + 0.5) * width
                v = float(c["paired_gain_ms"])
                svg.dot(center, mid - 75 * v / scale, ORANGE if v > 0 else BLUE, 5.8)
                if row == 1:
                    svg.lines.append(
                        f'<text x="{center}" y="{mid + 90}" transform="rotate(-52 {center} {mid + 90})" font-size="13" fill="{MUTED}" text-anchor="end">{s}</text>'
                    )
    svg.line(48, 686, 1272, 686)
    svg.dot(55, 718, BLUE, 6)
    svg.text(72, 724, "C 完整加载更早", 16)
    svg.dot(284, 718, ORANGE, 6)
    svg.text(301, 724, "D 只取主存更早", 16)
    svg.rect(513, 708, 28, 20, "#e9eff4")
    svg.text(554, 724, "D 多用了调度步", 16)
    svg.text(1272, 724, "一条请求独立执行，GPU 前缀缓存已清空", 15, MUTED, anchor="end")
    svg.text(
        48,
        765,
        "各列依次改变完整块的数量和块内余数。色块取自真实调度记录。多一步可能增加等待，最终盈亏还取决于搬运和计算耗时。",
        15,
        MUTED,
    )
    save(svg, out / "scheduling.svg")


def pauses(report, out):
    """Display when simultaneous SSE silences occurred, preserving seed boundaries."""
    from math import ceil, sqrt

    services = [
        r for r in records(report, "service.csv") if r["mode"] == "dual" and r["seed"] != "all"
    ]
    points = (
        [r for r in records(out, "episodes-detail.csv") if r["mode"] == "dual"]
        if (out / "episodes-detail.csv").exists()
        else []
    )
    height = 338 + len(services) * 38
    svg = SVG(
        1240,
        height,
        "多少条回答在同一时刻停住？",
        "每行是一次独立部署。点表示多条客户端长间隔共有的时间段，落在交集的中点。每个长间隔超过 100 ms。时间从该组第一笔计划到达算起。",
    )
    edge = ceil(max(float(r["elapsed_s"]) for r in services) / 30) * 30

    def x(seconds):
        return 209 + seconds / edge * 661

    stop = 175 + len(services) * 38
    for t in range(0, edge + 1, 30):
        svg.text(x(t), 147, f"{t} s", 14, MUTED, anchor="middle")
        svg.line(x(t), 160, x(t), stop, "#e6edf1")
    svg.text(45, 147, "策略与种子", 15, MUTED)
    for pos, label in [(954, "共同区间"), (1064, "长间隔"), (1177, "最多同时")]:
        svg.text(pos, 147, label, 15, MUTED, anchor="end")
    total = 0
    for i, row in enumerate(sorted(services, key=lambda r: (r["seed"], r["arm"]))):
        color = TEAL if row["arm"] == "T" else BLUE
        y = 182 + 38 * i
        if i and not i % 2:
            svg.line(45, y - 19, 1193, y - 19, "#d7e0e7")
        svg.text(48, y + 6, row["arm"], 17, color, weight=700)
        svg.text(84, y + 6, row["seed"], 16, INK)
        svg.line(x(0), y, x(float(row["elapsed_s"])), y, "#c7d4dc", 2)
        dots = [r for r in points if (r["seed"], r["arm"]) == (row["seed"], row["arm"])]
        ordered = sorted(dots, key=lambda r: int(r["start_ns"]))
        xs = [x((int(r["start_ns"]) + int(r["end_ns"])) / 2e9) for r in ordered]
        counts = [int(p["gaps"]) for p in ordered]
        previous = 0
        for j, (sx, n) in enumerate(zip(xs, counts, strict=True)):
            near = j and sx - xs[j - 1] < 17
            offset = -previous if near else -9 if j + 1 < len(xs) and xs[j + 1] - sx < 17 else 0
            svg.dot(sx, y + offset, color, sqrt(n) * 2.7)
            previous = offset
        values = (len(dots), sum(counts), max(counts, default=0))
        total += sum(counts)
        for pos, number in zip((954, 1064, 1177), values, strict=True):
            svg.text(pos, y + 5, number, 15, INK, anchor="end")
    sums = [r for r in records(out, "silence.csv") if r["seed"] == "all"]
    if sum(int(q["long_displayed"]) for q in sums) != total:
        raise ValueError("Different number of aligned client gaps")
    svg.line(46, stop + 7, 1193, stop + 7)
    for i, n in enumerate((1, 4, 8)):
        svg.dot(51 + i * 81, stop + 46, BLUE, sqrt(n) * 2.7)
        svg.text(67 + i * 81, stop + 51, f"{n} 条", 15)
    svg.text(315, stop + 51, "时间太近的点上下错开", 14, MUTED)
    multi = sum(int(x["gaps"]) >= 2 for x in points)
    svg.text(
        1183,
        stop + 51,
        f"{total} 个长间隔分为 {len(points)} 组，其中 {multi} 组涉及多条回答",
        17,
        TEAL,
        anchor="end",
        weight=700,
    )
    svg.text(
        48,
        stop + 102,
        "按开始时刻依次加入，组内所有间隔必须有共同交集。这种重合能帮助定位暂停，不等于已确认某个进程或设备是原因。",
        15,
        MUTED,
    )
    save(svg, out / "silences.svg")
