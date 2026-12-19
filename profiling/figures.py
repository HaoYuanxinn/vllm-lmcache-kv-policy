"""Dependency-free static SVG figures. All coordinates are derived from measured values."""

import math
from html import escape
from pathlib import Path

INK = "#172d3e"
MUTED = "#526876"
LINE = "#d8e2e9"
TEAL = "#00796b"
BLUE = "#275dbc"
ORANGE = "#bd5727"
PURPLE = "#8053b5"
GREY = "#628093"


class SVG:
    def __init__(self, width, height, title, caption):
        self.width, self.height = width, height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(caption)}</desc>',
            '<style>text {font-family:"Microsoft YaHei","Noto Sans CJK SC","PingFang SC",'
            "Arial,sans-serif;font-variant-numeric:tabular-nums}</style>",
        ]
        self.rect(0, 0, width, height, "#ffffff")
        self.rect(0, 0, 9, height, TEAL)
        self.text(48, 52, title, 27, INK, weight=700)
        self.text(48, 85, caption, 15, MUTED)
        self.line(48, 108, width - 40, 108)

    def text(self, x, y, value, size=15, color=INK, anchor="start", weight=400):
        self.lines.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, stroke=1):
        self.lines.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{stroke}"/>'
        )

    def rect(self, x, y, w, h, fill=LINE, r=0):
        if w < 0 or h < 0:
            raise ValueError("Negative bar size")
        self.lines.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{r}" fill="{fill}"/>'
        )

    def dot(self, x, y, color, r=5):
        self.lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
            'stroke="#ffffff" stroke-width="1.5"/>'
        )

    def save(self, path):
        Path(path).write_text("\n".join(self.lines + ["</svg>", ""]), encoding="utf-8")


def nice_scale(peak, n=5):
    rough = max(peak, 1e-3) / n
    base = 10 ** math.floor(math.log10(rough))
    unit = next(x * base for x in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if x * base >= rough)
    return n * unit, unit


def path_figure(directory, metrics, deltas):
    names = [
        ("native", "重算", BLUE),
        ("gpu", "GPU 热命中", GREY),
        ("l1", "主存 L1", TEAL),
        ("disk", "云盘 L2", ORANGE),
    ]
    vals = {(r["length"], r["path"]): r for r in metrics}
    lengths = sorted({r["length"] for r in metrics})
    n = len(lengths)
    if n != 4:
        raise ValueError("Path figure expects four lengths")
    svg = SVG(
        1260,
        706,
        "相同文档前缀，首个输出 token 要等多久？",
        f"Qwen2.5-7B-Instruct · BF16 · RTX 4090 × 1 · 追加 32 token · 串行 · 每个长度 {metrics[0]['n']} 个配对文档",
    )
    svg.text(48, 145, "端到端 TTFT 中位数（ms）", 18, weight=700)
    for i, (_, name, c) in enumerate(names):
        x = 82 + i * 142
        svg.dot(x, 181, c, 6)
        svg.text(x + 14, 186, name, 14)
    left, right, top, bottom = 106, 650, 221, 552
    ymax, tick = nice_scale(max(vals[length, k]["p75"] for length in lengths for k, _, _ in names))

    def y(m):
        return bottom - (bottom - top) * m / ymax

    for i in range(6):
        y0 = y(i * tick)
        svg.line(left, y0, right, y0)
        svg.text(left - 12, y0 + 5, f"{i * tick:g}", 13, MUTED, "end")
    for i, length in enumerate(lengths):
        x0 = left + (i + 0.5) * (right - left) / n
        svg.text(x0, bottom + 25, f"{length:,}", 14, INK, "middle")
        for j, (key, _, c) in enumerate(names):
            r = vals[length, key]
            mid = x0 + (j - 1.5) * 26
            svg.rect(mid - 9, y(r["p50"]), 18, bottom - y(r["p50"]), c, 2)
            hi, lo = y(r["p75"]), y(r["p25"])
            svg.line(mid, lo, mid, hi, INK, 1.3)
            for ypos in (lo, hi):
                svg.line(mid - 4, ypos, mid + 4, ypos, INK, 1.3)
    svg.text(378, 612, "实际共享前缀（token，按测试档位排列）", 14, MUTED, "middle")
    svg.line(687, 133, 687, 618)
    svg.text(725, 145, "MP 分段耗时中位数（ms）", 18, weight=700)
    coords = [725, 908, 1006, 1106, 1209]
    labels = ["前缀", "L1 预取", "L1 回传", "L2 预取", "L2 回传"]
    for i, label in enumerate(labels):
        svg.text(coords[i], 189, label, 14, MUTED, "end" if i else "start", 600)
    for i, length in enumerate(lengths):
        r1, r2 = vals[length, "l1"], vals[length, "disk"]
        y0 = 201 + i * 40
        svg.line(725, y0, 1212, y0)
        svg.text(725, y0 + 26, f"{length:,}")
        for j, value in enumerate(
            [r1["lookup_ms"], r1["retrieve_ms"], r2["lookup_ms"], r2["retrieve_ms"]]
        ):
            svg.text(
                coords[j + 1], y0 + 26, f"{value:.2f}", 15, TEAL if j < 2 else ORANGE, "end", 600
            )
    svg.text(725, 407, "读盘相对同一查找后放弃读盘的额外等待", 17, weight=700)
    svg.text(725, 433, "同文档 TTFT 差的中位数和配对重采样 95% 区间", 14, MUTED)
    for i, r in enumerate(deltas):
        y0 = 465 + i * 38
        svg.text(725, y0, f"{r['length']:,}", 15)
        svg.text(
            956, y0, f"{r['median']:+.1f} ms", 17, ORANGE if r["median"] > 0 else TEAL, "end", 600
        )
        svg.text(1209, y0, f"[{r['low']:+.1f}, {r['high']:+.1f}]", 15, MUTED, "end")
    svg.line(48, 636, 1212, 636)
    svg.text(
        48,
        665,
        "柱高表示中位数，短线表示 P25～P75。GPU 热命中和重算取自原生 vLLM。磁盘用缓冲模式隔离，使用直接 I/O。",
        14,
        MUTED,
    )
    svg.text(
        48,
        687,
        "预取包含查找和可见等待，回传取自 MP 的传输事件。各阶段可重叠，不相加估算 TTFT。本图只诊断单请求路径。",
        14,
        MUTED,
    )
    svg.save(directory / "paths.svg")


def transfer_figure(out, cells, plan):
    """Compare the prior gain estimate with paired forced actions and deployed decisions."""
    count = len(cells)
    if count != len(plan["units"]) or not count or len({r["n"] for r in cells}) != 1:
        raise ValueError("Incomplete layout grid")
    step = 33
    end = 246 + step * count
    svg = SVG(
        1420,
        end + 131,
        "换一批布局，什么时候补缺，什么时候放弃读盘？",
        f"独立外推检验 · {count} 个未见布局 · 每行 {cells[0]['n']} 对新文档 · 同一文档强制完整加载与仅取主存，另四条策略逐项部署",
    )
    fields = ["p25_gain_ms", "median_gain_ms", "p75_gain_ms", "expected_ms"]
    edge = 100 * max(1, math.ceil(max(abs(c[f]) for c in cells for f in fields) / 100))
    center, half = 698, 281

    def x(ms):
        return center + half * ms / edge

    svg.text(48, 144, "布局与读量（块）", 18, weight=700)
    svg.text(center, 144, "完整加载减仅取主存的 TTFT（ms）", 18, INK, "middle", 700)
    svg.text(1144, 144, "实际部署的选择", 18, weight=700)
    svg.line(380, 125, 380, end - 4)
    svg.line(1112, 125, 1112, end - 4)
    for col, pos in zip(
        ["总长", "连续 L1", "读盘", "比例", "分桶"], [69, 145, 219, 278, 342], strict=True
    ):
        svg.text(pos, 209, col, 14, MUTED, "middle", 600)
    svg.text(417, 177, "← 补缺更快", 14, ORANGE)
    svg.text(979, 177, "仅取主存更快 →", 14, TEAL, "end")
    svg.text(1090, 209, "中位差", 14, MUTED, "end", 600)
    positions = [1160, 1224, 1288, 1352]
    names = list("FGRH")
    for k, pos in zip(names, positions, strict=True):
        svg.text(pos, 209, k, 15, INK, "middle", 700)
    for j in range(-2, 3):
        val = edge * j / 2
        svg.text(x(val), 209, f"{val:g}", 13, MUTED, "middle")
    for i, c in enumerate(cells):
        y = 242 + step * i
        if i % 2 == 0:
            svg.rect(39, y - 16, 1344, 32, "#f6f9fa", 4)
        if (
            i == 0
            or c["source"] != cells[i - 1]["source"]
            or (c["source"] == "grid" and c["full"] != cells[i - 1]["full"])
        ):
            svg.line(39, y - 17, 1383, y - 17, "#c3d1db")
        for j in range(-2, 3):
            axis = x(edge * j / 2)
            svg.line(
                axis, y - 16, axis, y + 16, "#8ba1af" if not j else "#dde6eb", 1.4 if not j else 1
            )
        values = [
            c["full"],
            c["memory"],
            c["disk"],
            f"{c['ratio']:.0%}",
            "已知" if c["known"] else "未知",
        ]
        for pos, v in zip([69, 145, 219, 278, 342], values, strict=True):
            svg.text(pos, y + 5, v, 14, MUTED if pos == 342 else INK, "middle")
        mid = c["median_gain_ms"]
        color = TEAL if mid > 0 else ORANGE
        svg.line(x(c["p25_gain_ms"]), y, x(c["p75_gain_ms"]), y, color, 3)
        svg.dot(x(mid), y, color, 6)
        pred = x(c["expected_ms"])
        svg.line(pred, y - 10, pred, y + 10, PURPLE, 2.5)
        svg.text(1090, y + 5, f"{mid:+.1f}", 14, color, "end", 700)
        for k, pos in zip(names, positions, strict=True):
            use_memory = c[k + "_action"] == "memory"
            svg.rect(pos - 26, y - 11, 52, 23, "#e0f3ee" if use_memory else "#fce9df", 4)
            svg.text(
                pos,
                y + 5,
                "主存" if use_memory else "补缺",
                14,
                TEAL if use_memory else ORANGE,
                "middle",
                600,
            )
    svg.line(48, end, 1372, end)
    svg.text(
        48,
        end + 30,
        "读盘比例 ＝ 需读盘块数 ÷ 相比仅取主存多复用的块数。分桶列表示查表是否命中。最后两行来自开环试跑发现的两种布局。",
        15,
        MUTED,
    )
    svg.line(48, end + 57, 78, end + 57, TEAL, 3)
    svg.dot(63, end + 57, TEAL, 5)
    svg.text(92, end + 62, "横线表示成对差值的中间 50% 范围，圆点表示中位数。", 15, MUTED)
    svg.line(559, end + 49, 559, end + 65, PURPLE, 2.5)
    svg.text(
        574,
        end + 62,
        "紫线为训练模型的估计。H 对已知桶沿用 F，对未知桶才使用估计与保护量。",
        15,
        MUTED,
    )
    svg.text(
        48,
        end + 95,
        f"F 代价表　　G 缺口规则　　R 比例超过 {plan['threshold']:.2%} 则只取主存　　H 未知桶的预测收益超过 {plan['margin_ms'] + plan['guard_ms']:.2f} ms 才只取主存",
        15,
        INK,
    )
    svg.save(out / "transfer.svg")
