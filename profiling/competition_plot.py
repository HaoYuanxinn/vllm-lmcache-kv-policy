"""Display prediction misses separately from service changes in all paired requests."""

from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.refinement_figures import save


def draw(frontier, changes, out):
    if not frontier:
        return
    ev = {
        r["predicted"]: r
        for r in changes
        if r["reference"] == "E" and r["alternative"] == "V" and r["seed"] == "all"
    }
    if set(ev) != {0, 1, "all"}:
        raise ValueError("Missing E/V change counts")
    svg = SVG(
        1320,
        710,
        "步数的误差集中在哪里，首响应的变化又帮助了谁？",
        "同一批请求分三次启动服务，每步最多 512 个 token。上图比较 E 与 C 的步数差，下图比较从 E 改为 V 的交付结果。",
    )
    svg.text(48, 153, "01　按 256 取余，检查步数差预测", 19, INK, weight=700)
    svg.text(1270, 153, "只计命中状态与动作匹配的请求", 14, MUTED, anchor="end")
    svg.rect(48, 177, 1222, 37, "#f4f7f8", 5)
    for x, t in (
        (64, "尾长"),
        (226, "观察到的步数差与预测相同"),
        (861, "相同 / 配对数"),
        (1040, "不同"),
        (1140, "相符比例"),
    ):
        svg.text(x, 201, t, 14, MUTED)
    for i, r in enumerate(frontier):
        y = 246 + i * 45
        fraction = r["exact"] / r["n"]
        svg.text(64, y + 5, f"{r['remainder']} token", 16, INK, weight=700)
        svg.rect(226, y - 10, 570, 20, "#e8eff3", 4)
        svg.rect(226, y - 10, 570 * fraction, 20, TEAL, 4)
        svg.text(861, y + 5, f"{r['exact']} / {r['n']}", 16, INK)
        svg.text(1040, y + 5, r["misses"], 16, ORANGE, weight=700)
        svg.text(1140, y + 5, f"{fraction:.1%}", 16, TEAL, weight=700)
    svg.line(48, 373, 1270, 373)
    svg.text(48, 411, "02　从 E 换成 V，谁跨过了达标线？", 19, INK, weight=700)
    svg.text(1270, 411, "全部请求，正的首响应差值表示 V 更慢", 14, MUTED, anchor="end")
    svg.rect(48, 432, 1222, 37, "#f4f7f8", 5)
    for x, t in (
        (64, "预计 E 比 C"),
        (260, "配对数"),
        (400, "平均首响应差 V − E"),
        (678, "新增达标"),
        (820, "失去达标"),
        (957, "净增加"),
        (1090, "达标数 E → V"),
    ):
        svg.text(x, 456, t, 14, MUTED)
    for i, (key, title) in enumerate(((0, "相同步数"), (1, "多用一步"), ("all", "合计"))):
        y = 502 + i * 49
        if i == 2:
            svg.line(48, y - 26, 1270, y - 26)
        r = ev[key]
        weight = 700 if key == "all" else 500
        for x, t, c in (
            (64, title, INK),
            (260, r["n"], INK),
            (400, f"{r['mean_ttft_change_ms']:+.2f} ms", BLUE),
            (678, r["gained"], TEAL),
            (820, r["lost"], ORANGE),
            (957, f"{r['net']:+d}", INK),
            (1090, f"{r['before']} → {r['after']}", INK),
        ):
            svg.text(x, y, t, 17, c, weight=weight)
    svg.text(
        48,
        651,
        "E 只按可多用的块数判断，V 还考虑独占预算时预计增加的步数。首响应按客户端实际发送起算。",
        15,
        MUTED,
    )
    svg.text(
        48,
        680,
        "达标要求首响应不超过 1150 ms，平均后续间隔不超过 45 ms。计数不含额外的逐轮连续性要求。",
        15,
        MUTED,
    )
    save(svg, out / "competitive-budget.svg")
