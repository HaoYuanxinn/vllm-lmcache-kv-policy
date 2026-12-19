"""Compare fixed target request rates with output lengths and observed waiting clients."""

from math import ceil, isclose

from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG
from profiling.public_plan import API, CAP, CHAT, TESTS
from profiling.refinement_figures import records, save
from profiling.stats import write_csv


def point(cap, traffic, s):
    n = int(s["n"])
    output = int(traffic["output_tokens"])
    nominal = float(traffic["rate"])
    offered = nominal * output / n
    reference = int(cap["output_tokens"]) / float(cap["elapsed_s"])
    if (
        s["trace"] != cap["trace"]
        or s["trace"] != traffic["trace"]
        or s["arm"] != "C"
        or traffic["arm"] != "C"
        or cap["arm"] != "C"
        or int(traffic["n"]) != n
        or s["window"] != traffic["window"]
        or float(traffic["elapsed_s"]) != float(s["seconds"])
        or not isclose(float(s["mean_waiting"]) + float(s["mean_reply"]), float(s["mean_active"]))
        or not isclose(float(traffic["scaled_span_s"]) * nominal, n - 1, rel_tol=1e-8)
    ):
        raise ValueError("Inconsistent public duration or client counts")
    return dict(
        trace=s["trace"],
        window=s["window"],
        n=n,
        nominal=nominal,
        cap_rate=float(cap["completed_rate"]),
        cap_output_per_request=int(cap["output_tokens"]) / int(cap["n"]),
        cap_output_per_s=reference,
        mean_input=int(traffic["prompt_tokens"]) / n,
        mean_output=output / n,
        nominal_output_per_s=offered,
        ratio=offered / reference,
        waiting=float(s["mean_waiting"]),
        reply=float(s["mean_reply"]),
        active=float(s["mean_active"]),
        ttft_s=float(s["ttft_p95"]) / 1000,
        good=int(s["good"]),
    )


def draw(rows, path):
    chart = SVG(
        1280,
        854,
        "同样的请求速率，每个窗口都能留出四分之一余量吗？",
        "首轮完整加载 C · 每个来源固定请求到达率。平均在途数由每条请求的等待和回答时长分别求和，再除以实测窗口秒数。",
    )
    start = 497
    span = 365
    limit = max(8, ceil(max(r["active"] for r in rows) / 4) * 4)
    for x, name in (
        (82, "窗口"),
        (195, "输出 / 条"),
        (311, "目标输出 / 秒"),
        (426, "相对容量窗"),
        (982, "在途数"),
        (1096, "首响 P95"),
        (1205, "达标"),
    ):
        chart.text(x, 145, name, 15, MUTED, "middle")
    for x, label, color in [(518, "已开始回答", BLUE), (691, "仍在等待首响", ORANGE)]:
        chart.rect(x, 134, 22, 11, color, 2)
        chart.text(x + 31, 145, label, 15, color)
    for i, t in enumerate("AB"):
        block = [r for r in rows if r["trace"] == t]
        first = block[0]
        if [r["window"] for r in block] != list(TESTS) or any(
            r["nominal"] != first["nominal"] for r in block
        ):
            raise ValueError("Expected four paired constant-rate windows")
        y = 176 + 274 * i
        chart.rect(46, y, 1186, 43, "#edf4f8", 6)
        chart.text(
            63,
            y + 28,
            ("A   对话" if t == "A" else "B   接口") + f"　每秒计划 {first['nominal']:.3f} 条",
            18,
            INK,
            weight=660,
        )
        chart.text(
            1212,
            y + 27,
            f"容量窗   {first['cap_rate']:.3f} 条/秒　·　每条平均输出 {first['cap_output_per_request']:.1f} token　·　每秒完成 {first['cap_output_per_s']:.1f} 个输出 token",
            15,
            MUTED,
            "end",
        )
        for k in range(0, limit + 1, 4):
            x = start + span * k / limit
            chart.text(x, y + 67, k, 13, MUTED, "middle")
            chart.line(x, y + 76, x, y + 248)
        for j, r in enumerate(block):
            mid = y + 96 + 43 * j
            for x, value in (
                (82, j + 1),
                (195, f"{r['mean_output']:.1f}"),
                (311, f"{r['nominal_output_per_s']:.1f}"),
                (426, f"{r['ratio']:.1%}"),
                (982, f"{r['active']:.2f}"),
                (1096, f"{r['ttft_s']:.2f} 秒"),
                (1205, f"{r['good']}/{r['n']}"),
            ):
                chart.text(x, mid + 6, value, 16, INK, "middle", 640 if x in (82, 1096) else 450)
            offset = 0
            for key, color in (("reply", BLUE), ("waiting", ORANGE)):
                dx = span * r[key] / limit
                chart.rect(start + offset, mid - 9, dx, 18, color)
                offset += dx
            if r["waiting"] >= 1.5:
                chart.text(
                    start + offset - span * r["waiting"] / limit / 2,
                    mid + 4,
                    f"{r['waiting']:.1f}",
                    12,
                    "white",
                    "middle",
                    600,
                )
    chart.line(48, 723, 1232, 723)
    chart.text(
        48,
        761,
        "目标输出 / 秒 = 计划请求速率 × 每条平均输出长度。相对容量窗一列用它除以定并发测速时每秒完成的输出 token 数。",
        15,
        INK,
    )
    chart.text(
        48,
        793,
        "该比值只比较输出需求，未计入输入重算、预取、到达突发或批次效率，不能当作 GPU 利用率或可用余量。",
        15,
        INK,
    )
    chart.text(
        48,
        824,
        "在途数采用客户端时钟，已开始回答的时间从首枚输出计到请求结束。首响 P95 同样从实际发送时刻算起。",
        14,
        MUTED,
    )
    save(chart, path)


def render(steps, out):
    if not {CHAT, API, CAP}.issubset(steps):
        return
    cap = {r["trace"]: r for r in records(steps[CAP] / "report", "traffic.csv")}
    pressure = {
        (r["study"], r["window"]): r for r in records(out, "public-pressure.csv") if r["arm"] == "C"
    }
    rows = []
    for t, stage in (("A", CHAT), ("B", API)):
        q = {
            r["window"]: r
            for r in records(steps[stage] / "report", "traffic.csv")
            if r["arm"] == "C"
        }
        rows.extend(point(cap[t], q[w], pressure[stage, w]) for w in TESTS)
    write_csv(out / "public-demand.csv", rows)
    draw(rows, out / "public-demand.svg")
