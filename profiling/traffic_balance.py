"""Reconcile three quantities in matched runs: completed L2 IO, device IO and prompt work.

Missing a read does not imply that an entire external chunk was recomputed.
The device records all activity on the volume until drain, including non-KV writes.
"""

from collections import defaultdict

from benchmark.prompts import CHUNK, KV_BYTES
from profiling import admission_plan as active
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.public_plan import API, CHAT, REPEATS, TESTS
from profiling.refinement_figures import records, save
from profiling.stats import write_csv

GIB = 1 << 30
OBJECT = CHUNK * KV_BYTES


def counts(row):
    """Use exact integer amounts. Service CSV values in GiB are binary fractions."""

    def amount(key, unit=1):
        value = float(row[key]) * GIB
        if not value.is_integer() or value < 0 or int(value) % unit:
            raise ValueError(f"Unbalanced IO in {key}")
        return int(value) // unit

    values = {
        k: int(row[k]) for k in ("n", "prompt", "generated", "gpu_hit", "mp_hit", "compute", "good")
    }
    if (
        min(values.values()) < 0
        or not 0 < values["n"] <= values["prompt"]
        or values["good"] > values["n"]
        or values["gpu_hit"] + values["mp_hit"] + values["compute"] != values["prompt"]
    ):
        raise ValueError("Unbalanced prompt work")
    return dict(
        **values,
        read=amount("loaded_gib", OBJECT),
        write=amount("written_gib", OBJECT),
        device_read=amount("device_read_gib"),
        device_write=amount("device_write_gib"),
    )


def change(x, y):
    return y / x - 1 if x else None


def balance(before, after):
    """A positive saving means fewer completed objects. A positive change means growth."""
    c, t = counts(before), counts(after)
    if any(c[k] != t[k] for k in ("prompt", "n", "generated")):
        raise ValueError("Workload differs")
    parts = {k + "_delta": t[k] - c[k] for k in ("gpu_hit", "mp_hit", "compute")}
    return dict(
        n=c["n"],
        ref_read=c["read"],
        other_read=t["read"],
        ref_write=c["write"],
        other_write=t["write"],
        fewer_reads=c["read"] - t["read"],
        net_fewer_objects=c["read"] + c["write"] - t["read"] - t["write"],
        read_change=change(c["read"], t["read"]),
        l2_io_change=change(c["read"] + c["write"], t["read"] + t["write"]),
        device_io_change=change(
            c["device_read"] + c["device_write"], t["device_read"] + t["device_write"]
        ),
        ref_compute=c["compute"],
        other_compute=t["compute"],
        compute_change=change(c["compute"], t["compute"]),
        **parts,
        good_delta=t["good"] - c["good"],
    )


def discrepancy(c, t, policy):
    """Use only completed read volume at the first choices on C, never proposed volume."""
    fields = ("trace", "window", "line", "id", "input_tokens", "output_tokens")
    if any(c[k] != t[k] for k in fields) or c["arm"] != "C" or t["arm"] != policy:
        raise ValueError("Unpaired source line")
    base, other = int(c["complete_loads"]), int(t["complete_loads"])
    selected = int(c[policy + "_cells"])
    votes = int(c[policy + "_jobs"])
    declined = int(t["declined"])
    if not (0 <= selected <= base and min(other, votes, declined) >= 0) or (not votes and selected):
        raise ValueError("Invalid candidate opportunities")
    return dict(
        line=int(c["line"]),
        id=c["id"],
        ref_votes=votes,
        other_declines=declined,
        ref_completed=base,
        selected=selected,
        other_completed=other,
        residual=base - selected - other,
        ref_cached=int(c["cached_tokens"]),
        other_cached=int(t["cached_tokens"]),
    )


def study(path, name):
    second = name in active.STAGES
    key = "group" if second else "arm"
    windows = active.TESTS if second else TESTS
    service = records(path / "report", "service.csv")
    (trace,) = {r["trace"] for r in service}
    index = {(r["window"], r[key]): r for r in service}
    groups = sorted({r[key] for r in service})
    if len(index) != len(service) or set(index) != {
        (w, g) for w in (*windows, "all") for g in groups
    }:
        raise ValueError("Incomplete service matrix")
    for g in groups:
        parts = [counts(index[w, g]) for w in windows]
        if any(sum(item[k] for item in parts) != v for k, v in counts(index["all", g]).items()):
            raise ValueError("Summary totals differ from individual deployments")
    pairs = active.PAIRS if second else [("C", other) for other in groups if other != "C"]
    cases = defaultdict(dict)
    if not second:
        for r in records(path / "report", "answers.csv"):
            arm, w = r[key], r["window"]
            pair = cases[w, arm]
            if w not in windows or arm not in groups or r["trace"] != trace or r["id"] in pair:
                raise ValueError("Duplicate or unmatched request")
            pair[r["id"]] = r
    rows, examples = [], []
    for a, b in pairs:
        joined = []
        for w in (*windows, "all"):
            meta = dict(study=name, trace=trace, window=w, ref=a, other=b)
            totals = balance(index[w, a], index[w, b])
            detail = dict(
                selected=None,
                residual=None,
                more_than_predicted=None,
                less_than_predicted=None,
                differing_votes=None,
            )
            if not second:
                if w == "all":
                    data = joined
                else:
                    x, y = cases[w, a], cases[w, b]
                    if x.keys() != y.keys():
                        raise ValueError("Missing paired requests")
                    data = [
                        discrepancy(x[i], y[i], b)
                        for i in sorted(x, key=lambda i: int(x[i]["line"]))
                    ]
                    examples.extend(
                        dict(**meta, **r)
                        for r in data
                        if r["residual"] or r["ref_votes"] != r["other_declines"]
                    )
                    joined.extend(data)
                if len(data) != totals["n"] or any(
                    sum(r[k + "_completed"] for r in data) != totals[k + "_read"]
                    for k in ("ref", "other")
                ):
                    raise ValueError("Request volumes differ from service")
                detail = dict(
                    selected=sum(r["selected"] for r in data),
                    residual=sum(r["residual"] for r in data),
                    more_than_predicted=sum(r["residual"] < 0 for r in data),
                    less_than_predicted=sum(r["residual"] > 0 for r in data),
                    differing_votes=sum(r["ref_votes"] != r["other_declines"] for r in data),
                )
                if detail["selected"] + detail["residual"] != totals["fewer_reads"]:
                    raise ValueError("Unbalanced opportunity accounting")
            rows.append(dict(**meta, **totals, **detail))
    return rows, examples


def figure(rows, out):
    """Use the same byte denominator for both arms within a trace."""
    pairs = [
        r for r in rows if r["study"] in (CHAT, API) and r["window"] == "all" and r["other"] == "T"
    ]
    if len(pairs) != 2:
        return
    chart = SVG(
        1240,
        662,
        "读量降了，读写总量和本地计算量怎么变？",
        "百炼首轮回放 · 每个来源各四窗合计。左侧条形以同一来源的最大读写总量为满格，右侧是简单限长 T 相对完整加载 C 的变化。",
    )
    chart.rect(49, 134, 24, 13, BLUE, 2)
    chart.text(83, 146, "L2 完成读", 15)
    chart.rect(205, 134, 24, 13, "#b7d5ce", 2)
    chart.text(239, 146, "L2 完成写", 15)
    for i, r in enumerate(pairs):
        top = 174 + 198 * i
        caption = "A   对话" if r["trace"] == "A" else "B   接口"
        chart.rect(46, top, 1148, 38, "#eef3f6", 5)
        chart.text(
            58, top + 26, caption + "    ·    每组 " + str(r["n"]) + " 条", 18, INK, weight=670
        )
        for x, label in (
            (476, "读 GiB"),
            (579, "写 GiB"),
            (684, "合计 GiB"),
            (803, "完成读"),
            (916, "读写合计"),
            (1052, "设备读写"),
            (1177, "本地计算量"),
        ):
            chart.text(x, top + 25, label, 15, MUTED, "end")
        cap = max(r[k + "_read"] + r[k + "_write"] for k in ("ref", "other"))
        for j, (k, name) in enumerate((("ref", "C"), ("other", "T"))):
            y = top + 68 + j * 44
            left, right = r[k + "_read"], r[k + "_write"]
            unit = 298 / max(1, cap)
            chart.text(61, y + 6, name, 17, INK, weight=700)
            chart.rect(93, y - 10, left * unit, 20, BLUE)
            chart.rect(93 + left * unit, y - 10, right * unit, 20, "#b7d5ce")
            for x, n in ((476, left), (579, right), (684, left + right)):
                chart.text(x, y + 6, f"{n * OBJECT / GIB:.2f}", 16, INK, "end", 580)
        chart.line(716, top + 52, 716, top + 130)
        for x, key in (
            (803, "read_change"),
            (916, "l2_io_change"),
            (1052, "device_io_change"),
            (1177, "compute_change"),
        ):
            change = r[key]
            text = "未定义" if change is None else f"{change:+.2%}"
            chart.text(x, top + 76, text, 17, ORANGE if change and change > 0 else TEAL, "end", 680)
        chart.text(
            1177,
            top + 119,
            f"本地多算 {r['compute_delta']:,} 个输入 token"
            if r["compute_delta"] >= 0
            else f"本地少算 {-r['compute_delta']:,} 个输入 token",
            15,
            MUTED,
            "end",
        )
        chart.text(
            58,
            top + 162,
            f"相对 C 的变化　　读 {-r['fewer_reads']:+,} 块　　写 {r['other_write'] - r['ref_write']:+,} 块　　合计 {-r['net_fewer_objects']:+,} 块",
            15,
            INK,
        )
    chart.line(48, 561, 1193, 561)
    chart.text(
        48,
        595,
        "每块 14 MiB。写入采用 L2 完成事件计入的新增字节，已存在的键可能不增加字节。读写相加只比较传输量。",
        15,
        INK,
    )
    chart.text(
        48,
        628,
        "设备读写计到排空为止，含同盘上其他 I/O。本地计算按输入 token 计数，不含生成，不能换算成 GPU 时间。",
        15,
        MUTED,
    )
    save(chart, out / "public-io.svg")


def render(steps, out):
    rows, examples = [], []
    for name in (CHAT, API, *REPEATS, active.CHAT, active.API):
        if name in steps:
            totals, detail = study(steps[name], name)
            rows.extend(totals)
            examples.extend(detail)
    if rows:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "public-io.csv", rows)
        figure(rows, out)
    if examples:
        write_csv(out / "public-io-exceptions.csv", examples)
