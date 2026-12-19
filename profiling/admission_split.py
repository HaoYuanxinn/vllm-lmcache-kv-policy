"""How much of the initial wait occurs before any observed same-request prefetch?

This is a decomposition of real co-located monotonic clocks. A prefetch period
includes lookup, processing and polling. It must not be described as disk time,
nor does the complement identify where another request was executing.
"""

from collections import defaultdict

from ops.batch import read
from profiling.admission_plan import API, CHAT, SMOKE
from profiling.evidence import raw
from profiling.evidence import RID
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.refinement_figures import records, save
from profiling.stats import write_csv

MS = 1_000_000


def jobs(events):
    start = {}
    ready = {}
    for event in events:
        kind = event["kind"]
        if kind not in ("submit", "result") or event["job"] == -1:
            continue
        target = start if kind == "submit" else ready
        k = event["job"]
        if k in target:
            raise ValueError("Duplicate prefetch boundary")
        target[k] = event
    if ready.keys() - start.keys():
        raise ValueError("Observed a result without a submit")
    result = {}
    for k, ev in start.items():
        (rid,) = RID.findall(ev["req"])
        begin = ev["start_ns"]
        done = ready.get(k)
        if begin > ev["ns"] or (done and (done["req"] != ev["req"] or done["ns"] < begin)):
            raise ValueError("Changed prefetch identity or order")
        result[k] = (rid, begin, done["ns"] if done else None)
    return result


def covered(left, right, intervals):
    """Clip and merge before measuring. Repeated attempts cannot double-count elapsed time."""
    length = 0
    cursor = left
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("Backwards prefetch")
        length += max(0, min(right, b) - max(a, cursor))
        cursor = max(b, cursor)
    return length


def periods(sample, prefetch):
    rid = sample["id"]
    a = sample["sent_ns"]
    spans = []
    starts = []
    unclosed = loaded = 0
    seen = set()
    for j in sample["jobs"]:
        k = j["job"]
        request, s, t = prefetch[k]
        if (
            request != rid
            or k in seen
            or s < a
            or (t is None) != (j["lookup_ms"] is None)
            or (t is not None and (t - s) / MS != j["lookup_ms"])
        ):
            raise ValueError("Different MP job or timestamps")
        seen.add(k)
        starts.append(s)
        loaded += j["loaded_objects"] or 0
        if t is not None:
            spans.append((s, t))
        else:
            unclosed += 1
    return spans, starts, unclosed, loaded


def split(sample, allocation, prefetch):
    rid = sample["id"]
    a = sample["sent_ns"]
    b = allocation["added_ns"]
    c = allocation["start_ns"]
    d = allocation["end_ns"]
    e = sample["first_ns"]
    if rid != allocation["id"] or not a <= b <= c <= d <= e:
        raise ValueError("Inconsistent first assignment")
    spans, starts, unclosed, loaded = periods(sample, prefetch)
    waiting = c - b
    until = min(c, max(b, min(starts))) - b if starts else 0
    no_job = waiting if not starts else 0
    inside = covered(b, c, spans)
    rest = waiting - until - no_job - inside
    parts = dict(
        to_added=b - a,
        without_job=no_job,
        before_submit=until,
        prefetch=inside,
        remaining=rest,
        schedule=d - c,
        after_step=e - d,
    )
    if min(parts.values()) < 0 or sum(parts.values()) != e - a:
        raise ValueError("First-token intervals changed")
    return dict(
        id=rid,
        submitted=len(starts),
        unclosed=unclosed,
        loaded=loaded,
        wait=waiting,
        ttft=e - a,
        **parts,
    )


DURATIONS = (
    "ttft",
    "wait",
    "to_added",
    "without_job",
    "before_submit",
    "prefetch",
    "remaining",
    "schedule",
    "after_step",
)


def pool(values):
    n = len(values)
    wait = sum(r["wait"] for r in values)
    early = sum(r["before_submit"] + r["without_job"] for r in values)
    loaded = [r for r in values if r["loaded"]]
    return dict(
        n=n,
        submitted=sum(bool(r["submitted"]) for r in values),
        unclosed=sum(r["unclosed"] for r in values),
        with_load=len(loaded),
        early_fraction=early / wait if wait else None,
        before_submit_loaded_ms=sum(r["before_submit"] for r in loaded) / len(loaded) / MS
        if loaded
        else None,
        **{k + "_mean_ms": sum(r[k] for r in values) / n / MS for k in DURATIONS},
    )


def audit(folder):
    main = folder / "raw" / folder.name
    services = {
        (s["trace"], s["window"], s["group"]): s for s in records(folder / "report", "service.csv")
    }
    groups = defaultdict(list)
    details = []
    for item in read(main / "manifest.json")["groups"]:
        trace, w, g = item["id"].split("-")
        d = main / item["id"]
        header, *events = raw(d, "admission.jsonl")
        by = {r["id"]: r for r in events}
        if len(by) != len(events) or header["active"] != int(g[1:]):
            raise ValueError("Missing or duplicate admission event")
        mp = jobs(raw(d, "mp.jsonl"))
        for r in raw(d, "samples.jsonl"):
            row = split(r, by[r["id"]], mp)
            for k in ((trace, w, g), (trace, "all", g)):
                groups[k].append(row)
            details.append(
                dict(
                    trace=trace,
                    window=w,
                    group=g,
                    **{k: row[k] for k in ("id", "submitted", "unclosed", "loaded")},
                    **{k + "_ms": row[k] / MS for k in DURATIONS},
                )
            )
    totals = []
    for k, s in services.items():
        data = pool(groups.pop(k))
        if (
            data["n"] != int(s["n"])
            or abs(data["wait_mean_ms"] - float(s["wait_for_step_mean_ms"])) > 1e-6
            or abs(data["after_step_mean_ms"] - float(s["step_to_first_mean_ms"])) > 1e-6
            or abs(data["schedule_mean_ms"] - float(s["schedule_mean_ms"])) > 1e-6
            or abs(data["to_added_mean_ms"] - float(s["send_to_added_mean_ms"])) > 1e-6
        ):
            raise ValueError("Reconstructed admission intervals differ from service report")
        totals.append(dict(trace=k[0], window=k[1], group=k[2], **data))
    if any(w != "all" or not folder.name.endswith("-" + SMOKE) for (_, w, _) in groups):
        raise ValueError("Missing admission service report")
    return totals, details


def draw(rows, out):
    by = {(r["trace"], r["group"]): r for r in rows if r["window"] == "all"}
    legend = [
        ("to_added", "发出到加入", MUTED),
        ("without_job", "无作业时的等待", "#93a4b8"),
        ("before_submit", "首份预取提交前", BLUE),
        ("prefetch", "预取区间内", ORANGE),
        ("remaining", "其余等待", "#8155a9"),
        ("schedule", "首次正分配调用", "#8ac9b9"),
        ("after_step", "调用后到首响", TEAL),
    ]
    svg = SVG(
        1280,
        763,
        "等待首响应时，自己的预取进行到了哪一步？",
        "新窗口 · 首响应的逐请求分段均值（毫秒），不同来源分开缩放。8 和 16 是调度准入上限，执行位置固定为 16。",
    )
    for i, (_, caption, color) in enumerate(legend):
        left = [48, 202, 402, 592, 755, 890, 1082][i]
        svg.rect(left, 135, 16, 12, color, 2)
        svg.text(left + 24, 147, caption, 14)
    for i, trace in enumerate("AB"):
        top = 196 + i * 231
        largest = max(by[trace, g]["ttft_mean_ms"] for g in ("C8", "C16", "T8", "T16"))
        svg.text(48, top, {"A": "A   对话", "B": "B   API"}[trace], 20, INK, weight=700)
        for x, s in [
            (815, "首响应"),
            (967, "等正分配"),
            (1095, "预取区间内"),
            (1230, "无作业或提交前"),
        ]:
            svg.text(x, top, s, 14, MUTED, "end")
        for j, g in enumerate(("C8", "C16", "T8", "T16")):
            data = by[trace, g]
            mid = top + 36 + 42 * j
            left = 128
            svg.text(50, mid + 6, g, 16, INK, weight=650)
            for key, _, color in legend:
                width = data[key + "_mean_ms"] / largest * 568
                if width > 0:
                    svg.rect(left, mid - 10, width, 20, color)
                left += width
            for x, k in [(815, "ttft"), (967, "wait"), (1095, "prefetch")]:
                svg.text(x, mid + 6, f"{data[k + '_mean_ms']:,.2f}", 16, INK, "end")
            ratio = data["early_fraction"]
            svg.text(
                1230, mid + 6, f"{ratio:.1%}" if ratio is not None else "—", 16, BLUE, "end", 600
            )
        svg.line(48, top + 195, 1232, top + 195)
    svg.text(
        48,
        659,
        "等待指加入调度器后，到首次获得正数 token 的调度调用开始。末列为这段总等待中，本请求未提交过预取的时长占比。",
        15,
        INK,
    )
    svg.text(
        48,
        692,
        "橙段只计等待与本请求 MP 提交到返回结果的交集，重叠先合并。它可能包含查找和轮询，不能用来代表设备读盘耗时。",
        15,
        MUTED,
    )
    svg.text(
        48,
        725,
        "其余等待还可能涉及调度和外部传输。无作业也可能受到其他请求读写或计算的影响。时长分解无法单独证明原因。",
        15,
        MUTED,
    )
    save(svg, out / "admission-wait.svg")


def render(steps, out):
    totals = []
    details = []
    for stage in (SMOKE, CHAT, API):
        if stage in steps:
            a, b = audit(steps[stage])
            totals.extend(a)
            details.extend(b)
    if totals:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "admission-wait.csv", totals)
        write_csv(out / "admission-requests.csv", details)
        if {CHAT, API}.issubset(steps):
            draw(totals, out)
