"""Link scheduled tokens to execute_model NVTX ranges and CUPTI launch correlations.

Only the tagged execution call is attributed. Sampling, untagged launches and
background work stay separate. A shared kernel is never divided among requests.
"""

from collections import defaultdict
from statistics import median

from profiling.evidence import read_jsonl
from profiling.step_trace import correlate

WORKER = "e46a2659842b5b0238ca5d13ecb4a2dcff91f028493a7117d666edb0785a742c"
MASK = (1 << 24) - 1
PREFIX = "kvlab_batch_"


def label(i):
    return PREFIX + f"{i:06d}"


def extract(db):
    """Copy only the fields needed to replay joins. Use all kernel launches in this worker."""
    ranges = db.execute(
        """
        SELECT coalesce(nullif(n.text,''),s.value) AS tag,n.start,n.end,n.globalTid
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE substr(coalesce(nullif(n.text,''),s.value),1,?)=? AND n.end IS NOT NULL
        ORDER BY n.start,n.end,tag""",
        (len(PREFIX), PREFIX),
    ).fetchall()
    if not ranges or len({r[3] >> 24 for r in ranges}) != 1:
        raise ValueError("No marked batches or more than one worker")
    proc = ranges[0][3] >> 24
    kernels = db.execute(
        """
        SELECT globalPid, correlationId, start, end, streamId, graphId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE (globalPid>>24)=? ORDER BY start,end,streamId,correlationId""",
        (proc,),
    ).fetchall()
    launches = db.execute(
        """
        SELECT r.globalTid, r.correlationId, r.start, r.end, r.returnValue, s.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE (r.globalTid>>24)=? AND r.correlationId IN (
            SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE (globalPid>>24)=?)
        ORDER BY r.start,r.end,r.globalTid,r.correlationId""",
        (proc, proc),
    ).fetchall()
    return dict(schema="batch-launch-v1", ranges=ranges, launches=launches, kernels=kernels)


def union_ns(intervals, clip=None):
    """Count simultaneous kernels once, even across CUDA streams."""
    last = None
    total = 0
    for a, b in sorted(intervals):
        if type(a) is not int or type(b) is not int or b < a:
            raise ValueError("Invalid interval")
        if clip is not None:
            a, b = max(a, clip[0]), min(b, clip[1])
        if b <= a:
            continue
        total += max(0, b - max(a, last if last is not None else a))
        last = max(last, b) if last is not None else b
    return total


def join(trace):
    if trace.get("schema") != "batch-launch-v1":
        raise ValueError("Unrecognized worker capture")
    periods = trace["ranges"]
    if not periods or not trace["kernels"] or not trace["launches"]:
        raise ValueError("Incomplete GPU evidence")
    proc = periods[0][3] >> 24
    previous = -1
    for i, (tag, start, end, tid) in enumerate(periods):
        if tag != label(i) or tid >> 24 != proc or not 0 <= previous + 1 <= start < end:
            raise ValueError("Missing, unordered or overlapping execution ranges")
        previous = end - 1
    by = {}
    for tid, corr, start, end, status, api in trace["launches"]:
        key = tid >> 24, corr
        if key in by or key[0] != proc or status != 0 or start > end or not isinstance(api, str):
            raise ValueError("Ambiguous or unsuccessful CUDA API correlation")
        matching = [tag for tag, a, b, t in periods if tid == t and a <= start <= end <= b]
        if len(matching) > 1:
            raise ValueError("Ambiguous NVTX owner")
        by[key] = (matching[0] if matching else None, start, api)
    selected = defaultdict(list)
    found = set()
    for pid, corr, start, end, stream, graph in trace["kernels"]:
        key = pid >> 24, corr
        if pid & MASK or key not in by or start > end or start < by[key][1]:
            raise ValueError("Kernel lacking a consistent same-process launch")
        tag, _, api = by[key]
        found.add(key)
        selected[tag].append((start, end, corr, api, stream, graph))
    if set(by) != found:
        raise ValueError("Dangling kernel-launch reference")
    return selected


def verify_batches(steps, batches, trace, mapping):
    header, *calls = batches
    if header["worker"] != WORKER or type(header["pid"]) is not int:
        raise ValueError("Wrong traced worker")
    schedules = [s for s in steps[1:] if sum(s["assigned"].values())]
    low, high = mapping["clock_offset_ns"]
    if low > high:
        raise ValueError("Invalid clock offset")
    for i, (plan, call, event) in enumerate(zip(schedules, calls, trace["ranges"], strict=True)):
        tag, begin, end, tid = event
        if (
            call["label"] != tag
            or tag != label(i)
            or call["assigned"] != plan["assigned"]
            or not plan["end_ns"] <= call["start_ns"] <= call["end_ns"]
            or header["pid"] != ((tid >> 24) & MASK)
            or call["thread"] != tid & MASK
            or begin < call["start_ns"] + low
            or end > call["end_ns"] + high
        ):
            raise ValueError("Worker launch, clock, assignment or identity differs")
    return calls


def analyze(folder, sample, mapping, trace):
    steps = read_jsonl(folder / "steps.jsonl")
    batches = read_jsonl(folder / "batches.jsonl")
    correlate(folder / "steps.jsonl", sample, mapping)
    calls = verify_batches(steps, batches, trace, mapping)
    selected = join(trace)
    [prime, observer, target] = [item[0] for item in sample["identity"]]
    linked = []
    all_target = []
    passive = []
    per_batch = []
    for i, call in enumerate(calls):
        a = call["assigned"]
        tag = call["label"]
        entries = selected.get(tag, [])
        start, end = trace["ranges"][i][1:3]
        if not entries or set(a) - {prime, observer, target}:
            raise ValueError("Unattributed marked batch or unrelated request")
        kernels = [r[:2] for r in entries]
        busy = union_ns(kernels)
        if a.get(target):
            all_target += kernels
            per_batch.append(busy)
        if not a.get(target) and not a.get(prime) and a.get(observer) == 1:
            passive.append(busy)
        linked.append(
            dict(
                batch=i,
                prime_tokens=a.get(prime, 0),
                observer_tokens=a.get(observer, 0),
                target_tokens=a.get(target, 0),
                cpu_range_ms=(end - start) / 1e6,
                launch_calls=len({e[2] for e in entries}),
                kernels=len(entries),
                graph_kernels=sum(bool(e[5]) for e in entries),
                streams=len({k[4] for k in entries}),
                finish_after_range=sum(e[1] > end for e in entries),
                kernel_sum_ms=sum(b - a for a, b in kernels) / 1e6,
                kernel_union_ms=busy / 1e6,
                first_kernel_ns=min(a for a, b in kernels),
                last_kernel_ns=max(b for a, b in kernels),
            )
        )
    if (
        not passive
        or not all_target
        or sum(r["target_tokens"] for r in linked) != sample["expected_local_tokens"]
    ):
        raise ValueError("Missing observer or target work")
    rows = [r for r in linked if r["target_tokens"]]
    low, high = mapping["clock_offset_ns"]
    host = mapping["host_ns"]
    certain = possible = None
    if "post_peak_start" in host:
        a, b = host["post_peak_start"], host["post_peak_end"]
        certain = union_ns(all_target, (a + high, b + low)) / 1e6
        possible = union_ns(all_target, (a + low, b + high)) / 1e6
    result = dict(
        arm=sample["arm"],
        blocks=sample["blocks"],
        budget=sample["budget"],
        usable=sample["usable"],
        observer_status=sample["probes"][0]["status"],
        ttft_ms=sample["ttft_ms"],
        post_peak_ms=sample["probes"][0]["post_peak_ms"],
        assignments=" ".join(str(r["target_tokens"]) for r in rows),
        target_steps=len(rows),
        shared_steps=sum(r["observer_tokens"] > 0 for r in rows),
        target_batches_kernel_union_ms=union_ns(all_target) / 1e6,
        largest_target_batch_union_ms=max(per_batch) / 1e6,
        target_batches_kernels=len(all_target),
        target_batches_graph_kernels=sum(r["graph_kernels"] for r in rows),
        observer_only_median_ms=median(passive) / 1e6,
        target_union_in_peak_certain_ms=certain,
        target_union_in_peak_possible_ms=possible,
        worker_kernels=len(trace["kernels"]),
        unassigned_kernels=len(selected.get(None, [])),
        markers=len(calls),
        clock_width_ms=(high - low) / 1e6,
    )
    return result, linked
