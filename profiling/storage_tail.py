"""Decompose the conflicting mean and win counts on paired decisions. No row is trimmed."""

from collections import defaultdict
from statistics import fmean, median

from benchmark.prompts import CHUNK, KV_BYTES
from profiling.evidence import read_jsonl
from profiling.refinement_figures import records
from profiling.stats import quantile, write_csv

LOAD = "L2_LOAD_TASK"
STORE = "L2_STORE"
CELL = CHUNK * KV_BYTES


def match_tasks(events):
    """Instrumented task boundaries, not hardware timestamps. Use monotonic callback stamps.

    The native adapter can finish an operation before its event reaches the subscriber.
    A nonempty outstanding set here means reported by the event trace only.
    """
    active, seen = {}, set()
    by_job = defaultdict(list)
    for ev in sorted(
        (
            r
            for r in events
            if r["kind"] == "event"
            and r["event"]
            in {
                LOAD + "_SUBMITTED",
                LOAD + "_COMPLETED",
                STORE + "_SUBMITTED",
                STORE + "_COMPLETED",
            }
        ),
        key=lambda r: r["ns"],
    ):
        m = ev["meta"]
        kind, phase = ev["event"].rsplit("_", 1)
        key = kind, m["adapter_index"], m["task_id"]
        stamp = ev["ns"]
        if phase == "SUBMITTED":
            if key in seen or m["total_bytes"] != m["key_count"] * CELL or m["key_count"] <= 0:
                raise ValueError("Repeated task ID or unexpected task payload")
            seen.add(key)
            active[key] = dict(
                start_ns=stamp,
                request=m.get("request_id"),
                n=m["key_count"],
                other_reads=sum(k[0] == LOAD for k in active),
                writes=sum(k[0] == STORE for k in active),
            )
            continue
        if key not in active:
            raise ValueError("Completion without task start")
        task = active.pop(key)
        if kind == LOAD:
            rid = m["request_id"]
            if task["request"] != rid or type(rid) is not int:
                raise ValueError("Different prefetch at completion")
            by_job[rid].append(
                dict(
                    **task, end_ns=stamp, task=key[-1], duration_ms=(stamp - task["start_ns"]) / 1e6
                )
            )
    if active:
        raise ValueError("Unclosed task events")
    return dict(by_job)


def load_window(job, tasks):
    count = job["loaded_objects"] or 0
    parts = tasks.get(job["job"], [])
    if count != sum(r["n"] for r in parts) or count * CELL != job["submitted_bytes"]:
        raise ValueError("Failed or mismatched load")
    if not count:
        return None
    if len(parts) != 1:
        raise ValueError("Expected one adapter and one task for an isolated load")
    return parts[0]


def details(folder):
    """All timed C loads, including slow requests and long controls. Exclude primers and warm-ups."""
    path = folder / "raw" / folder.name
    for group in sorted(path.glob("C-*")):
        tasks = match_tasks(read_jsonl(group / "mp.jsonl"))
        for row in read_jsonl(group / "samples.jsonl"):
            [job] = row["jobs"]
            event = load_window(job, tasks)
            if (
                not event
                or not row["sent_ns"] <= event["start_ns"] <= event["end_ns"] <= row["end_ns"]
            ):
                raise ValueError("Missing isolated load or callback outside measurement")
            engine = row["engine"]
            yield dict(
                job=folder.name,
                seed=int(group.name.split("-")[1]),
                doc=row["doc"],
                prefetch=job["job"],
                task=event["task"],
                disk=event["n"],
                read_bytes=event["n"] * CELL,
                device_read_bytes=row["block"]["read_bytes"],
                read_ops=row["block"]["reads"],
                concurrent_loads=event["other_reads"],
                concurrent_stores=event["writes"],
                task_ms=event["duration_ms"],
                lookup_ms=job["lookup_ms"],
                queue_ms=engine["request_queue_time_seconds_sum"] * 1000,
                prefill_ms=engine["request_prefill_time_seconds_sum"] * 1000,
                ttft_ms=row["ttft_ms"],
            )


def disagreement(pairs, layouts, loads):
    """S-U on the same C/D pair. A positive delta favors U. Compare only the primary short set."""
    votes = {r["state"]: r for r in layouts if r["portion"] == "short"}
    by_doc = {r["doc"]: r for r in loads}
    for pair in pairs:
        if pair["portion"] != "short":
            continue
        doc = pair["doc"]
        v = votes[pair["state"]]
        load = by_doc[doc]
        if (
            float(pair["C_ms"]) != load["ttft_ms"]
            or int(pair["C_read"]) != load["read_bytes"]
            or pair["U_action"] != v["U"]
        ):
            raise ValueError("Inconsistent paired measurement")
        costs = {"memory": float(pair["D_ms"]), "full": load["ttft_ms"]}
        yield dict(
            **load,
            state=pair["state"],
            S=v["S"],
            U=v["U"],
            changed=int(v["S"] != v["U"]),
            D_ms=costs["memory"],
            S_minus_U_ms=costs[v["S"]] - costs[v["U"]],
        )


def sensitivity(rows):
    """Report signed totals, both tails and all leave-one-seed-out results."""
    if len({r["seed"] for r in rows}) < 2:
        raise ValueError("Leave-one-out requires multiple seeds")
    if any(not r["changed"] and r["S_minus_U_ms"] != 0 for r in rows):
        raise ValueError("The same action must reuse the same measurement")
    for omitted in [None, *sorted({r["seed"] for r in rows})]:
        selected = [r for r in rows if r["seed"] != omitted]
        dif = [r["S_minus_U_ms"] for r in selected if r["changed"]]
        yield dict(
            omit_seed="none" if omitted is None else omitted,
            n=len(selected),
            different=len(dif),
            U_wins=sum(v > 0 for v in dif),
            S_wins=sum(v < 0 for v in dif),
            ties=dif.count(0),
            U_saved_ms=sum(v for v in dif if v > 0),
            U_lost_ms=-sum(v for v in dif if v < 0),
            different_median_ms=median(dif) if dif else None,
            all_S_minus_U_ms=sum(dif) / len(selected),
        )


def render(fit, check, out):
    isolated = []
    for folder in (fit, check):
        observations = list(details(folder))
        for n in sorted({r["disk"] for r in observations}):
            sub = [r for r in observations if r["disk"] == n]
            delays = [r["task_ms"] for r in sub]
            isolated.append(
                dict(
                    job=folder.name,
                    disk=n,
                    n=len(sub),
                    task_p50_ms=median(delays),
                    task_p95_ms=quantile(delays, 0.95),
                    task_mean_ms=fmean(delays),
                    task_max_ms=max(delays),
                    read_ops_min=min(r["read_ops"] for r in sub),
                    read_ops_max=max(r["read_ops"] for r in sub),
                    concurrent_reads=sum(r["concurrent_loads"] > 0 for r in sub),
                    concurrent_stores=sum(r["concurrent_stores"] > 0 for r in sub),
                )
            )
    folder = check / "report"
    rows = list(
        disagreement(records(folder, "pairs.csv"), records(folder, "layouts.csv"), observations)
    )
    scores = list(sensitivity(rows))
    expected = {
        r["rule"]: float(r["mean_ms"])
        for r in records(folder, "scores.csv")
        if (r["portion"], r["seed"], r["source"]) == ("short", "all", "replay")
    }
    if abs(scores[0]["all_S_minus_U_ms"] - (expected["S"] - expected["U"])) > 1e-9:
        raise ValueError("Different primary replay cost")
    write_csv(out / "isolated-tasks.csv", isolated)
    write_csv(out / "disagreements.csv", rows)
    write_csv(out / "influence.csv", scores)
