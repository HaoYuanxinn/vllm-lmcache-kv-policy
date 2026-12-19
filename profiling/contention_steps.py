"""Reconcile asynchronous host assignments against independent per-request prompt accounting."""

from collections import defaultdict
from statistics import fmean, median

from benchmark.contention import BUDGET
from benchmark.prompts import CHUNK
from policy.core import Features
from policy.steps import predicted_extra_steps
from profiling.dynamics import opportunity


def split(records, raw):
    header, *steps = records
    if header["base"] not in ("AsyncScheduler", "Scheduler") or type(header["pid"]) is not int:
        raise ValueError("Unexpected scheduler identity")
    index = {r["id"]: r for r in raw}
    if len(index) != len(raw):
        raise ValueError("Duplicate request in schedule")
    assigned = defaultdict(list)
    end = 0
    for i, step in enumerate(steps):
        a = step["assigned"]
        if not a or set(a) - index.keys() or not end <= step["start_ns"] <= step["end_ns"]:
            raise ValueError("Unknown or out-of-order scheduler record")
        end = step["end_ns"]
        if any(type(n) is not int or n < 0 for n in a.values()) or sum(a.values()) > BUDGET:
            raise ValueError("Bad shared token budget")
        for rid, n in a.items():
            if n:
                assigned[rid].append((i, step["start_ns"], end, n, sum(a.values()) - n))

    result = {}
    for rid, r in index.items():
        if type(r["cached"]) is not int or not 0 <= r["cached"] < r["prompt_n"]:
            raise ValueError("No usable per-request cache count")
        local = r["prompt_n"] - r["cached"]
        remaining = local
        pre, after, co = [], [], []
        numbers = []
        for i, a, b, n, other in assigned[rid]:
            if remaining:
                if not r["sent_ns"] <= a <= b <= r["first_ns"] or n > remaining:
                    raise ValueError("Scheduled prompt does not match first output")
                numbers.append(i)
                pre.append(n)
                co.append(other)
                remaining -= n
            else:
                if n != 1:
                    raise ValueError("Unexpected multi-token allocation after prefill")
                after.append(n)
        if remaining or len(after) < r["output_n"] - 1:
            raise ValueError("Incomplete prompt or decode accounting")
        result[rid] = dict(
            local=local,
            steps=len(pre),
            allocations=" ".join(map(str, pre)),
            shared_steps=sum(v > 0 for v in co),
            other=" ".join(map(str, co)),
            between=numbers[-1] - numbers[0] + 1 - len(pre),
            decode_steps=len(after),
            post_prompt_excess=len(after) - (r["output_n"] - 1),
        )
    return result


def account(rows, raw, records, engine, seed, arm):
    if engine["num_preemptions_total"]:
        raise ValueError("Preemption invalidates a simple split into prefill and decode")
    schedules = split(records, raw)
    if sum(schedules[r["id"]]["local"] for r in rows) != engine["local_compute"]:
        raise ValueError("Timed prompt totals disagree with engine metrics")
    for r in rows:
        suffix = r["prompt_n"] - CHUNK
        u, rem = divmod(suffix, CHUNK)
        canonical = Features(u + 1, 0, 1, 1)
        votes = [(x, j["plans"][0]["action"]) for j in r["jobs"] if (x := opportunity(j))]
        loads = sum(j["loaded_objects"] or 0 for j in r["jobs"])
        full = arm == "C" or arm == "V" and bool(u % 2)
        route = "full" if full else "memory"
        matched = (
            votes == [(canonical, route)]
            and r["cached"] == int(full) * CHUNK
            and loads == int(full)
        )
        yield dict(
            seed=seed,
            arm=arm,
            key=r["key"],
            id=r["id"],
            suffix=suffix,
            whole=u,
            remainder=rem,
            output=r["output_n"],
            cached=r["cached"],
            completed=loads,
            offers=len(votes),
            matched=matched,
            actions=" ".join(a for x, a in votes),
            predicted=predicted_extra_steps(canonical, BUDGET),
            ttft_ms=r["ttft_ms"],
            **schedules[r["id"]],
        )


def compare(observations):
    pairs = defaultdict(dict)
    for row in observations:
        group = pairs[row["seed"], row["id"]]
        if row["arm"] in group:
            raise ValueError("Duplicate arm in contention study")
        group[row["arm"]] = row
    for (seed, rid), group in pairs.items():
        if (
            set(group) != set("CEV")
            or len({(r["key"], r["suffix"], r["output"], r["predicted"]) for r in group.values()})
            != 1
        ):
            raise ValueError("Missing or mismatched contention arm")
        c, e, v = group["C"], group["E"], group["V"]
        delta = e["steps"] - c["steps"]
        yield dict(
            seed=seed,
            id=rid,
            key=c["key"],
            suffix=c["suffix"],
            output=c["output"],
            predicted=c["predicted"],
            matched=all(r["matched"] for r in group.values()),
            observed=delta,
            exact=delta == c["predicted"],
            shared=any(r["shared_steps"] for r in group.values()),
            **{
                k + "_" + name: r[name]
                for k, r in group.items()
                for name in ("steps", "ttft_ms", "allocations", "other")
            },
            C_minus_E_ms=c["ttft_ms"] - e["ttft_ms"],
            E_minus_V_ms=e["ttft_ms"] - v["ttft_ms"],
        )


def reduce_rows(pairs):
    for seed in [*sorted({r["seed"] for r in pairs}), "all"]:
        selected = [r for r in pairs if seed == "all" or seed == r["seed"]]
        for prediction in ("all", 0, 1):
            data = [r for r in selected if prediction == "all" or r["predicted"] == prediction]
            matched = [r for r in data if r["matched"]]
            yield dict(
                seed=seed,
                prediction=prediction,
                n=len(data),
                matched=len(matched),
                exact=sum(r["exact"] for r in matched),
                shared=sum(r["shared"] for r in matched),
                C_earlier_matched=sum(r["C_minus_E_ms"] < 0 for r in matched),
                C_minus_E_median_ms=median(r["C_minus_E_ms"] for r in matched) if matched else None,
                E_minus_V_mean_ms=fmean(r["E_minus_V_ms"] for r in data),
                E_minus_V_median_ms=median(r["E_minus_V_ms"] for r in data),
                V_earlier=sum(r["E_minus_V_ms"] > 0 for r in data),
            )
