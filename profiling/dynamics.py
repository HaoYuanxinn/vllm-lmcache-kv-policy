"""After-the-fact diagnostics for natural traffic. They never select the main policy or pass rule."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from benchmark.mixed import idle
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import dump, read
from policy.core import Features
from profiling import objectives
from profiling.calibrate import selectors
from profiling.protocol import groups
from profiling.stats import quantile, write_csv
from profiling.study import inspect, paired_intervals


def timing(rows, origin):
    """Summarize the client's view of overlapping streams. No assumption of GPU co-execution."""
    started = sorted(r["sent_ns"] for r in rows)
    first = sorted(r["first_ns"] for r in rows)
    ended = sorted(r["end_ns"] for r in rows)
    for r in rows:
        s, f, last, e = (r[k] for k in ("sent_ns", "first_ns", "last_ns", "end_ns"))
        schedule = origin + r["offset_ns"]
        if not origin <= s <= f <= last <= e or r["output_n"] < 2:
            raise ValueError(f"Bad streaming timestamps for {r['id']}")
        for key, value in (
            ("ttft_ms", (f - s) / 1e6),
            ("tpot_ms", (last - f) / (r["output_n"] - 1) / 1e6),
            ("late_ms", (s - schedule) / 1e6),
        ):
            if abs(value - r[key]) > 1e-6:
                raise ValueError(f"Inconsistent {key} for {r['id']}")
        if r["scheduled_ns"] != schedule or not r["ok"]:
            raise ValueError("Schedule or completion lost")
        # In-flight streams use [send, end). Ties are treated as simultaneous.
        yield dict(
            duration_ns=e - s,
            scheduled_ttft_ms=(f - schedule) / 1e6,
            active=bisect_right(started, s) - bisect_right(ended, s),
            already_streaming=bisect_right(first, s) - bisect_right(ended, s) - int(s == f),
        )


def classify(r, slo):
    a = r["ttft_ms"] <= slo["ttft_ms"]
    b = r["tpot_ms"] <= slo["tpot_ms"]
    return {
        (True, True): "pass",
        (False, True): "ttft",
        (True, False): "tpot",
        (False, False): "both",
    }[(a, b)]


def opportunity(job):
    if not job["plans"]:
        return None
    p = job["plans"][0]
    if "disk" not in p:
        return None
    x = Features(p["searched"], p["memory"], p["full"], p["disk"])
    return x if x.disk else None


def snapshot(r, point, seed, arm, policies, slo):
    offers = []
    for j in r.get("jobs", ()):
        x = opportunity(j)
        if x is None:
            continue
        first = j["plans"][0]
        f, reason = policies["F"].choose(x)
        g = policies["G"].choose(x)[0]
        offers.append(
            dict(
                searched=x.searched,
                memory=x.memory,
                full=x.full,
                disk=x.disk,
                key=x.key,
                actual=first["action"],
                reason=first["reason"],
                F=f,
                F_reason=reason,
                G=g,
                job=j["job"],
                attempts=len(j["plans"]),
            )
        )
    jobs = r.get("jobs", [])
    return dict(
        seed=seed,
        arm=arm,
        id=r["id"],
        index=r["index"],
        phase=r["phase"],
        kind=r["kind"],
        doc=r["doc"],
        shared=r["shared"],
        output_n=r["output_n"],
        prompt_n=r["prompt_n"],
        cached=r["cached"],
        ttft_ms=r["ttft_ms"],
        tpot_ms=r["tpot_ms"],
        late_ms=r["late_ms"],
        slo=classify(r, slo),
        scheduled_pass=point["scheduled_ttft_ms"] <= slo["ttft_ms"]
        and r["tpot_ms"] <= slo["tpot_ms"],
        offers=offers,
        loaded_bytes=sum(j["submitted_bytes"] for j in jobs),
        lookup_ms=[j["lookup_ms"] for j in jobs],
        **point,
    )


def pressure(load, arm, rows, elapsed):
    count = Counter(r["slo"] for r in rows)
    offers = [x for r in rows for x in r["offers"]]

    def values(field):
        return [r[field] for r in rows]

    return dict(
        load=load,
        arm=arm,
        n=len(rows),
        pass_both=count["pass"],
        miss_ttft_only=count["ttft"],
        miss_tpot_only=count["tpot"],
        miss_both=count["both"],
        mean_inflight=sum(values("duration_ns")) / 1e9 / elapsed,
        peak_inflight=max(values("active")),
        p95_inflight_at_send=quantile(values("active"), 0.95),
        p95_streaming_at_send=quantile(values("already_streaming"), 0.95),
        approx_client_ms_p95=quantile(values("scheduled_ttft_ms"), 0.95),
        scheduled_goodput=sum(values("scheduled_pass")) / elapsed,
        lag_over_50_ms=sum(v > 50 for v in values("late_ms")),
        offer_jobs=len(offers),
        offer_requests=sum(bool(r["offers"]) for r in rows),
        l2_only_suffix=sum(x["disk"] == x["full"] - x["memory"] for x in offers),
        bridge=sum(x["disk"] < x["full"] - x["memory"] for x in offers),
        F_unknown=sum(x["F_reason"] == "unknown" for x in offers),
        F_G_differ_same_snapshot=sum(x["F"] != x["G"] for x in offers),
        actual_disk_requests=sum(v > 0 for v in values("loaded_bytes")),
    )


def contrast(load, ref, treatment):
    """Pair only exogenous request identities. Cache state and outstanding work can differ."""
    counts = Counter()
    for a, b in zip(ref, treatment, strict=True):
        if (a["seed"], a["id"], a["index"]) != (b["seed"], b["id"], b["index"]):
            raise ValueError("Unpaired requests")
        key = (
            ("both_pass" if b["slo"] == "pass" else "reference_only")
            if a["slo"] == "pass"
            else ("F_only" if b["slo"] == "pass" else "both_miss")
        )
        counts[key] += 1

        def features(row):
            return [
                tuple(x[k] for k in ("searched", "memory", "full", "disk")) for x in row["offers"]
            ]

        x, y = features(a), features(b)
        if x or y:
            if x != y:
                counts["differing_offer"] += 1
            elif [o["actual"] for o in a["offers"]] != [o["actual"] for o in b["offers"]]:
                counts["same_features_new_action"] += 1
            else:
                counts["same_features_same_action"] += 1
        else:
            counts["neither_offer"] += 1
    return dict(
        load=load,
        reference=ref[0]["arm"],
        policy="F",
        n=len(ref),
        **{
            k: counts[k]
            for k in (
                "both_pass",
                "F_only",
                "reference_only",
                "both_miss",
                "neither_offer",
                "differing_offer",
                "same_features_same_action",
                "same_features_new_action",
            )
        },
    )


def breakdown(load, ref, treatment):
    """Keep pre-assigned slices separate from post-treatment opportunity strata."""
    strata = defaultdict(list)
    for lhs, rhs in zip(ref, treatment, strict=True):
        if any(lhs[k] != rhs[k] for k in ("seed", "index", "id", "kind", "output_n")):
            raise ValueError("Changed exogenous slice")
        observed = int(bool(lhs["offers"])) + int(bool(rhs["offers"]))
        for key, value in (
            ("kind", lhs["kind"]),
            ("output", str(lhs["output_n"])),
            ("observed_offer", ("neither", "one", "both")[observed]),
        ):
            strata[key, value].append((lhs, rhs))
    details = []
    for (key, value), pairs in sorted(strata.items()):
        a, b = zip(*pairs, strict=True)
        totals = contrast(load, a, b)
        details.append(
            dict(
                axis=key,
                subset=value,
                **totals,
                net_pass_F=totals["F_only"] - totals["reference_only"],
                ref_tpot_p95=quantile([r["tpot_ms"] for r in a], 0.95),
                F_tpot_p95=quantile([r["tpot_ms"] for r in b], 0.95),
                ref_ttft_p95=quantile([r["ttft_ms"] for r in a], 0.95),
                F_ttft_p95=quantile([r["ttft_ms"] for r in b], 0.95),
            )
        )
    return details


def examples(base, chosen):
    """Select representative traces for the report. Do not estimate regret from an outlier."""
    pairs = list(zip(base, chosen, strict=True))
    cases = {}
    for how in (
        "first_both_offer",
        "first_different_action",
        "first_only_reference_pass",
        "first_only_F_pass",
        "first_after_switch",
    ):
        for a, b in pairs:
            if how == "first_both_offer":
                ok = bool(a["offers"] and b["offers"])
            elif how == "first_different_action":
                ok = bool(contrast(None, [a], [b])["same_features_new_action"])
            elif how == "first_only_reference_pass":
                ok = a["slo"] == "pass" and b["slo"] != "pass"
            elif how == "first_only_F_pass":
                ok = a["slo"] != "pass" and b["slo"] == "pass"
            else:
                ok = a["phase"] == 1
            if ok:
                cases[how] = [a, b]
                break
    return cases


def sensitivity(arms, plan):
    """Post hoc checks. The single preregistered interval remains in paired.csv."""
    interested = {k: arms[k] for k in ("C", "F", "G")}
    reps = []
    for length in (25, 100, 250):
        settings = dict(plan, block_size=length)
        reps.extend(
            dict(change="block_length", block=length, **row)
            for row in paired_intervals(interested, settings)
        )
    from_schedule = {}
    for k, group in interested.items():
        from_schedule[k] = [replace(o, rows=[(r[0] + r[2], *r[1:]) for r in o.rows]) for o in group]
    reps.extend(
        dict(change="from_scheduled_time", block=plan["block_size"], **row)
        for row in paired_intervals(from_schedule, plan)
    )
    for skipped in (o.seed for o in arms["F"]):
        point = {
            k: quantile([r[0] for o in group if o.seed != skipped for r in o.rows], 0.95)
            for k, group in interested.items()
        }
        for k in ("C", "G"):
            reps.append(
                dict(
                    change=f"omit_{skipped}",
                    block=None,
                    reference=k,
                    policy="F",
                    ref_minus_policy_ms=point[k] - point["F"],
                    lo_ms=None,
                    hi_ms=None,
                    relative_reduction=1 - point["F"] / point[k],
                    seed_wins=None,
                )
            )
    return reps


def io_stats(load, arm, windows):
    """Achieved mixed traffic, with a distinct scale for overlapping individual jobs."""
    jobs = [
        j for _, _, rows in windows for r in rows for j in r.get("jobs", ()) if j["submitted_bytes"]
    ]
    elapsed = sum(w["elapsed_s"] + w["drain_s"] for _, w, _ in windows)
    reads = sum(j["submitted_bytes"] for j in jobs)
    store_requests = sum(
        (s["events"] or {}).get("metrics", {}).get("L2_STORE_SUBMITTED.total_bytes", 0)
        for s, _, _ in windows
    )
    writes = sum(
        (s["events"] or {}).get("metrics", {}).get("L2_STORE_COMPLETED.bytes_transferred", 0)
        for s, _, _ in windows
    )
    rates = []
    cells = defaultdict(list)
    for job in jobs:
        n = job["loaded_objects"]
        delay = job["load_to_result_ms"]
        if not delay or delay <= 0 or job["submitted_bytes"] != n * CHUNK * KV_BYTES:
            raise ValueError("Inconsistent L2 completion interval")
        rates.append(job["submitted_bytes"] / 2**20 * 1000 / delay)
        cells[n].append(delay)
    host = Counter()
    for _, w, _ in windows:
        host.update(w["host_drained"])
    summary = dict(
        load=load,
        arm=arm,
        elapsed_and_drain_s=elapsed,
        read_jobs=len(rates),
        achieved_read_mib_s=reads / 2**20 / elapsed,
        submitted_write_mib_s=store_requests / 2**20 / elapsed,
        achieved_write_mib_s=writes / 2**20 / elapsed,
        device_read_mib_s=host["read_bytes"] / 2**20 / elapsed,
        device_write_mib_s=host["write_bytes"] / 2**20 / elapsed,
        per_job_mib_s_p50=quantile(rates, 0.5) if rates else None,
        per_job_mib_s_p05=quantile(rates, 0.05) if rates else None,
    )
    details = [
        dict(
            load=load,
            arm=arm,
            objects=n,
            mib=n * CHUNK * KV_BYTES / 2**20,
            count=len(ms),
            load_to_result_ms_p50=quantile(ms, 0.5),
            load_to_result_ms_p95=quantile(ms, 0.95),
        )
        for n, ms in sorted(cells.items())
    ]
    return summary, details


def render(folders, cfg, out):
    protocol = read(cfg / "protocol.json")
    policies = selectors(read(cfg / "selection.json"), read(cfg / "cost.json"))
    out.mkdir(parents=True, exist_ok=True)
    table, shift, cases, checks, buckets = [], [], {}, [], Counter()
    traffic, latencies, slices = [], [], []
    curves, sweep_checks, joint = [], [], []
    for folder in folders:
        load, arms, _ = inspect(folder, protocol, cfg)
        if str(load) in cases:
            raise ValueError("Duplicate load")
        data = defaultdict(list)
        windows = defaultdict(list)
        elapsed = Counter()
        merged_pairs = set()
        for _, summary, window, rows, _ in groups(folder):
            if not idle(window["pre"]) or not idle(window["post"]):
                raise ValueError("Outstanding MP work at window boundary")
            arm = summary["arm"]
            # Keep just disk events, not every token interval from all 21,000 requests.
            retained = [
                {k: j[k] for k in ("loaded_objects", "load_to_result_ms", "submitted_bytes")}
                for r in rows
                for j in r.get("jobs", ())
                if j["submitted_bytes"]
            ]
            windows[arm].append((summary, window, [{"jobs": retained}]))
            elapsed[arm] += window["elapsed_s"]
            for r, obs in zip(rows, timing(rows, window["first_ns"]), strict=True):
                if arm in {"C", "F"} and r["merged"]:
                    merged_pairs.add((summary["seed"], r["index"]))
                one = snapshot(r, obs, summary["seed"], arm, policies, protocol["slo"])
                data[arm].append(one)
                for x in one["offers"]:
                    buckets[
                        (
                            load,
                            arm,
                            x["searched"],
                            x["memory"],
                            x["full"],
                            x["disk"],
                            x["F"],
                            x["F_reason"],
                            x["G"],
                            x["actual"],
                        )
                    ] += 1
        for arm, rows in sorted(data.items()):
            rows.sort(key=lambda r: (r["seed"], r["index"]))
            table.append(pressure(load, arm, rows, elapsed[arm]))
            rates, cells = io_stats(load, arm, windows[arm])
            traffic.append(rates)
            latencies.extend(cells)
        cases[str(load)] = {}
        display, checks_at_load = objectives.sensitivity(
            load, data, arms, merged_pairs, protocol["slo"]
        )
        curves.extend(display)
        sweep_checks.extend(checks_at_load)
        duration = {k: sum(w["last_ns"] - w["first_ns"] for _, w, _ in windows[k]) for k in "CFG"}
        if any(abs(duration[k] - elapsed[k] * 1e9) > 0.5 for k in duration):
            raise ValueError("Window timestamps disagree with elapsed seconds")
        times = {k: [(r["ttft_ms"], r["tpot_ms"]) for r in data[k]] for k in "CFG"}
        joint.extend(dict(load=load, **r) for r in objectives.joint_sweep(times, duration))
        for ref in ("C", "G"):
            shift.append(contrast(load, data[ref], data["F"]))
            slices.extend(breakdown(load, data[ref], data["F"]))
            cases[str(load)][ref] = examples(data[ref], data["F"])
        if load == protocol["primary"]["load"]:
            checks = sensitivity(arms, protocol["paired_bootstrap"])
    write_csv(out / "pressure.csv", table)
    objectives.save(out, curves, sweep_checks, protocol["slo"])
    write_csv(out / "slo_joint.csv", joint)
    write_csv(out / "traffic.csv", traffic)
    if latencies:
        write_csv(out / "load_intervals.csv", latencies)
    write_csv(out / "slo_pairs.csv", shift)
    write_csv(out / "slo_breakdown.csv", slices)
    fields = ("load", "arm", "searched", "memory", "full", "disk", "F", "F_reason", "G", "actual")
    if buckets:
        write_csv(
            out / "opportunities.csv",
            [dict(zip(fields, k, strict=True), n=n) for k, n in sorted(buckets.items())],
        )
    if checks:
        write_csv(out / "sensitivity.csv", checks)
    dump(out / "examples.json", cases)
    return len(table), sum(r["n"] for r in table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--config-dir", default=Path("configs"), type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print("Verified arm/load pairs and requests:", render(a.folders, a.config_dir, a.out))
