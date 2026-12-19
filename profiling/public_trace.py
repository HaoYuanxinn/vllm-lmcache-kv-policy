"""Rebuild and evaluate public prefix trajectories on the pinned single-GPU service."""

from collections import Counter, defaultdict
from functools import partial

from benchmark.bailian import BUDGET, CAPACITY_K, check, load
from ops.batch import digest, dump, read
from ops.bundle import group_data
from ops.prepare_bailian import WARM, WINDOWS
from policy.core import Selector
from policy.exact import Exact
from policy.steps import Step512
from profiling.branches import linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.emissions import delivery_rows, delivery_summary, event_data, launch
from profiling.evidence import read_jsonl
from profiling.protocol import groups
from profiling.public_effects import allocation, paired_changes
from profiling.public_plan import CAP, PILOT, capacity_rate, deployments, design, pilot_rate
from profiling.public_stats import paired, verdict
from profiling.replay import reconstruct
from profiling.stats import quantile, write_csv
from profiling.study import observe, summary_row
from profiling.support import scan, total


def selector(arm, cfg):
    if arm == "C":
        return Selector()
    if arm in ("E", "T"):
        return Selector("threshold", threshold=2 if arm == "E" else 5)
    if arm == "V":
        return Step512()
    if arm == "U":
        return Exact(table=read(cfg / "exact.json"))
    raise ValueError("Unknown public arm")


def traffic(s, w, rows, trajectory, source):
    """The potential overlap refers only to previously submitted prompt blocks."""
    seconds = w["elapsed_s"]
    first = w["first_ns"]
    last = max(r["sent_ns"] for r in rows)
    active = sum(r["end_ns"] > last for r in rows)
    timed = trajectory[WARM:]
    potential = sum(r["prior_prompt_tokens"] for r in timed)
    inputs = sum(r["prompt_n"] for r in rows)
    engine = w["engine"]
    if (
        sum(engine[k] for k in ("local_cache_hit", "external_kv_transfer", "local_compute"))
        != inputs
        or seconds != (max(r["end_ns"] for r in rows) - first) / 1e9
        or active < 1
        or active > w["peak_clients"]
        or not 0 < seconds
        or w["drained_ns"] < w["last_ns"]
        or w["warm_n"] != WARM
    ):
        raise ValueError("Mismatched traffic accounting")
    volume = sum((j["loaded_objects"] or 0) for r in rows for j in r["jobs"])
    counts = Counter(s["events"]["metrics"])
    if volume != counts["L2_PREFETCH_LOAD_COMPLETED.loaded_count"]:
        raise ValueError("Completed load accounting changed")
    for r in rows:
        if r["sent_ns"] < first:
            raise ValueError("Measured response outside window")
    if s["concurrency"] is not None and w["peak_clients"] != CAPACITY_K:
        raise ValueError("Capacity run did not reach expected concurrency")
    span = (timed[-1]["source_ns"] - timed[0]["source_ns"]) / 1e9
    return dict(
        n=len(rows),
        first_line=timed[0]["source_line"],
        last_line=timed[-1]["source_line"],
        excluded_context=source["excluded"]["over_context"],
        excluded_single=source["excluded"]["one_token"],
        source_span_s=span,
        source_selected_req_s=(len(rows) - 1) / span,
        scaled_span_s=timed[-1]["offset_ns"] / 1e9 if s["rate"] else None,
        rate=s["rate"],
        elapsed_s=seconds,
        drain_s=w["drain_s"],
        warm_s=w["warm_s"],
        peak=w["peak_clients"],
        at_last=active,
        completed_rate=len(rows) / seconds,
        preemptions=engine["num_preemptions_total"],
        late_p95=quantile([r["late_ms"] for r in rows], 0.95) if s["rate"] else None,
        output_tokens=sum(r["output_n"] for r in rows),
        prompt_tokens=inputs,
        prior_16_tokens=potential,
        prior_256_requests=sum(r["prior_prompt_tokens"] >= 256 for r in timed),
        identical=sum(r["kind"] == "repeat" for r in timed),
        gpu_hit=engine["local_cache_hit"],
        external=engine["external_kv_transfer"],
        compute=engine["local_compute"],
        completed_cells=volume,
        actual_device_read=w["host_drained"]["read_bytes"],
        actual_device_write=w["host_drained"]["write_bytes"],
    )


def reports(meta, records, trajectory, answers, details, rules):
    for r, d, p in zip(records, answers, trajectory[WARM:], strict=True):
        yield dict(
            **meta,
            id=r["id"],
            key=r["key"],
            line=p["source_line"],
            input_tokens=r["prompt_n"],
            output_tokens=r["output_n"],
            prior_prompt_tokens=p["prior_prompt_tokens"],
            kind=p["kind"],
            cached_tokens=r.get("cached"),
            **allocation(r, rules),
            merged=r["merged"],
            late_ms=r["late_ms"],
            ttft_ms=r["ttft_ms"],
            tpot_ms=r["tpot_ms"],
            sse_ms=details[r["id"]]["sse_ms"],
            good=d["good"],
            planned_good=d["planned_good"],
        )


def strata(all_answers):
    for arm in sorted({r["arm"] for r in all_answers}):
        for lo, hi in [(2, 32), (33, 128), (129, 512), (513, 9215)]:
            rows = [r for r in all_answers if r["arm"] == arm and lo <= r["n"] <= hi]
            valid = [r for r in rows if r["sse_ms"] is not None]
            yield dict(
                arm=arm,
                output_lo=lo,
                output_hi=hi,
                answers=len(rows),
                measured=len(valid),
                merged=sum(r["merged"] for r in rows),
                good=sum(r["good"] for r in rows),
                over_100=sum(r["sse_ms"] > 100 for r in valid),
                peak_p95=quantile([r["sse_ms"] for r in valid], 0.95) if valid else None,
            )


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Changed public trace design")
    slo = plan["context"]["slo"]
    sources, signatures, pooled = set(), {}, defaultdict(list)
    answers, report, services, proofs, demands, states, coverage, bounds, delivery = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    actual = groups(directory, trajectory_check=partial(check, cfg=cfg))
    rules = {name: selector(name, cfg) for name in "ETUV"}
    decision = {}
    for dep, (ident, s, w, rows, settings) in zip(deployments(cfg, stage), actual, strict=True):
        trace, name, arm, rate = dep
        profile = "bailian-" + trace
        if (
            ident != f"{trace}-{name}-{arm}"
            or s["source"]["window"] != name
            or s["source"]["trace"] != trace
            or s["profile"] != profile
            or s["batch_tokens"] != BUDGET
            or s["arm"] != arm
            or s["rate"] != rate
            or s["concurrency"] != (CAPACITY_K if rate is None else None)
            or len(rows) != WINDOWS[name][-1]
            or s["table_sha256"] != (digest(cfg / "exact.json") if arm == "U" else None)
        ):
            raise ValueError("Wrong public replay job")
        base = directory / ident
        work = group_data(base, read(base / "complete.json"))
        model = launch(read(work / "stack.json"), cfg, arm, "client")
        code = read(work / "spec.json")["code"]
        sources.add((code, model, s["kv_tokens"]))
        proof = reconstruct(base, s, w, rows, settings)
        fingerprint = (
            s["trajectory"],
            proof["warm_input_output_sha256"],
            proof["input_output_sha256"],
        )
        if len(sources) != 1 or signatures.setdefault((trace, name), fingerprint) != fingerprint:
            raise ValueError("Inputs, generated tokens, capacity or service environment changed")
        meta = dict(trace=trace, window=name, arm=arm)
        proofs.append(
            dict(trace=trace, window=name, code=code, trajectory=s["trajectory"], **proof)
        )
        trajectory = read_jsonl(work / "trajectory.jsonl")
        details = event_data(work, "client", s, rows)
        source = load(cfg, trace, name)
        demand = traffic(s, w, rows, trajectory, source)
        demands.append(dict(**meta, **demand))
        offers = list(scan(rows, cfg, meta))
        states.extend(offers)
        coverage.append(dict(**meta, **total(offers)))
        if stage in (CAP, PILOT):
            decision[trace] = dict(**demand, **total(offers))
            if stage == CAP:
                capacity_rate(demand["n"], demand["elapsed_s"])
            else:
                pilot_rate(
                    rate,
                    demand["peak"],
                    demand["at_last"],
                    demand["preemptions"],
                    demand["late_p95"],
                )
        if rate is None:
            for r in rows:
                if any(p["action"] != "full" for j in r["jobs"] for p in j["plans"]):
                    raise ValueError("Unexpected capacity treatment")
            continue
        observed = observe(s, w, rows, settings, slo, selector(arm, cfg))
        pooled[arm].append(observed)
        services.append(
            dict(
                trace=trace,
                window=name,
                **summary_row([observed], rate, s["seed"], quantiles=linear_quantiles),
            )
        )
        bounds.extend(dict(**meta, **r) for r in answer_bounds(rows, w, slo))
        events = list(delivery_rows(meta, rows, details, slo))
        delivery.append(dict(**meta, **delivery_summary(events, w["elapsed_s"])))
        answers.extend(events)
        report.extend(reports(meta, rows, trajectory, events, details, rules))
    out.mkdir(exist_ok=True, parents=True)
    if stage not in (CAP, PILOT):
        service = {}
        for arm, observations in sorted(pooled.items()):
            all_service = summary_row(observations, rate, "all", quantiles=linear_quantiles)
            services.append(dict(trace=trace, window="all", **all_service))
            service[arm] = all_service
            events = [r for r in answers if r["arm"] == arm]
            delivery.append(
                dict(
                    trace=trace,
                    window="all",
                    arm=arm,
                    **delivery_summary(events, all_service["elapsed_s"]),
                )
            )
        limits = plan["context"]["guard"]
        decision = verdict(service, bounds, limits)
        write_csv(out / "sensitivity.csv", list(paired(pooled, service, limits)))
        write_csv(out / "strata.csv", list(strata(answers)))
        write_csv(out / "changes.csv", list(paired_changes(report)))
    dump(out / "decision.json", decision)
    for name, data in [
        ("proofs", proofs),
        ("traffic", demands),
        ("service", services),
        ("delivery", delivery),
        ("answers", report),
        ("bounds", bounds),
        ("support", coverage),
        ("states", states),
    ]:
        if data:
            write_csv(out / (name + ".csv"), data)
