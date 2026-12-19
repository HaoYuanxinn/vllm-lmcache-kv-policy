"""Aggregate completed open-loop runs. Pair by request identity, never by wall time."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark.mixed import ARMS as MODES
from benchmark.mixed import config as service_config
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read, spec_id
from policy.core import Features
from profiling.calibrate import selectors
from profiling.evidence import read_jsonl
from profiling.protocol import GPU_BYTES, automatic_budget, groups
from profiling.stats import quantile, write_csv
from profiling.writeback import audit_receipts

GIB = 2**30
SLICE = ("hot", "tail", "new")


@dataclass
class Observation:
    seed: int
    arm: str
    seconds: float
    rows: list
    counts: Counter
    decisions: Counter
    native_us: list
    extra_us: list
    extra_disk_us: list
    itl: list
    trace: bool
    capacity: int
    observed: bool = True


def decisions(r, selector, counts, times, choices):
    """The first plan describes the original choice. All invocations incur CPU time."""
    for j in r.get("jobs", ()):
        counts["jobs"] += 1
        counts["planned_objects"] += j["requested"]
        counts["complete_l1"] += j["l1"]
        counts["complete_l2"] += j["l2"]
        counts["submitted"] += j["submitted_bytes"]
        counts["loaded"] += (j["loaded_objects"] or 0) * CHUNK * KV_BYTES
        counts["failed_objects"] += j["failed_objects"] or 0
        if j["cells"] != j["l1"] + j["l2"]:
            raise ValueError(f"Unreconciled cells for {r['id']}")
        for i, plan in enumerate(j["plans"]):
            if "extra_ns" not in plan:
                counts["unsupported"] += 1
                continue
            times[0].append(plan["native_ns"] / 1e3)
            times[1].append(plan["extra_ns"] / 1e3)
            x = Features(*(plan[k] for k in ("searched", "memory", "full", "disk")))
            if selector and selector.choose(x) != (plan["action"], plan["reason"]):
                raise ValueError(f"Unexpected online policy choice {r['id']} {x}")
            if x.disk:
                times[2].append(plan["extra_ns"] / 1e3)
            if i == 0:
                counts["initial_plans"] += 1
                choices[plan["reason"]] += 1
                if x.disk:
                    counts["offers"] += 1
                    counts["bridge"] += int(x.disk < x.extra)
                    counts["declined"] += int(plan["action"] == "memory")
                    counts["unknown"] += int(plan["reason"] == "unknown")
                    counts["candidate_B"] += x.disk * CHUNK * KV_BYTES
                    counts["saved_candidate_B"] += (
                        (plan["action"] == "memory") * x.disk * CHUNK * KV_BYTES
                    )
            elif x.disk:
                counts["later_disk_plans"] += 1
    for t in r.get("transfers", ()):
        counts[t["direction"] + "_bytes"] += t["bytes"]
        counts[t["direction"] + "_tokens"] += t["tokens"]


def observe(summary, window, rows, cfg, slo, policy=None):
    engine = window["engine"]
    counts = Counter(
        n=len(rows),
        errors=window["errors"],
        timeouts=window["timeouts"],
        preemptions=engine["num_preemptions_total"],
        gpu=engine["local_cache_hit"],
        mp=engine["external_kv_transfer"],
        compute=engine["local_compute"],
        host_read_B=window["host_drained"]["read_bytes"],
        host_write_B=window["host_drained"]["write_bytes"],
        host_window_read_B=window["host_window"]["read_bytes"],
        host_window_write_B=window["host_window"]["write_bytes"],
        drain_s=window["drain_s"],
        warm_s=window["warm_s"],
    )
    values, choices, times, intervals = [], Counter(), ([], [], []), []
    for phase in ("queue", "prefill"):
        name = f"request_{phase}_time_seconds_sum"
        if name in engine:
            counts[phase + "_s"] = engine[name]
    for r in rows:
        if r["scheduled_ns"] != window["first_ns"] + r["offset_ns"]:
            raise ValueError("Schedule does not match the server-side clock")
        lat, tpot = r["ttft_ms"], r["tpot_ms"]
        good = lat <= slo["ttft_ms"] and tpot <= slo["tpot_ms"]
        counts["prompt"] += r["prompt_n"]
        counts["output"] += r["output_n"]
        counts["merged"] += int(r["merged"])
        counts["good"] += int(good)
        if not r["merged"]:
            intervals.extend(r["itl_ms"])
        values.append((lat, tpot, r["late_ms"], good, r["kind"], r["phase"]))
        decisions(r, policy, counts, times, choices)
    if counts["prompt"] != counts["gpu"] + counts["mp"] + counts["compute"]:
        raise ValueError("Unbalanced prompt sources")
    observed = cfg["trace"] or cfg["tier"] == "native"
    if summary["events"] is not None:
        counts.update(audit_receipts(summary["events"], window))
        event = Counter(summary["events"]["metrics"])
        counts["l2_write_B"] = event["L2_STORE_COMPLETED.bytes_transferred"]
        counts["failed_writes"] = event["L2_STORE_COMPLETED.failed_count"]
        if (
            counts["submitted"] != event["L2_LOAD_TASK_SUBMITTED.total_bytes"]
            or counts["loaded"] != counts["submitted"]
            or counts["failed_objects"]
            or counts["failed_writes"]
        ):
            raise ValueError("MP and L2 completion totals differ")
    elif cfg["tier"] != "native" and cfg["trace"]:
        raise ValueError("Tracing enabled but missing data")
    return Observation(
        summary["seed"],
        summary["arm"],
        window["elapsed_s"],
        values,
        counts,
        choices,
        *times,
        intervals,
        cfg["trace"],
        summary["kv_tokens"],
        observed,
    )


def summary_row(obs, load, key, *, automatic=False, quantiles=None):
    counts, choices = Counter(), Counter()
    for o in obs:
        counts.update(o.counts)
        choices.update(o.decisions)
    caps = {o.capacity for o in obs}
    if len({o.arm for o in obs}) != 1 or (not automatic and len(caps) != 1):
        raise ValueError("Wrong comparison group")
    sec = sum(o.seconds for o in obs)
    samples = [r for o in obs for r in o.rows]
    n, total = len(samples), counts["prompt"]

    def mean_duration(phase):
        key = phase + "_s"
        return counts[key] * 1000 / n if all(key in o.counts for o in obs) else None

    def times(name):
        return [t for o in obs for t in getattr(o, name)]

    seen = all(o.observed for o in obs)

    def gib(name):
        return counts[name] / GIB if seen else None

    def qs(values, name, ps):
        if not values:
            return {f"{name}_p{p}": None for p in ps}
        probabilities = [p / 100 for p in ps]
        if quantiles is None:
            import numpy as np

            x = np.quantile(values, probabilities)
        else:
            x = quantiles(values, probabilities)
        return {f"{name}_p{p}": float(v) for p, v in zip(ps, x, strict=True)}

    return dict(
        load=load,
        arm=obs[0].arm,
        seed=key,
        n=n,
        kv_capacity=obs[0].capacity if len(caps) == 1 else None,
        **(dict(kv_min=min(caps), kv_max=max(caps)) if automatic else {}),
        **qs([v[0] for v in samples], "ttft_ms", (50, 95, 99)),
        ttft_mean_ms=sum(v[0] for v in samples) / n,
        engine_queue_mean_ms=mean_duration("queue"),
        engine_prefill_mean_ms=mean_duration("prefill"),
        **qs([v[1] for v in samples], "tpot_ms", (50, 95, 99)),
        **qs([v[2] for v in samples], "late_ms", (50, 95, 99)),
        **qs(times("itl"), "itl_ms", (50, 95, 99)),
        merged=counts["merged"],
        success=n,
        errors=counts["errors"],
        timeouts=counts["timeouts"],
        preemptions=counts["preemptions"],
        elapsed_s=sec,
        post_drain_s=counts["drain_s"],
        warm_s=counts["warm_s"],
        throughput=n / sec,
        output_tok_s=counts["output"] / sec,
        good=counts["good"],
        pass_fraction=counts["good"] / n,
        goodput=counts["good"] / sec,
        prompt=total,
        generated=counts["output"],
        gpu_hit=counts["gpu"],
        gpu_fraction=counts["gpu"] / total,
        mp_hit=counts["mp"],
        mp_fraction=counts["mp"] / total,
        compute=counts["compute"],
        compute_per_request=counts["compute"] / n,
        jobs=counts["jobs"] if seen else None,
        submitted_gib=gib("submitted"),
        loaded_gib=gib("loaded"),
        store_tasks=counts["write_tasks"] if seen else None,
        store_keys=counts["write_keys"] if seen else None,
        repeated_store_keys=counts["write_repeated_keys"] if seen else None,
        no_new_key_tasks=counts["write_zero_tasks"] if seen else None,
        mixed_store_tasks=counts["write_mixed_tasks"] if seen else None,
        store_submitted_gib=gib("write_submitted_B"),
        written_gib=gib("l2_write_B"),
        device_read_gib=counts["host_read_B"] / GIB,
        device_write_gib=counts["host_write_B"] / GIB,
        device_window_read_gib=counts["host_window_read_B"] / GIB,
        device_window_write_gib=counts["host_window_write_B"] / GIB,
        retrieve_gib=gib("retrieve_bytes"),
        store_gib=gib("store_bytes"),
        retrieve_tokens=counts["retrieve_tokens"] if seen else None,
        initial_plans=counts["initial_plans"],
        offers=counts["offers"],
        bridges=counts["bridge"],
        declined=counts["declined"],
        decline_fraction=counts["declined"] / counts["offers"] if counts["offers"] else None,
        unknown=counts["unknown"],
        fallback_fraction=counts["unknown"] / counts["offers"] if counts["offers"] else None,
        later_disk_plans=counts["later_disk_plans"],
        invocations=len(times("native_us")),
        **qs(times("native_us"), "native_us", (50, 99)),
        **qs(times("extra_us"), "extra_us", (50, 99)),
        **qs(times("extra_disk_us"), "extra_disk_us", (50, 99)),
    )


def paired_intervals(arms, settings, main="F"):
    """Paired two-stage bootstrap, stratified by hot-set phase with contiguous blocks."""
    import numpy as np

    size, draws = settings["block_size"], settings["draws"]
    rng = np.random.default_rng(settings["seed"])
    keys = sorted(arms)
    if main not in keys or len(keys) < 2:
        raise ValueError("Missing treatment or reference")
    seed_order = [o.seed for o in arms[main]]
    if any([o.seed for o in arms[k]] != seed_order for k in keys):
        raise ValueError("Unpaired seeds")
    if len(set(seed_order)) != len(seed_order):
        raise ValueError("Duplicate seeds")
    ttft = np.asarray([[[r[0] for r in o.rows] for o in arms[k]] for k in keys])
    _, num, length = ttft.shape
    if length % (2 * size) or num < 2:
        raise ValueError("Need an integral number of blocks in each half of each trajectory")
    half = length // 2 // size
    flat = ttft.reshape(len(keys), -1)
    point = np.quantile(flat, 0.95, axis=1)
    boot = np.empty((len(keys), draws))
    for first in range(0, draws, 64):
        n = min(64, draws - first)
        seed = rng.integers(0, num, size=(n, num, 1, 1))
        block = (
            rng.integers(0, half, size=(n, num, 2, half)) + np.arange(2)[None, None, :, None] * half
        )
        offset = seed * length + block * size
        idx = (offset[..., None] + np.arange(size)).reshape(n, -1)
        for a, values in enumerate(flat):
            boot[a, first : first + n] = np.quantile(values[idx], 0.95, axis=1)
    b = keys.index(main)
    out = []
    for a, key in enumerate(keys):
        if key == main:
            continue
        lo, hi = np.quantile(boot[a] - boot[b], [0.025, 0.975])
        out.append(
            dict(
                reference=key,
                policy=main,
                ref_minus_policy_ms=float(point[a] - point[b]),
                lo_ms=float(lo),
                hi_ms=float(hi),
                relative_reduction=1 - float(point[b] / point[a]),
                seed_wins=sum(
                    np.quantile(x, 0.95) > np.quantile(y, 0.95)
                    for x, y in zip(ttft[a], ttft[b], strict=True)
                ).item(),
            )
        )
    return out


def slice_rows(load, k, obs):
    result = []
    for name in SLICE:
        for phase in [0, 1, "both"]:
            rows = [
                r
                for o in obs
                for r in o.rows
                if r[4] == name and (phase == "both" or r[5] == phase)
            ]
            if rows:
                result.append(
                    dict(
                        load=load,
                        arm=k,
                        kind=name,
                        phase=phase,
                        n=len(rows),
                        ttft_p50=quantile([r[0] for r in rows], 0.5),
                        ttft_p95=quantile([r[0] for r in rows], 0.95),
                        tpot_p95=quantile([r[1] for r in rows], 0.95),
                        pass_fraction=sum(int(r[3]) for r in rows) / len(rows),
                    )
                )
    return result


def agreement(ref, rows):
    items = [(r["id"], r["prompt_sha256"], r["offset_ns"], r["output_ids"]) for r in rows]
    if ref is not None and ref != items:
        if len(ref) != len(items):
            raise ValueError("Different numbers of requests")
        i = next(i for i, (a, b) in enumerate(zip(ref, items, strict=True)) if a != b)
        earlier, current = ref[i], items[i]
        if earlier[:3] != current[:3]:
            raise ValueError(f"Request identity/order/arrival mismatch at index {i}")
        a, b = earlier[3], current[3]
        pos = next(
            (j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
        )
        raise ValueError(f"Greedy output mismatch at index {i}, token {pos + 1}, id={current[0]}")
    return items


def check_previous(attempt, steps, current, context, code):
    """Stop on a mismatch with a committed same-seed reference before starting the next arm."""
    run = attempt.parents[1]
    result = read(attempt / "result.json")
    for item in steps:
        if item["id"] == current["id"]:
            return
        group = run / item["id"]
        receipt = read(group / "complete.json")
        if receipt["signature"] != spec_id(dict(code=code, context=context, item=item)):
            raise ValueError("Completed group signature changed")
        if not receipt["attempt"].startswith("attempt-") or not receipt["attempt"][8:].isdigit():
            raise ValueError("Invalid attempt path")
        older = group / receipt["attempt"]
        previous = read(older / "result.json")
        if result["seed"] != previous["seed"] or result.get("profile", "original") != previous.get(
            "profile", "original"
        ):
            continue
        if (
            previous["trajectory"] != result["trajectory"]
            or previous["rate"] != result["rate"]
            or digest(older / "samples.jsonl") != receipt["hashes"]["samples.jsonl"]
        ):
            raise ValueError(f"Trajectory or reference changed for {current['id']}")
        reference = agreement(None, read_jsonl(older / "samples.jsonl"))
        agreement(reference, read_jsonl(attempt / "samples.jsonl"))
        return


def check_service(arm, cfg, config_dir, budget, *, l1_gib=8, batch_tokens=None):
    expected = asdict(
        service_config(arm, budget, l1_gib, False, config_dir, batch_tokens=batch_tokens)
    )
    if batch_tokens is not None and type(cfg.get("max_num_batched_tokens")) is not int:
        raise ValueError(f"Service mismatch for {arm}: missing or noninteger batch token budget")
    # The absolute model directory is different between the server and replay machines.
    if expected["table_path"] is not None:
        if (
            not cfg.get("table_path")
            or Path(cfg["table_path"]).name != Path(expected["table_path"]).name
        ):
            raise ValueError("Missing cost table path")
        expected["table_path"] = cfg["table_path"]
    if cfg != expected:
        changed = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"Service mismatch for {arm}: {changed}")


def inspect(folder, protocol, config_dir, extra=False, *, automatic=False):
    p = protocol
    manifest = read(folder / "manifest.json")
    ctx = manifest["context"]
    if digest(config_dir / "protocol.json") != ctx["protocol"]:
        raise ValueError("Changed protocol")
    load = "extra" if extra else ctx["load"]
    name = "auto80" if automatic else ("extras" if extra else f"main{load}")
    if automatic and (extra or load != 80 or manifest != automatic_budget(config_dir)):
        raise ValueError("Automatic sizing is an independent sensitivity experiment")
    if ctx["kv_bytes"] != (None if automatic else GPU_BYTES) or manifest != read(
        config_dir / (name + ".json")
    ):
        raise ValueError("Deployment differs from the frozen workload")
    rps = p["rates"]["80" if extra else str(load)]
    expected = (
        {"stock", "C", "untraced", "plain", "prefetch", "F", "G"} if extra else set(p["groups"])
    )
    if (
        digest(config_dir / "selection.json") != p["selection"]
        or digest(config_dir / "cost.json") != p["table"]
    ):
        raise ValueError("Changed frozen model or hyperparameters")
    policies = selectors(read(config_dir / "selection.json"), read(config_dir / "cost.json"))
    refs, traces, arms, seeds = {}, {}, defaultdict(list), ([41117] if extra else p["seeds"])
    capacity = None
    for ident, s, w, rows, cfg in groups(folder):
        arm, seed = s["arm"], s["seed"]
        check_service(arm, cfg, config_dir, ctx["kv_bytes"])
        if (
            arm not in expected
            or ident != f"{arm}-{seed}"
            or s["kv_tokens"] < 9216
            or seed not in seeds
            or s["rate"] != rps
            or cfg["eager"]
            or cfg["reset"]
            or not cfg["invariant"]
            or cfg["gpu_bytes"] != ctx["kv_bytes"]
            or cfg["l1_gib"] != ctx["l1_gib"]
            or (cfg["tier"], cfg["mode"]) != MODES[arm]
            or cfg["gpu"] != 0
            or arm == "F"
            and s["table_sha256"] != p["table"]
        ):
            raise ValueError(f"Unexpected stack, policy or trajectory in {ident}")
        capacity = capacity or s["kv_tokens"]
        if (not automatic and capacity != s["kv_tokens"]) or len(rows) != (
            350 if extra else p["n_per_seed"]
        ):
            raise ValueError("Different token budget or length")
        if traces.setdefault(seed, s["trajectory"]) != s["trajectory"]:
            raise ValueError("Warm and timed trajectory digest mismatch")
        try:
            refs[seed] = agreement(refs.get(seed), rows)
        except ValueError as exc:
            raise ValueError(f"{ident}: {exc}") from exc
        arms[arm].append(observe(s, w, rows, cfg, p["slo"], policies.get(arm)))
    if set(arms) != expected:
        raise ValueError(f"Missing groups {expected - set(arms)}")
    for arm in arms:
        arms[arm].sort(key=lambda o: o.seed)
        if [o.seed for o in arms[arm]] != sorted(seeds):
            raise ValueError("Incomplete seeds")
    proof = {
        str(seed): dict(
            n=len(values),
            tokens=sum(len(e[3]) for e in values),
            trajectory=traces[seed],
            agreement_sha256=spec_id(values),
        )
        for seed, values in refs.items()
    }
    return load, arms, proof


def assess(measures, diffs, protocol):
    rules = protocol["primary"]
    by_arm = {r["arm"]: r for r in measures if r["load"] == rules["load"]}
    comparisons = [
        d for d in diffs if d["load"] == rules["load"] and d["reference"] in rules["compare"]
    ]
    if set(d["reference"] for d in comparisons) != set(rules["compare"]):
        raise ValueError("Missing preregistered comparison")
    f = by_arm["F"]
    data = {}
    for d in comparisons:
        k = d["reference"]
        base = by_arm[k]
        tr, gr = f["tpot_ms_p95"] / base["tpot_ms_p95"], f["goodput"] / base["goodput"]
        data[k] = dict(
            ttft_significant=d["lo_ms"] > 0,
            tpot_ratio=tr,
            goodput_ratio=gr,
            pass_all=d["lo_ms"] > 0
            and tr <= rules["max_tpot_p95_ratio"]
            and gr >= rules["min_goodput_ratio"]
            and f["errors"] <= rules["max_errors"],
        )
    return dict(comparisons=data, passed=all(x["pass_all"] for x in data.values()))


def render(folders, config_dir, out, extras=False):
    protocol = read(config_dir / "protocol.json")
    measures, per_seed, diffs, slices, proof, decisions = [], [], [], [], {}, {}
    out.mkdir(exist_ok=True, parents=True)
    for folder in folders:
        load, arms, pg = inspect(folder, protocol, config_dir, extras)
        if str(load) in proof:
            raise ValueError("Repeated load")
        proof[str(load)] = pg
        decisions[str(load)] = {}
        for k, group in sorted(arms.items()):
            measures.append(summary_row(group, load, "pooled"))
            per_seed.extend(summary_row([o], load, o.seed) for o in group)
            slices.extend(slice_rows(load, k, group))
            decisions[str(load)][k] = dict(sum((o.decisions for o in group), Counter()))
            value = measures[-1]
            print(
                load,
                k,
                value["n"],
                *(
                    round(value[x], 3)
                    for x in ("ttft_ms_p95", "tpot_ms_p95", "goodput", "device_read_gib")
                ),
            )
        if not extras:
            diffs.extend(
                dict(load=load, **d) for d in paired_intervals(arms, protocol["paired_bootstrap"])
            )
    dump(out / "agreement.json", proof)
    dump(out / "decisions.json", decisions)
    write_csv(out / "summary.csv", measures)
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "segments.csv", slices)
    if diffs:
        write_csv(out / "paired.csv", diffs)
        if str(protocol["primary"]["load"]) in proof:
            result = assess(measures, diffs, protocol)
            dump(out / "verdict.json", result)
            print(result)
    return measures, diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extras", action="store_true")
    a = p.parse_args()
    render(a.folders, a.config_dir, a.out, a.extras)
