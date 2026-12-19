"""Freeze explicit rates and comparison sets before the public trace replays."""

import argparse
import math
from pathlib import Path

from benchmark.bailian import BUDGET, CAPACITY_K, GPU_BYTES, L1, MAPPING, TIMEOUT, load
from ops.batch import digest, read
from ops.prepare_bailian import COMMIT, SCHEMA, WARM, WINDOWS
from profiling.calibrate import frozen_write
from profiling.protocol import manifest

CAP = "public-capacity"
PILOT = "public-pilot"
CHAT = "public-chat"
API = "public-api"
REPEATS = {"repeat-chat": CHAT, "repeat-api": API}
STAGES = (CAP, PILOT, CHAT, API, *REPEATS)
CAP_RATES = "public-load.json"
FINAL_RATES = "public-offer.json"
TRACES = {CAP: "AB", PILOT: "AB", CHAT: "A", API: "B"}
TESTS = ("test1", "test2", "test3", "test4")
METRICS = ("loaded_gib", "ttft_ms_p95", "tpot_ms_p95", "goodput")


def capacity_rate(n, seconds):
    """Keep headroom relative to the observed eight-client throughput, rounded down."""
    if n != WINDOWS["capacity"][-1] or seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Invalid closed-loop capacity window")
    rate = math.floor(0.75 * n / seconds * 1000) / 1000
    if rate <= 0:
        raise ValueError("Cannot schedule an empty offer")
    return rate


def pilot_rate(rate, peak, at_last, preemptions, late_p95):
    if not 0 <= late_p95 <= 50 or min(peak, at_last, preemptions) < 0 or peak < at_last:
        raise ValueError("Untrustworthy arrival clock or occupancy")
    protect = peak >= 32 or at_last >= 16 or preemptions > 0
    final = math.floor(rate * 800 + 1e-9) / 1000 if protect else rate
    if not math.isfinite(final) or final <= 0:
        raise ValueError("Invalid replay rate")
    return final


def arms_for(pilot, quantum):
    """Screen one challenger by paired isolated evidence and opportunities, never test outcomes."""
    if quantum["followup"] and pilot["V_diff_E"] and pilot["V_declines"]:
        return "CTEV"
    if pilot["U_diff_E"] and pilot["U_declines"]:
        return "CTEU"
    return "CTE"


def orders(arms):
    if arms not in ("CTE", "CTEV", "CTEU"):
        raise ValueError("Unexpected public comparison")
    if len(arms) == 3:
        return ("CTE", "TEC", "ECT", "ETC")
    return tuple("".join(arms[(j + i) % 4] for j in (0, 1, 3, 2)) for i in range(4))


def deployments(cfg, stage):
    if stage in REPEATS:
        original = list(deployments(cfg, REPEATS[stage]))
        for window in TESTS:
            pair = [d for d in original if d[1] == window and d[2] in ("C", "T")]
            yield from reversed(pair)
        return
    for t in TRACES[stage]:
        if stage == CAP:
            yield t, "capacity", "C", None
        elif stage == PILOT:
            yield t, "pilot", "C", read(cfg / CAP_RATES)["rates"][t]
        else:
            conditions = read(cfg / FINAL_RATES)["traces"][t]
            for window, order in zip(TESTS, orders(conditions["arms"]), strict=True):
                for arm in order:
                    yield t, window, arm, conditions["rate"]


def design(cfg, stage):
    if stage not in STAGES:
        raise ValueError("Unknown public stage")
    if stage in REPEATS:
        original = REPEATS[stage]
        path = cfg / (original + ".json")
        plan = design(cfg, original)
        if read(path) != plan:
            raise ValueError("Cannot repeat a different public study")
        # Inherit every input, guard and measurement option, including launch arguments.
        groups = {g["id"]: g for g in plan["groups"]}
        plan["groups"] = [groups[f"{t}-{w}-{a}"] for t, w, a, _ in deployments(cfg, stage)]
        ctx = plan["context"]
        ctx["files"][path.name] = digest(path)
        ctx.update(
            experiment="public-repeat-v1",
            phase=stage,
            candidates="Repeat only C and T, reversing their relative order in each window.",
            primary=(
                "Measurement repeat after viewing the first two chat windows. Apply the original "
                "service and strict streaming rules separately to this repeat. No promotion, "
                "retuning, new windows or pooling across rounds. Both sources must be shown."
            ),
            comparison=(
                "Require identical worker builds, inputs, warmup and generated token digests. "
                "Compare T-C within each round against C-C and T-T between rounds. "
                "Report reads, latency, goodput, qualification flips and 100 ms bounds in "
                "each paired window. Order, elapsed time and intervening arms are confounded."
            ),
        )
        return plan
    protocol = read(cfg / "confirm-protocol.json")
    if read(cfg / "selection.json")["threshold"] != 2 or protocol["threshold"] != 5:
        raise ValueError("Public thresholds must match the original frozen comparisons")
    refs = [
        "selection.json",
        "cost.json",
        "transfer-model.json",
        "exact.json",
        "confirm-protocol.json",
        "bailian/LICENSE.txt",
        "bailian/NOTICE.txt",
        "bailian/sources.json",
    ]
    if stage != CAP:
        refs.extend([CAP + ".json", CAP_RATES])
    if stage not in (CAP, PILOT):
        refs.extend([PILOT + ".json", "quantum-grid.json", FINAL_RATES])
    jobs = []
    for t, name, arm, rate in deployments(cfg, stage):
        load(cfg, t, name)
        refs.append(f"bailian/{t}-{name}.json")
        argv = ["-m", "benchmark.bailian", "--trace", t, "--window", name, "--arm", arm]
        if rate is not None:
            argv.extend(["--rate", str(rate)])
        n = WINDOWS[name][-1]
        jobs.append(
            dict(
                id=f"{t}-{name}-{arm}",
                argv=argv,
                samples=n,
                stall_s=1800,
                timeout_s=4200 if rate is None else max(3600, math.ceil(n / rate * 2 + 1800)),
                retries=0,
            )
        )
    return manifest(
        cfg,
        stage,
        jobs,
        dict(
            experiment="public-trace-v1",
            workload=SCHEMA,
            revision=COMMIT,
            mapping=MAPPING,
            files={f: digest(cfg / f) for f in sorted(set(refs))},
            gpu_bytes=GPU_BYTES,
            l1_gib=L1,
            batch_tokens=BUDGET,
            warm_documents=WARM,
            timeout_s=TIMEOUT,
            capacity_k=CAPACITY_K,
            slo=protocol["slo"],
            guard=protocol["guard"],
            thresholds={"E": 2, "T": 5},
            preparation=(
                "Use distinct row windows of anonymous 16-token block IDs. Synthetic inputs, "
                "no second chat template. Keep exact timed input and output lengths for "
                "input+output<=9216 and >=2 output tokens. Warm sequentially with one output."
            ),
            timing=(
                "Capacity at k=8. Per source take 75% of completed req/s rounded down to .001. "
                "Scale original relative timestamps by a single multiplier per window. "
                "Keep ties in source order. In a separate pilot reduce offered rate once by 20% "
                "if peak clients >=32 or concurrent requests at the last send >=16 or any preemption. "
                "Require pilot p95 send lag <=50 ms. No rate selection from the test."
            ),
            candidates=(
                "Always C, T and E. One additional rule only if it both declines and differs from E "
                "on at least one C pilot opportunity. Prefer V when it passes the independent "
                "quantum test. Otherwise use U if eligible. Shadow all decisions on every first plan."
            ),
            primary=(
                "Separate primary T versus C within A and B. Original five pooled service limits and "
                "for every window a strictly positive margin of T 100 ms guarded lower goodput "
                "minus C upper. No promotion if either trace fails. Secondary arms use identical limits. "
                "Also report actual SSE event silence, scheduled arrival, full drain, and output strata. "
                "Retain negative results. No claims of production generality."
            ),
            uncertainty=(
                "Show each window, every leave-one-window-out result and percentiles across "
                "all 4**4 paired whole-window resamples. These are sensitivity ranges. "
                "Windows from one source can be correlated."
            ),
        ),
    )


def rates(base, stage):
    """Derive each decision from precursors, without reading downstream results or writing files."""

    def decision(name):
        (folder,) = (p for p in base.glob("*-" + name) if (p / "verified.json").is_file())
        meta = read(folder / "verified.json")
        file = folder / "report" / "decision.json"
        if meta["job"] != folder.name or digest(file) != meta["reports"]["decision.json"]:
            raise ValueError("Changed precursor report")
        return read(file), digest(file)

    if stage == PILOT:
        cap, proof = decision(CAP)
        offered = {t: capacity_rate(cap[t]["n"], cap[t]["elapsed_s"]) for t in "AB"}
        return CAP_RATES, dict(measurement=proof, rates=offered)
    if stage == "test":
        pilot, proof = decision(PILOT)
        quantum, qproof = decision("quantum-grid")
        choices = {}
        for t in "AB":
            p = pilot[t]
            rate = pilot_rate(p["rate"], p["peak"], p["at_last"], p["preemptions"], p["late_p95"])
            choices[t] = dict(rate=rate, arms=arms_for(p, quantum))
        return FINAL_RATES, dict(pilot=proof, quantum=qproof, traces=choices)
    raise ValueError("Unknown decision stage")


def verify_rates(cfg, base, steps):
    """Recreate the published decisions and prove that all precursors are in the audited set."""
    from profiling.admission_plan import STAGES as ACTIVE

    if any(k in steps and v not in steps for k, v in REPEATS.items()):
        raise ValueError("Missing original public study")
    for target, needs in ((PILOT, {CAP}), ("test", {PILOT, CAP, "quantum-grid"})):
        entered = {CHAT, API, *ACTIVE} if target == "test" else {PILOT}
        if not set(steps).intersection(entered):
            continue
        if not needs.issubset(steps):
            raise ValueError("Incomplete public study precursors")
        filename, expected = rates(base, target)
        if read(cfg / filename) != expected:
            raise ValueError(f"Frozen selection differs from audited measurements: {filename}")


def advance(cfg, base, stage):
    """Only advance from already verified reports produced on disjoint windows."""
    if stage not in (CAP, PILOT, "test"):
        raise ValueError("Unknown freeze stage")
    if stage != CAP:
        if stage == "test":
            verify_rates(cfg, base, {CAP, PILOT})
        filename, value = rates(base, stage)
        frozen_write(cfg / filename, value)
    for name in (CHAT, API, *REPEATS) if stage == "test" else (stage,):
        frozen_write(cfg / (name + ".json"), design(cfg, name))
    if stage == "test":
        from profiling import admission_plan, poll_plan

        for name in admission_plan.STAGES:
            frozen_write(cfg / (name + ".json"), admission_plan.design(cfg, name))
        for name in poll_plan.STAGES:
            frozen_write(cfg / (name + ".json"), poll_plan.design(cfg, name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(CAP, PILOT, "test"))
    args = p.parse_args()
    advance(Path("configs"), Path("results/refinement/live"), args.stage)
