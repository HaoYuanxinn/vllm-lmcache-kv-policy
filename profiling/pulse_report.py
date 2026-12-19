"""Event-loop diagnosis in new C runs, balanced against the same dual delivery capture."""

from pathlib import Path

from ops.batch import digest, dump, read
from ops.bundle import group_data
from policy.core import Selector
from profiling.branches import linear_quantiles
from profiling.calibrate import frozen_write
from profiling.emissions import BUDGET, L1, PROFILE, RATE, N, event_data, launch, perturbation
from profiling.episodes import episodes, stats
from profiling.evidence import read_jsonl
from profiling.loop_health import MIN_NS, SHIFT_NS, align, loop_records, states, summarize
from profiling.protocol import groups, item, manifest
from profiling.pulse import FILES, PERIOD_NS, POLL_NS
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row

SMOKE = "pulse-smoke"
GRID = "pulse-grid"
SEEDS = (273031, 275029, 277031, 279023)


def deployments(stage):
    if stage == SMOKE:
        yield 271027, "timer", 96
    elif stage == GRID:
        for i, seed in enumerate(SEEDS):
            for mode in ("base", "timer") if i % 2 == 0 else ("timer", "base"):
                yield seed, mode, N
    else:
        raise ValueError("Unknown timer study")


def design(cfg, stage):
    jobs = []
    for seed, mode, n in deployments(stage):
        g = item("C", seed, n, rate=RATE, l1_gib=L1)
        g["id"] = f"C-{mode}-{seed}"
        g["argv"].extend(
            [
                "--profile",
                PROFILE,
                "--progress-mode",
                "worker",
                "--batch-tokens",
                str(BUDGET),
                "--delivery",
                "dual",
            ]
        )
        if mode == "timer":
            g["argv"].append("--pulse")
        jobs.append(g)
    return manifest(
        cfg,
        "Loop timer diagnosis",
        jobs,
        dict(
            stage=stage,
            experiment="pulse-v1",
            workload="boundary-v1",
            profile=PROFILE,
            l1_gib=L1,
            batch_tokens=BUDGET,
            protocol_source=digest(cfg / "confirm-protocol.json"),
            precursor=digest(cfg / "delivery-cost.json"),
            slo=read(cfg / "confirm-protocol.json")["slo"],
            period_ns=PERIOD_NS,
            poll_ns=POLL_NS,
            shift_ns=SHIFT_NS,
            min_overlap_ns=MIN_NS,
            approach="Fixed C only, dual observers in both modes. Add timers, GC callbacks and state sampling together to timer mode. Temporary timer observations use tmpfs. No policy selection or change in garbage collection.",
            primary="Group >100 ms inter-event client gaps sorted by start while all share positive time. Report episodes with >=20ms overlap of their common interval and a single late timer (>10ms after previous observation), by process. Compare to +1s (-1s if needed), without wrapping. Count excluded controls.",
            limits="Timer brackets include callback work and scheduling uncertainty. The state sampler shares the client process. D samples and runqueue fields are observations, not proof about hardware. Compare same-seed measurement shifts and report every seed.",
        ),
    )


def process(work, window, intervals, who):
    start, end = window["first_ns"], window["last_ns"]
    pid = read(work / "ready.json")["pids"]["vllm"]
    client_pid, points = states(read_jsonl(work / FILES[2]), pid, start, end)
    api = loop_records(read_jsonl(work / FILES[0]), "api", pid, start, end)
    client = loop_records(read_jsonl(work / FILES[1]), "client", client_pid, start, end)
    events = [
        dict(**who, **result)
        for episode in intervals
        for result in align(episode, start, end, api, client, points)
    ]
    coverage = [dict(**who, **clock.coverage) for clock in (api, client)]
    return coverage, events


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if plan != read(directory / "manifest.json") or plan != read(cfg / (stage + ".json")):
        raise ValueError("Altered loop diagnostic")
    env = set()
    signatures = {}
    services = []
    footprint = []
    all_intervals = []
    linked = []
    proofs = []
    obs = {"base": [], "timer": []}
    shifts = []
    for dep, actual in zip(deployments(stage), groups(directory), strict=True):
        seed, mode, n = dep
        ident, s, w, rows, settings = actual
        timer = mode == "timer"
        who = dict(seed=seed, mode=mode)
        if (
            ident != f"C-{mode}-{seed}"
            or s["seed"] != seed
            or len(rows) != n
            or s["arm"] != "C"
            or s["rate"] != RATE
            or s["profile"] != PROFILE
            or s["batch_tokens"] != BUDGET
            or s["concurrency"] is not None
        ):
            raise ValueError("Wrong diagnostic workload")
        base = directory / ident
        receipt = read(base / "complete.json")
        work = group_data(base, receipt)
        if any((f in receipt["hashes"]) != timer or (work / f).exists() != timer for f in FILES):
            raise ValueError("Unexpected or missing loop traces")
        if timer and any(digest(work / f) != receipt["hashes"][f] for f in FILES):
            raise ValueError("Loop records changed")
        model = launch(read(work / "stack.json"), cfg, "C", "dual", pulse=timer)
        env.add((read(work / "spec.json")["code"], s["kv_tokens"], model))
        proof = reconstruct(base, s, w, rows, settings)
        signature = (
            s["trajectory"],
            proof["input_output_sha256"],
            proof["warm_input_output_sha256"],
        )
        if len(env) != 1 or signatures.setdefault(seed, signature) != signature:
            raise ValueError("Unmatched diagnostic deployments")
        proofs.append(dict(group=ident, mode=mode, **proof))
        event_data(work, "dual", s, rows)
        entry = observe(s, w, rows, settings, plan["context"]["slo"], Selector())
        obs[mode].append(entry)
        intervals = list(episodes(rows, w["first_ns"]))
        measurement = summary_row([entry], RATE, seed, quantiles=linear_quantiles)
        services.append(dict(mode=mode, **measurement, **stats(intervals)))
        all_intervals.extend(dict(**who, **x) for x in intervals)
        if timer:
            coverage, pairs = process(work, w, intervals, who)
            footprint.extend(coverage)
            linked.extend(pairs)
    if stage == GRID:
        for mode, items in obs.items():
            combined = summary_row(items, RATE, "all", quantiles=linear_quantiles)
            intervals = [x for x in all_intervals if x["mode"] == mode]
            services.append(dict(mode=mode, **combined, **stats(intervals)))
        by = {(r["seed"], r["mode"]): r for r in services}
        for seed in (*SEEDS, "all"):
            shifts.append(dict(seed=seed, **perturbation(by[seed, "base"], by[seed, "timer"])))
    result = {
        label: summarize([r for r in linked if r["window"] == label]) for label in ("real", "shift")
    }
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "observation.json", result)
    for field, records in [
        ("service", services),
        ("proofs", proofs),
        ("footprint", footprint),
        ("overlap", linked),
        ("episodes", all_intervals),
        ("shifts", shifts),
    ]:
        if records:
            write_csv(out / (field + ".csv"), records)


if __name__ == "__main__":
    base = Path("configs")
    for stage in (SMOKE, GRID):
        frozen_write(base / (stage + ".json"), design(base, stage))
