"""Recheck the complete publication experiment rather than timing only a selected outlier."""

from functools import partial

from benchmark.bailian import BUDGET, check, load
from ops.batch import read
from ops.bundle import group_data
from profiling.admission_events import check_launch
from profiling.branches import linear_quantiles
from profiling.budget_trial import answer_bounds
from profiling.emissions import event_data
from profiling.evidence import read_jsonl
from profiling.log_checks import verify_isolated
from profiling.poll_events import audit, summary
from profiling.poll_plan import CASES, design
from profiling.protocol import groups
from profiling.public_trace import selector, traffic
from profiling.refinement_figures import records
from profiling.replay import reconstruct
from profiling.stats import write_csv
from profiling.study import observe, summary_row


def analyze(directory, cfg, out, stage):
    plan = design(cfg, stage)
    if read(directory / "manifest.json") != plan or read(cfg / (stage + ".json")) != plan:
        raise ValueError("Wrong publication study manifest")
    rate = plan["context"]["rate"]
    fingerprints = set()
    paired = {}
    service, proofs, tasks, totals, bounds = [], [], [], [], []
    for ident, s, w, rows, settings in groups(directory, trajectory_check=partial(check, cfg=cfg)):
        trace, window, group = ident.split("-")
        arm, active = group[0], int(group[1:])
        data = load(cfg, trace, window)
        if (
            s.get("poll_clock") is not True
            or s["arm"] != arm
            or s["source"]["trace"] != trace
            or s["source"]["window"] != window
            or s["batch_tokens"] != BUDGET
            or s["profile"] != "bailian-A"
            or s["rate"] != rate
            or s["concurrency"] is not None
            or s["table_sha256"] is not None
            or len(rows) != data["timed"]
            or s["active"] != active
        ):
            raise ValueError("Unexpected public poll input")
        base = directory / ident
        work = group_data(base, read(base / "complete.json"))
        model = check_launch(read(work / "stack.json"), cfg, arm, active, poll=True)
        logs = verify_isolated(work, s, w)
        source = read(work / "spec.json")["code"]
        proof = reconstruct(base, s, w, rows, settings)
        event_data(work, "client", s, rows)
        demand = traffic(s, w, rows, read_jsonl(work / "trajectory.jsonl"), data)
        facts, items = audit(work, rows, active)
        if (
            len(items) != proof["joined_jobs"]
            or sum(r["cells"] for r in items) != demand["completed_cells"]
        ):
            raise ValueError("Different jobs or completed cells")
        measured = observe(s, w, rows, settings, plan["context"]["slo"], selector(arm, cfg))
        meta = dict(trace=trace, window=window, group=group, active=active)
        bounds.extend(dict(**meta, **b) for b in answer_bounds(rows, w, plan["context"]["slo"]))
        service.append(
            dict(
                **meta,
                over_8=facts["over_8"],
                peak=facts["peak"],
                **summary_row([measured], rate, s["seed"], quantiles=linear_quantiles),
            )
        )
        proofs.append(
            dict(
                **meta,
                code=source,
                trajectory=s["trajectory"],
                **logs,
                **proof,
                **facts,
            )
        )
        fingerprints.add((source, model, s["kv_tokens"], facts["backend"], facts["modules"]))
        signature = s["trajectory"], proof["warm_input_output_sha256"], proof["input_output_sha256"]
        if paired.setdefault(window, signature) != signature:
            raise ValueError("Matched input or output changed across limits")
        meta["arm"] = arm
        tasks.extend(dict(**meta, **r) for r in items)
        for scope, subset in (
            ("all", items),
            ("loaded", [r for r in items if r["cells"]]),
            ("no_load", [r for r in items if not r["cells"]]),
        ):
            totals.append(dict(**meta, subset=scope, **summary(subset)))
    if len(fingerprints) != 1 or len(proofs) != len(plan["groups"]):
        raise ValueError("Clock experiment inputs, outputs or build changed")
    out.mkdir(exist_ok=True, parents=True)
    for name, values in (
        ("service", service),
        ("proofs", proofs),
        ("jobs", tasks),
        ("summary", totals),
        ("bounds", bounds),
    ):
        write_csv(out / (name + ".csv"), values)


def verify_parent(original, probe):
    """Compare trajectories and tokens only. The old runner had eight slots."""

    def extract(path, measured):
        data = {}
        for r in records(path / "report", "proofs.csv"):
            key = r["window"], r["arm"]
            if key not in {(w, a) for w, a, _ in CASES}:
                continue
            if measured:
                key = (*key, int(r["active"]))
            if key in data:
                raise ValueError("Duplicate public group")
            data[key] = tuple(
                r[k]
                for k in (
                    "trace",
                    "seed",
                    "trajectory",
                    "warm",
                    "n",
                    "input_output_sha256",
                    "warm_input_output_sha256",
                    "output_tokens",
                )
            )
        return data

    base, observed = extract(original, False), extract(probe, True)
    if set(observed) != set(CASES) or any(observed[k] != base.get(k[:2]) for k in CASES):
        raise ValueError("The observed public inputs or outputs differ from the reference run")
