"""Post-hoc accounting for shared prefill steps. No time or order used for fitting.

Classify token slots by the per-request boundary between local prompt work and
subsequent one-token assignments. Count only steps which gave this prompt work.
An excess step is not a delay estimate and these are not counterfactual batches.
"""

from collections import Counter, defaultdict

from benchmark.contention import BUDGET
from benchmark.prompts import CHUNK
from ops.batch import read
from profiling.evidence import raw
from profiling.refinement_figures import records
from profiling.stats import write_csv


def blocks(steps, requests):
    """One chronological pass. A one-token *first* allocation is not necessarily decode."""
    left = {r["id"]: r["prompt_n"] - r["cached"] for r in requests}
    if not left or len(left) != len(requests) or min(left.values()) <= 0:
        raise ValueError("Nonpositive local work or repeated request")
    for i, step in enumerate(steps, 1):
        prefill = {}
        singles = 0
        for key, n in step["assigned"].items():
            if key not in left or type(n) is not int or n < 0:
                raise ValueError("Unrecognized assignment")
            if not n:
                continue
            if left[key]:
                if n > left[key]:
                    raise ValueError("Exceeded remaining prompt")
                prefill[key] = n
                left[key] -= n
            elif n == 1:
                singles += n
            else:
                raise ValueError("Multiple tokens after the prompt")
        total = sum(prefill.values())
        empty = BUDGET - total - singles
        if empty < 0:
            raise ValueError("Exceeded token budget")
        for key, n in prefill.items():
            yield (
                key,
                dict(step=i, own=n, other_prompt=total - n, after_prompt=singles, unused=empty),
            )
    if any(left.values()):
        raise ValueError("Unfulfilled prompt")


def explain(local, allocs):
    """Partition unused headroom at the minimum number of assignments, never including idle steps."""
    count = len(allocs)
    baseline = (local + BUDGET - 1) // BUDGET
    slack = baseline * BUDGET - local
    if (
        local <= 0
        or count < baseline
        or sum(x["own"] for x in allocs) != local
        or any(
            x["own"] <= 0
            or x["own"] + x["other_prompt"] + x["after_prompt"] + x["unused"] != BUDGET
            or min(x["other_prompt"], x["after_prompt"], x["unused"]) < 0
            for x in allocs
        )
    ):
        raise ValueError("Unbalanced per-step budget")
    totals = {
        k: sum(v[k] for v in allocs[:baseline]) for k in ("other_prompt", "after_prompt", "unused")
    }
    co = totals["other_prompt"] + totals["after_prompt"]
    gap = co + totals["unused"] - slack
    if gap != sum(x["own"] for x in allocs[baseline:]) or bool(gap) != (count > baseline):
        raise ValueError("Slack equation failed")
    if gap == 0:
        reason = "fits"
    elif co <= slack:
        reason = "unused_needed"
    elif min(totals["other_prompt"], totals["after_prompt"]) > slack:
        reason = "either"
    elif totals["after_prompt"] > slack:
        reason = "after_prompt"
    elif totals["other_prompt"] > slack:
        reason = "other_prompt"
    else:
        reason = "combined"
    return dict(
        min_steps=baseline,
        actual=count,
        extra=count - baseline,
        slack=slack,
        **totals,
        outstanding=gap,
        sufficient=reason,
    )


def unpack(work):
    groups = defaultdict(list)
    requests = raw(work, "requests.jsonl")
    for rid, block in blocks(raw(work, "steps.jsonl")[1:], requests):
        groups[rid].append(block)
    for r in requests:
        if r["index"] < 0:
            continue
        rid = r["id"]
        local = r["prompt_n"] - r["cached"]
        yield rid, local, groups[rid], explain(local, groups[rid])


def annotate(job):
    groups = defaultdict(dict)
    for r in records(job / "report", "assignments.csv"):
        items = groups[r["seed"], r["arm"]]
        if r["id"] in items:
            raise ValueError("Repeated schedule assignment")
        items[r["id"]] = r
    for (seed, arm), items in sorted(groups.items()):
        work = job / "raw" / job.name / f"{arm}-{seed}"
        for rid, local, steps, detail in unpack(work):
            r = items.pop(rid)
            if (
                int(r["local"]) != local
                or int(r["steps"]) != len(steps)
                or [int(x) for x in r["allocations"].split()] != [p["own"] for p in steps]
                or [int(x) for x in r["other"].split()]
                != [p["after_prompt"] + p["other_prompt"] for p in steps]
            ):
                raise ValueError("Different total or per-step assignments")
            meta = dict(seed=seed, arm=arm, key=r["key"], id=rid)
            yield (
                dict(**meta, local=local, **detail),
                [dict(**meta, ordinal=i, **x) for i, x in enumerate(steps, 1)],
            )
        if items:
            raise ValueError("Missing raw schedule")


def differences(totals, pairs):
    by = {(r["seed"], r["id"], r["arm"]): r for r in totals}
    if len(totals) != len(by):
        raise ValueError("Repeated prefill request")
    for pair in pairs:
        name = pair["seed"], pair["id"]
        c, e, v = (by.pop((*name, arm)) for arm in "CEV")
        predicted = int(pair["predicted"])
        observed = int(pair["observed"])
        matched = pair["matched"] == "True"
        minimum = e["min_steps"] - c["min_steps"]
        delta = e["extra"] - c["extra"]
        if observed != minimum + delta or (matched and predicted != minimum):
            raise ValueError("Difference of excess steps does not explain the mismatch")
        status = (
            "unmatched"
            if not matched
            else "more_E"
            if delta > 0
            else "more_C"
            if delta < 0
            else "equal_excess"
            if c["extra"]
            else "both_min"
        )
        yield dict(
            seed=name[0],
            id=name[1],
            key=pair["key"],
            matched=matched,
            predicted=predicted,
            observed=observed,
            minimum_delta=minimum,
            extra_delta=delta,
            C_extra=c["extra"],
            E_extra=e["extra"],
            V_extra=v["extra"],
            status=status,
        )
    if by:
        raise ValueError("Unpaired prefill request")


def render(job, out):
    totals, pieces = [], []
    for meta, splits in annotate(job):
        totals.append(meta)
        pieces.extend(splits)
    pairs = list(differences(totals, records(job / "report", "pairs.csv")))
    write_csv(out / "competitive-steps.csv", pieces)
    write_csv(out / "competitive-budget.csv", totals)
    write_csv(out / "competitive-delta.csv", pairs)
    frontier = list(by_remainder(pairs, totals))
    changes = list(outcomes(job, pairs))
    write_csv(out / "competitive-frontier.csv", frontier)
    write_csv(out / "competitive-outcomes.csv", changes)
    from profiling.competition_plot import draw

    draw(frontier, changes, out)


def by_remainder(pairs, totals):
    """Only matching decisions can test the one-block formula."""
    suffix = {(r["seed"], r["id"]): r["local"] % CHUNK for r in totals if r["arm"] == "C"}
    counts = defaultdict(Counter)
    for r in pairs:
        if not r["matched"]:
            continue
        remainder = suffix[r["seed"], r["id"]]
        counts[remainder].update(
            n=1,
            exact=int(r["observed"] == r["predicted"]),
            **{k: int(r["status"] == k) for k in ("both_min", "more_C", "more_E", "equal_excess")},
        )
    for remainder, values in sorted(counts.items()):
        if values["exact"] != values["both_min"] + values["equal_excess"]:
            raise ValueError("Matched steps do not reconcile")
        yield dict(remainder=remainder, **values, misses=values["n"] - values["exact"])


def outcomes(job, pairs):
    """Use every answer here, even those outside the mechanism test."""
    base = job / "raw" / job.name
    plan = read(base / "manifest.json")
    slo = plan["context"]["slo"]
    samples = defaultdict(dict)
    for item in plan["groups"]:
        arm, seed = item["id"].split("-")
        for r in raw(base / item["id"], "samples.jsonl"):
            group = samples[seed, r["id"]]
            if arm in group:
                raise ValueError("Repeated competitive response")
            group[arm] = r
    rows = []
    for record in pairs:
        group = samples.pop((record["seed"], record["id"]))
        if set(group) != set("CEV") or any(r["key"] != record["key"] for r in group.values()):
            raise ValueError("Changed competition group")
        passes = {
            arm: (r["ttft_ms"] <= slo["ttft_ms"] and r["tpot_ms"] <= slo["tpot_ms"])
            for arm, r in group.items()
        }
        rows.append((record, group, passes))
    if samples:
        raise ValueError("Missing competitive record")
    for seed in [*sorted({r["seed"] for r in pairs}), "all"]:
        for pred in (0, 1, "all"):
            use = [
                (g, p)
                for r, g, p in rows
                if (seed == "all" or seed == r["seed"])
                and (pred == "all" or pred == r["predicted"])
            ]
            for a, b in ("CE", "CV", "EV"):
                gain = sum(p[b] and not p[a] for g, p in use)
                loss = sum(p[a] and not p[b] for g, p in use)
                delta = [g[b]["ttft_ms"] - g[a]["ttft_ms"] for g, p in use]
                yield dict(
                    seed=seed,
                    predicted=pred,
                    reference=a,
                    alternative=b,
                    n=len(use),
                    before=sum(p[a] for g, p in use),
                    after=sum(p[b] for g, p in use),
                    gained=gain,
                    lost=loss,
                    net=gain - loss,
                    earlier=sum(t < 0 for t in delta),
                    mean_ttft_change_ms=sum(delta) / len(delta),
                    tpot_miss=sum(g[b]["tpot_ms"] > slo["tpot_ms"] for g, p in use),
                )
