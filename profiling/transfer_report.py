"""Blind checks and paired estimates for the separate layout-shift experiment."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.gaps import cases, validate
from benchmark.transfer import grid
from ops.batch import digest, dump, read, spec_id
from profiling.calibrate import disjoint, pairs
from profiling.figures import transfer_figure
from profiling.stats import quantile, write_csv
from profiling.transfer import MODES, REPEATS, SEEDS, manifest, plans
from profiling.verify import compare, load_arms


def interval(delta, settings):
    """Resample seeds and paired requests, preserving the weight of every predefined layout."""
    import numpy as np

    values = np.asarray(delta, dtype=float)
    if values.ndim != 3 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError("Need a complete seed by layout by repeat cube")
    s, k, d = values.shape
    rng = np.random.default_rng(settings["seed"])
    n = settings["draws"]
    if n < 100:
        raise ValueError("Too few draws")
    samples = np.empty(n)
    for i in range(0, n, 256):
        m = min(n - i, 256)
        ids = rng.integers(0, s, size=(m, s, 1, 1))
        docs = rng.integers(0, d, size=(m, s, k, d))
        samples[i : i + m] = values[ids, np.arange(k)[None, None, :, None], docs].mean(
            axis=(1, 2, 3)
        )
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        reference_minus_H_ms=float(values.mean()),
        low_ms=float(low),
        high_ms=float(high),
        seed_means_ms=[float(v) for v in values.mean(axis=(1, 2))],
    )


def validate_run(folder, cfg, plan, programs):
    run = read(folder / "manifest.json")
    seed = run["context"]["seed"]
    if run != manifest(cfg, plan, seed):
        raise ValueError(f"Transfer protocol mismatch on {folder}")
    arms = load_arms(folder)
    proof = compare(arms)
    if (
        set(arms) != set(MODES.values())
        or proof["conditions"] != read(cfg / "selection.json")["conditions"]
    ):
        raise ValueError("Wrong transfer arms or serving configuration")
    expected = dict(cases(seed, REPEATS, transfer=True))
    samples = {}
    for arm, mode in MODES.items():
        stack, rows = arms[mode]
        if (
            stack["mode"] != mode
            or stack["tier"] != "tiered"
            or stack["stock_policy"]
            or not stack["capture_keys"]
            or stack["allow_none"]
            or not stack["reset"]
            or not stack["trace"]
            or stack["eager_prefetch"]
            or (arm in {"H", "R", "F"} and stack["margin_ms"] != plan["margin_ms"])
        ):
            raise ValueError(f"Invalid transfer service {arm}")
        if [r["doc"] for r in rows] != list(expected):
            raise ValueError("Changed transfer order or missing samples")
        for r in rows:
            layout = expected[r["doc"]]
            x = layout.features()
            trace = r["jobs"][0]["plans"][0]
            action, reason = programs[arm].choose(x)
            if (
                r["layout"] != vars(layout)
                or r["output_n"] != 32
                or r["x"] != vars(x)
                or r["action"] != action
                or r["mode"] != mode
                or (trace["action"], trace["reason"]) != (action, reason)
                or r["prompt_n"] != layout.blocks * 256 + 32
                or abs(r["ttft_ms"] - (r["first_ns"] - r["sent_ns"]) / 1e6) > 1e-6
                or abs(r["tpot_ms"] - (r["last_ns"] - r["first_ns"]) / 31e6) > 1e-6
            ):
                raise ValueError(f"Decision, timing or layout differs on {arm}/{r['doc']}")
            validate(r.copy(), r["jobs"], r["transfers"])
        samples[arm] = {r["doc"]: r for r in rows}
    proof["input_output_digest"] = spec_id(
        [(v["id"], v["prompt_sha256"], v["output_ids"]) for v in samples["C"].values()]
    )
    return seed, proof, pairs(arms), samples


def rows_for(seed, units, arms):
    layout_index = {x: i for i, x in enumerate(grid())}
    for u in units:
        idx = layout_index[(u.x.full, u.x.memory, u.x.disk)]
        for k in MODES:
            sample = arms[k][u.doc]
            action = sample["action"]
            selected = u.time(action)
            job = sample["jobs"][0]
            yield dict(
                seed=seed,
                layout=idx,
                doc=u.doc,
                id=sample["id"],
                arm=k,
                key=u.x.key,
                full=u.x.full,
                memory=u.x.memory,
                disk=u.x.disk,
                action=action,
                reason=job["plans"][0]["reason"],
                measured_ms=sample["ttft_ms"],
                tpot_ms=sample["tpot_ms"],
                forced_full_ms=u.full,
                forced_memory_ms=u.memory,
                selected_pair_ms=selected,
                pair_regret_ms=selected - min(u.full, u.memory),
                read_mib=job["submitted_bytes"] / (1 << 20),
                first_extra_us=job["plans"][0]["extra_ns"] / 1e3,
            )


def summary(arm, rows):
    subset = [r for r in rows if r["arm"] == arm]
    t = [r["measured_ms"] for r in subset]
    return dict(
        arm=arm,
        n=len(t),
        only_memory=sum(r["action"] == "memory" for r in subset),
        mean_ms=fmean(t),
        median_ms=median(t),
        p95_ms=quantile(t, 0.95),
        tpot_p95_ms=quantile([r["tpot_ms"] for r in subset], 0.95),
        read_mib=sum(r["read_mib"] for r in subset),
        pair_regret_ms=fmean(r["pair_regret_ms"] for r in subset),
        pair_losses=sum(r["pair_regret_ms"] > 0 for r in subset),
        p99_first_extra_us=quantile([r["first_extra_us"] for r in subset], 0.99),
    )


def cell_summary(i, rows, plan):
    meta = plan["units"][i]
    group = [r for r in rows if r["layout"] == i]
    c = [r for r in group if r["arm"] == "C"]
    gains = [r["forced_full_ms"] - r["forced_memory_ms"] for r in c]
    gain = median(gains)
    result = dict(
        layout=i,
        source=meta["source"],
        full=meta["searched"],
        memory=meta["memory"],
        disk=meta["disk"],
        n=len(c),
        key=meta["key"],
        known=meta["actions"]["F"][1] != "unknown",
        expected_ms=meta["estimates_ms"],
        median_gain_ms=gain,
        p25_gain_ms=quantile(gains, 0.25),
        p75_gain_ms=quantile(gains, 0.75),
        prefer_memory=sum(x > 0 for x in gains),
        ratio=meta["disk"] / (meta["searched"] - meta["memory"]),
    )
    for k in MODES:
        items = [r for r in group if r["arm"] == k]
        if len(items) != REPEATS * len(SEEDS) or any(
            [r["action"], r["reason"]] != meta["actions"][k] for r in items
        ):
            raise ValueError("Deployment differs from the frozen grid")
        result[k + "_action"] = items[0]["action"]
        result[k + "_mean_ms"] = fmean(r["measured_ms"] for r in items)
        result[k + "_regret_ms"] = fmean(r["pair_regret_ms"] for r in items)
    return result


def paired_data(rows, ref):
    maps = defaultdict(dict)
    for r in rows:
        if r["arm"] in (ref, "H"):
            k = (r["seed"], r["layout"], r["doc"])
            if r["arm"] in maps[k]:
                raise ValueError("Duplicate paired measurement")
            maps[k][r["arm"]] = r["measured_ms"]
    blocks = defaultdict(list)
    for (seed, layout, _doc), item in sorted(maps.items()):
        blocks[seed, layout].append(item[ref] - item["H"])
    if len(blocks) != len(SEEDS) * len(grid()) or any(len(v) != REPEATS for v in blocks.values()):
        raise ValueError("Unbalanced layout comparisons")
    return [[blocks[s, i] for i in range(len(grid()))] for s in SEEDS]


def render(folders, original, cfg, out):
    plan = read(cfg / "transfer-protocol.json")
    if (
        digest(cfg / "transfer-model.json") != plan["model"]
        or plan["seeds"] != list(SEEDS)
        or plan["repeats"] != REPEATS
        or plan["arms"] != MODES
    ):
        raise ValueError("Unexpected frozen transfer design")
    programs = plans(cfg)
    prior = [
        pairs(load_arms(original / rel))
        for rel in ("training/train01", "validation/valid01", "holdout/holdout01", "holes/holes02")
    ]
    proof, rows = {}, []
    for folder in folders:
        seed, agreement, new_units, data = validate_run(folder, cfg, plan, programs)
        if str(seed) in proof:
            raise ValueError("Duplicate transfer seed")
        prior.append(new_units)
        proof[str(seed)] = agreement
        rows.extend(rows_for(seed, new_units, data))
    disjoint(*prior)
    if set(proof) != set(map(str, SEEDS)):
        raise ValueError("Missing transfer seed")
    totals = {k: summary(k, rows) for k in MODES}
    cells = [cell_summary(i, rows, plan) for i in range(len(grid()))]
    comparison = {}
    for k in plan["compare"]:
        stats = interval(paired_data(rows, k), plan["resampling"])
        if (
            abs(stats["reference_minus_H_ms"] - (totals[k]["mean_ms"] - totals["H"]["mean_ms"]))
            > 1e-5
        ):
            raise ValueError("Incorrect paired time accounting")
        ratio = totals["H"]["tpot_p95_ms"] / totals[k]["tpot_p95_ms"]
        comparison[k] = dict(
            **stats,
            tpot_ratio=ratio,
            passed=stats["low_ms"] > 0 and ratio <= plan["max_tpot_p95_ratio"],
        )
    report = dict(
        passed=all(e["passed"] for e in comparison.values()),
        comparisons=comparison,
        layout_count=len(cells),
        unknown=sum(not x["known"] for x in cells),
        proof=proof,
        splits_disjoint=True,
        n=len(rows),
        errors=0,
    )
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "transfer.json", report)
    write_csv(out / "summary.csv", list(totals.values()))
    write_csv(out / "cells.csv", cells)
    write_csv(out / "decisions.csv", rows)
    transfer_figure(out, cells, plan)
    return totals, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--original", type=Path, default=Path("results"))
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    totals, report = render(a.folders, a.original, a.config_dir, a.out)
    for key, s in totals.items():
        print(key, s["n"], round(s["mean_ms"], 2), round(s["pair_regret_ms"], 2), s["read_mib"])
    print("Pass", report["passed"], report["comparisons"])
