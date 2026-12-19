"""V3 pre-registration for an independent layout shift, using only V2's forced training pairs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmark.gaps import MAIN, PROBE, Layout
from benchmark.transfer import PILOT, grid
from ops.batch import digest, read, spec_id
from policy.extension import Extension, design
from profiling.calibrate import frozen_write, pairs, selectors
from profiling.verify import load_arms

SEEDS = (64513, 69127, 73037)
REPEATS = 4
MODES = {"C": "full", "D": "memory", "F": "cost", "G": "bridge", "R": "ratio", "H": "hybrid"}


def fit_layout(units):
    """One response per layout, equally weighted. Leave out the entire layout for each residual."""
    import numpy as np

    values = defaultdict(list)
    if len({u.doc for u in units}) != len(units):
        raise ValueError("Repeated document")
    for u in units:
        if u.x.searched != u.x.full or not u.x.disk:
            raise ValueError("Need disk offers with complete external prefixes")
        values[u.x].append(u.full - u.memory)
    keys = sorted(values, key=lambda x: (x.searched, x.memory, x.disk))
    if min((len(v) for v in values.values()), default=0) < 8:
        raise ValueError("Sparse design")
    x = np.asarray([design(k) for k in keys], dtype=float)
    y = np.asarray([median(values[k]) for k in keys])
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite response")

    def solve(design_matrix, response):
        beta, _, rank, _ = np.linalg.lstsq(design_matrix, response, rcond=None)
        if rank != 4:
            raise ValueError("Rank-deficient training grid")
        return beta

    beta = solve(x, y)
    rows = []
    for i, k in enumerate(keys):
        hold = solve(np.delete(x, i, 0), np.delete(y, i))
        rows.append(
            dict(
                features=vars(k),
                n=len(values[k]),
                median_ms=round(float(y[i]), 8),
                omitted_prediction_ms=round(float(x[i] @ hold), 8),
                omitted_error_ms=round(float(y[i] - x[i] @ hold), 8),
            )
        )
    return dict(
        coefficients=[round(float(v), 8) for v in beta],
        calibration=rows,
        layout_median_abs_error_ms=median(abs(r["omitted_error_ms"]) for r in rows),
    )


def plans(cfg):
    selected = read(cfg / "selection.json")
    base = read(cfg / "cost.json")
    table = read(cfg / "transfer-model.json")
    if table["base"] != base or table["margin_ms"] != selected["margin_ms"]:
        raise ValueError("Original F table or margin changed")
    out = selectors(selected, base)
    for name in ("H", "R"):
        out[name] = Extension(MODES[name], table, margin_ms=table["margin_ms"])
    return out


def manifest(config, protocol, seed):
    index = SEEDS.index(seed)
    order = protocol["orders"][index]
    ctx = read(config / "holdout.json")["context"]
    ctx.update(
        phase="transfer to unseen layout combinations",
        seed=seed,
        transfer=digest(config / "transfer-protocol.json"),
        transfer_model=digest(config / "transfer-model.json"),
    )
    groups = []
    for arm in order:
        mode = MODES[arm]
        cmd = [
            "-m",
            "benchmark.gaps",
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--transfer",
            "--repeats",
            str(REPEATS),
            "--tokens",
            "32",
        ]
        if arm in ("F", "H", "R"):
            table = "cost" if arm == "F" else "transfer-model"
            cmd += ["--table", f"configs/{table}.json", "--margin-ms", str(protocol["margin_ms"])]
        groups.append(
            dict(
                id=mode,
                argv=cmd,
                samples=REPEATS * len(grid()),
                timeout_s=3600,
                stall_s=600,
                retries=0,
            )
        )
    return dict(context=ctx, min_free_gib=75, groups=groups)


def freeze(training, config):
    units = pairs(load_arms(training))
    sel = read(config / "selection.json")
    source = spec_id([(u.doc, u.prompt) for u in units])
    if (
        source != sel["doc_splits"]["training"]
        or len(units) != sel["train_n"]
        or digest(training / "manifest.json") != sel["inputs"].get(training.name)
    ):
        raise ValueError("Unexpected training split")
    grid_now = grid()
    if set(grid_now) & set(MAIN + PROBE) or len(set(grid_now)) != len(grid_now):
        raise ValueError("New layouts overlap earlier experiments")
    base = read(config / "cost.json")
    model = dict(
        schema="transfer-1",
        base=base,
        margin_ms=sel["margin_ms"],
        features=["constant", "memory>0", "extra", "disk"],
        training_manifest=digest(training / "manifest.json"),
        training_docs=source,
        **fit_layout(units),
    )
    frozen_write(config / "transfer-model.json", model)
    policies = plans(config)
    reference = []
    for n, m, d in grid_now:
        x = Layout(n, m, d).features()
        reference.append(
            dict(
                searched=n,
                memory=m,
                disk=d,
                key=x.key,
                source="pilot" if (n, m, d) in PILOT else "grid",
                estimates_ms=round(policies["H"].predict(x), 5),
                actions={a: list(policies[a].choose(x)) for a in MODES},
            )
        )
    protocol = dict(
        schema=1,
        training=source,
        model=digest(config / "transfer-model.json"),
        threshold=round(-model["coefficients"][2] / model["coefficients"][3], 8),
        margin_ms=sel["margin_ms"],
        guard_ms=model["layout_median_abs_error_ms"],
        units=reference,
        arms=MODES,
        seeds=list(SEEDS),
        orders=["CFHRGD", "RHDGFC", "GDFCHR"],
        repeats=REPEATS,
        primary="mean TTFT measured in separate controlled deployments",
        compare=["F", "G", "R"],
        max_tpot_p95_ratio=1.10,
        max_errors=0,
        interval="paired hierarchical resampling of seeds, then documents within layout",
        decision="all three two-sided 95% lower bounds of reference minus H > 0, token agreement and TPOT guard",
        resampling=dict(seed=23011, draws=10000),
    )
    frozen_write(config / "transfer-protocol.json", protocol)
    for i, s in enumerate(SEEDS, 1):
        frozen_write(config / f"transfer{i}.json", manifest(config, protocol, s))
    return model, protocol


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    a = p.parse_args()
    model, plan = freeze(a.train, a.config_dir)
    print(
        "Layout OLS",
        model["coefficients"],
        "LOO guard",
        plan["guard_ms"],
        "ratio",
        plan["threshold"],
    )
    print(len(plan["units"]), "layouts", len(plan["seeds"]), "seeds", plan["repeats"], "repeats")
