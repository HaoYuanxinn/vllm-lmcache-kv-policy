"""Fit only forced pairs. Select margin and length threshold on a separate validation replay."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from ops.batch import digest, dump, read, spec_id
from policy.core import Features, Selector, fit
from profiling.stats import quantile
from profiling.verify import compare, load_arms

THRESHOLDS = (1, 2, 4, 8, 37)  # 1 reads all eligible, 37 exceeds 9216/256
MARGINS_MS = (0.2, 0.5, 1.0, 2.0, 5.0)


@dataclass(frozen=True)
class Unit:
    doc: str
    prompt: str
    x: Features
    full: float
    memory: float

    def time(self, action):
        if action not in {"full", "memory"}:
            raise ValueError("Expected one of the two replayed actions")
        return getattr(self, action)


def pairs(arms):
    proof = compare(arms)
    if not {"full", "memory"} <= arms.keys() or not proof["conditions"]["invariant"]:
        raise ValueError("Expected both forced actions with batch invariance")
    by_doc = {n: {r["doc"]: r for r in rows} for n, (_, rows) in arms.items()}
    result = []
    for doc, row in by_doc["full"].items():
        x = Features(**row["x"])
        q = by_doc["memory"][doc]
        if (
            not x.disk
            or row["action"] != "full"
            or q["action"] != "memory"
            or any(d[doc]["x"] != row["x"] for d in by_doc.values())
        ):
            raise ValueError(f"Inconsistent experiment state for {doc}")
        result.append(Unit(doc, row["prompt_sha256"], x, row["ttft_ms"], q["ttft_ms"]))
    return sorted(result, key=lambda u: u.doc)


def disjoint(*parts):
    all_units = [u for part in parts for u in part]
    for name in ("doc", "prompt"):
        if len({getattr(u, name) for u in all_units}) != len(all_units):
            raise ValueError(f"Repeated {name} across or within splits")
    if not all(parts):
        raise ValueError("No empty splits")


def score(units, selector):
    actions = [selector.choose(u.x)[0] for u in units]
    times = [u.time(a) for u, a in zip(units, actions, strict=True)]
    regret = [t - min(u.full, u.memory) for u, t in zip(units, times, strict=True)]
    return dict(
        n=len(units),
        mean_ms=fmean(times),
        p95_ms=quantile(times, 0.95),
        memory=actions.count("memory"),
        mean_regret_ms=fmean(regret),
        disagreements=sum(x > 0 for x in regret),
    )


def tune(training, validation):
    disjoint(training, validation)
    table = fit((u.doc, u.x, dict(full=u.full, memory=u.memory)) for u in training)
    length = [
        dict(threshold=t, **score(validation, Selector("threshold", threshold=t)))
        for t in THRESHOLDS
    ]
    margins = [
        dict(margin_ms=m, **score(validation, Selector("cost", table=table, margin_ms=m)))
        for m in MARGINS_MS
    ]
    # If scores tie, keep a larger safety margin. Prefer the default at equal simple cost.
    threshold = min(length, key=lambda v: (v["mean_ms"], v["threshold"]))["threshold"]
    margin = min(margins, key=lambda v: (v["mean_ms"], -v["margin_ms"]))["margin_ms"]
    simple = {
        "C": score(validation, Selector("full")),
        "D": score(validation, Selector("memory")),
        "E": score(validation, Selector("threshold", threshold=threshold)),
    }
    original = min(simple, key=lambda k: simple[k]["mean_ms"])
    simple["G"] = score(validation, Selector("bridge"))
    choice = min(simple, key=lambda k: simple[k]["mean_ms"])
    return table, dict(
        schema=1,
        threshold=threshold,
        margin_ms=margin,
        best_simple=choice,
        simple=simple,
        best_original=original,
        length_grid=length,
        margin_grid=margins,
        objective="minimum paired validation mean TTFT in ms",
        features="ceil(log2) lengths, disk/extra cutoffs 1/8,1/4,1/2,1",
        allow_none=False,
        table_id=spec_id(table),
        train_n=len(training),
        val_n=len(validation),
    )


def selectors(selection, table):
    if selection["table_id"] != spec_id(table) or selection["allow_none"]:
        raise ValueError("Policy table and frozen selection do not match")
    return {
        "C": Selector("full"),
        "D": Selector("memory"),
        "G": Selector("bridge"),
        "E": Selector("threshold", threshold=selection["threshold"]),
        "F": Selector("cost", table=table, margin_ms=selection["margin_ms"]),
    }


def frozen_write(path, value):
    if path.exists():
        if read(path) != value:
            raise FileExistsError(f"Will not overwrite a different frozen result at {path}")
    else:
        dump(path, value)


def freeze(train_folder, val_folder, target):
    train, val = (load_arms(p) for p in (train_folder, val_folder))
    if set(train) != {"full", "memory"} or set(val) != set(train):
        raise ValueError("Calibration is only for the two forced-action groups")
    train_cfg, val_cfg = compare(train)["conditions"], compare(val)["conditions"]
    if train_cfg != val_cfg:
        raise ValueError("Training and validation configurations differ")
    learning, validation = pairs(train), pairs(val)
    table, selection = tune(learning, validation)
    selection["conditions"] = train_cfg
    selection["inputs"] = {p.name: digest(p / "manifest.json") for p in (train_folder, val_folder)}
    selection["doc_splits"] = {
        part: spec_id([(u.doc, u.prompt) for u in samples])
        for part, samples in [("training", learning), ("validation", validation)]
    }
    target.mkdir(parents=True, exist_ok=True)
    frozen_write(target / "cost.json", table)
    frozen_write(target / "selection.json", selection)
    print(
        f"{len(table['buckets'])} buckets, threshold {selection['threshold']}, "
        f"margin {selection['margin_ms']} ms, simple baseline {selection['best_simple']}"
    )
    return selection


def holdout_config(folder, seed=8861, repeats=4):
    selection = read(folder / "selection.json")
    selectors(selection, read(folder / "cost.json"))
    context = read(folder / "validation.json")["context"]
    context.update(
        phase="unseen documents, real deployment of frozen selectors",
        selection=digest(folder / "selection.json"),
        table=digest(folder / "cost.json"),
    )
    groups = []
    for mode in ("cost", "full", "threshold", "memory", "bridge"):
        argv = [
            "-m",
            "benchmark.gaps",
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--repeats",
            str(repeats),
            "--tokens",
            "32",
        ]
        if mode == "cost":
            argv += ["--table", "configs/cost.json", "--margin-ms", str(selection["margin_ms"])]
        if mode == "threshold":
            argv += ["--threshold", str(selection["threshold"])]
        groups.append(
            dict(id=mode, argv=argv, samples=15 * repeats, timeout_s=2700, stall_s=600, retries=0)
        )
    frozen_write(folder / "holdout.json", dict(context=context, min_free_gib=75, groups=groups))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("training", type=Path)
    ap.add_argument("validation", type=Path)
    ap.add_argument("--out", type=Path, default=Path("configs"))
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    freeze(args.training, args.validation, args.out)
    if args.holdout:
        holdout_config(args.out)
