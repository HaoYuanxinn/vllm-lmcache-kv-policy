"""Predeclare, audit and score the exact short-prefix calibration and independent challenge."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.frontier import (
    BUDGET,
    CHECK,
    FIT,
    ORDER,
    OUTPUT,
    ROUNDS,
    SPLITS,
    SplitHole,
    cases,
    layouts,
    reconstruct,
)
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read, spec_id
from policy.core import Features, Selector
from policy.exact import LIMIT, MARGIN, REPEATS, SCHEMA, SEEDS, Exact, state
from policy.feedback import ShortCost
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.probe_report import verified_folders
from profiling.stats import write_csv
from profiling.verify import compare


def deployments(stage):
    for seed, order in zip(SPLITS[stage], ORDER[stage], strict=True):
        for arm in order:
            yield seed, arm


def design(cfg, stage):
    if stage not in SPLITS or set(SPLITS[FIT]).intersection(SPLITS[CHECK]):
        raise ValueError("Invalid split")
    ctx = read(cfg / "train.json")["context"]
    ctx.update(
        phase=stage,
        experiment=SCHEMA,
        budget=BUDGET,
        kv_bytes=4 << 30,
        l1_gib=4,
        eager=False,
        designs={s: [dict(**vars(x), positions=x.positions()) for x in layouts(s)] for s in SPLITS},
        splits={s: list(v) for s, v in SPLITS.items()},
        orders={s: list(v) for s, v in ORDER.items()},
        repeats=ROUNDS,
        output=OUTPUT,
        margin_ms=MARGIN,
        max_extra=LIMIT,
        warm=3,
        original_table=digest(cfg / "cost.json"),
        selection=digest(cfg / "selection.json"),
        question="At matched incremental prefix length does the disk cell count change which path wins?",
        training=(
            "Only C-D pairs on gap-fit. Group by exact searched/memory/full/disk. "
            "Decline disk if extra<=4, each of four seeds has four pairs and every seed median "
            "TTFT(C)-TTFT(D)>5 ms. Keep full if unknown. Use no holdout measurements."
        ),
        testing=(
            "Independent gap-check. Report direct C/T/U timings and paired replay on forced C/D. "
            "Separate contiguous, displaced last hole, unseen counts and long controls. "
            "Include bounded all-disk, G, S, T, capacity-capped linear ratio and U. "
            "Demand lower direct mean TTFT for U vs T on supported short counts for all seeds "
            "and lower pooled forced replay mean than each simple bounded rule to claim isolated "
            "incremental value. Always show disk reads. No promotion from isolated pairs."
        ),
        ratio_model=digest(cfg / "transfer-model.json"),
    )
    if stage == CHECK:
        ctx.update(
            prompts=digest(cfg / "fit-prompts.json"),
            training_manifest=digest(cfg / (FIT + ".json")),
            table=digest(cfg / "exact.json"),
        )
        Exact(table=read(cfg / "exact.json"))
    jobs = [
        dict(
            id=f"{arm}-{seed}",
            argv=["-m", "benchmark.frontier", "--stage", stage, "--arm", arm, "--seed", str(seed)],
            samples=len(layouts(stage)) * ROUNDS[stage],
            retries=0,
            timeout_s=2400,
            stall_s=990,
        )
        for seed, arm in deployments(stage)
    ]
    return dict(context=ctx, groups=jobs, min_free_gib=65)


def collect(directory, cfg, stage):
    plan = design(cfg, stage)
    if plan != read(directory / "manifest.json") or plan != read(cfg / (stage + ".json")):
        raise ValueError("Changed frontier design")
    groups, versions, seen, proofs = {}, set(), set(), []
    if stage == CHECK:
        seen.update(read(cfg / "fit-prompts.json"))
        if len(seen) != 2 * len(SPLITS[FIT]) * (ROUNDS[FIT] * len(layouts(FIT)) + 3):
            raise ValueError("Missing calibration prompt hashes")
    for (item, work, receipt), (seed, arm) in zip(
        verified_folders(directory, plan), deployments(stage), strict=True
    ):
        code = read(work / "spec.json")["code"]
        versions.add((code, read(work / "stack.json")["vllm"][2]))
        signature = spec_id(dict(code=code, context=plan["context"], item=item))
        if len(versions) != 1 or signature != receipt["signature"] or item["id"] != f"{arm}-{seed}":
            raise ValueError("Unexpected frontier group or source")
        data = reconstruct(work, stage, seed, arm, cfg)
        raw = read_jsonl(work / "requests.jsonl")
        raw[1::2] = data
        timed = [r for r in data if not r["doc"].startswith("f-warm-")]
        if timed != read_jsonl(work / "samples.jsonl") or len(timed) != item["samples"]:
            raise ValueError("Rebuilt samples differ")
        groups[arm] = (read(work / "stack.json")["cfg"], raw)
        if len(groups) != len(ORDER[stage][0]):
            continue
        paired = {
            a: (c, [dict(r, doc=r["doc"] + "-" + r["role"]) for r in rs])
            for a, (c, rs) in groups.items()
        }
        proof = compare(paired)
        hashes = [r["prompt_sha256"] for r in raw]
        if seen.intersection(hashes) or len(set(hashes)) != len(hashes):
            raise ValueError("Prompt repeated within or across seeds")
        seen.update(hashes)
        proofs.append(
            dict(
                seed=seed,
                code=code,
                arms="".join(proof["arms"]),
                all_prompts=proof["documents"],
                tokens_per_arm=proof["compared_tokens_per_arm"],
                input_output_sha256=spec_id([(r["prompt_sha256"], r["output_ids"]) for r in raw]),
            )
        )
        for i, (doc, x) in enumerate(cases(stage, seed)):
            if doc.startswith("f-warm-"):
                continue
            by_arm = {a: rs[2 * i + 1] for a, (_, rs) in groups.items()}
            seen_count = x.features() in {y.features() for y in layouts(FIT)}
            portion = (
                "displaced"
                if isinstance(x, SplitHole)
                else "unseen"
                if not seen_count
                else "long"
                if x.features().extra > LIMIT
                else "short"
            )
            yield dict(
                seed=seed,
                doc=doc,
                prompt_sha256=by_arm["C"]["prompt_sha256"],
                portion=portion,
                state=state(x.features()),
                positions=" ".join(map(str, x.positions())),
                **{a + "_ms": by_arm[a]["ttft_ms"] for a in sorted(by_arm)},
                **{
                    a + "_read": (by_arm[a]["jobs"][0]["loaded_objects"] or 0) * CHUNK * KV_BYTES
                    for a in sorted(by_arm)
                },
                gain_ms=by_arm["C"]["ttft_ms"] - by_arm["D"]["ttft_ms"],
                **{a + "_action": by_arm[a]["action"] for a in sorted(by_arm)},
            )
        groups = {}
    if groups or len(proofs) != len(SPLITS[stage]):
        raise ValueError("Missing frontier deployments")
    yield proofs


def train(rows, cfg):
    """Keep the seed as the deployment unit. Require the complete fixed calibration grid."""
    expected = {
        doc: (seed, state(x.features()))
        for seed in SPLITS[FIT]
        for doc, x in cases(FIT, seed)
        if not doc.startswith("f-warm-")
    }
    if (
        len(rows) != len(expected)
        or len({r["prompt_sha256"] for r in rows}) != len(rows)
        or {r["doc"]: (r["seed"], r["state"]) for r in rows} != expected
    ):
        raise ValueError("Missing, repeated or non-training pair")
    by_state = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if (
            r["C_action"] != "full"
            or r["D_action"] != "memory"
            or r["gain_ms"] != r["C_ms"] - r["D_ms"]
        ):
            raise ValueError("Expected the paired forced routes")
        by_state[r["state"]][r["seed"]].append(r["gain_ms"])
    cells = {}
    for x in layouts(FIT):
        f = x.features()
        k = state(f)
        values = [by_state[k][s] for s in SPLITS[FIT]]
        if len(values) != SEEDS or any(len(v) != REPEATS for v in values):
            raise ValueError("Incomplete training layout")
        if f.extra <= LIMIT:
            cells[k] = dict(
                pairs_per_seed=list(map(len, values)), seed_medians_ms=list(map(median, values))
            )
    table = dict(
        schema=SCHEMA,
        margin_ms=MARGIN,
        max_extra=LIMIT,
        rows=cells,
        seeds=list(SPLITS[FIT]),
        manifest=digest(cfg / (FIT + ".json")),
        pairs_sha256=spec_id(rows),
    )
    Exact(table=table)
    return table


def alternatives(cfg, table):
    from policy.extension import Extension

    ratio = Extension("ratio", read(cfg / "transfer-model.json"))
    short = ShortCost(
        table=read(cfg / "cost.json"), margin_ms=read(cfg / "selection.json")["margin_ms"]
    )
    rules = dict(
        C=Selector(),
        D=Selector("memory"),
        G=Selector("bridge"),
        S=short,
        T=Selector("threshold", threshold=LIMIT + 1),
        U=Exact(table=table),
    )

    def votes(x):
        choices = {k: v.choose(x)[0] for k, v in rules.items()}
        choices["bounded_G"] = choices["G"] if x.extra <= LIMIT else "full"
        choices["bounded_ratio"] = ratio.choose(x)[0] if x.extra <= LIMIT else "full"
        return choices

    return votes


def summary(rows, cfg, table):
    groups = defaultdict(list)
    votes = alternatives(cfg, table)
    for r in rows:
        groups[r["portion"], r["state"]].append(r)
    for (portion, k), records in sorted(groups.items()):
        x = Features(*map(int, k.split("/")))
        choices = votes(x)
        if any(
            r[a + "_action"] != v for r in records for a, v in choices.items() if a + "_action" in r
        ):
            raise ValueError("Actual policy disagrees with offline choice")
        gains = [r["gain_ms"] for r in records]
        per_seed = [
            median(r["gain_ms"] for r in records if r["seed"] == s)
            for s in sorted({r["seed"] for r in records})
        ]
        yield dict(
            portion=portion,
            state=k,
            extra=x.extra,
            n=len(gains),
            C_mean_ms=fmean(r["C_ms"] for r in records),
            D_mean_ms=fmean(r["D_ms"] for r in records),
            median_gain_ms=median(gains),
            min_seed_median_ms=min(per_seed),
            max_seed_median_ms=max(per_seed),
            D_faster=sum(g > 0 for g in gains),
            **choices,
        )


def score(rows, cfg, table):
    """Compare deployments directly and replay selectors on the same forced time pairs."""
    votes = alternatives(cfg, table)
    groups = defaultdict(list)
    for r in rows:
        x = Features(*map(int, r["state"].split("/")))
        choices = votes(x)
        for rule, action in choices.items():
            forced = "C" if action == "full" else "D"
            for source, arm in [("replay", forced), ("live", rule)]:
                if source == "live" and rule not in ("C", "T", "U", "D"):
                    continue
                time, volume = r[arm + "_ms"], r[arm + "_read"]
                if volume != r[forced + "_read"] or (
                    source == "live" and r[arm + "_action"] != action
                ):
                    raise ValueError("Direct action or bytes differ from the same-state choice")
                observation = (
                    time,
                    volume,
                    time - min(r["C_ms"], r["D_ms"]),
                    action,
                    choices["U"] != action,
                    choices["T"] != action,
                )
                for seed in (str(r["seed"]), "all"):
                    for part in (r["portion"], "all"):
                        groups[part, seed, source, rule].append(observation)
    for (part, seed, source, rule), data in sorted(groups.items()):
        times, volumes, loss, actions, du, dt = zip(*data, strict=True)
        yield dict(
            portion=part,
            seed=seed,
            source=source,
            rule=rule,
            n=len(times),
            mean_ms=fmean(times),
            read_bytes=sum(volumes),
            declines=actions.count("memory"),
            different_U=sum(du),
            different_T=sum(dt),
            mean_forced_regret_ms=fmean(loss) if source == "replay" else "",
        )


def assess(scores):
    compared = {
        (r["seed"], r["source"], r["rule"]): r["mean_ms"] for r in scores if r["portion"] == "short"
    }
    direct = {
        str(s): compared[str(s), "live", "T"] - compared[str(s), "live", "U"] for s in SPLITS[CHECK]
    }
    replay = {
        a: compared["all", "replay", a] - compared["all", "replay", "U"]
        for a in ("C", "S", "T", "bounded_G", "bounded_ratio")
    }
    return dict(
        direct_T_minus_U_ms=direct,
        replay_reference_minus_U_ms=replay,
        supported_contiguous_short_only=True,
        isolated_incremental_value=min(*direct.values(), *replay.values()) > 0,
        replaces_service_default=False,
    )


def analyze(directory, cfg, out, stage):
    *rows, proofs = collect(directory, cfg, stage)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "pairs.csv", rows)
    write_csv(out / "proofs.csv", proofs)
    if stage == FIT:
        table = train(rows, cfg)
        dump(out / "exact.json", table)
    else:
        table = read(cfg / "exact.json")
        scores = list(score(rows, cfg, table))
        write_csv(out / "scores.csv", scores)
        dump(out / "decision.json", assess(scores))
    write_csv(out / "layouts.csv", list(summary(rows, cfg, table)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=SPLITS)
    p.add_argument("--cfg", type=Path, default=Path("configs"))
    args = p.parse_args()
    frozen_write(args.cfg / (args.stage + ".json"), design(args.cfg, args.stage))
