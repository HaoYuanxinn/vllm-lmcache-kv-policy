"""Check fixed versus automatic vLLM sizing on exactly the same open-loop requests."""

import argparse
from pathlib import Path

from ops.batch import dump, read
from profiling import prefetch
from profiling.protocol import ARMS
from profiling.stats import write_csv
from profiling.study import inspect, paired_intervals, summary_row


def check_commands(record, automatic):
    argv = record["vllm"]
    budget = record["cfg"]["gpu_bytes"]
    if "--gpu-memory-utilization" in argv:
        raise ValueError("Memory utilization override in the automatic sizing comparison")
    flag = "--kv-cache-memory-bytes"
    if automatic:
        if budget is not None or flag in argv:
            raise ValueError("Automatic run still limits the KV cache")
    elif budget != 4 << 30 or argv.count(flag) != 1 or argv[argv.index(flag) + 1] != str(budget):
        raise ValueError("Expected the 4 GiB reference")
    # Compare flags and served-model names, not the executable and local model path.
    if argv[1] != "serve":
        raise ValueError("Expected a vLLM serving process")
    command = argv[3:]
    if not automatic:
        k = command.index(flag)
        command = command[:k] + command[k + 2 :]
    return command


def change(ref, test):
    for k in ("arm", "seed", "n", "generated", "prompt", "load"):
        if ref[k] != test[k]:
            raise ValueError(f"Different {k} in sizing comparison")
    values = (
        "ttft_ms_p95",
        "tpot_ms_p95",
        "goodput",
        "gpu_fraction",
        "mp_fraction",
        "loaded_gib",
        "store_submitted_gib",
        "written_gib",
        "offers",
        "declined",
        "preemptions",
    )
    return dict(
        arm=test["arm"],
        seed=test["seed"],
        n=test["n"],
        fixed_tokens=ref["kv_capacity"],
        auto_min=test["kv_min"],
        auto_max=test["kv_max"],
        **{k + "_auto_minus_fixed": test[k] - ref[k] for k in values},
    )


def render(fixed, automatic, cfg, out):
    plan = read(cfg / "protocol.json")
    lhs, baseline, ref_proof = inspect(fixed, plan, cfg)
    rhs, measured, obs_proof = inspect(automatic, plan, cfg, automatic=True)
    if lhs != rhs or lhs != 80 or ref_proof != obs_proof:
        raise ValueError("Timing trajectory, inputs or generated tokens changed across budgets")
    summary, per_seed, diff = [], [], []
    for k in ARMS:
        for a, b in zip(baseline[k], measured[k], strict=True):
            ident = f"{k}-{a.seed}"
            ref = check_commands(read(fixed / ident / "stack.json"), False)
            trial = check_commands(read(automatic / ident / "stack.json"), True)
            if ref != trial:
                raise ValueError(f"Runtime flags differ for {ident}")
            entry = summary_row([b], rhs, b.seed, automatic=True)
            diff.append(change(summary_row([a], lhs, a.seed), entry))
            per_seed.append(entry)
        row = summary_row(measured[k], rhs, "pooled", automatic=True)
        diff.append(change(summary_row(baseline[k], lhs, "pooled"), row))
        summary.append(row)
        print(
            k, row["kv_min"], row["kv_max"], round(row["ttft_ms_p95"], 2), round(row["goodput"], 3)
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "changes.csv", diff)
    write_csv(out / "paired.csv", paired_intervals(measured, plan["paired_bootstrap"]))
    dump(out / "agreement.json", obs_proof)
    prefetch.render([automatic], out, plot=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixed", type=Path)
    p.add_argument("automatic", type=Path)
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(args.fixed, args.automatic, args.config_dir, args.out)
