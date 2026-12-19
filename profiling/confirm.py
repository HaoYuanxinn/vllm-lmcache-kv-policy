"""Independent confirmation after exploring feedback. No tuning on the confirmation data."""

import argparse
from itertools import pairwise, permutations
from pathlib import Path

from ops.batch import digest, read
from policy.feedback import SHORT
from profiling import feedback
from profiling.calibrate import frozen_write
from profiling.protocol import CAP_SEED, PILOT_SEED, item, manifest, separated

SEEDS = (93827, 97453, 101513, 106619)
ARMS = ("C", "S", "T", "WS")
ORDERS = (
    ("C", "S", "WS", "T"),
    ("S", "T", "C", "WS"),
    ("T", "WS", "S", "C"),
    ("WS", "C", "T", "S"),
)


def design(cfg):
    trial = read(cfg / "feedback-protocol.json")
    base = read(cfg / "protocol.json")
    if trial != feedback.design(cfg) or SHORT != trial["short_limit"]:
        raise ValueError("Feedback guard or its fixed operating conditions changed")
    separated((CAP_SEED, PILOT_SEED, 41117, *base["seeds"], *trial["seeds"], *SEEDS))
    if any(set(col) != set(ARMS) for col in (*ORDERS, *zip(*ORDERS, strict=True))):
        raise ValueError("Each arm must occupy each position once")
    if sorted(p for row in ORDERS for p in pairwise(row)) != sorted(permutations(ARMS, 2)):
        raise ValueError("Preceding arms must be balanced")
    return dict(
        schema=1,
        question="Does the bounded cost rule save reads with service guardrails without polling?",
        primary="S versus C. Same pooled point requirements for T versus C as a challenger.",
        diagnostics="S versus T checks dependence on the table. WS versus S checks observer effects, including merged streams.",
        interval="Show per-seed ratios and all 4**4 paired resamples of whole seeds. No extra selection or significance rule.",
        arms=dict(C="full", S="short_cost", T="threshold", WS="observe_short"),
        seeds=list(SEEDS),
        orders=[list(order) for order in ORDERS],
        n=1000,
        rate=trial["rate"],
        short_limit=SHORT,
        threshold=SHORT + 1,
        progress="worker",
        slo=trial["slo"],
        guard={
            k: trial[k]
            for k in (
                "max_read_ratio",
                "max_ttft_p95_ratio",
                "max_tpot_p95_ratio",
                "min_goodput_ratio",
                "max_errors",
            )
        },
        table=trial["table"],
        selection=trial["selection"],
        reference=digest(cfg / "feedback-protocol.json"),
        paired_bootstrap=dict(seed=115471, draws=2000, block_size=50),
    )


def workload(cfg, plan):
    runs = []
    for seed, order in zip(plan["seeds"], plan["orders"], strict=True):
        for arm in order:
            group = item(arm, seed, plan["n"], rate=plan["rate"])
            group["argv"].extend(["--progress-mode", plan["progress"]])
            runs.append(group)
    return manifest(
        cfg,
        "independent test of the four-chunk guard without a scheduler poller",
        runs,
        dict(load=80, confirmation=digest(cfg / "confirm-protocol.json")),
    )


def freeze(cfg):
    trial = design(cfg)
    frozen_write(cfg / "confirm-protocol.json", trial)
    frozen_write(cfg / "confirm.json", workload(cfg, trial))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--freeze", action="store_true", required=True)
    freeze(p.parse_args().config_dir)
