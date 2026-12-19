"""Recheck the independent short-prefix experiment and its two implementation controls."""

import argparse
import math
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from pathlib import Path

from ops.batch import digest, dump, read, spec_id
from ops.bundle import group_data
from policy.core import Selector
from policy.feedback import ShortCost
from profiling.confirm import ARMS, design, workload
from profiling.dispatch import cadence, check_spans
from profiling.dynamics import opportunity
from profiling.evidence import read_jsonl
from profiling.feedback import monitor_stats
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.protocol import GPU_BYTES, groups
from profiling.stats import quantile, write_csv
from profiling.study import agreement, check_service, observe, paired_intervals, summary_row

PAIRS = (("S", "C"), ("T", "C"), ("S", "T"), ("WS", "S"))
LIMITS = {
    "loaded_gib": "max_read_ratio",
    "ttft_ms_p95": "max_ttft_p95_ratio",
    "tpot_ms_p95": "max_tpot_p95_ratio",
    "goodput": "min_goodput_ratio",
}


def guard(treatment, reference, limits, *, allow_undefined=False):
    """An empty baseline never passes a relative check, including 0 / 0.

    The original trials require positive baselines. Sparse trace windows can
    legitimately contain no completed reads or no on-time completions.
    """
    if any(
        not math.isfinite(row[k]) or row[k] < 0 for row in (treatment, reference) for k in LIMITS
    ):
        raise ValueError("Invalid service metric")
    if not allow_undefined and any(reference[k] == 0 for k in LIMITS):
        raise ValueError("Undefined confirmation ratio")
    ratios = {k: treatment[k] / reference[k] if reference[k] else None for k in LIMITS}
    checks = {
        k: ratios[k] is not None
        and (ratios[k] >= limits[rule] if rule.startswith("min") else ratios[k] <= limits[rule])
        for k, rule in LIMITS.items()
    }
    checks["no_errors"] = treatment["errors"] == reference["errors"] == limits["max_errors"]
    return dict(ratios=ratios, checks=checks, passed=all(checks.values()))


def compare_plans(rows, short, threshold, *, group=None, details=None):
    """Evaluate both rules on exactly the same observed state. Do not simulate latency."""
    stats = Counter()
    for r in rows:
        for job in r["jobs"]:
            x = opportunity(job)
            if x is None:
                continue
            a, why = short.choose(x)
            b, why_t = threshold.choose(x)
            if details is not None:
                # A row has two policy votes but exactly one execution. Keep them distinct.
                details.append(
                    dict(
                        group=group,
                        key=r["key"],
                        id=r["id"],
                        job=job["job"],
                        searched=x.searched,
                        memory=x.memory,
                        full=x.full,
                        extra=x.extra,
                        disk=x.disk,
                        bucket=x.key,
                        observed_action=job["plans"][0]["action"],
                        observed_loaded_objects=job["loaded_objects"],
                        S_vote=a,
                        S_reason=why,
                        T_vote=b,
                        T_reason=why_t,
                        different=int(a != b),
                    )
                )
            stats["offered"] += 1
            stats["S_declines"] += a == "memory"
            stats["T_declines"] += b == "memory"
            if a == b:
                continue
            if a != "full" or b != "memory":
                raise ValueError("The length-only rule failed to contain S's choices")
            stats["different"] += 1
            stats["different_disk_blocks"] += x.disk
            stats["unknown_among_different"] += why == "unknown"
    keys = (
        "offered",
        "S_declines",
        "T_declines",
        "different",
        "different_disk_blocks",
        "unknown_among_different",
    )
    return {k: stats[k] for k in keys}


def inspect(folder, cfg):
    plan = read(cfg / "confirm-protocol.json")
    spec = read(folder / "manifest.json")
    if plan != design(cfg) or spec != workload(cfg, plan) or spec != read(cfg / "confirm.json"):
        raise ValueError("Unexpected confirmation protocol")
    margin = read(cfg / "selection.json")["margin_ms"]
    table = read(cfg / "cost.json")
    short = ShortCost(table=table, margin_ms=margin)
    pure = Selector("threshold", threshold=plan["threshold"])
    policies = {"C": Selector(), "S": short, "WS": short, "T": pure}
    arms, refs, proof = defaultdict(list), {}, {}
    history, progress, actions, details = [], [], [], []
    for ident, s, w, rows, settings in groups(folder):
        arm, seed = s["arm"], s["seed"]
        check_service(arm, settings, cfg, GPU_BYTES)
        expected_hash = plan["table"] if arm in {"WS", "S"} else None
        if (
            ident != f"{arm}-{seed}"
            or s["rate"] != plan["rate"]
            or s["table_sha256"] != expected_hash
        ):
            raise ValueError("Changed service or table")
        refs[seed] = agreement(refs.get(seed), rows)
        sig = dict(
            n=len(rows),
            generated=sum(r["output_n"] for r in rows),
            inputs_outputs=spec_id(refs[seed]),
            trajectory=s["trajectory"],
        )
        if proof.setdefault(str(seed), sig) != sig:
            raise ValueError("Different replay across confirmation arms")
        d = folder / ident
        receipt = read(d / "complete.json")
        d = group_data(d, receipt)
        for name in ("mp.jsonl", "progress_spans.json"):
            if digest(d / name) != receipt["hashes"][name]:
                raise ValueError("Changed capture")
        _, ticks = check_spans(rows, w, read(d / "progress_spans.json"), plan["progress"])
        progress.append(dict(group=ident, **cadence(rows), **ticks))
        events = read_jsonl(d / "mp.jsonl")
        if arm == "WS":
            history.append(monitor_stats(ident, arm, rows, events, w, short.selector))
        elif any(e.get("kind") == "scheduler" for e in events):
            raise ValueError("Unplanned scheduler poller")
        audit = observe(s, w, rows, settings, plan["slo"], policies[arm])
        arms[arm].append(audit)
        action = compare_plans(rows, short, pure, group=ident, details=details)
        if audit.counts["offers"] != action["offered"]:
            raise ValueError("Inconsistent first-plan count")
        actions.append(dict(group=ident, **action))
    if set(arms) != set(ARMS) or any(
        [o.seed for o in arm] != plan["seeds"] for arm in arms.values()
    ):
        raise ValueError("Missing or unpaired confirmation arm")
    caps = {o.capacity for a in arms.values() for o in a}
    if len(caps) != 1 or min(caps) < 9216:
        raise ValueError("Different GPU budgets")
    return arms, proof, history, progress, actions, details


def pool(observations):
    """Keep whole-seed windows, including the drain of the final client response."""
    rows = [r for o in observations for r in o.rows]
    if not rows or any(o.seconds <= 0 for o in observations):
        raise ValueError("Invalid window")
    return dict(
        loaded_gib=sum(o.counts["loaded"] for o in observations) / 2**30,
        ttft_ms_p95=quantile([r[0] for r in rows], 0.95),
        tpot_ms_p95=quantile([r[1] for r in rows], 0.95),
        goodput=sum(o.counts["good"] for o in observations) / sum(o.seconds for o in observations),
        errors=sum(o.counts["errors"] for o in observations),
        merged_pct=100 * sum(o.counts["merged"] for o in observations) / len(rows),
    )


def seed_comparisons(arms, limits):
    """Exhaustive paired resampling with multiplicities. Recompute each pooled P95."""
    seeds = [o.seed for o in arms["C"]]
    n = len(seeds)
    if n != 4 or len(set(seeds)) != n or any([o.seed for o in a] != seeds for a in arms.values()):
        raise ValueError("Need all four seeds in the same order")

    @cache
    def scores(key, indices):
        return pool([arms[key][i] for i in indices])

    distributions, by_seed = [], []
    for treatment, ref in PAIRS:
        labels = dict(arm=treatment, reference=ref)

        def evaluate(indices, treatment=treatment, ref=ref):
            a = scores(treatment, indices)
            b = scores(ref, indices)
            return {
                **guard(a, b, limits)["ratios"],
                "merged_diff_pp": a["merged_pct"] - b["merged_pct"],
            }

        stats = evaluate(tuple(range(n)))
        samples = [evaluate(tuple(sorted(idx))) for idx in product(range(n), repeat=n)]
        for i, s in enumerate(seeds):
            by_seed.append(dict(**labels, seed=s, **evaluate((i,))))
        for metric, v in stats.items():
            values = [sample[metric] for sample in samples]
            distributions.append(
                dict(
                    **labels,
                    metric=metric,
                    estimate=v,
                    low=quantile(values, 0.025),
                    high=quantile(values, 0.975),
                    draws=len(values),
                )
            )
    return distributions, by_seed


def comparison_figure(out, intervals, plan, actions):
    """One common percentage scale for S/C and T/C. Use whole-seed intervals only."""
    values = {(r["arm"], r["reference"], r["metric"]): r for r in intervals}
    metrics = [
        ("loaded_gib", "成功读盘量", "越低越好"),
        ("ttft_ms_p95", "首 token P95", "越低越好"),
        ("tpot_ms_p95", "TPOT P95", "越低越好"),
        ("goodput", "达标请求 / 秒", "越高越好"),
    ]
    endpoints = [
        100 * (r[k] - 1)
        for r in intervals
        if r["reference"] == "C"
        for k in ("low", "high", "estimate")
        if r["metric"] in LIMITS
    ]
    step = max(5, 5 * math.ceil((max(25, -min(endpoints)) + max(15, max(endpoints))) / 45))
    lo = step * math.floor(min(-25, min(endpoints)) / step)
    hi = step * math.ceil(max(15, max(endpoints)) / step)

    def x(pct):
        return 284 + 580 * (pct - lo) / (hi - lo)

    def delta(value):
        return f"{100 * (value - 1):+.2f}%"

    n = plan["n"] * len(plan["seeds"])
    svg = SVG(
        1260,
        718,
        "限制重算后，首 token 和解码各变了多少？",
        f"对照 C 完整加载　·　每组 {n:,} 条合成问答　·　每秒 {plan['rate']:g} 条　·　固定 4 GiB GPU KV　·　下图三组均未开启指标轮询",
    )
    for pos, color, label in [(48, TEAL, "S　代价表加长度上限"), (295, BLUE, "T　只看长度")]:
        svg.dot(pos + 6, 139, color, 7)
        svg.text(pos + 24, 145, label, 16, INK, weight=600)
    svg.line(516, 128, 516, 149, ORANGE, 3)
    svg.text(530, 145, "预设界限", 16, INK)
    svg.text(989, 145, "相对变化", 16, INK, "end", 600)
    svg.text(1214, 145, "整轮重采样区间", 16, INK, "end", 600)
    for t in range(lo, hi + 1, step):
        svg.line(x(t), 185, x(t), 592, "#9bafb9" if t == 0 else "#e6edf1", 2 if t == 0 else 1)
        svg.text(x(t), 176, f"{t:+d}%" if t else "同 C", 14, MUTED, "middle")
    for i, (key, name, direction) in enumerate(metrics):
        y = 236 + i * 102
        svg.text(48, y - 4, name, 19, INK, weight=650)
        bound = 100 * (plan["guard"][LIMITS[key]] - 1)
        op = "≥" if LIMITS[key].startswith("min") else "≤"
        svg.text(48, y + 22, f"{direction}　{op} {bound:+.0f}%", 15, MUTED)
        svg.line(x(bound), y - 32, x(bound), y + 32, ORANGE, 2.5)
        for arm, color, dy in (("S", TEAL, -17), ("T", BLUE, 17)):
            row = values[arm, "C", key]
            a, b, p = [x(100 * (row[k] - 1)) for k in ("low", "high", "estimate")]
            h = y + dy
            svg.text(232, h + 6, arm, 17, color, "middle", 700)
            svg.line(a, h, b, h, color, 3)
            for end in (a, b):
                svg.line(end, h - 5, end, h + 5, color, 2)
            svg.dot(p, h, color, 7)
            svg.text(989, h + 6, delta(row["estimate"]), 18, color, "end", 700)
            svg.text(1214, h + 6, f"[{delta(row['low'])}, {delta(row['high'])}]", 16, INK, "end")
        svg.line(48, y + 51, 1214, y + 51)
    different = sum(r["different"] for r in actions)
    offers = sum(r["offered"] for r in actions)
    svg.text(
        48,
        630,
        f"同一输入上，S 与 T 在 {offers:,} 次可读盘的首次规划中有 {different} 次选择不同。这个计数没有假定未执行动作的时延。",
        17,
        INK,
        weight=600,
    )
    draws = values["S", "C", "ttft_ms_p95"]["draws"]
    svg.text(
        48,
        664,
        f"圆点为合并后的相对变化。横线是四个种子按整轮配对重采样 {draws} 次后的 2.5% 与 97.5% 分位，反映这四轮内部波动。",
        15,
        MUTED,
    )
    svg.text(
        48,
        691,
        "验收用合并点估计，并要求无失败。判断代价表是否有额外收益，需要看 S 和 T 的直接配对差。",
        15,
        MUTED,
    )
    svg.save(out / "comparison.svg")


def render(folder, cfg, out):
    arms, proof, history, progress, actions, details = inspect(folder, cfg)
    plan = read(cfg / "confirm-protocol.json")
    table = {k: summary_row(arms[k], 80, "pooled") for k in ARMS}
    intervals, ratios = seed_comparisons(arms, plan["guard"])
    for k, row in table.items():
        if any(abs(row[key] - v) > 1e-8 for key, v in pool(arms[k]).items() if key in row):
            raise ValueError("Pooled indicators disagree")
    verdict = {k: guard(table[k], table["C"], plan["guard"]) for k in ("S", "T")}
    out.mkdir(exist_ok=True, parents=True)
    dump(out / "agreement.json", proof)
    dump(out / "guards.json", verdict)
    write_csv(out / "summary.csv", list(table.values()))
    write_csv(out / "per_seed.csv", [summary_row([o], 80, o.seed) for k in ARMS for o in arms[k]])
    write_csv(out / "paired.csv", paired_intervals(arms, plan["paired_bootstrap"], main="S"))
    write_csv(out / "seed_intervals.csv", intervals)
    write_csv(out / "seed_ratios.csv", ratios)
    write_csv(out / "actions.csv", actions)
    write_csv(out / "votes.csv", details)
    write_csv(out / "sensors.csv", history)
    write_csv(out / "progress.csv", progress)
    comparison_figure(out, intervals, plan, actions)
    return verdict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(render(a.folder, a.config_dir, a.out))
