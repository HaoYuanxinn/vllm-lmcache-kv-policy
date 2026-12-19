"""Compare forced alternatives with genuinely deployed decisions on held-out documents."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read
from profiling.calibrate import disjoint, pairs, selectors, tune
from profiling.figures import BLUE, INK, MUTED, SVG, TEAL
from profiling.stats import describe, paired_median, quantile, write_csv
from profiling.verify import compare, load_arms

NAMES = {"C": "full", "D": "memory", "E": "threshold", "F": "cost", "G": "bridge"}
COLORS = {"full": TEAL, "memory": BLUE}
MIB = CHUNK * KV_BYTES / 2**20


def deployed(arms, units, policies):
    docs = {u.doc: u for u in units}
    if set(arms) != set(NAMES.values()):
        raise ValueError("Expected all five deployed arms")
    rows, by_arm = [], {}
    for label, name in NAMES.items():
        svc, measured = arms[name]
        if svc["mode"] != name or svc["tier"] != "tiered" or svc["stock_policy"]:
            raise ValueError("Incorrect experimental stack")
        by_arm[label] = {}
        for r in measured:
            u = docs[r["doc"]]
            decision, reason = policies[label].choose(u.x)
            first = r["jobs"][0]["plans"][0]
            if (
                decision != r["action"]
                or decision != first["action"]
                or first["reason"] != reason
                or r["prompt_sha256"] != u.prompt
                or first["disk"] != u.x.disk
            ):
                raise ValueError(f"Online choice differs from frozen policy for {u.doc}")
            cost = u.time(decision) - min(u.full, u.memory)
            row = dict(
                doc=u.doc,
                arm=label,
                **vars(u.x),
                extra=u.x.extra,
                key=u.x.key,
                gain_ms=u.full - u.memory,
                decision=decision,
                reason=reason,
                selected_pair_ms=u.time(decision),
                measured_ms=r["ttft_ms"],
                regret_ms=cost,
                l2_mib=r["jobs"][0]["submitted_bytes"] / 2**20,
                native_us=first["native_ns"] / 1000,
                extra_us=first["extra_ns"] / 1000,
            )
            by_arm[label][u.doc] = row
            rows.append(row)
    return rows, by_arm


def aggregate(groups):
    result = {}
    for k, docs in groups.items():
        v = list(docs.values())
        timed = [r["measured_ms"] for r in v]
        mistakes = [r["regret_ms"] for r in v]
        result[k] = dict(
            n=len(v),
            mean_ms=fmean(timed),
            p50_ms=median(timed),
            p95_ms=quantile(timed, 0.95),
            disagreements=sum(r > 0 for r in mistakes),
            mean_regret_ms=fmean(mistakes),
            total_read_mib=sum(r["l2_mib"] for r in v),
            actions=dict(Counter(r["decision"] for r in v)),
            extra_us=describe([r["extra_us"] for r in v]),
            native_us=describe([r["native_us"] for r in v]),
        )
    return result


def matrix(units, table, policies):
    bins = defaultdict(list)
    for u in units:
        bins[u.x].append(u)
    rows = []
    for x, group in sorted(bins.items(), key=lambda z: (z[0].extra, z[0].memory, z[0].disk)):
        stats = paired_median({u.doc: u.full for u in group}, {u.doc: u.memory for u in group})
        bucket = table["buckets"][x.key]["memory"]
        rows.append(
            dict(
                **vars(x),
                extra=x.extra,
                extra_tokens=x.extra * CHUNK,
                read_mib=x.disk * MIB,
                train_n=bucket["n"],
                train_median_ms=bucket["gain_ms"],
                train_lower_ms=bucket["lower_ms"],
                key=x.key,
                E=policies["E"].choose(x)[0],
                F=policies["F"].choose(x)[0],
                G=policies["G"].choose(x)[0],
                **stats,
            )
        )
    return rows


def draw(out, cells, report):
    svg = SVG(
        1280,
        718,
        "多复用多少 token，值得付出多少读盘时间？",
        "独立受控测试 · 同一预取入口 · 每格 "
        + str(cells[0]["n"])
        + " 个配对文档 · 16 个 vLLM 块组成一个 256-token 外部块",
    )
    svg.text(48, 146, "单格为 TTFT（完整加载 − 只取 L1）的配对中位差，单位 ms", 17, weight=700)
    svg.text(48, 186, "额外复用", 14, MUTED)
    svg.text(185, 186, "已有 L1", 14, MUTED, "end")
    xaxis = sorted({c["disk"] for c in cells})
    yaxis = sorted({(c["extra"], c["memory"]) for c in cells})
    right = 788
    pitch = (right - 214) / len(xaxis)
    step = 334 / len(yaxis)
    for i, d in enumerate(xaxis):
        svg.text(214 + (i + 0.5) * pitch, 186, f"{d * MIB:g} MiB", 14, MUTED, "middle")
    for i, (n, m) in enumerate(yaxis):
        y = 204 + i * step
        svg.text(48, y + step * 0.56, f"{n * CHUNK:,}", 16, INK, weight=600)
        svg.text(185, y + step * 0.56, f"{m * CHUNK:,}", 15, MUTED, "end")
        for j, d in enumerate(xaxis):
            x = 214 + j * pitch
            c = next((e for e in cells if (e["extra"], e["memory"], e["disk"]) == (n, m, d)), None)
            if c is None:
                svg.rect(x, y, pitch - 6, step - 6, "#f1f5f7", 4)
                continue
            actual = "full" if c["median"] <= 0 else "memory"
            svg.rect(x, y, pitch - 6, step - 6, COLORS[actual], 4)
            svg.text(
                x + pitch / 2 - 3,
                y + step * 0.56,
                f"{c['median']:+.1f}",
                16,
                "white",
                "middle",
                650,
            )
            if actual != c["F"]:
                svg.dot(x + pitch - 14, y + 8, "#ffa62b", 5)
    for i, (name, color) in enumerate(
        [("完整加载更快", TEAL), ("只取 L1 更快", BLUE), ("F 与格内较快动作不同", "#ffa62b")]
    ):
        x = 57 + i * 212
        svg.dot(x, 568, color, 7)
        svg.text(x + 14, 573, name, 14)
    svg.text(
        48,
        608,
        "前两列单位为 token。上方列名表示完整方案比只取 L1 多读的载荷。灰格未测。",
        14,
        MUTED,
    )
    svg.line(810, 134, 810, 620)
    svg.text(847, 146, "在同一批强制重放中，选错有多贵？", 17, weight=700)
    svg.text(847, 181, "平均额外等待（ms / 请求）", 14, MUTED)
    peak = max(r["mean_regret_ms"] for r in report.values())
    for i, (label, title) in enumerate(
        zip(NAMES, ("完整加载", "只取 L1", "长度阈值", "代价表", "缺口规则"), strict=True)
    ):
        line = report[label]
        y = 217 + i * 66
        n, v = line["disagreements"], line["mean_regret_ms"]
        svg.text(847, y, f"{label}   {title}", 16, INK, weight=600)
        svg.text(1112, y, f"{n}/{line['n']} 次较慢", 14, MUTED, "end")
        svg.text(1228, y, f"{v:.2f}", 17, INK, "end", 650)
        svg.rect(847, y + 14, 381, 13, "#eaf1f3", 3)
        svg.rect(847, y + 14, 381 * v / max(peak, 1e-6), 13, TEAL if label == "F" else BLUE, 3)
    svg.text(847, 555, "每条请求先取两次强制重放的较小 TTFT。", 14, MUTED)
    svg.text(847, 581, "再计算所选路径与这个参照的时间差。", 14, MUTED)
    svg.text(847, 607, "此参照只在评估时可见，包含运行波动。", 14, MUTED)
    svg.line(48, 637, 1232, 637)
    svg.text(
        48,
        668,
        "主存缺口由本实验主动构造。E、F、G 在独立服务中真实执行，逐条核对在线决策。右侧仅用成对重放估计选错的代价。",
        14,
        MUTED,
    )
    svg.text(
        48,
        693,
        "短样本反映边界，方向以带符号差值表示。各布局权重相同，不能用这里的平均收益推算实际混合负载。",
        14,
        MUTED,
    )
    svg.save(out / "choices.svg")


def render(train, val, test, config_dir, out):
    training, validation = (pairs(load_arms(p)) for p in (train, val))
    arms = load_arms(test)
    proof, testing = compare(arms), pairs(arms)
    disjoint(training, validation, testing)
    selection, table = read(config_dir / "selection.json"), read(config_dir / "cost.json")
    fresh, params = tune(training, validation)
    if fresh != table or any(selection[k] != v for k, v in params.items()):
        raise ValueError("Rebuilt training estimates or validation settings differ")
    if proof["conditions"] != selection["conditions"]:
        raise ValueError("Test and calibration conditions differ")
    ctx = read(test / "manifest.json")["context"]
    if ctx.get("selection") != digest(config_dir / "selection.json") or ctx.get("table") != digest(
        config_dir / "cost.json"
    ):
        raise ValueError("Holdout manifest does not match frozen policy")
    policies = selectors(selection, table)
    rows, groups = deployed(arms, testing, policies)
    summary = aggregate(groups)
    cells = matrix(testing, table, policies)
    diffs = {}
    observed = {k: {doc: r["measured_ms"] for doc, r in g.items()} for k, g in groups.items()}
    for arm in ("C", "D", "E", "G"):
        diffs[arm + "-F"] = paired_median(observed[arm], observed["F"])
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "holdout.json", dict(agreement=proof, deployed=summary, paired_measured_ms=diffs))
    write_csv(out / "decisions.csv", rows)
    write_csv(out / "cells.csv", cells)
    draw(out, cells, summary)
    for k, r in summary.items():
        print(k, {name: round(v, 3) for name, v in r.items() if isinstance(v, (float, int))})
    print(diffs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for s in ("training", "validation", "holdout"):
        ap.add_argument(s, type=Path)
    ap.add_argument("--config-dir", type=Path, default=Path("configs"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render(args.training, args.validation, args.holdout, args.config_dir, args.out)
