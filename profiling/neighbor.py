"""Check the neighbor probe on the server or replay it from its exported records."""

import argparse
import itertools
import math
from pathlib import Path
from statistics import median

from benchmark.neighbor import MODES, ORDERS, SEEDS, TRIGGER, WARM, WIDTH, N, design, reconstruct
from ops.batch import dump, read
from ops.bundle import verified_groups
from profiling.calibrate import frozen_write
from profiling.evidence import read_jsonl
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL, nice_scale
from profiling.stats import quantile, write_csv

FIELDS = ("peak_change_ms", "total_change_ms", "probe_tpot_ms", "other_ttft_ms")


def freeze(cfg):
    frozen_write(cfg / "neighbor.json", design(cfg))


def compare(pairs):
    seeds = []
    for seed, order in zip(SEEDS, ORDERS, strict=True):
        subset = [row for row in pairs if row["seed"] == seed]
        if len(subset) != N or len({row["doc"] for row in subset}) != N:
            raise ValueError("Expected a complete set of paired documents in each deployment")
        seeds.append(
            dict(
                seed=seed,
                order=order,
                **{k: median(r[k] for r in subset) for k in FIELDS},
            )
        )
    # The unit of replication is a pair of deployments. Enumerate all 6**6 seed resamples.
    effects = {}
    for k in FIELDS:
        points = [s[k] for s in seeds]
        draws = [median(t) for t in itertools.product(points, repeat=len(points))]
        effects[k] = dict(
            estimate=median(points),
            low=quantile(draws, 0.025),
            high=quantile(draws, 0.975),
            positive_seeds=sum(x > 0 for x in points),
        )
    return seeds, effects


def pauses(traces):
    """Descriptive only. Label gaps by the preceding token, without filtering any pair."""
    records = []
    for doc, variants in traces.items():
        for arm in MODES:
            values = variants[arm]
            if len(values) != 2 * WIDTH or any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("Invalid neighborhood of arrival times")
            for phase, start, part in (
                ("before", TRIGGER - WIDTH, values[:WIDTH]),
                ("after", TRIGGER, values[WIDTH:]),
            ):
                peaks = sorted(enumerate(part, start), key=lambda x: -x[1])
                records.append(
                    dict(
                        doc=doc,
                        arm=arm,
                        phase=phase,
                        max_gap=peaks[0][0],
                        max_ms=peaks[0][1],
                        second_gap=peaks[1][0],
                        second_ms=peaks[1][1],
                        over_100ms=sum(v > 100 for v in part),
                        gaps_over_100ms=" ".join(
                            str(i) for i, v in enumerate(part, start) if v > 100
                        ),
                    )
                )
    return records


def evaluate(job, cfg, out=None):
    spec = read(job / "manifest.json")
    if spec != design(cfg) or spec != read(cfg / "neighbor.json"):
        raise ValueError("Unrecognized observer protocol")
    if (job / "runner.exit").exists():
        deployments = [(item, p) for item, p, _ in verified_groups(job)]
    else:
        deployments = [(item, job / item["id"]) for item in spec["groups"]]
    rows, inputs, lines, versions = {}, {}, {}, set()
    for item, folder in deployments:
        arm, s = item["id"].split("-")
        seed = int(s)
        stack = read(folder / "stack.json")["cfg"]
        versions.add(read(folder / "spec.json")["code"])
        expected = dict(
            gpu=0,
            tier="tiered",
            mode=MODES[arm],
            gpu_bytes=4 * 2**30,
            eager=False,
            invariant=True,
            capture_keys=True,
            reset=True,
            trace=True,
            stock_policy=False,
            eager_prefetch=False,
            l1_gib=8,
            margin_ms=read(cfg / "selection.json")["margin_ms"],
        )
        if any(stack[k] != v for k, v in expected.items()):
            raise ValueError(f"Different setup {folder}")
        measured, identity = reconstruct(folder, arm, seed)
        if measured != read_jsonl(folder / "samples.jsonl") or len(measured) != N:
            raise ValueError("Saved result differs from raw streams")
        if inputs.setdefault(seed, identity) != identity:
            raise ValueError(f"Unmatched prompts or generated tokens at {seed}")
        observers = read_jsonl(folder / "requests.jsonl")[1::3][WARM:]
        for r, raw in zip(measured, observers, strict=True):
            if (r["doc"], arm) in rows:
                raise ValueError("Duplicate deployment")
            rows[r["doc"], arm] = r
            k = TRIGGER - 1
            lines[r["doc"], arm] = raw["itl_ms"][k - WIDTH : k + WIDTH]
    if len(versions) != 1 or len(rows) != 2 * N * len(SEEDS):
        raise ValueError("Incomplete or inconsistent measurements")
    pairs, traces = [], {}
    for doc, arm in rows:
        if arm != "C":
            continue
        c, f = rows[doc, arm], rows[doc, "F"]
        pairs.append(dict(seed=c["seed"], doc=doc, **{k: f[k] - c[k] for k in FIELDS}))
        traces[doc] = {a: lines[doc, a] for a in MODES}
    by_seed, effects = compare(pairs)
    arms = {}
    for arm in MODES:
        selected = [r for (doc, a), r in rows.items() if a == arm]
        arms[arm] = dict(
            n=len(selected),
            sent_in_first_gap=sum(r["sent_in_first_gap"] for r in selected),
            other_inside_window=sum(r["other_inside_window"] for r in selected),
            max_delay_ms=max(r["delay_ms"] for r in selected),
            **{k: median(r[k] for r in selected) for k in list(selected[0]) if k.endswith("_ms")},
        )
    summary = dict(
        paired_docs=len(pairs),
        input_output_pairs=sum(map(len, inputs.values())),
        per_arm_target_tokens=sum(
            len(r[2])
            for cases in inputs.values()
            for i, r in enumerate(cases)
            if i >= WARM * 3 and i % 3 in (1, 2)
        ),
        arms=arms,
        paired_f_minus_c=effects,
    )
    if out:
        out.mkdir(exist_ok=True, parents=True)
        dump(out / "summary.json", summary)
        dump(out / "traces.json", traces)
        write_csv(out / "observations.csv", list(rows.values()))
        write_csv(out / "paired.csv", pairs)
        write_csv(out / "per_seed.csv", by_seed)
        write_csv(out / "pauses.csv", pauses(traces))
        figure(traces, pairs, by_seed, out / "neighbor.svg")
    return summary


def figure(traces, pairs, seeds, path):
    first = pairs[0]["doc"]
    plot = SVG(
        1140,
        770,
        "一个请求的取舍，另一个请求的停顿",
        f"单卡受控实验  /  C 读入 224 MiB，F 选择重算  /  首例 {first}  /  下半图含全部 {len(pairs)} 对",
    )
    x0, x1 = 122, 1070
    top, bottom = 171, 380
    center = (x0 + x1) / 2
    data = traces[first]
    limit, tick = nice_scale(max(map(max, data.values())), 4)
    plot.text(48, 143, "观察者相邻 token 的间隔  /  ms", 17, INK, weight=650)
    plot.text(center, 143, "收到第 48 个 token，提交另一条请求", 14, MUTED, "middle")
    plot.text(896, 143, "●  C 完整加载", 14, BLUE, weight=650)
    plot.text(1018, 143, "●  F 代价表", 14, ORANGE, weight=650)
    for i in range(5):
        y = bottom - (bottom - top) * i / 4
        plot.line(x0, y, x1, y)
        plot.text(x0 - 14, y + 5, f"{tick * i:g}", 14, MUTED, "end")
    plot.line(center, top, center, bottom, INK, 1.5)
    for arm, c in (("C", BLUE), ("F", ORANGE)):
        for i, itl in enumerate(data[arm]):
            x = x0 + (i + 0.5) * (x1 - x0) / (2 * WIDTH) + (-2 if arm == "C" else 2)
            y = bottom - (bottom - top) * itl / limit
            plot.rect(x - 1.6, y, 3.2, bottom - y, c, 1)
    plot.text(x0, 405, "触发前 40 个间隔", 14, MUTED)
    plot.text(x1, 405, "触发后 40 个间隔", 14, MUTED, "end")
    plot.text(48, 456, "最长间隔的变化  /  ms", 17, INK, weight=650)
    plot.text(
        301, 456, "先算触发后减触发前，再对同一份输入算 F 减 C。正数表示 F 下增加更多。", 15, MUTED
    )
    values = [r["peak_change_ms"] for r in pairs]
    lo, hi = min(0, min(values)), max(0, max(values))
    _, step = nice_scale(hi - lo, 6)
    start, end = math.floor(lo / step), max(1, math.ceil(hi / step))

    def coord(x):
        return x0 + (x1 - x0) * (x / step - start) / (end - start)

    for i in range(start, end + 1):
        x = coord(i * step)
        plot.line(x, 478, x, 665, INK if i == 0 else "#d8e2e9")
        plot.text(x, 690, f"{i * step:g}", 14, MUTED, "middle")
    for i, s in enumerate(seeds):
        y = 491 + i * 32
        plot.text(x0 - 15, y + 5, s["seed"], 14, MUTED, "end")
        points = [r for r in pairs if r["seed"] == s["seed"]]
        for j, row in enumerate(points):
            plot.dot(coord(row["peak_change_ms"]), y + 1.7 * (j - 3.5), TEAL, 4)
        x = coord(s["peak_change_ms"])
        plot.rect(x - 1.8, y - 11, 3.6, 22, INK, 1)
    plot.text(
        48,
        735,
        "每行一个种子。绿点为成对文档，黑色短线为组内中位差。流式客户端观测无法定位具体 GPU 内核。",
        15,
        MUTED,
    )
    plot.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", type=Path, nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        freeze(args.configs)
    elif args.job:
        print(evaluate(args.job, args.configs, args.out))
    else:
        ap.error("Select --freeze or a job directory")
