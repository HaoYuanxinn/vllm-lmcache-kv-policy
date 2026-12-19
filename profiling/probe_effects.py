"""Compare budgets within each document, including the cases lost to window filtering."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.stats import write_csv

BASE = 2048
BUDGETS = (512, 1024, BASE, 4096)
METRICS = ("ttft_ms", "post_peak_ms", "peak_change_ms", "total_change_ms")


def contrasts(rows):
    # The original verifier checks prompt hashes AND every generated ID across
    # budgets. The document key contains the observer count; never mix counts.
    matched = defaultdict(dict)
    for r in rows:
        if int(r["observers"]) != 1 or int(r["blocks"]) not in (4, 16):
            continue
        key = (int(r["seed"]), int(r["blocks"]), int(r["rep"]), r["doc"])
        budget = int(r["budget"])
        if budget in matched[key] or r["usable"] not in ("True", "False"):
            raise ValueError("Duplicate budget or invalid coverage")
        matched[key][budget] = r
    result = []
    for (seed, blocks, rep, doc), group in sorted(matched.items()):
        if set(group) != set(BUDGETS):
            raise ValueError("Missing paired budget")
        ref = group[BASE]
        for budget in BUDGETS:
            if budget == BASE:
                continue
            row = group[budget]
            usable = row["usable"] == ref["usable"] == "True"
            entry = dict(
                seed=seed,
                blocks=blocks,
                rep=rep,
                doc=doc,
                budget=budget,
                reference=BASE,
                usable=usable,
            )
            for field in METRICS:
                for arm in ("C", "D", "D_minus_C"):
                    k = f"{arm}_{field}"
                    entry[k] = (
                        float(row[k]) - float(ref[k]) if usable or field == "ttft_ms" else None
                    )
            result.append(entry)
    return result


def summarize(contrasts):
    buckets = defaultdict(list)
    for row in contrasts:
        buckets[row["blocks"], row["budget"]].append(row)
    result = []
    for (blocks, budget), cell in sorted(buckets.items()):
        seeds = sorted({r["seed"] for r in cell})
        usable = [r for r in cell if r["usable"]]
        item = dict(
            blocks=blocks,
            budget=budget,
            reference=BASE,
            seeds=len(seeds),
            trials=len(cell),
            usable=len(usable),
        )
        for field in METRICS:
            for arm in ("C", "D", "D_minus_C"):
                k = f"{arm}_{field}"
                groups = [
                    [r[k] for r in cell if r["seed"] == s and r[k] is not None] for s in seeds
                ]
                item[k] = median(median(g) for g in groups) if all(groups) else None
                item[k + "_negative"] = sum(x < 0 for g in groups for x in g)
        result.append(item)
    return result


def draw(grid, path):
    rows = sorted(
        (r for r in grid if int(r["observers"]) == 1 and int(r["blocks"]) in (4, 16)),
        key=lambda r: (int(r["blocks"]), int(r["budget"])),
    )
    if [(int(r["blocks"]), int(r["budget"])) for r in rows] != [
        (b, k) for b in (4, 16) for k in BUDGETS
    ]:
        raise ValueError("Incomplete one-stream budget grid")
    fig = SVG(
        1250,
        765,
        "一次重算改变了谁的等待时间？",
        "单路旁观 · 每格两个种子各两次 · 柱长为同一次试验中重算 D 减完整加载 C 的差值，先按种子取中位数",
    )
    fig.text(48, 148, "前缀", weight=700)
    fig.text(135, 148, "预算", weight=700)
    fig.text(219, 148, "可用", weight=700)
    for j, (key, label, color) in enumerate(
        [
            ("D_minus_C_all_ttft_ms", "新请求首 token", BLUE),
            ("D_minus_C_peak_change_ms", "旁观流峰值增量", ORANGE),
            ("D_minus_C_total_change_ms", "旁观流总时长增量", TEAL),
        ]
    ):
        left = 310 + j * 302
        fig.text(left, 148, label + "  / ms", 16, color, weight=700)
        values = [float(r[key]) if r[key] else None for r in rows]
        low = min([0.0] + [n for n in values if n is not None])
        high = max([0.0] + [n for n in values if n is not None])
        unit = 189 / max(high - low, 1)
        zero = left - low * unit
        for i, (r, value) in enumerate(zip(rows, values, strict=True)):
            y = 197 + 56 * i + 20 * (i // 4)
            if j == 0:
                if i % 4 == 0:
                    fig.text(48, y + 5, r["blocks"] + " 块", 17, INK, weight=700)
                fig.text(
                    135,
                    y + 5,
                    r["budget"],
                    16,
                    INK,
                    weight=700 if int(r["budget"]) == BASE else 400,
                )
                fig.text(219, y + 5, r["usable"] + "/" + r["pairs"], 15, MUTED)
            if value is not None:
                fig.rect(min(zero, zero + value * unit), y - 7, abs(value) * unit, 14, color, 2)
            fig.line(zero, y - 14, zero, y + 14, MUTED)
            fig.text(
                left + 264,
                y + 5,
                f"{value:+.1f}" if value is not None else "缺测",
                16,
                INK,
                "end",
                700,
            )
    fig.line(48, 393, 1206, 393)
    fig.line(48, 656, 1206, 656)
    fig.text(
        48,
        690,
        "读图　各列零点和尺度独立，负值向左。首 token 使用所有配对。其余两列要求两臂均覆盖前后各 40 个间隔。",
        16,
        INK,
    )
    fig.text(
        48,
        725,
        "先算每条流的后窗减前窗，再比较 D 与 C。峰值取最长间隔，总时长累加整个窗口。客户端时钟不能定位具体内核。",
        15,
        MUTED,
    )
    # This addendum is verified by SHA-256 on both Windows and Linux.
    path.write_text("\n".join(fig.lines + ["</svg>", ""]), encoding="utf8", newline="\n")


def generate(folder: Path):
    with (folder / "paired.csv").open(encoding="utf8", newline="") as file:
        pairs = contrasts(csv.DictReader(file))
    write_csv(folder / "budget_trials.csv", pairs)
    write_csv(folder / "budget_deltas.csv", summarize(pairs))
    with (folder / "grid.csv").open(encoding="utf8", newline="") as file:
        draw(csv.DictReader(file), folder / "budget.svg")
