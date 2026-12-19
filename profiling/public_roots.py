"""Audit which nominally held-out requests have a previously seen 256-token root.

No synthetic token values or performance measurements participate in the grouping.
Distinct source lines do not imply distinct prefixes. Windows restart the service.
"""

from collections import Counter, defaultdict
from statistics import median

from benchmark.bailian import load, schedule
from benchmark.prompts import CHUNK
from ops.batch import read
from ops.prepare_bailian import BLOCK, WARM
from profiling.public_plan import API, CHAT, FINAL_RATES, TESTS
from profiling.refinement_figures import records
from profiling.stats import write_csv

ROOT_IDS = CHUNK // BLOCK
LABELS = ("too_short", "previously_seen", "new_root")


def root(record):
    _, _, n, _, ids = record
    if n < CHUNK:
        return None
    if len(ids) < ROOT_IDS:
        raise ValueError("Truncated anonymous root")
    return tuple(ids[:ROOT_IDS])


def peak(offsets, duration):
    """Largest planned number in any half-open window of this length."""
    start = largest = 0
    if not offsets or duration <= 0:
        raise ValueError("Empty traffic or nonpositive interval")
    for end, t in enumerate(offsets):
        if end and t < offsets[end - 1]:
            raise ValueError("Nonmonotonic arrivals")
        while t - offsets[start] >= duration:
            start += 1
        largest = max(largest, end - start + 1)
    return largest


def classify(records, warm, reference, earlier):
    last = {}
    for i, record in enumerate(records):
        line, _, n, k, _ = record
        block = root(record)
        if i >= warm:
            previous = last.get(block)
            kind = (
                "too_short"
                if n <= CHUNK
                else "previously_seen"
                if block in reference
                else "new_root"
            )
            yield dict(
                line=line,
                input_tokens=n,
                output_tokens=k,
                root_scope=kind,
                prior_in_window=previous is not None,
                prior_in_warm=previous is not None and previous < warm,
                distance=i - previous if previous is not None else None,
                earlier_test=block is not None and block in earlier,
            )
        if block is not None:
            last[block] = i


def inventory(cfg, trace, rate):
    previous = set()
    earlier = set()
    lines = set()

    def get(name):
        data = load(cfg, trace, name)
        rows = data["records"]
        keys = {r[0] for r in rows}
        if len(keys) != len(rows) or not lines.isdisjoint(keys):
            raise ValueError("Source lines overlap")
        lines.update(keys)
        return rows

    for name in ("capacity", "pilot"):
        previous.update(root(r) for r in get(name) if r[2] >= CHUNK)
    for name in TESTS:
        data = get(name)
        labels = list(classify(data, WARM, previous, earlier))
        times = schedule([x[1] for x in data[WARM:]], rate)
        frequencies = Counter(r["root_scope"] for r in labels)
        distances = [r["distance"] for r in labels if r["prior_in_window"]]
        info = dict(
            trace=trace,
            window=name,
            n=len(labels),
            **{k: frequencies[k] for k in LABELS},
            exact_256=sum(r["input_tokens"] == CHUNK for r in labels),
            prior_same_root=len(distances),
            prior_last_warm=sum(r["prior_in_warm"] for r in labels),
            median_arrival_distance=median(distances) if distances else None,
            earlier_test_root=sum(r["earlier_test"] for r in labels),
            peak_1s=peak(times, 10**9),
            peak_10s=peak(times, 10**10),
            max_planned_gap_s=max(b - a for a, b in zip(times, times[1:], strict=False)) / 10**9,
        )
        earlier.update(root(r) for r in data if r[2] >= CHUNK)
        yield info, labels


def outcomes(answers, trace, windows, arms):
    """Absolute counts for all arms. No throughput without a matching time denominator."""
    by = defaultdict(dict)
    for r in answers:
        key = (r["window"], int(r["line"]))
        if r["trace"] != trace or r["arm"] not in arms or r["arm"] in by[key]:
            raise ValueError("Unexpected public request, trace or policy")
        by[key][r["arm"]] = r
    tally = defaultdict(Counter)
    for name, labels in windows.items():
        for facts in labels:
            group = by.pop((name, facts["line"]), {})
            if set(group) != set(arms):
                raise ValueError("Missing matched public prompt")
            ref = group["C"]
            for arm, r in group.items():
                if (
                    int(r["input_tokens"]) != facts["input_tokens"]
                    or int(r["output_tokens"]) != facts["output_tokens"]
                    or (int(r["prior_prompt_tokens"]) >= CHUNK) != facts["prior_in_window"]
                    or r["good"] not in ("True", "False")
                    or r["planned_good"] not in ("True", "False")
                ):
                    raise ValueError("Source root differs from replay")
                for window in (name, "all"):
                    tally[window, facts["root_scope"], arm].update(
                        n=1,
                        earlier_within=int(facts["prior_in_window"]),
                        ref_cells=int(ref["complete_loads"]),
                        ref_selected_cells=int(ref[arm + "_cells"]) if arm != "C" else 0,
                        cells=int(r["complete_loads"]),
                        declines=int(r["declined"]),
                        good=int(r["good"] == "True"),
                        planned_good=int(r["planned_good"] == "True"),
                        gained=int(r["good"] == "True" and ref["good"] != "True"),
                        lost=int(r["good"] != "True" and ref["good"] == "True"),
                    )
    if by:
        raise ValueError("Extra public answers")
    for (w, scope, arm), counts in sorted(tally.items()):
        yield dict(
            trace=trace,
            window=w,
            root_scope=scope,
            arm=arm,
            **counts,
            saved_cells=counts["ref_cells"] - counts["cells"],
        )


def render(steps, cfg, out):
    if not (cfg / FINAL_RATES).is_file() or "public-pilot" not in steps:
        return
    shapes, results = [], []
    for trace, stage in (("A", CHAT), ("B", API)):
        plan = read(cfg / FINAL_RATES)["traces"][trace]
        groups = {}
        for row, labels in inventory(cfg, trace, plan["rate"]):
            shapes.append(row)
            groups[row["window"]] = labels
        if stage in steps:
            table = records(steps[stage] / "report", "answers.csv")
            results.extend(outcomes(table, trace, groups, plan["arms"]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "public-roots.csv", shapes)
    if results:
        write_csv(out / "public-root-outcomes.csv", results)
