"""Reconcile four-arm confirmation traffic and look for subsequent same-document L1 reuse."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.mixed import io_totals
from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read
from policy.core import Features, Selector
from policy.feedback import SHORT, ShortCost
from profiling.continuity import PROTOCOL, ROOT, load_run
from profiling.evidence import read_jsonl, trace_by_request, transfers_by_request
from profiling.stats import write_csv
from profiling.writeback import OBJECT_BYTES, audit_receipts

OUT = Path("results/continuity/placement")
ARMS = ("C", "S", "T", "WS")
FIELDS = ("searched", "memory", "full", "disk")
FOUR = Features(4, 0, 4, 4)
VOLUMES = ("retrieve", "store", "mp_total", "l2_read", "l2_submitted", "l2_new", "device_write")
FOLLOW = (
    "seed",
    "arm",
    "key",
    "doc",
    "job",
    "plan_ns",
    "action",
    "loaded_blocks",
    "cached",
    "stores",
    "store_blocks",
    "store_end_ns",
    "next_key",
    "next_ns",
    "next_memory",
    "next_retrieve_blocks",
    "outcome",
    "other_store_between",
    "store_then_full_l1",
)


def check_transfer(transfer):
    if (
        transfer["direction"] not in ("store", "retrieve")
        or transfer["count"] < 0
        or transfer["count"] * OBJECT_BYTES != transfer["bytes"]
        or transfer["tokens"] * KV_BYTES != transfer["bytes"]
    ):
        raise ValueError("Inconsistent MP transfer units")


def trace(path, rows):
    """Verify the joins and per-adapter receipts from the original MP log."""
    mp = path / "mp.jsonl"
    if digest(mp) != read(path / "complete.json")["hashes"][mp.name]:
        raise ValueError(f"MP digest mismatch in {path}")
    window = read(path / "window.json")
    totals = io_totals(mp, window["first_ns"], window["drained_ns"])
    if totals != read(path / "result.json")["events"]:
        raise ValueError(f"Changed MP event totals in {path}")
    receipts = audit_receipts(totals, window)
    traffic = Counter(
        l2_submitted=receipts["write_submitted_B"],
        l2_new=receipts["write_new_B"],
        repeated_keys=receipts["write_repeated_keys"],
        device_write=window["host_drained"]["write_bytes"],
    )
    jobs = trace_by_request(mp)
    transfers = transfers_by_request(mp)
    seen = set()
    for r in rows:
        rid = r["id"]
        if (
            rid in seen
            or jobs.get(rid, []) != r["jobs"]
            or transfers.get(rid, []) != r["transfers"]
        ):
            raise ValueError(f"Duplicate request or MP trace mismatch for {rid}")
        seen.add(rid)
        for t in r["transfers"]:
            check_transfer(t)
            traffic[t["direction"]] += t["bytes"]
        for j in r["jobs"]:
            volume = (j["loaded_objects"] or 0) * OBJECT_BYTES
            if volume != j["submitted_bytes"] or j["failed_objects"]:
                raise ValueError(f"Unreconciled disk load for {rid}")
            traffic["l2_read"] += volume
    metrics = Counter(totals["metrics"])
    if (
        traffic["l2_read"] != metrics["L2_LOAD_TASK_SUBMITTED.total_bytes"]
        or traffic["l2_read"] != metrics["L2_PREFETCH_LOAD_COMPLETED.loaded_count"] * OBJECT_BYTES
        or metrics["L2_PREFETCH_LOAD_COMPLETED.failed_count"]
    ):
        raise ValueError(f"Load receipts disagree in {path}")
    traffic["mp_total"] = traffic["store"] + traffic["retrieve"]
    return traffic


def event_index(events):
    """One session can have several lookups. Never silently take its last event."""
    lookups = defaultdict(list)
    stores = {}
    for event in events:
        if event.get("event") == "MP_LOOKUP_PREFETCH_END":
            meta = event["meta"]
            lookups[event["session"], meta["requested_tokens"]].append(meta)
        if event.get("event") == "MP_STORE_END":
            key = event["meta"]["transfer_key"]
            if key in stores:
                raise ValueError(f"Duplicate store end {key}")
            stores[key] = event["ns"]
    return lookups, stores


def first_plans(rows, lookups):
    """A task contributes one first plan, even if the controller planned again."""
    seen = set()
    for row in rows:
        for job in row["jobs"]:
            key = job["req"], job["requested"] * CHUNK
            matches = lookups.get(key, ())
            if len(matches) != 1 or key in seen or not job["plans"]:
                raise ValueError(f"Missing or ambiguous lookup for job {job['job']}")
            seen.add(key)
            plan = job["plans"][0]
            x = Features(*(plan[k] for k in FIELDS))
            if plan["job"] != job["job"] or x.searched != job["requested"]:
                raise ValueError("Job and first plan mismatch")
            yield row, job, plan, x, matches[0]


def followup(seed, arm, rows, plans, stores):
    """Order each document by MP plan time within this deployment, skipping same-request retries."""
    history = defaultdict(list)
    writes = defaultdict(list)
    for row, job, plan, x, _ in plans:
        history[row["doc"]].append((plan["ns"], row, job, x))
    for r in rows:
        for t in r["transfers"]:
            if t["direction"] == "store" and t["count"]:
                writes[r["doc"]].append((stores[t["key"]], r["key"]))
    for doc, visits in sorted(history.items()):
        visits.sort(key=lambda v: v[0])
        for index, (stamp, r, j, x) in enumerate(visits):
            if x != FOUR:
                continue
            ts = [t for t in r["transfers"] if t["direction"] == "store"]
            blocks = sum(t["count"] for t in ts)
            end = max((stores[t["key"]] for t in ts), default=None)
            nxt = next((v for v in visits[index + 1 :] if v[1]["key"] != r["key"]), None)
            next_key = next_ns = memory = retrieved = other = None
            outcome = "no_next"
            if nxt:
                next_ns, q, qjob, qx = nxt
                next_key, memory = q["key"], qx.memory
                retrieved = sum(t["count"] for t in q["transfers"] if t["direction"] == "retrieve")
                other = sum(stamp < ns < next_ns and key != r["key"] for ns, key in writes[doc])
                if q["shared"] != r["shared"] or qx.searched != 4 or len(q["jobs"]) != 1:
                    outcome = "different_layout"
                elif memory == 4 and qjob["l1"] == 4 and qjob["l2"] == 0 and retrieved == 4:
                    outcome = "full_l1"
                elif 0 < memory < 4:
                    outcome = "partial_l1"
                elif memory == 0:
                    outcome = "no_l1"
                else:
                    outcome = "unconfirmed"
            action = j["plans"][0]["action"]
            clean = (
                outcome == "full_l1"
                and action == "memory"
                and r["shared"] == 4 * CHUNK
                and len(r["jobs"]) == 1
                and (j["loaded_objects"] or 0) == 0
                and len(ts) == 1
                and blocks == 4
                and stamp < end < next_ns
                and other == 0
            )
            yield dict(
                seed=seed,
                arm=arm,
                key=r["key"],
                doc=doc,
                job=j["job"],
                plan_ns=stamp,
                action=action,
                loaded_blocks=j["loaded_objects"] or 0,
                cached=r["cached"],
                stores=len(ts),
                store_blocks=blocks,
                store_end_ns=end,
                next_key=next_key,
                next_ns=next_ns,
                next_memory=memory,
                next_retrieve_blocks=retrieved,
                outcome=outcome,
                other_store_between=other,
                store_then_full_l1=int(clean),
            )


def inspect_run(seed, arm, path, rows, short, threshold):
    traffic = trace(path, rows)
    lookups, stores = event_index(read_jsonl(path / "mp.jsonl"))
    plans = list(first_plans(rows, lookups))
    states = Counter()
    traffic.update(
        requests=len(rows), multi_job=sum(len(r["jobs"]) > 1 for r in rows), jobs=len(plans)
    )
    for _, _, p, x, meta in plans:
        if not x.disk:
            continue
        s_vote, s_reason = short.choose(x)
        t_vote, _ = threshold.choose(x)
        if p["action"] != {"C": "full", "S": s_vote, "T": t_vote, "WS": s_vote}[arm]:
            raise ValueError(f"Observed action disagrees with frozen rule in {path}")
        traffic["offers"] += 1
        traffic["declined"] += int(p["action"] == "memory")
        traffic["disagree"] += int(s_vote != t_vote)
        states[
            (
                x,
                meta["engine_hit_tokens"],
                meta["apc_covered_tokens"],
                p["action"],
                s_vote,
                s_reason,
                t_vote,
            )
        ] += 1
    follow = list(followup(seed, arm, rows, plans, stores))
    traffic["four"] = len(follow)
    traffic["four_written"] = sum(r["store_blocks"] == 4 for r in follow)
    traffic["four_store_then_full_l1"] = sum(r["store_then_full_l1"] for r in follow)
    traffic.update("four_" + r["outcome"] for r in follow)
    return traffic, states, follow


def report_row(seed, arm, counts):
    keys = (
        "requests",
        "multi_job",
        "jobs",
        "offers",
        "declined",
        "disagree",
        "repeated_keys",
        "four",
        "four_written",
        "four_store_then_full_l1",
        "four_full_l1",
        "four_partial_l1",
        "four_no_l1",
        "four_different_layout",
        "four_unconfirmed",
        "four_no_next",
    )
    return dict(
        seed=seed,
        arm=arm,
        **{k: counts[k] for k in keys},
        **{k + "_gib": counts[k] / 2**30 for k in VOLUMES},
    )


def thresholds(arm, extras, limit):
    for cap in range(17):
        yield dict(
            arm=arm,
            max_extra=cap,
            offers=extras.total(),
            exactly=extras[cap],
            declined=sum(n for e, n in extras.items() if e <= cap),
            changed_vs_T=sum(n for e, n in extras.items() if (e <= cap) != (e <= limit)),
        )


def analyze(root=ROOT, protocol=PROTOCOL):
    cfg = protocol.parent
    plan = read(protocol)
    fingerprint = digest(protocol)
    if (
        len(set(plan["seeds"])) != len(plan["seeds"])
        or not plan["seeds"]
        or plan["short_limit"] != SHORT
        or plan["threshold"] != SHORT + 1
        or digest(cfg / "cost.json") != plan["table"]
        or digest(cfg / "selection.json") != plan["selection"]
    ):
        raise ValueError("Confirmation policy parameters changed")
    short = ShortCost(
        table=read(cfg / "cost.json"), margin_ms=read(cfg / "selection.json")["margin_ms"]
    )
    threshold = Selector("threshold", threshold=plan["threshold"])
    totals, layouts = defaultdict(Counter), defaultdict(Counter)
    traffic, follow, states, caps = [], [], [], []
    for seed in plan["seeds"]:
        for arm in ARMS:
            requests, _, _ = load_run(root, seed, arm, plan, fingerprint)
            identity = {
                k: (r["doc"], r["shared"], r["offset_ns"], r["prompt_sha256"], r["output_ids"])
                for k, r in requests.items()
            }
            if arm == "C":
                reference = identity
            if reference != identity:
                raise ValueError("Unpaired confirmation requests")
            counts, seen, detail = inspect_run(
                seed, arm, root / f"{arm}-{seed}", list(requests.values()), short, threshold
            )
            traffic.append(report_row(seed, arm, counts))
            totals[arm].update(counts)
            layouts[arm].update(seen)
            follow.extend(detail)
    combined = Counter()
    for arm in ARMS:
        traffic.append(report_row("pooled", arm, totals[arm]))
        extras = Counter()
        for (x, gpu, apc, action, s, why, t), n in layouts[arm].items():
            extras[x.extra] += n
            states.append(
                dict(
                    arm=arm,
                    searched=x.searched,
                    memory=x.memory,
                    full=x.full,
                    disk=x.disk,
                    extra=x.extra,
                    engine_hit_tokens=gpu,
                    apc_covered_tokens=apc,
                    bucket=x.key,
                    action=action,
                    S_vote=s,
                    S_reason=why,
                    T_vote=t,
                    n=n,
                )
            )
        combined.update(extras)
        caps.extend(thresholds(arm, extras, SHORT))
    caps.extend(thresholds("all", combined, SHORT))
    return {
        "traffic.csv": traffic,
        "states.csv": states,
        "thresholds.csv": caps,
        "followup.csv": follow,
        "method.json": dict(
            protocol_sha256=fingerprint,
            seeds=plan["seeds"],
            arms=ARMS,
            state="Count one first plan per job with a disk candidate. Multiple jobs and arms "
            "can replay a question. GPU coverage is post-hoc lookup metadata, joined by "
            "session and requested length. It is not an online feature.",
            thresholds="Vote to skip disk when extra=full-memory <= max_extra. Vary only the vote "
            "on recorded states. No prediction of future hits, bytes, or latency.",
            traffic="MP total is logical Retrieve plus Store. L2 read counts completed loads. "
            "L2 submitted and newly credited writes come from adapter receipts. Device "
            "writes include other activity through drain. Do not sum across these layers.",
            followup="One row per (4,0,4,4) first plan. In the same run, take the next plan "
            "for a different request on the same document. Skip requests without a job. "
            "Store and Retrieve counts are per request. store_then_full_l1 requires one "
            "job, refusal, one positive 4-block Store ending before the next plan, no "
            "intervening same-document Store, and full L1 plus 4 retrieved blocks. "
            "Ordering uses client-independent MP log timestamps. No per-key provenance, "
            "no proof of future misses if Store were skipped. no_next is censored.",
        ),
    }


def write_report(reports, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        if name.endswith(".json"):
            dump(out / name, rows)
        elif name == "followup.csv" and not rows:
            with (out / name).open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerow(FOLLOW)
        else:
            write_csv(out / name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report = analyze(args.input, args.protocol)
    write_report(report, args.out)
    print(f"Wrote {len(report)} exploratory reports to {args.out}")
