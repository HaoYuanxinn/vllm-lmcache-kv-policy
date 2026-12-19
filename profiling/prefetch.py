"""Separate successful L2 reads per job, per request and transfers carrying that request ID."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.prompts import CHUNK, KV_BYTES
from ops.batch import digest, dump, read
from profiling.dynamics import opportunity
from profiling.evidence import read_jsonl, trace_by_request, transfers_by_request
from profiling.figures import BLUE, INK, MUTED, ORANGE, SVG, TEAL
from profiling.protocol import groups
from profiling.stats import write_csv

MIB = 2**20


def overlaps(a, b):
    """This is client TTFT overlap. It says nothing about a hardware data dependency."""
    return (
        a["doc"] == b["doc"]
        and a["id"] != b["id"]
        and max(a["sent_ns"], b["sent_ns"]) < min(a["first_ns"], b["first_ns"])
    )


def reads(row):
    total = 0
    for job in row["jobs"]:
        n = (job["loaded_objects"] or 0) * CHUNK * KV_BYTES
        if job["failed_objects"] or n != job["submitted_bytes"]:
            raise ValueError("Cannot compare failed or partial loads with complete data")
        total += n
    return total


def retrieves(row):
    return [t for t in row["transfers"] if t["direction"] == "retrieve"]


def counts(rows, load, arm, group, *, bridges=None):
    docs = defaultdict(list)
    for r in rows:
        docs[r["doc"]].append(r)
    total, details, examples = Counter(), [], []
    for r in rows:
        total["requests"] += 1
        total["multiple"] += len(r["jobs"]) > 1
        peers = None
        for order, j in enumerate(r["jobs"], 1):
            x = opportunity(j)
            if x:
                total["offer_jobs"] += 1
                if x.disk < x.extra:
                    total["bridge_jobs"] += 1
                    peers = [b for b in docs[r["doc"]] if overlaps(r, b)]
                    examples.append([r, *peers])
                    if bridges is not None:
                        bridges.append(
                            dict(
                                load=load,
                                group=group,
                                key=r["key"],
                                doc=r["doc"],
                                job=j["job"],
                                order=order,
                                jobs_in_request=len(r["jobs"]),
                                memory=x.memory,
                                full=x.full,
                                extra=x.extra,
                                disk=x.disk,
                                action=j["plans"][0]["action"],
                                job_read_mib=j["submitted_bytes"] / MIB,
                                earlier_jobs_mib=sum(
                                    t["submitted_bytes"] for t in r["jobs"][: order - 1]
                                )
                                / MIB,
                                request_read_mib=reads(r) / MIB,
                                own_retrieve_mib=sum(t["bytes"] for t in retrieves(r)) / MIB,
                                reported_cached_tokens=r["cached"],
                                same_doc_ttft_overlap=" ".join(b["key"] for b in peers),
                            )
                        )
        size = reads(r)
        if not size:
            continue
        total["read_requests"] += 1
        total["bytes"] += size
        if retrieves(r):
            continue
        if peers is None:
            peers = [b for b in docs[r["doc"]] if overlaps(r, b)]
        with_transfer = [b["key"] for b in peers if retrieves(b)]
        total["no_retrieve"] += 1
        total["unmatched"] += size
        total["paired"] += bool(peers)
        total["other_retrieve"] += bool(with_transfer)
        details.append(
            dict(
                load=load,
                arm=arm,
                group=group,
                key=r["key"],
                doc=r["doc"],
                id=r["id"],
                read_mib=size / MIB,
                reported_cached_tokens=r["cached"],
                ttft_ms=r["ttft_ms"],
                jobs=" ".join(str(x["job"]) for x in r["jobs"]),
                overlapping_peers=" ".join(b["key"] for b in peers),
                peers_with_retrieve=" ".join(with_transfer),
            )
        )
    return total, details, examples


def episode(folder, case, load, group):
    """Recover actual event IDs first. Use ns for offsets and the producer ts for duration."""
    path = folder / group / "mp.jsonl"
    if digest(path) != read(path.parent / "complete.json")["hashes"]["mp.jsonl"]:
        raise ValueError("MP digest mismatch")
    events = read_jsonl(path)
    jobs, transfers = trace_by_request(path), transfers_by_request(path)
    origin = min(r["sent_ns"] for r in case)

    def relative(t):
        return (t - origin) / 1e6

    def single(matches):
        items = list(matches)
        if len(items) != 1:
            raise ValueError("Missing or ambiguous timeline evidence")
        return items[0]

    output = []
    for r in case:
        key = r["id"]
        if r["jobs"] != jobs.get(key, []) or r["transfers"] != transfers.get(key, []):
            raise ValueError("Timeline does not match the assembled request")
        tasks = []
        for j in r["jobs"]:
            log = [e for e in events if e.get("job") == j["job"] and e.get("req") == j["req"]]
            a = single(e for e in log if e["kind"] == "submit")
            b = single(e for e in log if e["kind"] == "result")
            if (b["ns"] - a["start_ns"]) / 1e6 != j["lookup_ms"]:
                raise ValueError("Lookup clock mismatch")
            tasks.append(
                dict(
                    job=j["job"],
                    start_ms=relative(a["start_ns"]),
                    stop_ms=relative(b["ns"]),
                    queried=j["requested"],
                    returned_l1=j["l1"],
                    returned_l2=j["l2"],
                    read_mib=j["submitted_bytes"] / MIB,
                )
            )
        copies = []
        for tr in retrieves(r):
            match = [e for e in events if e.get("meta", {}).get("transfer_key") == tr["key"]]
            end = single(e for e in match if e.get("event") == "MP_RETRIEVE_END")
            copies.append(
                dict(
                    key=tr["key"],
                    callback_end_ms=relative(end["ns"]),
                    producer_span_ms=tr["ms"],
                    payload_mib=tr["bytes"] / MIB,
                )
            )
        output.append(
            dict(
                key=r["key"],
                doc=r["doc"],
                request=key,
                sent_ms=relative(r["sent_ns"]),
                first_ms=relative(r["first_ns"]),
                cached=r["cached"],
                ttft_ms=r["ttft_ms"],
                read_mib=reads(r) / MIB,
                tasks=tasks,
                retrieves=copies,
            )
        )
    return dict(
        job=folder.name, load=load, group=group, clock="monotonic_ns", offset_ns=origin, rows=output
    )


def draw(info, path):
    a, b = info["rows"]
    plot = SVG(
        1130,
        592,
        "一次预取只读了 4 块，整条请求读了多少？",
        f"{info['load']}% 到达率　/　{info['group']}　/　同一文档 {a['doc']}　/　各自的请求 ID 单独对账",
    )
    left, right = 204, 1066
    end = max(a["first_ms"], b["first_ms"])
    scale = (int(end / 1000) + 1) * 1000

    def x(ms):
        return left + ms / scale * (right - left)

    for i in range(7):
        value = scale * i / 6
        xx = x(value)
        plot.line(xx, 154, xx, 420)
        plot.text(xx, 143, f"{value / 1000:g} s", 14, MUTED, "middle")
    for i, row in enumerate((a, b)):
        y = 184 + 138 * i
        plot.text(44, y + 5, row["key"], 16, INK, weight=700)
        plot.text(44, y + 42, f"共读 {row['read_mib']:.0f} MiB", 15, ORANGE)
        plot.rect(
            x(row["sent_ms"]), y - 9, x(row["first_ms"]) - x(row["sent_ms"]), 18, "#d6e6fb", 4
        )
        plot.dot(x(row["first_ms"]), y, BLUE, 7)
        plot.text(
            x(row["first_ms"]) - 12,
            y - 16,
            f"首 token 等待 {row['ttft_ms']:.0f} ms",
            14,
            BLUE,
            "end",
        )
        for task in row["tasks"]:
            start, stop = x(task["start_ms"]), x(task["stop_ms"])
            plot.rect(start, y + 16, stop - start, 32, "#fce6d5", 4)
            plot.text(
                (start + stop) / 2,
                y + 37,
                f"任务 {task['job']} · 读 {task['read_mib']:.0f} MiB",
                14,
                ORANGE,
                "middle",
                600,
            )
            plot.text(
                (start + stop) / 2,
                y + 68,
                f"L1 {task['returned_l1']} 块 + L2 {task['returned_l2']} 块",
                13,
                MUTED,
                "middle",
            )
        if not row["retrieves"]:
            plot.text(44, y + 68, "无同 ID 回传记录", 14, MUTED)
        for event in row["retrieves"]:
            xx = x(event["callback_end_ms"])
            plot.line(xx, y + 11, xx, y + 56, TEAL, 2)
            plot.dot(xx, y, TEAL, 6)
            plot.text(xx + 9, y + 33, f"回传 {event['payload_mib']:.0f} MiB", 15, TEAL, weight=650)
            plot.text(xx + 9, y + 55, "结束事件写入日志", 13, TEAL)
    plot.line(46, 433, 1084, 433)
    plot.text(
        46,
        466,
        "蓝条为客户端发送至首个输出。橙条是 MP 提交预取至返回结果的整个窗口，包含等待与重新规划。",
        15,
        MUTED,
    )
    plot.text(
        46,
        500,
        "绿色圆点标出记录到回传完成事件的时间。回调可能延迟，不能用它反推设备上复制的准确起止位置。",
        15,
        MUTED,
    )
    plot.text(
        46,
        547,
        "同文档请求同时存在，只能说明可能共享状态。仅凭重叠，无法证明另一请求的回传如何被使用。",
        16,
        INK,
        weight=650,
    )
    plot.save(path)


def render(folders, out, *, plot=True):
    buckets, receipts, stories, bridges = defaultdict(Counter), [], [], []
    for folder in folders:
        load = read(folder / "manifest.json")["context"]["load"]
        for name, summary, _window, rows, _cfg in groups(folder):
            arm = summary["arm"]
            if arm not in {"C", "D", "E", "F", "G"}:
                continue
            stats, details, cases = counts(rows, load, arm, name, bridges=bridges)
            buckets[load, arm].update(stats)
            receipts.extend(details)
            stories.extend(episode(folder, case, load, name) for case in cases)
    summary = []
    for (load, arm), s in sorted(buckets.items()):
        summary.append(
            dict(
                load=load,
                arm=arm,
                requests=s["requests"],
                multiple_jobs=s["multiple"],
                offer_jobs=s["offer_jobs"],
                bridge_jobs=s["bridge_jobs"],
                read_requests=s["read_requests"],
                read_gib=s["bytes"] / 2**30,
                no_own_retrieve=s["no_retrieve"],
                no_own_retrieve_gib=s["unmatched"] / 2**30,
                same_doc_ttft_overlap=s["paired"],
                same_doc_peer_retrieve=s["other_retrieve"],
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "prefetch.csv", summary)
    if receipts:
        write_csv(out / "reads_without_retrieve.csv", receipts)
    if bridges:
        write_csv(out / "bridge_jobs.csv", bridges)
    dump(out / "bridges.json", dict(episodes=stories))
    if not plot:
        return
    # A case plot is only defined for two streams with room to label all events.
    for story in stories:
        if len(story["rows"]) == 2:
            a, b = story["rows"]
            if (
                len(a["tasks"]) == 2
                and not a["retrieves"]
                and len(b["tasks"]) == 1
                and len(b["retrieves"]) == 1
                and a["sent_ms"] == 0
                and b["first_ms"] < a["first_ms"]
            ):
                draw(story, out / "bridge.svg")
                break
    print(
        len(summary),
        "arm-load cells,",
        len(receipts),
        "reads without own Retrieve,",
        len(stories),
        "bridge jobs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.folders, args.out)
