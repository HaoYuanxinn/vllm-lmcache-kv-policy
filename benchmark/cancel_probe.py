"""Reproduce one cancellation while another reader holds the same 31 chunks.

The connector returns "pending" briefly for two real hits. No allocator, MP
lock, or lookup state is edited. This checks ownership, not natural frequency.
"""

import asyncio
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic_ns

from benchmark.cancellation import TRACE, CancellationStack
from benchmark.decode_probe import ProbeConfig
from benchmark.log_placement import TRANSPORT
from benchmark.mixed import config, idle, occupancy, settle
from benchmark.prompts import Corpus
from benchmark.stream import Client
from ops.batch import build_id, digest, dump, read
from policy.feedback import parse_gauges
from profiling.evidence import read_jsonl, request_id, trace_by_request, transfers_by_request

CANCEL, READER = (request_id("handoff", i) for i in range(2))
CELLS = 31
PREFIX = CELLS * 256


@dataclass(frozen=True)
class HoldConfig(ProbeConfig):
    guarded: bool = False

    def transfer(self):
        return dict(
            super().transfer(),
            kv_connector="GuardedHold" if self.guarded else "StockHold",
            kv_connector_module_path="benchmark.hold_lookup",
        )


class HoldStack(CancellationStack):
    def _launch(self, tag, args, env):
        if tag == "vllm":
            env = dict(env, KVLAB_PROBE_GATE=str(self.out.resolve()))
        return super()._launch(tag, args, env)


async def wait_until(marker, *tasks):
    async with asyncio.timeout(20):
        while not marker.exists():
            if any(task.done() for task in tasks):
                raise RuntimeError("A reader ended before the gate opened")
            await asyncio.sleep(0.02)
    return read(marker)


async def exercise(stack, pair):
    async with Client(stack.cfg.http, timeout=60) as client:
        await client.request(request_id("prime"), pair.a, 1)
        await settle(stack, client)
        await client.reset_gpu()
        async with asyncio.TaskGroup() as tasks:
            drop, keep = (
                tasks.create_task(client.request(rid, pair.b, 8)) for rid in (CANCEL, READER)
            )
            hits = {
                rid: await wait_until(stack.out / (rid + ".hit"), drop, keep)
                for rid in (CANCEL, READER)
            }
            both = await occupancy(client, stack.cfg.admin)
            sent = monotonic_ns()
            drop.cancel()
            finished = await wait_until(stack.out / "cancelled", keep)
            sharing = await occupancy(client, stack.cfg.admin)
            release = monotonic_ns()
            (stack.out / "allow").touch(exist_ok=False)
        if not drop.cancelled():
            raise ValueError("Client cancellation did not occur")
        reply = keep.result()
        samples = []
        for _ in range(6):
            await asyncio.sleep(0.4)
            async with client.session.get(client.root + "/metrics") as response:
                response.raise_for_status()
                gauges = parse_gauges(await response.text())
            samples.append(
                dict(
                    ns=monotonic_ns(), scheduler=gauges, mp=await occupancy(client, stack.cfg.admin)
                )
            )
        stack.check()
    return dict(
        hits=hits,
        both=both,
        cancel_ns=sent,
        finished=finished,
        sharing=sharing,
        allow_ns=release,
        reply=reply,
        samples=samples,
    )


def review(data):
    results = {}
    for name, guarded in (("stock", False), ("guarded", True)):
        case = data[name]
        after = case["samples"][-3:]
        expected = 0 if guarded else CELLS
        if (
            case["stack"]["cfg"]["guarded"] != guarded
            or len(after) != 3
            or not case["cancel_ns"] <= case["finished"]["at_ns"] <= case["allow_ns"]
            or case["both"]["read_locked_count"] < CELLS
            or case["sharing"]["read_locked_count"] != CELLS
            or case["reply"]["id"] != READER
            or len(case["reply"]["output_ids"]) != 8
            or not case["allow_ns"] < case["reply"]["end_ns"] < after[0]["ns"]
            or any(
                any(s["scheduler"])
                or s["mp"]["read_locked_count"] != expected
                or not idle(dict(s["mp"], read_locked_count=0))
                for s in after
            )
        ):
            raise ValueError("Unexpected scheduler or shared lock trajectory")
        for rid in (CANCEL, READER):
            hit = case["hits"][rid]
            (job,) = case["jobs"][rid]
            loads = [
                m["tokens"] for m in case["moves"].get(rid, []) if m["direction"] == "retrieve"
            ]
            if (
                hit["tokens"] != PREFIX
                or hit["at_ns"] > case["cancel_ns"]
                or job["cells"] != CELLS
                or loads != ([PREFIX] if rid == READER else [])
            ):
                raise ValueError("Wrong lookup, cancellation or transfer")
        events = case["events"]
        if (
            len(events) != int(guarded)
            or guarded
            and (
                CANCEL not in events[0]["req"]
                or events[0]["status"] != "ack"
                or events[0]["hit"] != PREFIX
                or not case["cancel_ns"]
                <= events[0]["begin_ns"]
                <= events[0]["end_ns"]
                <= case["finished"]["at_ns"]
            )
        ):
            raise ValueError("Unexpected cancellation release")
        results[name] = [
            case["both"]["read_locked_count"],
            case["sharing"]["read_locked_count"],
            after[-1]["mp"]["read_locked_count"],
        ]
    for key in ("output_ids", "prompt_sha256"):
        if data["stock"]["reply"][key] != data["guarded"]["reply"][key]:
            raise ValueError("The surviving reader's response changed")
    return results


def main():
    import fcntl
    import sys

    root, model = Path(os.environ["KVLAB_ROOT"]), Path(os.environ["MODEL_DIR"])
    (name,) = sys.argv[1:]
    if not name.isalnum() or digest(model / "snapshot.lock.json") != digest(
        Path("configs/model.lock.json")
    ):
        raise ValueError("Use a new diagnostic name and the pinned model")
    base = root / "diag" / name
    base.mkdir(mode=0o700, parents=True)
    pair = Corpus.from_dir(model).pair("shared-cancel", PREFIX)
    cfg = asdict(config("C", 4 << 30, 4, False, Path("configs"), batch_tokens=512))
    cfg["reset"] = True
    data = dict(code=build_id(Path.cwd()), diagnostic_only=True)
    (root / "series").mkdir(exist_ok=True)
    with (root / "series/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for tag in ("stock", "guarded"):
            folder = base / tag
            folder.mkdir()
            settings = HoldConfig(**cfg, guarded=tag == "guarded")
            with HoldStack(settings, folder, model, placement=TRANSPORT) as stack:
                stack.start()
                case = asyncio.run(exercise(stack, pair))
            mp = folder / "mp.jsonl"
            case.update(
                stack=read(folder / "stack.json"),
                jobs=trace_by_request(mp),
                moves=transfers_by_request(mp),
                events=read_jsonl(folder / TRACE)[1:],
                mp_sha256=digest(mp),
            )
            data[tag] = case
            dump(base / "probe.json", data)
            print(tag, case["sharing"]["read_locked_count"], case["samples"][-1]["mp"], flush=True)
    print(review(data), flush=True)


if __name__ == "__main__":
    main()
