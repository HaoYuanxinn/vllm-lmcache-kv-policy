"""Probe LMCache 0.5.9 MP with real Qwen KV. Never inject probe pages into generation."""

import argparse
import asyncio
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from tokenizers import Tokenizer

from benchmark.hotpot import encode
from benchmark.precision import PrecisionConfig
from benchmark.stream import Client
from ops.batch import dump
from ops.stack import Stack


class BlendConfig(PrecisionConfig):
    def server(self, storage):
        return super().server(storage) + ["--engine-type", "blend"]


def prompts(data, model):
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    with data.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            ids = encode(row, tokenizer)
            if len(ids) > 8000:
                continue
            docs = row["context"]
            cut = len(docs) // 2
            yield ids, {
                "swap_halves": encode(dict(row, context=docs[cut:] + docs[:cut]), tokenizer),
                "reverse": encode(dict(row, context=docs[::-1]), tokenizer),
            }


def poll(call):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = call().result(timeout=30)
        if result is not None:
            return result
        time.sleep(.005)
    raise TimeoutError("MP lookup did not resolve")


def transfer(call):
    from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
    backend = get_event_ipc_backend(0)
    ready = backend.create_event(0)
    backend.record_event(ready, None)
    ok = call(backend.export_event(ready, 0)).to_device_future().result(timeout=30)
    if not ok:
        raise RuntimeError("MP declined GPU transfer")


def check_pages(torch, pages, offset, segments, freq, all_segments):
    """Check all layers against an independent NeoX rotation of the stored keys."""
    src, dst = [], []
    for seg in segments:
        src.extend(range(seg.old_st, seg.old_ed))
        dst.extend(range(seg.cur_st, seg.cur_ed))
    old = torch.tensor(src, device="cuda")
    new = torch.tensor(dst, device="cuda")
    valid = torch.zeros(offset, device="cuda", dtype=torch.bool)
    for seg in all_segments:
        valid[seg.cur_st:seg.cur_ed] = True
    theta = (new - old)[:, None, None] * freq
    c, s = theta.cos(), theta.sin()
    errors = []
    for i, page in enumerate(pages):
        flat = page.view(-1, 4, 256)
        a, b = flat[old], flat[offset + new]
        if not torch.equal(a[..., 128:], b[..., 128:]) or not a[..., 128:].any():
            raise ValueError(f"Missing or changed V at layer {i}")
        if flat[offset:][~valid].any():
            raise ValueError(f"Overwrote unmatched positions at layer {i}")
        dtype = torch.float8_e4m3fn if i else torch.bfloat16
        x, y = a[..., :128].view(dtype).float().chunk(2, dim=-1)
        expected = torch.cat((x*c - y*s, y*c + x*s), dim=-1)
        got = b[..., :128].view(dtype).float()
        errors.append(float((got - expected).norm() / expected.norm()))
    if not all(e < (.01 if i == 0 else .07) for i, e in enumerate(errors)):
        raise ValueError(f"Unexpected K rotation errors {errors}")
    return dict(bf16_relative_l2=errors[0], fp8_max_relative_l2=max(errors[1:]))


async def run(stack, samples):
    import torch
    from lmcache.v1.client.transport.factory import RequestClientFactory
    from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
    from lmcache.v1.common.group_view import EngineGroupInfo
    from lmcache.v1.platform.devices.cuda.ipc_wrapper import CudaIPCWrapper

    model = str(stack.model)
    pid = os.getpid()
    # The actual vLLM worker keeps its own allocation. Register independent
    # source and destination pages with the same two physical layer groups.
    nb = max((len(p) + 31) // 32 for ids, variants in samples for p in [ids, *variants.values()])
    pages = [torch.zeros((2*nb, 32, 4, 256), device="cuda",
                         dtype=torch.uint8 if i else torch.bfloat16) for i in range(28)]
    groups = [EngineGroupInfo(0, (0,), 32), EngineGroupInfo(0, tuple(range(1, 28)), 32)]
    freq = 1e6 ** (-torch.arange(64, device="cuda", dtype=torch.float32) / 64)
    phase = torch.arange(32*nb, device="cuda")[:, None] * freq
    rope = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16()
    dst = list(range(nb, 2*nb))
    results = []
    with ExitStack() as cleanup:
        mp = RequestClientFactory.create(f"grpc://127.0.0.1:{stack.cfg.mp}")
        cleanup.callback(mp.close)
        protocol = mp.cb_protocol_handshake(1).result(timeout=30)
        print("CB handshake", protocol, flush=True)
        if tuple(protocol) != (1, True):
            raise RuntimeError("Unsupported Blend API")
        mp.register_kv_cache(pid, [CudaIPCWrapper(p) for p in pages], model, 1, EngineType.VLLM,
                             {}, groups, None, 256).result(timeout=30)
        cleanup.callback(lambda: mp.unregister_kv_cache(pid).result(timeout=30))
        mp.cb_register_rope(pid, [CudaIPCWrapper(rope)], 128, True, [], [], [],
                            "fp8_e4m3").result(timeout=30)
        cleanup.callback(lambda: mp.cb_unregister_rope(pid).result(timeout=30))

        def key(ids, rid):
            return IPCCacheServerKey.from_token_ids(model, 1, 0, ids, 0, len(ids), rid)

        def read_source(idx, rid):
            # Ordinary retrieve uses one page table per physical layer group.
            source = samples[idx][0]
            n = (len(source)-1) // 256 * 256
            ref = key(source[:n], rid)
            try:
                mp.lookup(ref.no_worker_id_version(), 1).result(timeout=30)
                hit = poll(lambda: mp.query_prefetch_status(ref.request_id))
                if hit != n:
                    raise RuntimeError(f"Source {idx} covered {hit}/{n}")
                blocks = list(range(n // 32))
                transfer(lambda event: mp.retrieve(ref, pid, [blocks, blocks], event, 0))
            finally:
                mp.end_session(ref.request_id).result(timeout=30)

        async with Client(stack.cfg.http, max_model_len=16384) as api:
            # STORE commits pages before its asynchronous fingerprint index
            # is ready. Build the corpus before issuing any changed prompt.
            origins = {}
            for i, (source, _) in enumerate(samples):
                for start in range(0, len(source)-256, 256):
                    fingerprint = (start, tuple(source[start:start+256]))
                    if fingerprint in origins:
                        raise ValueError("Ambiguous reference page in the probe corpus")
                    origins[fingerprint] = i
                await api.request(f"seed-{i}", source)
            await api.reset_gpu()
            for i, (_, variants) in enumerate(samples):
                for mode, query in variants.items():
                    k = key(query, f"{mode}-{i}")
                    try:
                        found = poll(lambda k=k: mp.cb_unified_lookup(k.no_worker_id_version(), 1))
                        matches = found.non_prefix_segments
                        rec = dict(index=i, mode=mode, tokens=len(query),
                                   prefix=found.prefix_coverage_tokens,
                                   matched=sum(m.cur_ed-m.cur_st for m in matches),
                                   ranges=[[m.old_st, m.old_ed, m.cur_st, m.cur_ed] for m in matches])
                        if matches:
                            by_source = {}
                            for m in matches:
                                idx = origins[m.old_st, tuple(query[m.cur_st:m.cur_ed])]
                                by_source.setdefault(idx, []).append(m)
                            rec["source_indices"] = sorted(by_source)
                            for p in pages:
                                p[nb:].zero_()
                            # Blend scatter uses one table per logical engine group.
                            transfer(lambda event, k=k, matches=matches: mp.cb_retrieve_pre_computed(
                                k, matches, [dst], pid, event))
                            for idx, spans in by_source.items():
                                read_source(idx, f"ref-{mode}-{i}-{idx}")
                                errors = check_pages(torch, pages, nb * 32, spans, freq, matches)
                                for metric, value in errors.items():
                                    rec[metric] = max(rec.get(metric, 0), value)
                        results.append(rec)
                        print(json.dumps(rec), flush=True)
                    finally:
                        mp.end_session(k.request_id).result(timeout=30)
            # Use the first actual match so the generation control exercises
            # the same input as a successful scatter.
            first = next(r for r in results if r["matched"] and not r["prefix"])
            control = await api.request("standard", samples[first["index"]][1][first["mode"]])
            dump(stack.out / "blend.json", dict(protocol=protocol, rows=results,
                                               control_index=first["index"], control_mode=first["mode"],
                                               standard_cached=control["cached"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/phase1_hotpot.jsonl"))
    args = parser.parse_args()
    model = Path(os.environ["MODEL_DIR"])
    cfg = BlendConfig("tiered", gpu_bytes=4 << 30, l1_gib=4, eager=False, stock_policy=True,
                      precision="fp8", attention_backend="FLASHINFER", keep_first=True,
                      budget=2048, dynamic=True)
    args.out.mkdir(parents=True)
    samples = list(prompts(args.data, model))[:64]
    with Stack(cfg, args.out, model) as stack:
        stack.start()
        asyncio.run(run(stack, samples))


if __name__ == "__main__":
    main()
