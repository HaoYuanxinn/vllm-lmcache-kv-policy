"""Serial HotpotQA replay of the three changed answers, with matched prefix lengths."""

from tokenizers import Tokenizer

from benchmark import hotpot
from benchmark.mixed import settle
from benchmark.precision_run import clear
from ops.batch import dump
from profiling.evidence import metrics, request_id, trace_by_request, verify_sources


def _margin(scores):
    values = sorted(scores.values(), reverse=True)
    return values[0] - values[1] if len(values) >= 2 else None


def _difference(left, right):
    for i, (a, b) in enumerate(zip(left["tokens"], right["tokens"], strict=False)):
        if a != b:
            margins = [_margin(row["top"][i]) for row in (left, right)]
            return dict(position=i + 1, ids=[a, b], logprob_margins=margins)
    return None


async def check(stack, client, args):
    """Run before other traffic on a private tiered instance with MP tracing on."""
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    samples = hotpot.load(args.data / "phase1_hotpot.jsonl", tokenizer)
    eos = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    report = []

    for number in (9, 25, 48):
        ids, gold = samples[number - 1]
        prefix = (len(ids) - 1) // 256 * 256
        salt = request_id("recall", number)
        paths = {}
        for path in ("fresh", "gpu", "ssd"):
            if path == "gpu":
                # Change only the first token after the desired full-chunk boundary.
                # The GPU and SSD then reuse exactly the same part of the prompt.
                alt = 1000 if ids[prefix] != 1000 else 1001
                await client.request(request_id(salt, "prime"), ids[:prefix] + [alt], cache_salt=salt)
            if path == "ssd":
                await settle(stack, client, timeout=15)
                await clear(stack, client)
            rid = request_id(salt, path)
            before = await metrics(client)
            row = await client.request(rid, ids, 32, logprobs=3,
                                       cache_salt=rid if path == "fresh" else salt)
            source = await verify_sources(client, before, len(ids))
            tokens = row["output_ids"]
            end = next((i for i, t in enumerate(tokens) if t in eos), len(tokens))
            text = tokenizer.decode(tokens[:end]).strip()
            paths[path] = dict(answer=text, f1=hotpot.f1(text, gold), tokens=tokens[:end + 1],
                               top=row["top"][:end + 1], local=source["local_cache_hit"],
                               external=source["external_kv_transfer"])
        jobs = trace_by_request(stack.out / "mp.jsonl").get(request_id(salt, "ssd"), [])
        hits = sum(j["l2"] or 0 for j in jobs)
        gpu, ssd = paths["gpu"], paths["ssd"]
        matched = (
            gpu["local"] == ssd["external"] == hits * 256 == prefix
            and not gpu["external"] and not ssd["local"]
        )
        result = dict(question=number, prefix=prefix, l2_chunks=hits, matched_prefix=matched,
                      fresh_vs_gpu=_difference(paths["fresh"], gpu),
                      gpu_vs_ssd=_difference(gpu, ssd), same_top3=gpu["top"] == ssd["top"])
        for record in paths.values():
            record.pop("top")
        result["paths"] = paths
        report.append(result)
        dump(stack.out / "recall.json", report)
        print("recall", number, "matched", matched, "top3 equal", result["same_top3"],
              "answers", [v["answer"] for v in paths.values()], flush=True)
    await clear(stack, client)
    return report
