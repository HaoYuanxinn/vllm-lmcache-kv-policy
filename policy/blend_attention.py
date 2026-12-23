"""Qwen2.5-7B, FlashInfer, 32-token pages, BF16 queries and E4M3 KV."""

import math

import flashinfer
import numpy as np
import torch


def pages(attn):
    # FlashInfer exposes [blocks, heads, tokens, K|V]. The NHD layer
    # view is a transpose, not a copy. FP8 is backed by uint8 storage.
    cache = attn.kv_cache.transpose(1, 2)
    if cache.shape[1:] != (32, 4, 256) or cache.dtype != torch.uint8:
        raise RuntimeError(f"Unexpected E4M3 page layout {cache.shape} {cache.dtype}")
    return cache


class SparseAttention:
    def __init__(self, v_pct=0):
        self.use_values = v_pct != 0
        self.fraction = v_pct / 100 if self.use_values else .15
        self.workspace = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, "NHD", backend="fa2"
        )

    def select(self, attn, k, v, blocks, spans):
        n = k.shape[0]
        device = k.device
        ids = torch.tensor(blocks[:math.ceil(n / 32)], device=device, dtype=torch.int32)
        pos = torch.arange(n, device=device, dtype=torch.int32)
        slots = ids[pos // 32].long() * 32 + pos % 32

        # Compare before the first FP8 write. Unlike K, V needs no RoPE
        # correction when a passage moves. Keep misses and the final query.
        hit = [i for a, b in spans for i in range(a, min(b, n-1))]
        idx = torch.tensor(hit, dtype=torch.long, device=device)
        old_slots = slots[idx]
        if self.use_values:
            fresh, cols, scale = v, slice(128, None), attn._v_scale_float
        else:
            # Both keys already carry RoPE at the destination positions.
            fresh, cols, scale = k, slice(0, 128), attn._k_scale_float
        cached = pages(attn)[old_slots // 32, old_slots % 32, :, cols]
        old = cached.view(torch.float8_e4m3fn).float() * scale
        diff = (fresh[idx].float() - old).square().sum((1, 2))
        scores = torch.full((n,), torch.inf, device=device)
        scores[idx] = diff
        keep = n - len(hit) + math.ceil(self.fraction * len(hit))
        active = scores.topk(keep, sorted=False).indices.sort().values
        # A compacted query at index j may only see keys <= active[j].
        # Plan once; reuse the mask and page table across all 27 layers.
        mask = pos[None, :] <= active[:, None]
        def ind(values):
            return torch.tensor(values, device=device, dtype=torch.int32)
        self.wrapper.plan(
            ind([0, keep]), ind([0, len(ids)]), ids, ind([(n - 1) % 32 + 1]),
            28, 4, 128, 32, custom_mask=mask, causal=False,
            q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
        self.slots = slots[active]
        return active

    def select_batch(self, attn, k, blocks, starts, counts, spans):
        """Select within each chunk and plan one ragged attention batch."""
        n = k.shape[0]
        if sum(counts) != n:
            raise ValueError("Expected one key per scheduled token")
        # Compute lengths on the host, where FlashInfer's FA2 planner needs
        # them. Only materialize page IDs up to this step's logical KV end.
        qptr, kptr, ids, last = [0], [0], [], []
        slots = np.empty(n, dtype=np.int64)
        hit = np.zeros(n, dtype=bool)
        chunks = []
        row = 0
        for table, start, count, regions in zip(blocks, starts, counts, spans, strict=True):
            end = start + count
            npage = (end + 31) // 32
            if count <= 0 or len(table) < npage:
                raise ValueError("Invalid chunk length or truncated page table")
            ids.extend(table[:npage])
            kptr.append(len(ids))
            last.append((end - 1) % 32 + 1)
            pos = np.arange(start, end, dtype=np.int64)
            slots[row:row+count] = np.asarray(table[:npage], dtype=np.int64)[pos // 32] * 32 + pos % 32

            # The sampler may read the last row of any request. Exclude it
            # from the candidates even when a cached span crosses the step.
            for a, b in regions:
                lo, hi = max(start, a), min(end - 1, b)
                if lo < hi:
                    hit[row+lo-start:row+hi-start] = True
            matched = int(hit[row:row+count].sum())
            redo = math.ceil(.15 * matched)
            keep = count - matched + redo
            chunks.append((matched, redo, start - row, end, keep))
            qptr.append(qptr[-1] + keep)
            row += count

        # Gather only hits. The sorted host indices group them by request,
        # so per-request topk needs no GPU length readback.
        def upload(x):
            return torch.from_numpy(x).to(k.device, non_blocking=True)

        slots = upload(slots)
        idx = upload(np.flatnonzero(hit))
        selected = [upload(np.flatnonzero(~hit))]
        if idx.numel():
            old_slots = slots[idx]
            cached = pages(attn)[old_slots // 32, old_slots % 32, :, :128]
            old = cached.view(torch.float8_e4m3fn).float() * attn._k_scale_float
            diff = (k[idx].float() - old).square().sum((1, 2))
            offset = 0
            for matched, redo, *_ in chunks:
                if matched:
                    scores = diff[offset:offset+matched]
                    selected.append(idx[offset + scores.topk(redo, sorted=False).indices])
                    offset += matched
        active = torch.cat(selected).sort().values

        # FlashInfer packs each request's [kept queries, full KV] mask
        # separately. Recover original causal positions from batch row IDs.
        keys = torch.arange(max(c[3] for c in chunks), device=k.device)
        size = sum(end * keep for _, _, _, end, keep in chunks)
        mask = torch.empty(size, device=k.device, dtype=torch.bool)
        offset = 0
        for q0, (_, _, delta, end, keep) in zip(qptr[:-1], chunks, strict=True):
            query = active[q0:q0+keep, None] + delta
            part = mask[offset:offset+keep*end].view(keep, end)
            torch.le(keys[:end], query, out=part)
            offset += keep * end

        def ind(values):
            return torch.tensor(values, device="cpu", dtype=torch.int32)

        self.wrapper.plan(
            ind(qptr), ind(kptr), ind(ids), ind(last),
            28, 4, 128, 32, custom_mask=mask, causal=False,
            q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
        self.slots = slots[active]
        return active

    def run(self, attention, q, k, v):
        # Reuse vLLM's native per-layer scaled quantization and slot scatter.
        attention.impl.do_kv_cache_update(attention, k, v, attention.kv_cache, self.slots)
        kv = pages(attention).view(torch.float8_e4m3fn).split(128, -1)
        return self.wrapper.run(q.contiguous(), kv, k_scale=attention._k_scale_float,
                                v_scale=attention._v_scale_float)
