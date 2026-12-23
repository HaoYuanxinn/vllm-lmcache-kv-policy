"""Single-GPU Qwen prefill extension for vLLM 0.33.0. Decode stays native."""

import json
import os

from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu_worker import Worker

from policy.blend_attention import SparseAttention
from policy.blend_connector import load_segments


def run_sparse(model, kernel, ids, positions, blocks, spans, layout=None):
    n = len(positions)
    h = model.embed_input_ids(ids)
    # BF16 layer 0 sees the whole new context, producing exact inputs for
    # scoring the first FP8 layer. All later blocks work on selected rows.
    h, residual = model.layers[0](positions, h, None)
    shapes = []
    for i in range(1, 28):
        layer = model.layers[i]
        a = layer.self_attn
        h, residual = layer.input_layernorm(h, residual)
        qkv, _ = a.qkv_proj(h)
        q, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        q, k = a.rotary_emb(positions, q, k)
        q, k, v = q.view(-1, 28, 128), k.view(-1, 4, 128), v.view(-1, 4, 128)
        if i == 1:
            if layout is None:
                active = kernel.select(a.attn, k, v, blocks, spans)
            else:
                active = kernel.select_batch(a.attn, k, blocks, *layout, spans)
            positions, residual = positions[active], residual[active]
            q, k, v = q[active], k[active], v[active]
        out = kernel.run(a.attn, q, k, v)
        h, _ = a.o_proj(out.flatten(1))
        h, residual = layer.post_attention_layernorm(h, residual)
        h = layer.mlp(h)
        shapes.append((qkv.shape[0], q.shape[0], h.shape[0]))

    h, _ = model.norm(h, residual)
    # The stock sampler uses the original last-token index. Only active
    # rows are valid. This path is disabled for prompt logprobs/pooling.
    output = h.new_zeros((n, h.shape[-1]))
    output.index_copy_(0, active, h)
    return output, shapes


class BlendWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.get_model().model
        original = model.forward
        if len(model.layers) != 28 or not self.vllm_config.model_config.enforce_eager:
            raise RuntimeError("Expected eager Qwen2.5-7B")
        kernel = None

        def forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            nonlocal kernel
            item = get_forward_context().additional_kwargs.get("kvlab_blend")
            if item is None:
                return original(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            adapter, plan = item
            rid, _, n, _, blocks = plan
            if inputs_embeds is not None or intermediate_tensors is not None or positions.shape != (n,):
                raise RuntimeError("Only an unpadded, single-sequence text prefill is supported")
            spans = load_segments(adapter, plan, model)
            if spans:
                if kernel is None:
                    kernel = SparseAttention(int(os.getenv("KVLAB_BLEND_V_PCT", "0")))
                output, shapes = run_sparse(model, kernel, input_ids, positions, blocks, spans)
            else:
                output = original(input_ids, positions)
                shapes = [(n, n, n)] * 27
            with open(os.environ["KVLAB_BLEND_ROWS"], "a", encoding="utf8") as log:
                log.write(json.dumps(dict(rid=rid, n=n, matched=sum(b-a for a,b in spans),
                                          shapes=shapes)) + "\n")
            return output

        model.forward = forward


class BatchBlendWorker(Worker):
    """Intercept only real sparse prefills, outside vLLM's Decode graph."""

    def _make_model_runner(self):
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        class Runner(BatchForward, GPUModelRunner):
            pass

        if self.use_v2_model_runner or self.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Batch Blend requires V1 and private KV pages (APC off)")
        return Runner(self.vllm_config, self.device)


class BatchForward:
    layout = None
    sparse_kernel = None
    graph_seen = False

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        result = super()._prepare_inputs(scheduler_output, num_scheduled_tokens)
        # The backend can reorder requests. Snapshot the actual execution
        # order after condensing the persistent input batch.
        batch = self.input_batch
        n = len(num_scheduled_tokens)
        rids = batch.req_ids[:n]
        starts = batch.num_computed_tokens_cpu[:n].tolist()
        lengths = batch.num_prompt_tokens[:n].tolist()
        prefill = any(start < end for start, end in zip(starts, lengths, strict=True))
        self.layout = (rids, starts, num_scheduled_tokens.tolist(), lengths, prefill)
        return result

    def _determine_batch_execution_and_padding(self, *args, **kwargs):
        # A final 1-token prefill slice can otherwise look like pure decode.
        if self.layout and self.layout[-1]:
            kwargs["force_eager"] = True
        return super()._determine_batch_execution_and_padding(*args, **kwargs)

    @staticmethod
    def record(**event):
        with open(os.environ["KVLAB_BLEND_ROWS"], "a", encoding="utf8") as log:
            log.write(json.dumps(event) + "\n")

    def _model_forward(self, *args, **kwargs):
        if self.layout is None:
            return super()._model_forward(*args, **kwargs)
        rids, starts, counts, lengths, prefill = self.layout
        self.layout = None
        context = get_forward_context()
        if not prefill:
            result = super()._model_forward(*args, **kwargs)
            if not self.graph_seen and context.cudagraph_runtime_mode.name == "FULL":
                self.record(decode_graph=True, batch=len(rids))
                self.graph_seen = True
            return result

        model = self.get_model().model
        if not hasattr(self, "regions"):
            self.regions = {}
        # Discard abandoned requests as well as completed prompts.
        self.regions = {rid: s for rid, s in self.regions.items() if rid in self.requests}
        item = context.additional_kwargs.get("kvlab_batch")
        if item:
            from policy.blend_connector import load_batch_segments
            adapter, plans = item
            for plan in plans:
                rid = plan[0]
                spans = load_batch_segments(adapter, plan, model) if plan[-1] else []
                self.regions[rid] = spans
                self.record(rid=rid, matched=sum(b-a for a, b in spans))
        spans = [self.regions.get(rid, []) if start < n else []
                 for rid, start, n in zip(rids, starts, lengths, strict=True)]
        for rid, start, count, n in zip(rids, starts, counts, lengths, strict=True):
            if start + count >= n:
                self.regions.pop(rid, None)
        if not any(spans):
            return super()._model_forward(*args, **kwargs)

        if kwargs["positions"].shape != (sum(counts),):
            raise RuntimeError("Unexpected padded or multi-axis sparse batch")
        table = self.input_batch.block_table[0].get_numpy_array()
        blocks = [table[i, :(s+c+31)//32].tolist() for i, (s,c) in enumerate(zip(starts, counts, strict=True))]
        if self.sparse_kernel is None:
            self.sparse_kernel = SparseAttention()
        output, shapes = run_sparse(model, self.sparse_kernel, kwargs["input_ids"],
                                    kwargs["positions"], blocks, spans, (starts, counts))
        self.record(batch=rids, starts=starts, counts=counts, active=shapes[-1][-1],
                    decode=sum(s >= n for s,n in zip(starts, lengths, strict=True)))
        return output
