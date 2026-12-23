"""Measure SSE at the client. Count only generated delta tokens; reject partial streams."""

import asyncio
import json
import time

from benchmark.prompts import ids_digest

# The API must keep idle sockets open longer than this pool will reuse them.
CLIENT_IDLE_S = 15


class Stream:
    def __init__(self, ids, requested):
        self.prompt = ids
        self.requested = requested
        self.tokens = []
        self.times = []
        self.counts = []
        self.usage = None
        self.stop = None
        self.done = False
        self.response_id = None
        self.distributions = []

    def feed(self, line, at_ns):
        line = line.strip()
        if not line or line.startswith(":"):
            return
        if self.done or not line.startswith("data:"):
            raise ValueError("Unexpected SSE payload")
        raw = line[5:].strip()
        if raw == "[DONE]":
            self.done = True
            return
        chunk = json.loads(raw)
        if "error" in chunk:
            raise RuntimeError(str(chunk["error"])[:400])
        rid = chunk.get("id")
        if rid:
            if self.response_id and self.response_id != rid:
                raise ValueError("Multiple response IDs")
            self.response_id = rid
        if chunk.get("usage") is not None:
            self.usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Expected a single completion")
            given = choice.get("prompt_token_ids")
            if given is not None and given != self.prompt:
                raise ValueError("Server prompt token IDs differ")
            new = choice.get("token_ids") or []
            if new:
                if self.stop or (self.times and self.times[-1] > at_ns):
                    raise ValueError("Out-of-order stream")
                if not all(type(x) is int and x >= 0 for x in new):
                    raise ValueError("Invalid tokens")
                self.tokens.extend(new)
                info = choice.get("logprobs") or {}
                if info.get("top_logprobs"):
                    self.distributions.extend(info["top_logprobs"])
                self.times.append(at_ns)
                self.counts.append(len(new))
            if choice.get("finish_reason") is not None:
                self.stop = choice["finish_reason"]

    def finish(self, sent_ns, end_ns):
        if not self.done or self.stop not in {"stop", "length"} or not self.tokens:
            raise ValueError("Empty or incomplete stream")
        if not self.usage or self.usage.get("prompt_tokens") != len(self.prompt):
            raise ValueError("Inconsistent prompt token count")
        if (
            self.usage.get("completion_tokens") != len(self.tokens)
            or len(self.tokens) != self.requested
        ):
            raise ValueError("Inconsistent output token count")
        if self.times[0] < sent_ns or self.times[-1] > end_ns:
            raise ValueError("Inconsistent clock")
        first, last = self.times[0], self.times[-1]
        merged = any(n > 1 for n in self.counts)
        details = self.usage.get("prompt_tokens_details") or {}
        return dict(
            response_id=self.response_id,
            ttft_ms=(first - sent_ns) / 1e6,
            tpot_ms=(last - first) / (len(self.tokens) - 1) / 1e6 if len(self.tokens) > 1 else None,
            itl_ms=None
            if merged
            else [(v - u) / 1e6 for u, v in zip(self.times, self.times[1:], strict=False)],
            merged=merged,
            output_ids=self.tokens,
            prompt_sha256=ids_digest(self.prompt),
            prompt_n=len(self.prompt),
            cached=details.get("cached_tokens"),
            details=details,
            finish_reason=self.stop,
            sent_ns=sent_ns,
            first_ns=first,
            last_ns=last,
            end_ns=end_ns,
        )


class HTTPStatusError(RuntimeError):
    """Only recover from an HTTP rejection in an explicit diagnostic run."""

    def __init__(self, status, message):
        self.status = status
        super().__init__(f"HTTP {status} {message}")


class Client:
    def __init__(self, port=8000, timeout=150, max_model_len=9216):
        self.root = f"http://127.0.0.1:{int(port)}"
        self.timeout = timeout
        self.max_model_len = max_model_len

    async def __aenter__(self):
        import aiohttp

        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout, connect=8),
            connector=aiohttp.TCPConnector(limit=128, keepalive_timeout=CLIENT_IDLE_S),
            read_bufsize=1 << 20,
            headers={"Accept-Encoding": "identity"},
        )
        return self

    async def __aexit__(self, *_):
        await self.session.close()

    async def request(
        self,
        rid,
        ids,
        count=1,
        *,
        skip=False,
        scheduled_ns=None,
        logprobs=0,
        cache_salt=None,
        after_token=None,
        record_events=False,
        progress=None,
    ):
        if not ids or count < 1 or len(ids) + count > self.max_model_len:
            raise ValueError("Invalid model length")
        body = dict(
            model="qwen-kvlab",
            prompt=ids,
            max_tokens=count,
            ignore_eos=True,
            temperature=0.0,
            seed=17,
            request_id=rid,
            stream=True,
            stream_options={"include_usage": True},
            add_special_tokens=False,
            return_token_ids=True,
        )
        if cache_salt is not None:
            body["cache_salt"] = cache_salt
        if skip:
            body["kv_transfer_params"] = {"lmcache.skip_load": True}
        if logprobs:
            body.update(logprobs=logprobs, return_tokens_as_token_ids=True)
        payload = json.dumps(body, separators=(",", ":")).encode()
        stream = Stream(ids, count)
        if after_token is not None:
            position, callback = after_token
            if not 0 < position < count or not callable(callback):
                raise ValueError("Invalid token trigger")
            fired = False
        if progress is not None:
            progress.update(prompt_sha256=ids_digest(ids), requested=count, response_id=None)
        sent = time.monotonic_ns()
        if progress is not None:
            # Diagnostic only. Keep references so cancelled streams retain just the
            # observed prefix, including the case where no event has arrived yet.
            progress.update(
                sent_ns=sent,
                event_ns=stream.times,
                event_counts=stream.counts,
                output_ids=stream.tokens,
            )
        async with self.session.post(
            self.root + "/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status != 200:
                raise HTTPStatusError(resp.status, (await resp.text())[:480])
            async for line in resp.content:
                stamp = time.monotonic_ns()
                stream.feed(line.decode("utf-8"), stamp)
                if (
                    progress is not None
                    and stream.response_id is not None
                    and progress["response_id"] is None
                ):
                    progress["response_id"] = stream.response_id
                    if rid not in stream.response_id:
                        raise ValueError("Unexpected response identifier in partial stream")
                if after_token is not None and not fired and len(stream.tokens) >= position:
                    if len(stream.tokens) != position and not record_events:
                        raise ValueError("Merged stream crossed the token trigger")
                    fired = True
                    callback(stamp)
        row = stream.finish(sent, time.monotonic_ns())
        if record_events:
            # The first event reaching the threshold can contain multiple tokens.
            # Preserve the crossing and its width, never infer per-token timestamps.
            row.update(event_ns=stream.times, event_counts=stream.counts)
        if after_token is not None:
            if not fired or (row["merged"] and not record_events):
                raise ValueError("Need one event per token for the paired probe")
            if not row["merged"]:
                row["token_ns"] = stream.times
        if logprobs:
            if len(stream.distributions) != len(stream.tokens):
                raise ValueError("Incomplete logprob trace")
            row["top"] = stream.distributions
        row.update(
            id=rid,
            skip=skip,
            ok=True,
            scheduled_ns=scheduled_ns,
            late_ms=None if scheduled_ns is None else (sent - scheduled_ns) / 1e6,
        )
        return row

    async def reset_gpu(self):
        # Only use this endpoint with an idle, loopback-only development server.
        deadline = time.monotonic() + 30
        while True:
            async with self.session.post(
                self.root + "/reset_prefix_cache?reset_external=false"
            ) as resp:
                resp.raise_for_status()
                result = await resp.json()
                if result.get("success") is True:
                    return
                if result.get("success") is not False or time.monotonic() > deadline:
                    raise RuntimeError(f"Failed to reset APC: {result}")
            await asyncio.sleep(0.1)  # in-flight Store can temporarily pin GPU blocks
