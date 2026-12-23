"""Bounded single-GPU vLLM + LMCache MP stack. All endpoints use the loopback host."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.stream import CLIENT_IDLE_S
from ops.batch import dump, now
from ops.doctor import validate_workdir
from policy.feedback import MODES as MONITORED

HOST = "127.0.0.1"
MODEL = "Qwen2.5-7B-Instruct"


@dataclass(frozen=True)
class StackConfig:
    tier: str  # native, l1, disk (isolation), tiered
    gpu: int = 0
    http: int = 8000
    mp: int = 5555
    admin: int = 8080
    gpu_bytes: int | None = 1879048192
    l1_gib: int = 8
    eager: bool = True
    eager_prefetch: bool = False
    trace: bool = True
    reset: bool = True
    mode: str = "full"
    threshold: int = 1
    table_path: str | None = None
    margin_ms: float = 0.5
    allow_none: bool = False
    stock_policy: bool = False
    capture_keys: bool = False
    invariant: bool = False
    keep_cache: bool = False
    log_abort_probe: bool = False
    server_keepalive_s: int = 30

    def __post_init__(self):
        if self.tier not in {"native", "l1", "disk", "tiered"}:
            raise ValueError("Unknown cache setup")
        if self.l1_gib < 1 or (self.gpu_bytes is not None and self.gpu_bytes < 9216 * 57344):
            raise ValueError("Cache capacity too small")
        if self.mode != "full" and (self.stock_policy or self.tier == "native"):
            raise ValueError("No custom decision when running the stock planner or vLLM alone")
        if self.gpu < 0 or len({self.http, self.mp, self.admin}) != 3:
            raise ValueError("Bad GPU or duplicate ports")
        if type(self.server_keepalive_s) is not int or self.server_keepalive_s <= CLIENT_IDLE_S:
            raise ValueError("API idle timeout must exceed client connection reuse time")
        if self.capture_keys and (not self.trace or self.tier != "tiered"):
            raise ValueError("Controlled L1 eviction requires a private tiered stack and traces")

    def transfer(self):
        return {
            "kv_connector": "LMCacheMPConnector",
            "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lmcache.mp.host": HOST,
                "lmcache.mp.port": self.mp,
                "lmcache.mp.eager_prefetch": self.eager_prefetch,
                "lmcache.mp.save_unfull_chunk": False,
                "lmcache.mp.save_decode_cache": False,
                "lmcache.mp.lazy_offload": False,
            },
        }

    def vllm(self, model, *, max_num_batched_tokens=2048, kv_dtype="auto",
             max_model_len=9216, max_num_seqs=8, chunked=True):
        # Historical StackConfig records are compared by exact dataclass field set.
        # Experiments that vary this value serialize the budget in a subclass.
        limit = 9216 if chunked else max_model_len
        if type(max_num_batched_tokens) is not int or not 8 <= max_num_batched_tokens <= limit:
            raise ValueError("Batch token budget outside supported range")
        args = [
            str(Path(sys.executable).with_name("vllm")),
            "serve",
            str(model),
            "--served-model-name",
            "qwen-kvlab",
            "--host",
            HOST,
            "--port",
            str(self.http),
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            kv_dtype,
            "--max-model-len",
            str(max_model_len),
            "--max-num-seqs",
            str(max_num_seqs),
            "--enable-chunked-prefill" if chunked else "--no-enable-chunked-prefill",
            "--max-num-batched-tokens",
            str(max_num_batched_tokens),
            "--enable-prefix-caching",
            "--block-size",
            "16",
            "--enable-prompt-tokens-details",
            "--generation-config",
            "vllm",
        ]
        # The budget sensitivity leaves both sizing switches to the installed vLLM.
        if self.gpu_bytes is not None:
            args += ["--kv-cache-memory-bytes", str(self.gpu_bytes)]
        if self.eager:
            args += ["--enforce-eager"]
        if self.log_abort_probe:
            # Synthetic cancellation checks only. Keep prompt logging out of timing campaigns.
            args += ["--enable-log-requests", "--max-log-len", "16"]
        if self.tier != "native":
            args += ["--kv-transfer-config", json.dumps(self.transfer(), separators=(",", ":"))]
        return args

    def server(self, storage):
        if self.tier == "native":
            return []
        args = [
            sys.executable,
            "-m",
            "policy.serve",
            "server",
            "--transport",
            "grpc",
            "--host",
            HOST,
            "--port",
            str(self.mp),
            "--http-host",
            HOST,
            "--http-port",
            str(self.admin),
            "--chunk-size",
            "256",
            "--l1-size-gb",
            str(self.l1_gib),
            "--l1-init-size-gb",
            str(min(2, self.l1_gib)),
            "--l1-align-bytes",
            "4096",
            "--kv-load-policy",
            "DEFAULT",
        ]
        if self.tier in {"disk", "tiered"}:
            args += [
                "--l2-adapter",
                json.dumps(
                    dict(type="fs_native", base_path=str(storage), use_odirect=True),
                    separators=(",", ":"),
                ),
            ]
        if self.tier == "disk":
            args += [
                "--eviction-policy",
                "noop",
                "--l2-store-policy",
                "skip_l1",
                "--l2-prefetch-policy",
                "skip_l1" if self.stock_policy else "kvlab_buffer",
            ]
        else:
            args += [
                "--eviction-policy",
                "LRU",
                "--l2-prefetch-policy",
                "default" if self.stock_policy else "kvlab",
            ]
        return args


def wait_service(process, timeout, probe, tag):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{tag} exited {process.returncode}, see {tag}.log")
        try:
            if probe():
                return
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{tag} readiness timed out")


def listening(port):
    with socket.create_connection((HOST, port), timeout=1):
        return True


def check_port_free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))


def stop(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=55)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


class Stack(ExitStack):
    def __init__(self, cfg, out, model):
        super().__init__()
        self.cfg = cfg
        self.out = out.resolve()
        self.storage = self.out / "l2"
        self.model = model.resolve()
        self.procs = {}

    def check(self):
        for tag, proc in self.procs.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{tag} exited {proc.returncode}")

    def _process_log(self, tag):
        return self.out / (tag + ".log")

    def _launch(self, tag, args, env):
        log = self.enter_context(self._process_log(tag).open("xb"))
        proc = subprocess.Popen(
            args, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
        )
        self.procs[tag] = proc
        self.callback(stop, proc)
        return proc

    def models(self, port=None):
        with urllib.request.urlopen(
            f"http://{HOST}:{port or self.cfg.http}/v1/models", timeout=3
        ) as r:
            return any(m["id"] == "qwen-kvlab" for m in json.load(r)["data"])

    def start(self):
        c = self.cfg
        validate_workdir(self.out, 18)
        if not (self.model / "model.safetensors.index.json").is_file():
            raise FileNotFoundError(self.model)
        for port in [c.http] if c.tier == "native" else [c.http, c.mp, c.admin]:
            check_port_free(port)
        if c.tier in ("tiered", "disk"):
            if c.keep_cache:
                self.storage.mkdir(exist_ok=False)
            else:
                # ExitStack shuts down API and MP before reclaiming only this run's scratch KV.
                self.storage = Path(
                    self.enter_context(TemporaryDirectory(dir=self.out, prefix="kv-"))
                )
        env = dict(
            os.environ,
            PYTHONUNBUFFERED="1",
            PYTHONNOUSERSITE="1",
            CUDA_VISIBLE_DEVICES=str(c.gpu),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_HTTP_TIMEOUT_KEEP_ALIVE=str(c.server_keepalive_s),
            DO_NOT_TRACK="1",
            VLLM_HOST_IP=HOST,
            TOKENIZERS_PARALLELISM="false",
            VLLM_SERVER_DEV_MODE="1" if c.reset else "0",
            VLLM_BATCH_INVARIANT=str(int(c.invariant)),
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            NO_PROXY="127.0.0.1,localhost",
        )
        policy = dict(
            mode=c.mode,
            threshold=c.threshold,
            table_path=c.table_path,
            margin_ms=c.margin_ms,
            allow_none=c.allow_none,
        )
        if c.mode in MONITORED.values():
            policy["monitor_port"] = c.http
        mp_env = dict(
            env,
            KVLAB_POLICY=json.dumps(policy),
            KVLAB_TRACE=str(self.out / "mp.jsonl") if c.trace else "",
            KVLAB_KEYS=str(self.out / "keys") if c.capture_keys else "",
        )
        if c.capture_keys:
            (self.out / "keys").mkdir(mode=0o700)
        server_args = c.server(self.storage)
        api_args = c.vllm(self.model)
        dump(
            self.out / "stack.json",
            dict(cfg=asdict(c), mp=server_args, vllm=api_args, policy=policy, started=now()),
        )
        if server_args:
            proc = self._launch("mp", server_args, mp_env)
            wait_service(proc, 180, lambda: listening(c.mp) and listening(c.admin), "mp")
        api = self._launch("vllm", api_args, env)
        wait_service(api, 780 if not c.eager else 360, self.models, "vllm")
        self.check()
        dump(
            self.out / "ready.json",
            dict(ready=now(), pids={k: p.pid for k, p in self.procs.items()}),
        )
        return self
