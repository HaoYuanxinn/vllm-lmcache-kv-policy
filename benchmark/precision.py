"""Compare native KV dtypes on one 4090 with a fresh LMCache MP instance per run."""

import argparse
import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from ops.stack import Stack, StackConfig

DTYPES = {"bf16": "auto", "fp8": "fp8_e4m3", "int4": "int4_per_token_head"}
MAX_LEN = 16384


@dataclass(frozen=True)
class PrecisionConfig(StackConfig):
    precision: str = "bf16"
    attention_backend: str | None = None
    keep_first: bool = False
    budget: int = 512
    step_times: bool = False
    dynamic: bool = False

    def vllm(self, model):
        args = super().vllm(
            model, max_num_batched_tokens=self.budget, kv_dtype=DTYPES[self.precision],
            max_model_len=MAX_LEN, max_num_seqs=16,
        )
        if self.attention_backend:
            args += ["--attention-backend", self.attention_backend]
        if self.keep_first:
            args += ["--kv-cache-dtype-skip-layers", "0"]
        if self.dynamic:
            args += ["--scheduler-cls", "policy.scheduler.JointScheduler"]
        elif self.step_times:
            args += ["--scheduler-cls", "profiling.step_trace.StaticTiming"]
        return [*args, "--max-num-active-seqs", "16"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=DTYPES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=os.getenv("MODEL_DIR"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--rate", type=float, default=1.5)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--reference", type=Path, help="First-stage mixed KV requests.jsonl for common SLOs")
    parser.add_argument("--capacity", action="store_true",
                        help="Stop submitting once a 95%% pass is impossible on this 512-request window")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--step-times", action="store_true", help="Measure native active step times")
    mode.add_argument("--dynamic", action="store_true", help="Use the joint scheduler, ceiling 2048")
    parser.add_argument("--floor-from", type=Path, help="Isolate long requests from a previous replay")
    parser.add_argument("--recall", action="store_true", help="Check the three changed QA answers")
    parser.add_argument("--count", type=int, choices=[64, 512], default=64)
    parser.add_argument("--attention-backend", choices=["TRITON_ATTN", "FLASHINFER", "FLASH_ATTN"])
    parser.add_argument("--keep-first", action="store_true", help="Keep layer 0 KV in model precision")
    parser.add_argument("--quality-only", action="store_true", help="Run only fresh and SSD HotpotQA")
    parser.add_argument("--min-f1", type=float, default=0.0,
                        help="Skip timing if either cold or restored answer F1 misses this threshold")
    args = parser.parse_args()
    if args.quality_only and (args.capacity or args.floor_from or args.recall):
        parser.error("--quality-only is a separate HotpotQA run")
    if args.capacity and (args.count != 512 or not args.reference):
        parser.error("--capacity requires --count 512 and --reference")
    if args.dynamic:
        args.budget = 2048
    backend = args.attention_backend
    if backend is None and args.precision == "int4":
        backend = "TRITON_ATTN"
    cfg = PrecisionConfig("tiered", gpu_bytes=4 << 30, l1_gib=4, eager=False,
                          stock_policy=True, precision=args.precision, attention_backend=backend,
                          keep_first=args.keep_first, budget=args.budget, step_times=args.step_times,
                          dynamic=args.dynamic)
    args.out.mkdir(parents=True)
    if args.dynamic:
        os.environ["KVLAB_BUDGET_LOG"] = str(args.out.resolve() / "budgets.txt")
    if args.step_times or args.dynamic:
        os.environ["KVLAB_STEP_SAMPLES"] = str(args.out.resolve() / "steps.csv")
        root = str(Path(__file__).resolve().parents[1])
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [root, os.getenv("PYTHONPATH")]))
    with Stack(cfg, args.out, args.model) as stack:
        stack.start()
        if args.floor_from or args.recall:
            from benchmark.idle import run
        else:
            from benchmark.precision_run import run

        asyncio.run(run(stack, args))


if __name__ == "__main__":
    main()
