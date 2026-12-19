"""An open-loop diagnostic: will the isolated one-block step prediction survive competition?

Cold-start *pressure*, not forced eviction. Before timing, prime each distinct
one-block stem and then fill both caches with unrelated longer prompts. Record
the actual tiers on every timed request; never filter misses out of service metrics.
"""

import argparse
import os
import random
from pathlib import Path

from benchmark.mixed import config, run_service
from benchmark.prompts import CHUNK, ids_digest
from benchmark.workload import Prepared, Query, offsets
from ops.batch import spec_id

SMOKE = "contention-smoke"
GRID = "contention-grid"
SEEDS = {
    SMOKE: (301003,),
    GRID: (303007, 305017, 307009, 309011, 311021, 313019),
}
REPEATS = {SMOKE: 1, GRID: 4}
RATE = 2.032
BUDGET = 512
FILLERS = 16
FILL_BLOCKS = 24
PROFILE = "one-block-pressure-v1"


def layouts():
    return tuple((u, r) for u in range(6) for r in (1, 32, 255))


def stage_for(seed):
    (stage,) = (stage for stage, seeds in SEEDS.items() if seed in seeds)
    return stage


def tokens(seed, key, n):
    # Entirely synthetic IDs. Avoid special tokens and encode no natural-language claims.
    rnd = random.Random(f"{PROFILE}-{seed}-{key}")
    return [rnd.randrange(2048, 90000) for _ in range(n)]


def prepare(seed):
    stage = stage_for(seed)
    order = [(rep, i, u, r) for rep in range(REPEATS[stage]) for i, (u, r) in enumerate(layouts())]
    random.Random(f"timed-{seed}").shuffle(order)
    due = offsets(seed, len(order), RATE)
    warm, timed = [], []
    indices = list(range(len(order)))
    random.Random(f"prime-{seed}").shuffle(indices)
    seen = set()

    def prime(j, blocks):
        key = f"p-{seed}-{j}"
        stem = tokens(seed, key, CHUNK * blocks)
        if ids_digest(stem[:CHUNK]) in seen:
            raise ValueError("Unexpected stem collision")
        seen.add(ids_digest(stem[:CHUNK]))
        k = -(len(warm) + 1)
        query = Query(k, key + "-warm", key, blocks, "warm", -1, 0, 1)
        ids = stem + [1000]  # unique marker, absent from timed suffixes
        warm.append(Prepared(query, ids, ids_digest(ids), None))
        return stem

    stems = {j: prime(j, 1) for j in indices}
    for i in range(FILLERS):
        prime(i + len(order), FILL_BLOCKS)
    for j, (rep, i, u, r) in enumerate(order):
        key = f"p-{seed}-{j}"
        output = 32 if (rep + i) % 2 == 0 else 128
        kind = "odd" if u % 2 else "even"
        q = Query(j, key + "-target", key, 1, kind, int(j >= len(order) // 2), i, output)
        ids = stems[j] + tokens(seed, key + "-tail", u * CHUNK + r)
        timed.append(Prepared(q, ids, ids_digest(ids), due[j]))
    return warm, timed


def check(summary, trajectory, rows, warm_n):
    w, t = prepare(summary["seed"])
    if (
        summary["profile"] != PROFILE
        or summary["rate"] != RATE
        or summary["concurrency"] is not None
        or summary["batch_tokens"] != BUDGET
        or summary["table_sha256"] is not None
        or len(w) != warm_n
        or [p.spec() for p in w + t] != trajectory
        or spec_id(trajectory) != summary["trajectory"]
    ):
        raise ValueError("Changed contention workload, order or configuration")
    for request, actual in zip(t, rows, strict=True):
        known = request.spec()
        if (
            any(
                known[k] != actual[k]
                for k in (
                    "id",
                    "index",
                    "doc",
                    "key",
                    "kind",
                    "phase",
                    "prompt_n",
                    "prompt_sha256",
                    "offset_ns",
                )
            )
            or actual["shared"] != CHUNK
            or actual["output_n"] != known["output"]
            or actual["skip"]
            or actual["id"] not in actual["response_id"]
        ):
            raise ValueError("Unexpected measured input, arrival or output")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("C", "E", "V"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    args.out = Path(os.environ["KVLAB_ATTEMPT"])
    args.model = Path(os.environ["MODEL_DIR"])
    args.concurrency = None
    args.rate = RATE
    args.delivery = "client"
    args.progress_mode = "worker"
    args.profile = PROFILE
    args.batch_tokens = BUDGET
    cfg = config(args.arm, 4 << 30, 4, False, Path("configs"), batch_tokens=BUDGET)
    run_service(args, cfg, *prepare(args.seed), schedule_trace=True)


if __name__ == "__main__":
    main()
