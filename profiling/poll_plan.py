"""Pair the two high-demand public windows at fixed runner capacity."""

from benchmark.admission import LIMITS, RUNNER
from benchmark.bailian import BUDGET, GPU_BYTES, L1, MAPPING, TIMEOUT, load
from benchmark.log_placement import ISOLATED, PLACEMENTS
from ops.batch import digest, read
from ops.prepare_bailian import COMMIT, SCHEMA, WARM
from profiling.protocol import manifest
from profiling.public_plan import CHAT, FINAL_RATES

SMOKE, CLOCK = STAGES = ("poll-smoke", "poll-clock")
LIMIT_NS = 10**9

# Use both limits on the same high-demand inputs. Reverse the order for the
# second C pair. T is a secondary diagnostic on test3, not a new policy trial.
CASES = (
    ("test3", "C", 8),
    ("test3", "C", 16),
    ("test3", "T", 16),
    ("test3", "T", 8),
    ("test4", "C", 16),
    ("test4", "C", 8),
)


def design(cfg, stage):
    if stage not in STAGES:
        raise ValueError("Unknown poll experiment")
    original = read(cfg / (CHAT + ".json"))
    rate = read(cfg / FINAL_RATES)["traces"]["A"]["rate"]
    cases = (("check", "C", 8), ("check", "C", 16)) if stage == SMOKE else CASES
    files = {
        CHAT + ".json",
        FINAL_RATES,
        "confirm-protocol.json",
        "bailian/NOTICE.txt",
        "bailian/LICENSE.txt",
        "bailian/sources.json",
        "bailian/admission-sources.json",
    }
    if stage == CLOCK:
        files.add(SMOKE + ".json")
    baseline = {g["id"]: g for g in original["groups"]}
    groups = []
    for window, arm, active in cases:
        files.add(f"bailian/A-{window}.json")
        data = load(cfg, "A", window)
        name = f"A-{window}-{arm}"
        argv = [
            "-m",
            "benchmark.bailian",
            "--trace",
            "A",
            "--window",
            window,
            "--arm",
            arm,
            "--rate",
            str(rate),
        ]
        if stage == CLOCK and (
            baseline[name]["argv"] != argv or baseline[name]["samples"] != data["timed"]
        ):
            raise ValueError("Clock probe must replay an existing public treatment")
        groups.append(
            dict(
                id=f"{name}{active}",
                argv=[*argv, "--active", str(active), "--poll-clock"],
                samples=data["timed"],
                retries=0,
                timeout_s=5400 if stage == CLOCK else 2400,
                stall_s=1500,
            )
        )
    return manifest(
        cfg,
        stage,
        groups,
        dict(
            experiment="publication-admission-v2",
            tmpfs_logs=list(PLACEMENTS[ISOLATED]),
            workload=SCHEMA,
            revision=COMMIT,
            mapping=MAPPING,
            kv_bytes=GPU_BYTES,
            l1_gib=L1,
            batch_tokens=BUDGET,
            warm_documents=WARM,
            runner=RUNNER,
            active=list(LIMITS),
            timeout_s=TIMEOUT,
            rate=rate,
            slo=original["context"]["slo"],
            long_ns=LIMIT_NS,
            files={n: digest(cfg / n) for n in sorted(files)},
            selection="Diagnostic on the two highest scheduled output demand windows in the original A pilot. C8 vs C16 in both, T16 vs T8 only in test3. No pooling with independent windows.",
            question="Count successful queries starting at least one second after publication returned. Split completed L2 loads and all jobs. Count contained scheduler calls at the assigned limit at both endpoints and matching connector checks.",
            limit="Same host monotonic clock. Method bounds are not disk latency. The earlier pilot used a different runner and logging. Compare limits within this study only.",
        ),
    )
