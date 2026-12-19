"""An independent admission experiment on intervening windows of the same sources."""

from benchmark.admission import LIMITS, RUNNER
from benchmark.bailian import BUDGET, GPU_BYTES, L1, MAPPING, TIMEOUT, load
from benchmark.log_placement import ISOLATED, PLACEMENTS
from ops.batch import digest, read
from ops.prepare_bailian import ADMISSION_WINDOWS, COMMIT, SCHEMA, WARM, WINDOWS
from profiling.protocol import manifest
from profiling.public_plan import FINAL_RATES, PILOT, orders

SMOKE = "active-smoke"
CHAT = "active-chat"
API = "active-api"
STAGES = (SMOKE, CHAT, API)
TESTS = tuple(w for w in ADMISSION_WINDOWS if w != "check")
ARMS = {"C": "C8", "T": "T8", "E": "C16", "V": "T16"}
PAIRS = (("C8", "C16"), ("T8", "T16"), ("C8", "T8"), ("C16", "T16"))


def deployments(cfg, stage):
    rates = read(cfg / FINAL_RATES)["traces"]
    if stage == SMOKE:
        for trace, seq in (("A", LIMITS), ("B", LIMITS[::-1])):
            for active in seq:
                yield trace, "check", "C", active, rates[trace]["rate"]
        return
    trace = {CHAT: "A", API: "B"}[stage]
    for w, order in zip(TESTS, orders("CTEV"), strict=True):
        for token in order:
            cell = ARMS[token]
            yield trace, w, cell[0], int(cell[1:]), rates[trace]["rate"]


def validate(cfg, trace):
    spans = []
    for w in (*WINDOWS, *ADMISSION_WINDOWS):
        data = load(cfg, trace, w)
        spans.append((data["first_line"], data["last_line"]))
    spans.sort()
    if any(y[0] <= x[1] for x, y in zip(spans, spans[1:], strict=False)):
        raise ValueError("Overlapping source windows")


def design(cfg, stage):
    if stage not in STAGES:
        raise ValueError("Unknown admission experiment")
    protocol = read(cfg / "confirm-protocol.json")
    if protocol["threshold"] != 5:
        raise ValueError("Do not retune the threshold")
    refs = {
        FINAL_RATES,
        PILOT + ".json",
        "confirm-protocol.json",
        "bailian/NOTICE.txt",
        "bailian/LICENSE.txt",
        "bailian/sources.json",
        "bailian/admission-sources.json",
    }
    if stage != SMOKE:
        refs.add(SMOKE + ".json")
    jobs = []
    checked = set()
    for t, w, arm, active, rate in deployments(cfg, stage):
        if t not in checked:
            validate(cfg, t)
            checked.add(t)
        refs.add(f"bailian/{t}-{w}.json")
        jobs.append(
            dict(
                id=f"{t}-{w}-{arm}{active}",
                samples=ADMISSION_WINDOWS[w][-1],
                argv=[
                    "-m",
                    "benchmark.bailian",
                    "--trace",
                    t,
                    "--window",
                    w,
                    "--arm",
                    arm,
                    "--active",
                    str(active),
                    "--rate",
                    str(rate),
                ],
                retries=0,
                stall_s=1500,
                timeout_s=3600,
            )
        )
    return manifest(
        cfg,
        stage,
        jobs,
        dict(
            experiment="sequence-admission-v2",
            tmpfs_logs=list(PLACEMENTS[ISOLATED]),
            workload=SCHEMA,
            revision=COMMIT,
            mapping=MAPPING,
            warm_documents=WARM,
            batch_tokens=BUDGET,
            runner=RUNNER,
            active=list(LIMITS),
            gpu_bytes=GPU_BYTES,
            l1_gib=L1,
            timeout_s=TIMEOUT,
            files={f: digest(cfg / f) for f in sorted(refs)},
            threshold=5,
            slo=protocol["slo"],
            policy_guard=protocol["guard"],
            admission_guard=dict(
                max_errors=0,
                max_ttft_p95_ratio=0.90,
                max_tpot_p95_ratio=1.10,
                max_read_ratio=1.10,
                min_goodput_ratio=1.05,
            ),
            primary=(
                "Diagnostic motivated by waiting in the public pilot. Compare C16 against C8 "
                "separately for A and B with 16 runner slots in both. Use the admission guard "
                "and require zero preemptions, actual use beyond 8 and strictly positive "
                "candidate-lower minus reference-upper 100 ms guarded goodput in each window. "
                "No default switch. Smoke tests validate measurement only."
            ),
            secondary=(
                "Repeat the admission comparison within T. Separately apply original policy "
                "limits to T vs C within each cap, plus zero preemptions and the same streaming rule. "
                "Report paired gains and losses, all four windows, leave-one-out and 4**4 "
                "whole-window sensitivity. Keep original rates. No pooling across sources."
            ),
            interpretation=(
                "Capture first positive host scheduling assignments with an identical private "
                "observer in all four cells. Time from add_request to first positive step can "
                "include waits for external KV. Do not label it as engine queue time or GPU time."
            ),
        ),
    )
