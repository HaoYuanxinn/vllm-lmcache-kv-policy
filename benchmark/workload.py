"""Versioned, state-free arrivals for a self-authored synthetic Chinese QA workload."""

import math
import random
from dataclasses import asdict, dataclass

from benchmark.prompts import CHUNK, QUESTIONS, Corpus, ids_digest
from profiling.evidence import request_id

POOL = 64
DOC_SIZES = (4, 16, 16, 4, 32, 16, 4, 16)  # blocks per document, repeated eight times
PROFILES = ("original", "boundary", "branches")
BOUNDARY = (2, 3, 4, 5, 6, 8, 16, 32)
STEM = CHUNK + 32  # one MP chunk plus two 16-token GPU blocks
HEADER = (
    "<|im_start|>system\n你是一名系统工程师。依据随附记录回答问题，"
    "没有数据时说明缺少哪些信息。<|im_end|>\n<|im_start|>user\n"
)
FOOTER = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass(frozen=True)
class Query:
    index: int
    key: str
    doc: str
    blocks: int
    kind: str
    phase: int
    variant: int
    output: int

    @property
    def rid(self):
        return request_id("qa-v1", self.key)

    @property
    def shared(self):
        return CHUNK * self.blocks


def make_query(seed, i, slot, kind, phase, variant, output, profile="original"):
    sizes = DOC_SIZES if profile == "original" else BOUNDARY
    return Query(
        i,
        f"qa-{seed}-{i}",
        f"doc-{seed}-{slot}",
        sizes[slot % len(sizes)],
        kind,
        phase,
        variant,
        output,
    )


def workload(seed, count, profile="original"):
    if type(count) is not int or count < 2 or profile not in PROFILES:
        raise ValueError("Need a trajectory with both phases")
    rng = random.Random(seed)
    order = list(range(POOL))
    rng.shuffle(order)
    warm = [make_query(seed, -(i + 1), j, "warm", -1, 0, 1, profile) for i, j in enumerate(order)]
    timed = []
    for i in range(count):
        phase = int(i >= count // 2)
        hot = range(8 * phase, 8 * (phase + 1))
        x = rng.random()
        if x < 0.52:
            kind, slot = "hot", rng.choice(hot)
        elif x < 0.91:
            kind, slot = "tail", rng.choice([s for s in range(POOL) if s not in hot])
        else:
            kind, slot = "new", POOL + i
        timed.append(
            make_query(
                seed,
                i,
                slot,
                kind,
                phase,
                rng.randrange(len(QUESTIONS)),
                128 if rng.random() < 0.25 else 32,
                profile,
            )
        )
    return warm, timed


def offsets(seed, count, rate):
    """Exponential interarrival draws conditioned on a fixed last scheduled arrival."""
    if count < 2 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Bad rate or length")
    rng = random.Random(f"arrival-v1-{seed}")
    arrival = [0.0]
    for _ in range(count - 1):
        arrival.append(arrival[-1] + rng.expovariate(1.0))
    duration = (count - 1) / rate
    return [round(t / arrival[-1] * duration * 1_000_000_000) for t in arrival]


@dataclass
class Prepared:
    query: Query
    ids: list[int]
    digest: str
    offset_ns: int | None

    def spec(self):
        return dict(
            **asdict(self.query),
            id=self.query.rid,
            prompt_n=len(self.ids),
            prompt_sha256=self.digest,
            offset_ns=self.offset_ns,
        )


def unique_warm_tokens(warm):
    """Count distinct complete prefixes incrementally, including shared warmup blocks once."""
    import hashlib

    seen = set()
    for p in warm:
        chain = hashlib.sha256()
        for i in range(0, p.query.shared, CHUNK):
            block = p.ids[i : i + CHUNK]
            if len(block) != CHUNK:
                raise ValueError("Incomplete warm prefix")
            chain.update(bytes.fromhex(ids_digest(block)))
            seen.add(chain.digest())
    return len(seen) * CHUNK


def prepare(corpus: Corpus, seed, count, rate=None, *, profile="original"):
    """Tokenize before any timed request. All variants share the document prefix exactly."""
    warm, timed = workload(seed, count, profile)
    header = corpus.encode(HEADER)
    arrivals = offsets(seed, count, rate) if rate is not None else [None] * count
    if not 1 < len(header) < CHUNK:
        raise ValueError("Unexpected chat format")
    docs, hashes, roots = {}, set(), {}

    def encode(q):
        if q.doc not in docs:
            if profile == "original":
                prefix = header + corpus.document(q.doc, q.shared - len(header))
                identifier = ids_digest(prefix[:CHUNK])
            else:
                # Eight siblings share a synthetic history. Boundary is the matched
                # control with a distinct history per document and identical tails.
                slot = int(q.doc.rsplit("-", 1)[1])
                family = slot // 8 if profile == "branches" else slot
                root = f"{profile}-{seed}-root-{family}"
                stem = header + corpus.document(root, STEM - len(header))
                if roots.setdefault(ids_digest(stem[:CHUNK]), family) != family:
                    raise ValueError("Unexpected cross-family hit")
                prefix = stem + corpus.document(q.doc, q.shared - STEM)
                identifier = ids_digest(prefix[: 2 * CHUNK])
            if len(prefix) != q.shared or identifier in hashes:
                raise ValueError("Unexpected shared document block or prefix length")
            docs[q.doc] = prefix
            hashes.add(identifier)
        question = f"\n工单 {10000000 + q.index}，" + QUESTIONS[q.variant][2:] + FOOTER
        suffix = corpus.encode(question)
        ids = docs[q.doc] + suffix
        if not 0 < len(suffix) < CHUNK or len(ids) + q.output > 9216:
            raise ValueError("Question does not fit expected length")
        return Prepared(q, ids, ids_digest(ids), arrivals[q.index] if q.index >= 0 else None)

    prepared = [encode(q) for q in warm + timed]
    if len({p.digest for p in prepared}) != len(prepared):
        raise ValueError("Repeated prompt instead of document-only reuse")
    return prepared[:POOL], prepared[POOL:]
