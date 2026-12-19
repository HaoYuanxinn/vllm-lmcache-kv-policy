"""An optional MP-side guard. No request content, forecast, or HTTP in plan_load."""

import http.client
import re
from dataclasses import asdict, dataclass
from threading import Event, Thread
from time import monotonic_ns

from policy.core import Selector

MODES = {"WC": "observe_full", "WF": "observe_cost", "WS": "observe_short", "WQ": "observe_load"}
POLL_MS = 100
MAX_AGE_MS = 300
ENTER = 2
EXIT = 4
SHORT = 4


@dataclass(frozen=True)
class Snapshot:
    sequence: int
    start_ns: int
    end_ns: int
    running: int | None
    waiting: int | None
    calm: bool

    def fresh(self, now_ns):
        return (
            self.running is not None
            and self.waiting is not None
            and self.end_ns <= now_ns <= self.start_ns + MAX_AGE_MS * 1_000_000
        )


def advance(previous, start_ns, end_ns, running, waiting):
    """Low load requires zero waiting. The middle band keeps the previous *fresh* state."""
    if start_ns < 0 or end_ns < start_ns or (previous and start_ns < previous.end_ns):
        raise ValueError("Invalid observation time")
    if (running is None) != (waiting is None) or any(
        n is not None and (type(n) is not int or n < 0) for n in (running, waiting)
    ):
        raise ValueError("Invalid scheduler counts")
    calm = False
    if waiting == 0 and end_ns - start_ns <= MAX_AGE_MS * 1_000_000:
        if running <= ENTER:
            calm = True
        elif running < EXIT and previous is not None and previous.fresh(end_ns):
            calm = previous.calm
    return Snapshot(
        1 if previous is None else previous.sequence + 1, start_ns, end_ns, running, waiting, calm
    )


_SAMPLE = re.compile(
    r"vllm:num_requests_(?:running|waiting)"
    r"(?:\{(?P<labels>.*)\})?\s+(?P<value>\S+)(?:\s+(?P<stamp>-?\d+))?"
)
_LABEL = re.compile(r'\s*([A-Za-z_]\w*)\s*=\s*"((?:[^"\\]|\\["\\n])*)"\s*(?:,|$)')


def _series(labels):
    """Compare all labels including engine/model, independent of order."""
    fields = {}
    pos = 0
    while pos < len(labels):
        match = _LABEL.match(labels, pos)
        if not match or match[1] in fields:
            raise ValueError("Invalid or duplicate scheduler label")
        fields[match[1]] = match[2]
        pos = match.end()
    return fields


def parse_gauges(text):
    """Accept one coherent series pair, optionally with matching millisecond timestamps."""
    metrics = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    result = {}
    source = None
    for row in text.splitlines():
        row = row.strip()
        if not row.startswith(metrics):
            continue
        name = row.split("{", 1)[0].split()[0]
        if name not in metrics:
            continue
        match = _SAMPLE.fullmatch(row)
        if not match:
            raise ValueError("Invalid scheduler sample")
        identity = (_series((match["labels"] or "").strip()), match["stamp"])
        if source is not None and identity != source:
            raise ValueError("Inconsistent scheduler labels or timestamp")
        source = identity
        n = float(match["value"])
        if name in result or not n.is_integer() or n < 0:
            raise ValueError("Ambiguous or invalid scheduler metric")
        result[name] = int(n)
    if len(result) != 2:
        raise ValueError("Missing scheduler metric")
    return tuple(result[k] for k in metrics)


class Observer:
    """A bounded HTTP poller on loopback, with immutable snapshots and stale fallback."""

    def __init__(self, port, emit):
        self.port = port
        self.emit = emit
        self.latest = None
        self.stop = Event()
        self.thread = Thread(target=self.poll, name="kvlab-scheduler", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=1)

    def poll(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=POLL_MS / 1000)
        try:
            while not self.stop.is_set():
                start = monotonic_ns()
                try:
                    conn.request("GET", "/metrics", headers={"Accept-Encoding": "identity"})
                    response = conn.getresponse()
                    body = response.read(4 * 2**20 + 1)
                    if response.status != 200 or len(body) > 4 * 2**20:
                        raise ValueError("Unavailable scheduler metrics")
                    running, waiting = parse_gauges(body.decode("utf-8"))
                except (OSError, http.client.HTTPException, ValueError):
                    conn.close()
                    running = waiting = None
                snap = advance(self.latest, start, monotonic_ns(), running, waiting)
                self.emit("scheduler", **asdict(snap))
                # Publishing a single immutable reference keeps the planner free of locks or I/O.
                self.latest = snap
                remaining = POLL_MS / 1000 - (monotonic_ns() - start) / 1e9
                self.stop.wait(max(0.01, remaining))
        finally:
            conn.close()


def decide(arm, original, x, sample, checked_ns):
    """Keep F's constraints. Only further restrict when it may replace an L2 read."""
    if arm not in MODES:
        raise ValueError("Unknown monitored arm")
    action, reason = original
    if arm == "WC":
        return "full", ("baseline" if x.full else "miss")
    if arm == "WF" or action != "memory":
        return action, reason
    if arm == "WS":
        return ("memory", "short") if x.extra <= SHORT else ("full", "long")
    if sample is None or not sample.fresh(checked_ns):
        return "full", "stale"
    return ("memory", "calm") if sample.calm else ("full", "busy")


class ShortCost:
    """Use WS's bounded recomputation rule without any scheduler thread or network access."""

    def __init__(self, *, table, margin_ms, threshold=1, allow_none=False):
        if allow_none or threshold != 1:
            raise ValueError("The length cap only applies to the calibrated pair")
        self.selector = Selector("cost", table=table, margin_ms=margin_ms)

    def choose(self, x):
        return decide("WS", self.selector.choose(x), x, None, 0)


class Monitored:
    def __init__(self, observer, *, mode, table, margin_ms, threshold=1, allow_none=False):
        if allow_none or threshold != 1:
            raise ValueError("Only the two original candidates are supported")
        self.arm = {v: k for k, v in MODES.items()}[mode]
        self.selector = Selector("cost", table=table, margin_ms=margin_ms)
        self.observer = observer

    def vote(self, x):
        original = self.selector.choose(x)
        snap = self.observer.latest
        checked_ns = monotonic_ns()
        selected = decide(self.arm, original, x, snap, checked_ns)
        metadata = dict(observation=snap.sequence if snap else 0, checked_ns=checked_ns)
        return selected, metadata
