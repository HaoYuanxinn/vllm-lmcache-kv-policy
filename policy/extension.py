"""Layout-transfer experiment. No additional lookup, I/O, request ID or runtime feedback."""

from math import isfinite

from policy.core import Selector
from policy.feedback import ShortCost

EXTENDED_MODES = ("hybrid", "ratio")


def design(x):
    return (1, int(x.memory > 0), x.extra, x.disk)


class Extension:
    """Hybrid preserves F on known buckets. Ratio is the simpler slope-only challenger."""

    def __init__(self, mode, table, *, margin_ms=5, threshold=1, allow_none=False):
        if (
            mode not in EXTENDED_MODES
            or not table
            or table.get("schema") != "transfer-1"
            or allow_none
            or threshold != 1
            or margin_ms != table.get("margin_ms")
        ):
            raise ValueError("Wrong parameters for the frozen transfer study")
        self.base = Selector("cost", table=table["base"], margin_ms=margin_ms)
        self.mode = mode
        self.margin = margin_ms
        self.beta = tuple(table["coefficients"])
        self.residual = table["layout_median_abs_error_ms"]
        if (
            len(self.beta) != 4
            or not all(isfinite(v) for v in (*self.beta, self.residual))
            or self.beta[2] >= 0
            or self.beta[3] <= 0
            or self.residual < 0
        ):
            raise ValueError("Invalid slope or error guard")

    def predict(self, x):
        return sum(a * b for a, b in zip(design(x), self.beta, strict=True))

    def choose(self, x):
        if not x.disk:
            return self.base.choose(x)
        if self.mode == "hybrid":
            original = self.base.choose(x)
            if original[1] != "unknown":
                return original
        if x.searched > 32 or x.full != x.searched or x.memory > 16:
            return "full", "outside"
        if self.mode == "ratio":
            # The calibrated slopes alone imply an exchange rate for I/O vs recomputation.
            decline = self.beta[3] * x.disk > -self.beta[2] * x.extra
            return ("memory" if decline else "full"), "ratio"
        decline = self.predict(x) > self.margin + self.residual
        return ("memory" if decline else "full"), "estimate"


def make(**kwargs):
    if kwargs.get("mode") == "step512":
        from policy.steps import Step512

        kwargs.pop("mode")
        return Step512(**kwargs)
    if kwargs.get("mode") == "exact":
        from policy.exact import Exact

        kwargs.pop("mode")
        return Exact(**kwargs)
    if kwargs.get("mode") == "short_cost":
        kwargs.pop("mode")
        return ShortCost(**kwargs)
    if kwargs.get("mode") in EXTENDED_MODES:
        return Extension(**kwargs)
    return Selector(**kwargs)
