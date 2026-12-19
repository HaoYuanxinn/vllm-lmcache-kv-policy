"""A preregistered scheduling hypothesis, evaluated independently of measured TTFT.

Let b be a whole number of MP blocks per full scheduler budget and u the known
whole suffix beyond the reusable prefix. With a positive residual smaller than
one block and no competing sequence, floor(u/b)+1 steps are sufficient. The
planner cannot see the residual, other streams or the actual future schedule.
"""

from benchmark.prompts import CHUNK


def predicted_extra_steps(x, budget):
    if type(budget) is not int or budget < CHUNK or budget % CHUNK:
        raise ValueError("Expected a positive whole-block scheduling budget")
    slots = budget // CHUNK
    after = x.searched - x.full
    return (after + x.extra) // slots - after // slots


def vote(x, budget):
    if not x.full:
        return "full", "miss"
    if not x.disk:
        return "full", "no_disk"
    if x.extra > 4 or x.disk < x.extra:
        return "full", "guard"
    if predicted_extra_steps(x, budget):
        return "full", "spill"
    return "memory", "same_steps"


class Step512:
    def __init__(self, *, threshold=1, table=None, allow_none=False, margin_ms=0.5):
        if threshold != 1 or table is not None or allow_none or margin_ms != 0.5:
            raise ValueError("No fitted parameters in the 512-token rule")

    def choose(self, x):
        return vote(x, 512)
