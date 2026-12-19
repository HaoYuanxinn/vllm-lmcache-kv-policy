"""Fresh layout grid for a separate generalization check. Do not modify V2's training grid."""

from fractions import Fraction

SIZES = ((6, 0), (12, 0), (20, 4), (28, 12))
RATIOS = (Fraction(1, 6), Fraction(1, 2), Fraction(2, 3), Fraction(5, 6), Fraction(1, 1))
PILOT = ((4, 3, 1), (16, 13, 3))


def grid():
    import math

    return [(n, m, math.ceil((n - m) * r)) for n, m in SIZES for r in RATIOS] + list(PILOT)
