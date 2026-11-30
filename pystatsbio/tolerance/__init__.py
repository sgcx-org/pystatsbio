"""
Statistical tolerance intervals (normal-theory exact k-factors and
distribution-free order-statistic intervals).

Validates against: base R ``qt(ncp=)``, ``integrate()``, ``pbeta()``.
"""

from pystatsbio.tolerance._interval import (
    ToleranceParams,
    ToleranceSolution,
    k_one_sided,
    k_two_sided,
    tolerance_interval,
)

__all__ = [
    "ToleranceParams",
    "ToleranceSolution",
    "k_one_sided",
    "k_two_sided",
    "tolerance_interval",
]
