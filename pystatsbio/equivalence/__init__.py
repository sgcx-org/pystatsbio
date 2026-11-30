"""
Equivalence testing: two one-sided tests (TOST) for means.

Used for comparability (pre/post process change, biosimilar attributes) and
any claim that two means differ by less than a stated margin. Sample size for
these designs lives in :mod:`pystatsbio.power`.

Validates against: R ``t.test()``.
"""

from pystatsbio.equivalence._tost import TOSTParams, TOSTSolution, tost

__all__ = ["TOSTParams", "TOSTSolution", "tost"]
