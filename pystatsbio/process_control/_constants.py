"""Control-chart constants d2, d3 and c4 for subgroup size n.

* ``c4(n)`` — exact: ``E[s] = c4·σ``; ``c4 = √(2/(n−1))·Γ(n/2)/Γ((n−1)/2)``.
* ``d2(n)`` — exact: ``E[R] = d2·σ``; ``d2 = ∫ 1 − Φ(x)ⁿ − (1 − Φ(x))ⁿ dx``.
* ``d3(n)`` — ``SD[R] = d3·σ``; tabulated (ASTM STP-15D / Montgomery,
  Appendix VI) for n = 2..25, the standard published values.
"""

from __future__ import annotations

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import norm

MAX_SUBGROUP = 25

_D3 = {2: 0.853, 3: 0.888, 4: 0.880, 5: 0.864, 6: 0.848, 7: 0.833, 8: 0.820,
       9: 0.808, 10: 0.797, 11: 0.787, 12: 0.778, 13: 0.770, 14: 0.763, 15: 0.756,
       16: 0.750, 17: 0.744, 18: 0.739, 19: 0.734, 20: 0.729, 21: 0.724, 22: 0.720,
       23: 0.716, 24: 0.712, 25: 0.708}


def _check(n: int) -> int:
    if int(n) != n or not 2 <= n <= MAX_SUBGROUP:
        raise ValidationError(f"subgroup size must be an integer in 2..{MAX_SUBGROUP}, got {n}")
    return int(n)


def c4(n: int) -> float:
    """Unbiasing constant for the sample standard deviation."""
    n = _check(n)
    return float(np.sqrt(2.0 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2)))


def d2(n: int) -> float:
    """Mean of the relative range of n standard normals."""
    n = _check(n)
    val, _ = quad(lambda x: 1 - norm.cdf(x) ** n - norm.sf(x) ** n, -np.inf, np.inf,
                  epsabs=1e-12, epsrel=1e-12)
    return float(val)


def d3(n: int) -> float:
    """Standard deviation of the relative range of n standard normals (table)."""
    return _D3[_check(n)]
