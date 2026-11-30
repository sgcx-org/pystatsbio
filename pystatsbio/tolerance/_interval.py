"""Statistical tolerance intervals: a range that covers at least a proportion
``coverage`` of the population with confidence ``conf_level``.

``method='normal'`` assumes a normal population and uses **exact** k-factors:

* one-sided — ``k = t'_{conf}(n − 1, z_coverage·√n) / √n`` (non-central t);
* two-sided — the Odeh/Owen integral: ``k`` solves
  ``√(2n/π) ∫₀^∞ P(χ²_{n−1} > (n−1)·r(x)²/k²)·exp(−n x²/2) dx = conf``
  (256-node Gauss-Legendre quadrature),
  where ``Φ(x + r) − Φ(x − r) = coverage``.

``method='nonparametric'`` uses order statistics (no distributional
assumption): the widest symmetric pair of ranks whose coverage
(Beta-distributed) reaches ``conf_level``. Small samples cannot support a
high coverage/confidence pair; that raises rather than returning a weaker one.

Validates against: base R ``qt(ncp=)``, ``integrate()``, ``pbeta()``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.optimize import brentq
from scipy.stats import beta, chi2, nct, norm

from pystatsbio._solution import ParamsSolution, cpu_result
from pystatsbio._validate import choice, finite_1d, probability

SIDES = ("two-sided", "lower", "upper")
METHODS = ("normal", "nonparametric")


@dataclass(frozen=True)
class ToleranceParams:
    """Computed payload of a tolerance interval."""

    lower: float | None  # None for an upper-only interval
    upper: float | None  # None for a lower-only interval
    coverage: float
    conf_level: float
    sides: str
    method: str
    n: int
    mean: float
    std: float
    k_factor: float | None  # normal method only
    ranks: tuple[int | None, int | None] | None  # nonparametric: 1-based order statistics
    achieved_confidence: float | None  # nonparametric: actual confidence (>= conf_level)


class ToleranceSolution(ParamsSolution[ToleranceParams]):
    """Public result of :func:`tolerance_interval`."""

    @property
    def lower(self) -> float | None:
        return self._p.lower

    @property
    def upper(self) -> float | None:
        return self._p.upper

    @property
    def coverage(self) -> float:
        return self._p.coverage

    @property
    def conf_level(self) -> float:
        return self._p.conf_level

    @property
    def sides(self) -> str:
        return self._p.sides

    @property
    def method(self) -> str:
        return self._p.method

    @property
    def n(self) -> int:
        return self._p.n

    @property
    def mean(self) -> float:
        return self._p.mean

    @property
    def std(self) -> float:
        return self._p.std

    @property
    def k_factor(self) -> float | None:
        return self._p.k_factor

    @property
    def ranks(self) -> tuple[int | None, int | None] | None:
        return self._p.ranks

    @property
    def achieved_confidence(self) -> float | None:
        return self._p.achieved_confidence

    def summary(self) -> str:
        p = self._p
        lo = "-inf" if p.lower is None else f"{p.lower:.5g}"
        hi = "inf" if p.upper is None else f"{p.upper:.5g}"
        lines = [f"{p.sides.capitalize()} {p.method} tolerance interval", "",
                 f"  {100 * p.coverage:g}% coverage with {100 * p.conf_level:g}% confidence"
                 f" (n = {p.n})", f"  Interval: [{lo}, {hi}]"]
        if p.k_factor is not None:
            lines.append(f"  mean {p.mean:.5g}, sd {p.std:.5g}, k = {p.k_factor:.5g}")
        if p.ranks is not None:
            lines.append(f"  order statistics {p.ranks}; achieved confidence "
                         f"{p.achieved_confidence:.4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"ToleranceSolution(lower={self._p.lower}, upper={self._p.upper}, "
                f"method={self._p.method!r})")


def k_one_sided(n: int, coverage: float, conf_level: float) -> float:
    """Exact one-sided normal tolerance factor."""
    return float(nct.ppf(conf_level, n - 1, norm.ppf(coverage) * np.sqrt(n)) / np.sqrt(n))


#: Gauss-Legendre nodes for the Odeh/Owen integral (integrand is smooth and
#: negligible beyond x = 10/sqrt(n), where exp(-n x^2 / 2) = exp(-50)).
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(256)


def k_two_sided(n: int, coverage: float, conf_level: float) -> float:
    """Exact two-sided normal tolerance factor (Odeh/Owen)."""
    df, upper = n - 1, 10.0 / np.sqrt(n)
    x = 0.5 * upper * (_GL_NODES + 1.0)
    w = 0.5 * upper * _GL_WEIGHTS * np.exp(-n * x**2 / 2) * np.sqrt(2 * n / np.pi)
    # r(x) depends only on coverage, so it is solved once per node, not per k:
    # vectorised bisection of Phi(x + r) - Phi(x - r) = coverage on [0, 50].
    lo, hi_r = np.zeros_like(x), np.full_like(x, 50.0)
    for _ in range(64):
        mid = 0.5 * (lo + hi_r)
        above = norm.cdf(x + mid) - norm.cdf(x - mid) > coverage
        hi_r, lo = np.where(above, mid, hi_r), np.where(above, lo, mid)
    r2 = (0.5 * (lo + hi_r)) ** 2

    def confidence(k: float) -> float:
        return float(np.sum(w * chi2.sf(df * r2 / k**2, df)))

    z = norm.ppf((1 + coverage) / 2)
    hi = 2 * k_one_sided(n, (1 + coverage) / 2, conf_level) + z
    return float(brentq(lambda k: confidence(k) - conf_level, z * 0.999, hi, xtol=1e-12))


def _nonparametric(x, coverage, conf_level, sides):
    n, xs = x.size, np.sort(x)
    if sides == "two-sided":
        # [X(r), X(n-r+1)] covers Beta(n - 2r + 1, 2r) of the population
        best = None
        for r in range(1, n // 2 + 1):
            conf = float(beta.sf(coverage, n - 2 * r + 1, 2 * r))
            if conf < conf_level:
                break
            best = (r, conf)
        if best is None:
            raise ValidationError(_too_few(n, coverage, conf_level, sides))
        r, conf = best
        return xs[r - 1], xs[n - r], (r, n - r + 1), conf
    best = None
    for r in range(1, n + 1):  # [X(r), inf) covers Beta(n - r + 1, r)
        conf = float(beta.sf(coverage, n - r + 1, r))
        if conf < conf_level:
            break
        best = (r, conf)
    if best is None:
        raise ValidationError(_too_few(n, coverage, conf_level, sides))
    r, conf = best
    if sides == "lower":
        return xs[r - 1], None, (r, None), conf
    return None, xs[n - r], (None, n - r + 1), conf


def _too_few(n, coverage, conf_level, sides):
    need = 1
    while True:
        need += 1
        c = (beta.sf(coverage, need - 1, 2) if sides == "two-sided"
             else beta.sf(coverage, need, 1))
        if c >= conf_level:
            break
    return (f"n = {n} is too small for a {sides} nonparametric interval with "
            f"{coverage:g} coverage at {conf_level:g} confidence; at least {need} needed")


def tolerance_interval(
    x, *,
    coverage: float,
    conf_level: float = 0.95,
    sides: str = "two-sided",
    method: str = "normal",
) -> ToleranceSolution:
    """Tolerance interval covering ``coverage`` of the population.

    Parameters
    ----------
    x : array
        Sample (at least 2 values).
    coverage : float
        Population proportion to cover, e.g. 0.99. Required: it is a
        specification decision, so there is no default.
    conf_level : float
        Confidence that the coverage is achieved (default 0.95).
    sides : {'two-sided', 'lower', 'upper'}
        ``'lower'`` gives ``[L, inf)``, ``'upper'`` gives ``(-inf, U]``.
    method : {'normal', 'nonparametric'}

    Returns
    -------
    ToleranceSolution
    """
    x = finite_1d("x", x, min_len=2)
    cov_p = probability("coverage", coverage)
    conf = probability("conf_level", conf_level)
    sides = choice("sides", sides, SIDES)
    method = choice("method", method, METHODS)
    n, mean, sd = int(x.size), float(x.mean()), float(x.std(ddof=1))

    k = ranks = achieved = None
    if method == "normal":
        if not sd > 0:
            raise ValidationError("x has zero variance; a normal tolerance interval is undefined")
        k = k_two_sided(n, cov_p, conf) if sides == "two-sided" else k_one_sided(n, cov_p, conf)
        lower = mean - k * sd if sides in ("two-sided", "lower") else None
        upper = mean + k * sd if sides in ("two-sided", "upper") else None
    else:
        lower, upper, ranks, achieved = _nonparametric(x, cov_p, conf, sides)
        lower = None if lower is None else float(lower)
        upper = None if upper is None else float(upper)

    params = ToleranceParams(
        lower=None if lower is None else float(lower),
        upper=None if upper is None else float(upper),
        coverage=cov_p, conf_level=conf, sides=sides, method=method, n=n,
        mean=mean, std=sd, k_factor=k, ranks=ranks, achieved_confidence=achieved)
    return ToleranceSolution(cpu_result(params, {"method": method, "sides": sides}))
