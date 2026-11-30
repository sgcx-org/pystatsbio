"""Two one-sided tests (TOST) for equivalence of means.

Equivalence is concluded at level α when both one-sided nulls are rejected:
``H01: Δ <= lower_margin`` and ``H02: Δ >= upper_margin`` — equivalently, when
the ``1 − 2α`` confidence interval for Δ lies inside the margins.

Designs: one-sample (Δ = mean(x) − ``reference_value``), paired
(Δ = mean(x − y)) and two-sample (Δ = mean(x) − mean(y), Welch by default
or pooled variance). On ``scale='ratio'`` the data and margins are
log-transformed, so Δ is a ratio of geometric means (margins such as
``(0.8, 1.25)``), and the estimate and interval are reported back on the ratio
scale.

Margins are required: they are a scientific decision, so there are no defaults.

Validates against: R ``t.test()`` (two one-sided calls with shifted ``mu``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.stats import t as t_dist

from pystatsbio._solution import ParamsSolution, cpu_result
from pystatsbio._validate import choice, finite_1d, finite_scalar, probability

DESIGNS = ("one-sample", "paired", "two-sample")
SCALES = ("difference", "ratio")


@dataclass(frozen=True)
class TOSTParams:
    """Computed payload of a TOST equivalence test."""

    design: str
    scale: str
    estimate: float  # difference, or ratio of geometric means on scale='ratio'
    ci_lower: float  # 1 - 2*alpha interval, on the same scale as estimate
    ci_upper: float
    lower_margin: float
    upper_margin: float
    t_lower: float  # statistic for H01: delta <= lower_margin
    t_upper: float  # statistic for H02: delta >= upper_margin
    p_lower: float
    p_upper: float
    p_value: float  # max(p_lower, p_upper)
    df: float
    std_error: float  # on the analysis (difference / log) scale
    alpha: float
    equivalent: bool
    equal_var: bool | None  # two-sample only


class TOSTSolution(ParamsSolution[TOSTParams]):
    """Public result of :func:`tost`."""

    @property
    def design(self) -> str:
        return self._p.design

    @property
    def scale(self) -> str:
        return self._p.scale

    @property
    def estimate(self) -> float:
        return self._p.estimate

    @property
    def ci_lower(self) -> float:
        return self._p.ci_lower

    @property
    def ci_upper(self) -> float:
        return self._p.ci_upper

    @property
    def lower_margin(self) -> float:
        return self._p.lower_margin

    @property
    def upper_margin(self) -> float:
        return self._p.upper_margin

    @property
    def t_lower(self) -> float:
        return self._p.t_lower

    @property
    def t_upper(self) -> float:
        return self._p.t_upper

    @property
    def p_lower(self) -> float:
        return self._p.p_lower

    @property
    def p_upper(self) -> float:
        return self._p.p_upper

    @property
    def p_value(self) -> float:
        return self._p.p_value

    @property
    def df(self) -> float:
        return self._p.df

    @property
    def std_error(self) -> float:
        return self._p.std_error

    @property
    def alpha(self) -> float:
        return self._p.alpha

    @property
    def equivalent(self) -> bool:
        return self._p.equivalent

    def summary(self) -> str:
        p = self._p
        what = "ratio of geometric means" if p.scale == "ratio" else "difference in means"
        pct = round(100 * (1 - 2 * p.alpha))
        return "\n".join([
            f"TOST equivalence ({p.design}, {what})", "",
            f"  Estimate = {p.estimate:.4g}, {pct}% CI [{p.ci_lower:.4g}, {p.ci_upper:.4g}]",
            f"  Margins  = [{p.lower_margin:.4g}, {p.upper_margin:.4g}]",
            f"  Lower test: t = {p.t_lower:.4g}, p = {p.p_lower:.4g}",
            f"  Upper test: t = {p.t_upper:.4g}, p = {p.p_upper:.4g}  (df = {p.df:.4g})",
            "",
            f"  {'EQUIVALENT' if p.equivalent else 'Equivalence NOT shown'} at alpha = {p.alpha:g}"
            f" (TOST p = {p.p_value:.4g})",
        ])

    def __repr__(self) -> str:
        return (f"TOSTSolution(estimate={self._p.estimate:.4g}, "
                f"p_value={self._p.p_value:.4g}, equivalent={self._p.equivalent})")


def _difference_stats(x, y, design, reference_value, equal_var):
    """(Δ̂, SE, df) on the analysis scale."""
    if design == "one-sample":
        return x.mean() - reference_value, x.std(ddof=1) / np.sqrt(x.size), float(x.size - 1)
    if design == "paired":
        d = x - y
        return d.mean(), d.std(ddof=1) / np.sqrt(d.size), float(d.size - 1)
    vx, vy, nx, ny = x.var(ddof=1), y.var(ddof=1), x.size, y.size
    if equal_var:
        sp2 = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
        return x.mean() - y.mean(), np.sqrt(sp2 * (1 / nx + 1 / ny)), float(nx + ny - 2)
    se2 = vx / nx + vy / ny
    df = se2**2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    return x.mean() - y.mean(), np.sqrt(se2), float(df)


def tost(
    x, y=None, *,
    lower_margin: float,
    upper_margin: float,
    design: str | None = None,
    reference_value: float = 0.0,
    scale: str = "difference",
    equal_var: bool = False,
    alpha: float = 0.05,
) -> TOSTSolution:
    """Two one-sided tests for equivalence of means.

    Parameters
    ----------
    x : array
        Sample (test group).
    y : array or None
        Second sample (reference group) for ``'two-sample'``, or the paired
        partner of ``x`` for ``'paired'``; omit for ``'one-sample'``.
    lower_margin, upper_margin : float
        Equivalence margins for Δ (on ``scale='ratio'``: ratio margins, > 0).
    design : {'one-sample', 'paired', 'two-sample'} or None
        Defaults to ``'one-sample'`` without ``y`` and ``'two-sample'`` with it.
    reference_value : float
        One-sample target (on ``scale='ratio'``: a positive target value).
    scale : {'difference', 'ratio'}
        ``'ratio'`` works on log-transformed data (all values must be > 0).
    equal_var : bool
        Two-sample only: pooled variance instead of Welch.
    alpha : float
        Level of each one-sided test (default 0.05 → 90% CI).

    Returns
    -------
    TOSTSolution
    """
    scale = choice("scale", scale, SCALES)
    design = design if design is not None else ("one-sample" if y is None else "two-sample")
    design = choice("design", design, DESIGNS)
    a = probability("alpha", alpha)
    if a >= 0.5:
        raise ValidationError(f"alpha must be < 0.5, got {a}")
    lo = finite_scalar("lower_margin", lower_margin)
    hi = finite_scalar("upper_margin", upper_margin)
    if not lo < hi:
        raise ValidationError("lower_margin must be below upper_margin")
    ref = finite_scalar("reference_value", reference_value)

    x = finite_1d("x", x, min_len=2)
    if design == "one-sample":
        if y is not None:
            raise ValidationError("a one-sample design takes no y")
    else:
        if y is None:
            raise ValidationError(f"a {design} design needs y")
        y = finite_1d("y", y, min_len=2)
        if design == "paired" and y.size != x.size:
            raise ValidationError("paired x and y must have the same length")

    if scale == "ratio":
        if lo <= 0 or (design == "one-sample" and ref <= 0):
            raise ValidationError("ratio margins and reference_value must be > 0")
        if np.any(x <= 0) or (y is not None and np.any(y <= 0)):
            raise ValidationError("scale='ratio' needs all values > 0")
        x, y = np.log(x), None if y is None else np.log(y)
        lo, hi, ref = np.log(lo), np.log(hi), np.log(ref) if design == "one-sample" else ref

    est, se, df = _difference_stats(x, y, design, ref, equal_var)
    if not se > 0:
        raise ValidationError("the data have zero variance; the t statistics are undefined")
    t_lo, t_hi = (est - lo) / se, (est - hi) / se
    p_lo, p_hi = float(t_dist.sf(t_lo, df)), float(t_dist.cdf(t_hi, df))
    q = t_dist.ppf(1 - a, df)
    ci = (est - q * se, est + q * se)
    back = np.exp if scale == "ratio" else (lambda v: v)
    params = TOSTParams(
        design=design, scale=scale, estimate=float(back(est)),
        ci_lower=float(back(ci[0])), ci_upper=float(back(ci[1])),
        lower_margin=float(lower_margin), upper_margin=float(upper_margin),
        t_lower=float(t_lo), t_upper=float(t_hi), p_lower=p_lo, p_upper=p_hi,
        p_value=max(p_lo, p_hi), df=df, std_error=float(se), alpha=a,
        equivalent=bool(max(p_lo, p_hi) < a),
        equal_var=bool(equal_var) if design == "two-sample" else None,
    )
    return TOSTSolution(cpu_result(params, {"method": "TOST", "design": design}))
