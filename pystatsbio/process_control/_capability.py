"""Process capability (Cp, Cpk) and performance (Pp, Ppk) indices.

* **Within** sigma (Cp, Cpk): ``MR̄/d2(2)`` for individual values, or
  ``s̄/c4(n)`` for equal-size subgroups — the same estimators the control
  charts use, so the indices describe the process the chart shows.
* **Overall** sigma (Pp, Ppk): the sample standard deviation of all values.

Confidence intervals are given for Pp (exact, chi-square) and Ppk
(Bissell 1990 normal approximation), whose sigma has a known distribution.
Cp/Cpk are reported as point estimates: the within estimators' sampling
distributions are only approximate, and no interval is better than a
misleading one.

Normality is assumed throughout; a Shapiro-Wilk test is reported and a
warning is raised when it rejects at 0.05.

Validates against: base R recomputation of the same formulas
(``qchisq()``, ``qnorm()``, ``pnorm()``, ``shapiro.test()``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.stats import chi2, norm, shapiro

from pystatsbio._solution import ParamsSolution, cpu_result
from pystatsbio._validate import finite_1d, finite_scalar, probability
from pystatsbio.process_control._charts import _subgroup
from pystatsbio.process_control._constants import c4, d2


@dataclass(frozen=True)
class CapabilityParams:
    """Computed payload of a capability analysis."""

    n: int
    mean: float
    sigma_within: float
    sigma_within_source: str
    sigma_overall: float
    lower_spec: float | None
    upper_spec: float | None
    cp: float | None  # needs both limits
    cpk: float
    pp: float | None  # needs both limits
    ppk: float
    pp_ci: tuple[float, float] | None
    ppk_ci: tuple[float, float]
    conf_level: float
    ppm_below: float | None  # expected nonconforming, overall normal model
    ppm_above: float | None
    normality_p_value: float | None  # Shapiro-Wilk; None outside 3..5000 values


class CapabilitySolution(ParamsSolution[CapabilityParams]):
    """Public result of :func:`capability`."""

    @property
    def n(self) -> int:
        return self._p.n

    @property
    def mean(self) -> float:
        return self._p.mean

    @property
    def sigma_within(self) -> float:
        return self._p.sigma_within

    @property
    def sigma_overall(self) -> float:
        return self._p.sigma_overall

    @property
    def cp(self) -> float | None:
        return self._p.cp

    @property
    def cpk(self) -> float:
        return self._p.cpk

    @property
    def pp(self) -> float | None:
        return self._p.pp

    @property
    def ppk(self) -> float:
        return self._p.ppk

    @property
    def pp_ci(self) -> tuple[float, float] | None:
        return self._p.pp_ci

    @property
    def ppk_ci(self) -> tuple[float, float]:
        return self._p.ppk_ci

    @property
    def conf_level(self) -> float:
        return self._p.conf_level

    @property
    def ppm_below(self) -> float | None:
        return self._p.ppm_below

    @property
    def ppm_above(self) -> float | None:
        return self._p.ppm_above

    @property
    def normality_p_value(self) -> float | None:
        return self._p.normality_p_value

    def summary(self) -> str:
        p = self._p
        pct = round(100 * p.conf_level)
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        lines = ["Process capability", "",
                 f"  n = {p.n}, mean = {p.mean:.5g}",
                 f"  sigma within = {p.sigma_within:.5g} ({p.sigma_within_source}), "
                 f"overall = {p.sigma_overall:.5g}", "",
                 f"  Cp  = {fmt(p.cp)}    Cpk = {p.cpk:.3f}",
                 f"  Pp  = {fmt(p.pp)}    Ppk = {p.ppk:.3f}  "
                 f"({pct}% CI {p.ppk_ci[0]:.3f} to {p.ppk_ci[1]:.3f})"]
        if p.pp_ci is not None:
            lines.append(f"  Pp {pct}% CI {p.pp_ci[0]:.3f} to {p.pp_ci[1]:.3f}")
        ppm = [v for v in (p.ppm_below, p.ppm_above) if v is not None]
        lines.append(f"  Expected nonconforming: {sum(ppm):.4g} ppm")
        if p.normality_p_value is not None:
            lines.append(f"  Shapiro-Wilk p = {p.normality_p_value:.4g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"CapabilitySolution(cpk={self._p.cpk:.3f}, ppk={self._p.ppk:.3f})"


def capability(
    values, *,
    lower_spec: float | None = None,
    upper_spec: float | None = None,
    subgroups=None,
    conf_level: float = 0.95,
) -> CapabilitySolution:
    """Capability and performance indices against specification limits.

    Parameters
    ----------
    values : array
        Measurements in time order (time order matters for the within sigma).
    lower_spec, upper_spec : float or None
        Specification limits; at least one is required. Cp and Pp need both.
    subgroups : array or None
        Equal-size subgroup labels; without them the values are individuals.
    conf_level : float
        Confidence level for the Pp/Ppk intervals.

    Returns
    -------
    CapabilitySolution
    """
    x = finite_1d("values", values, min_len=3)
    if lower_spec is None and upper_spec is None:
        raise ValidationError("give lower_spec, upper_spec, or both")
    lo = None if lower_spec is None else finite_scalar("lower_spec", lower_spec)
    hi = None if upper_spec is None else finite_scalar("upper_spec", upper_spec)
    if lo is not None and hi is not None and not lo < hi:
        raise ValidationError("lower_spec must be below upper_spec")
    conf = probability("conf_level", conf_level)

    n, mean, s_all = x.size, float(x.mean()), float(x.std(ddof=1))
    if subgroups is None:
        s_w, source = float(np.abs(np.diff(x)).mean() / d2(2)), "MR-bar/d2"
    else:
        mat, _, k = _subgroup(x, subgroups)
        s_w, source = float(mat.std(axis=1, ddof=1).mean() / c4(k)), "s-bar/c4"
    if not (s_w > 0 and s_all > 0):
        raise ValidationError("the data show no variation; capability is undefined")

    def one_sided(sig):
        sides = [(mean - lo) / (3 * sig)] if lo is not None else []
        sides += [(hi - mean) / (3 * sig)] if hi is not None else []
        return min(sides)

    both = lo is not None and hi is not None
    cp = (hi - lo) / (6 * s_w) if both else None
    pp = (hi - lo) / (6 * s_all) if both else None
    cpk, ppk = one_sided(s_w), one_sided(s_all)
    a, z = 1 - conf, norm.ppf(1 - (1 - conf) / 2)
    pp_ci = (pp * np.sqrt(chi2.ppf(a / 2, n - 1) / (n - 1)),
             pp * np.sqrt(chi2.ppf(1 - a / 2, n - 1) / (n - 1))) if both else None
    half = z * np.sqrt(1 / (9 * n) + ppk**2 / (2 * (n - 1)))

    warnings, sw_p = [], None
    if 3 <= n <= 5000:
        sw_p = float(shapiro(x).pvalue)
        if sw_p < 0.05:
            warnings.append(f"Shapiro-Wilk rejects normality (p = {sw_p:.3g}); normal-based "
                            "indices and ppm estimates may be misleading")
    params = CapabilityParams(
        n=int(n), mean=mean, sigma_within=s_w, sigma_within_source=source,
        sigma_overall=s_all, lower_spec=lo, upper_spec=hi,
        cp=None if cp is None else float(cp), cpk=float(cpk),
        pp=None if pp is None else float(pp), ppk=float(ppk),
        pp_ci=None if pp_ci is None else (float(pp_ci[0]), float(pp_ci[1])),
        ppk_ci=(float(ppk - half), float(ppk + half)), conf_level=conf,
        ppm_below=None if lo is None else float(1e6 * norm.cdf((lo - mean) / s_all)),
        ppm_above=None if hi is None else float(1e6 * norm.sf((hi - mean) / s_all)),
        normality_p_value=sw_p)
    return CapabilitySolution(cpu_result(params, {"method": "normal"}, tuple(warnings)))
