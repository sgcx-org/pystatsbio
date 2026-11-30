"""Parallelism assessment for two 4PL (LL.4) bioassay curves.

Relative potency is only meaningful when the test and reference curves have the
same shape. :func:`parallelism` assesses that two ways, as described in
USP <1032>/<1034>:

* **Difference test** — the extra-sum-of-squares F-test of the parallel model
  (shared hill, bottom, top) against separate curves.
* **Equivalence test** — two-sided ``1 − 2α`` confidence intervals for the
  slope ratio and the asymptote differences from the separate-curves model,
  compared with *user-supplied* equivalence margins. There are no default
  margins: they are an assay-specific decision.

It also reports the relative potency estimated under the parallel model,
``rp = ec50_ref / ec50_test`` (> 1: the test is more potent), with a Wald
confidence interval on the log scale.

Both models are fitted jointly with one pooled residual variance and the
Gauss-Newton covariance, matching R ``nls()`` on the same model.

Validates against: R ``nls()`` + ``anova()`` (base R stats).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

from pystatsbio._solution import ParamsSolution, cpu_result
from pystatsbio._validate import finite_1d, probability
from pystatsbio.doseresponse._fit import fit_drm
from pystatsbio.doseresponse._joint import JointFit, fit_joint

#: Equivalence criteria that can be given margins, and what each compares.
CRITERIA = ("slope_ratio", "bottom_difference", "top_difference")


@dataclass(frozen=True)
class EquivalenceCriterion:
    """One parallelism criterion: estimate, ``1 − 2α`` CI and its verdict."""

    name: str
    estimate: float
    ci_lower: float
    ci_upper: float
    margin_lower: float | None
    margin_upper: float | None
    equivalent: bool | None  # None when no margin was given


@dataclass(frozen=True)
class ParallelismParams:
    """Computed payload of a two-curve parallelism assessment."""

    f_statistic: float
    df_numerator: int
    df_denominator: int
    p_value: float
    rss_full: float
    rss_parallel: float
    criteria: tuple[EquivalenceCriterion, ...]
    equivalence_alpha: float
    parallel: bool | None  # all margined criteria equivalent; None if no margins
    relative_potency: float
    rp_ci_lower: float
    rp_ci_upper: float
    conf_level: float
    parallel_hill: float
    parallel_bottom: float
    parallel_top: float
    parallel_ec50_reference: float
    n_reference: int
    n_test: int


class ParallelismSolution(ParamsSolution[ParallelismParams]):
    """Public result of :func:`parallelism`."""

    @property
    def f_statistic(self) -> float:
        return self._p.f_statistic

    @property
    def df_numerator(self) -> int:
        return self._p.df_numerator

    @property
    def df_denominator(self) -> int:
        return self._p.df_denominator

    @property
    def p_value(self) -> float:
        return self._p.p_value

    @property
    def rss_full(self) -> float:
        return self._p.rss_full

    @property
    def rss_parallel(self) -> float:
        return self._p.rss_parallel

    @property
    def criteria(self) -> tuple[EquivalenceCriterion, ...]:
        return self._p.criteria

    def criterion(self, name: str) -> EquivalenceCriterion:
        """The criterion called ``name`` (one of :data:`CRITERIA`)."""
        for c in self._p.criteria:
            if c.name == name:
                return c
        raise ValidationError(f"criterion must be one of {CRITERIA}, got {name!r}")

    @property
    def equivalence_alpha(self) -> float:
        return self._p.equivalence_alpha

    @property
    def parallel(self) -> bool | None:
        return self._p.parallel

    @property
    def relative_potency(self) -> float:
        return self._p.relative_potency

    @property
    def rp_ci_lower(self) -> float:
        return self._p.rp_ci_lower

    @property
    def rp_ci_upper(self) -> float:
        return self._p.rp_ci_upper

    @property
    def conf_level(self) -> float:
        return self._p.conf_level

    @property
    def parallel_hill(self) -> float:
        return self._p.parallel_hill

    @property
    def parallel_bottom(self) -> float:
        return self._p.parallel_bottom

    @property
    def parallel_top(self) -> float:
        return self._p.parallel_top

    @property
    def parallel_ec50_reference(self) -> float:
        return self._p.parallel_ec50_reference

    def summary(self) -> str:
        p = self._p
        pct = round(100 * (1 - 2 * p.equivalence_alpha))
        lines = [
            "Parallelism of two LL.4 curves (test vs reference)", "",
            f"  F-test (parallel vs separate): F({p.df_numerator}, {p.df_denominator})"
            f" = {p.f_statistic:.4g}, p = {p.p_value:.4g}", "",
            f"  Equivalence ({pct}% CIs):",
        ]
        for c in p.criteria:
            verdict = ("no margin" if c.equivalent is None
                       else "equivalent" if c.equivalent else "NOT equivalent")
            lines.append(f"    {c.name:<18s} {c.estimate:9.4g}  "
                         f"[{c.ci_lower:.4g}, {c.ci_upper:.4g}]  {verdict}")
        lines += ["", f"  Relative potency (parallel model) = {p.relative_potency:.4g}"
                  f"  {round(100 * p.conf_level)}% CI [{p.rp_ci_lower:.4g}, {p.rp_ci_upper:.4g}]"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        p = self._p
        return (f"ParallelismSolution(p_value={p.p_value:.4g}, parallel={p.parallel}, "
                f"relative_potency={p.relative_potency:.4g})")


def _check_margins(margins) -> dict[str, tuple[float, float]]:
    if margins is None:
        return {}
    if not isinstance(margins, dict):
        raise ValidationError("equivalence_margins must be a dict of criterion -> (lower, upper)")
    out = {}
    for name, bounds in margins.items():
        if name not in CRITERIA:
            raise ValidationError(f"unknown equivalence criterion {name!r}; use {CRITERIA}")
        try:
            lo, hi = (float(b) for b in bounds)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"margin for {name!r} must be (lower, upper)") from exc
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValidationError(f"margin for {name!r} must be finite with lower < upper")
        if name == "slope_ratio" and lo <= 0:
            raise ValidationError("slope_ratio margins must be positive")
        out[name] = (lo, hi)
    return out


def _criteria(full: JointFit, alpha: float, margins) -> tuple[EquivalenceCriterion, ...]:
    th, cov = full.theta, full.cov
    q = t_dist.ppf(1 - alpha, full.df_resid)
    b_r, b_t = th[0], th[4]
    ratio_grad = np.zeros(8)
    ratio_grad[0], ratio_grad[4] = -b_t / b_r**2, 1.0 / b_r
    diff = {"bottom_difference": 1, "top_difference": 2}
    rows = []
    for name in CRITERIA:
        if name == "slope_ratio":
            est, grad = b_t / b_r, ratio_grad
        else:
            i = diff[name]
            grad = np.zeros(8)
            grad[i], grad[4 + i] = -1.0, 1.0
            est = th[4 + i] - th[i]
        se = float(np.sqrt(grad @ cov @ grad))
        lo, hi = est - q * se, est + q * se
        m = margins.get(name)
        verdict = None if m is None else bool(m[0] <= lo and hi <= m[1])
        rows.append(EquivalenceCriterion(
            name=name, estimate=float(est), ci_lower=float(lo), ci_upper=float(hi),
            margin_lower=None if m is None else m[0],
            margin_upper=None if m is None else m[1], equivalent=verdict))
    return tuple(rows)


def parallelism(
    reference_dose, reference_response, test_dose, test_response, *,
    equivalence_margins: dict[str, tuple[float, float]] | None = None,
    equivalence_alpha: float = 0.05,
    conf_level: float = 0.95,
) -> ParallelismSolution:
    """Assess parallelism of a test and a reference LL.4 curve.

    Parameters
    ----------
    reference_dose, reference_response : array
        Doses (>= 0) and responses of the reference standard.
    test_dose, test_response : array
        Doses (>= 0) and responses of the test sample.
    equivalence_margins : dict or None
        Equivalence margins ``{criterion: (lower, upper)}`` for any of
        ``'slope_ratio'`` (test hill / reference hill), ``'bottom_difference'``
        and ``'top_difference'`` (test − reference). A criterion is equivalent
        when its whole ``1 − 2α`` CI lies inside the margins. Without margins
        the CIs are still reported and ``parallel`` is ``None``.
    equivalence_alpha : float
        α of the equivalence test (CIs at ``1 − 2α``; default 0.05 → 90%).
    conf_level : float
        Confidence level of the relative potency interval (default 0.95).

    Returns
    -------
    ParallelismSolution
    """
    rd = finite_1d("reference_dose", reference_dose, min_len=5)
    rr = finite_1d("reference_response", reference_response, min_len=5)
    td = finite_1d("test_dose", test_dose, min_len=5)
    tr = finite_1d("test_response", test_response, min_len=5)
    if rd.size != rr.size or td.size != tr.size:
        raise ValidationError("each dose array must match its response array in length")
    if np.any(rd < 0) or np.any(td < 0):
        raise ValidationError("doses must be >= 0")
    alpha = probability("equivalence_alpha", equivalence_alpha)
    if alpha >= 0.5:
        raise ValidationError(f"equivalence_alpha must be < 0.5, got {alpha}")
    conf = probability("conf_level", conf_level)
    margins = _check_margins(equivalence_margins)

    fr, ft = fit_drm(rd, rr, model="LL.4").params, fit_drm(td, tr, model="LL.4").params
    dose, resp = np.concatenate([rd, td]), np.concatenate([rr, tr])
    is_test = np.concatenate([np.zeros(rd.size, bool), np.ones(td.size, bool)])
    start_full = np.array([fr.hill, fr.bottom, fr.top, np.log(fr.ec50),
                           ft.hill, ft.bottom, ft.top, np.log(ft.ec50)])
    full = fit_joint("full", dose, resp, is_test, start_full)
    th = full.theta
    start_par = np.array([(th[0] + th[4]) / 2, (th[1] + th[5]) / 2, (th[2] + th[6]) / 2,
                          th[3], th[3] - th[7]])
    par = fit_joint("parallel", dose, resp, is_test, start_par)

    df_num = par.df_resid - full.df_resid
    f_stat = ((par.rss - full.rss) / df_num) / (full.rss / full.df_resid)
    f_stat = max(f_stat, 0.0)  # the nested fit cannot beat the full one beyond rounding
    p_value = float(f_dist.sf(f_stat, df_num, full.df_resid))

    criteria = _criteria(full, alpha, margins)
    judged = [c.equivalent for c in criteria if c.equivalent is not None]
    verdict = all(judged) if judged else None

    log_rp, se_log_rp = par.theta[4], float(np.sqrt(par.cov[4, 4]))
    q = t_dist.ppf(1 - (1 - conf) / 2, par.df_resid)
    params = ParallelismParams(
        f_statistic=float(f_stat), df_numerator=int(df_num),
        df_denominator=full.df_resid, p_value=p_value,
        rss_full=full.rss, rss_parallel=par.rss, criteria=criteria,
        equivalence_alpha=alpha, parallel=verdict,
        relative_potency=float(np.exp(log_rp)),
        rp_ci_lower=float(np.exp(log_rp - q * se_log_rp)),
        rp_ci_upper=float(np.exp(log_rp + q * se_log_rp)),
        conf_level=conf, parallel_hill=float(par.theta[0]),
        parallel_bottom=float(par.theta[1]), parallel_top=float(par.theta[2]),
        parallel_ec50_reference=float(np.exp(par.theta[3])),
        n_reference=int(rd.size), n_test=int(td.size),
    )
    info = {"model": "LL.4", "method": "joint least squares (Gauss-Newton covariance)",
            "margins": margins}
    return ParallelismSolution(cpu_result(params, info))
