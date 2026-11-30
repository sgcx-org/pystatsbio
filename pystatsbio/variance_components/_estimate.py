"""Nested variance components for assay precision (repeatability and
intermediate precision, ICH Q2).

The model is fully nested random effects, outermost factor first — for
example ``{'day': ..., 'run': ...}`` means runs within days and replicates
within runs:

    y = μ + a_day + b_run(day) + e,   a ~ N(0, σ²_day), b ~ N(0, σ²_run), e ~ N(0, σ²).

* ``method='reml'`` (default) fits the model by REML with
  :func:`pystatistics.mixed.lmm` (used as a library; balanced or not). Point
  estimates only.
* ``method='anova'`` uses the expected-mean-squares (method-of-moments)
  estimator, which requires a balanced design. It also gives an exact
  chi-square CI for the repeatability SD and a Satterthwaite CI for the
  intermediate-precision SD. Negative moment estimates are truncated to zero
  *and reported* (``raw_variance`` and a warning), never hidden.

Validates against: R ``nlme::lme()`` (REML) and base R ``aov()`` mean squares.
"""

from __future__ import annotations

import numpy as np
from pystatistics.core.exceptions import ConvergenceError, ValidationError
from pystatistics.mixed import lmm
from scipy.stats import chi2

from pystatsbio._solution import cpu_result
from pystatsbio._validate import choice, finite_1d, labels_1d, probability
from pystatsbio.variance_components._common import (
    Component,
    VarianceComponentsParams,
    VarianceComponentsSolution,
)

METHODS = ("reml", "anova")


def _nested_labels(factors: dict, n: int) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """Each factor's labels made unique within its parents ('d1/r2', ...)."""
    if not isinstance(factors, dict) or not factors:
        raise ValidationError("factors must be a non-empty dict {name: labels}, outermost first")
    names, out, prefix = tuple(factors), [], np.full(n, "", dtype=object)
    for name in names:
        if name == "residual":
            raise ValidationError("'residual' is reserved; rename that factor")
        raw = labels_1d(f"factors[{name!r}]", factors[name], n)
        prefix = np.array([f"{p}/{v}" for p, v in zip(prefix, raw, strict=True)], dtype=object)
        out.append(prefix.copy())
    return names, out


def _is_balanced(levels: list[np.ndarray]) -> bool:
    cells = levels[-1]
    _, counts = np.unique(cells, return_counts=True)
    if len(set(counts)) != 1:
        return False
    for outer, inner in zip(levels[:-1], levels[1:], strict=True):
        children = {}
        for o, i in zip(outer, inner, strict=True):
            children.setdefault(o, set()).add(i)
        if len({len(c) for c in children.values()}) != 1:
            return False
    return True


def _anova(y, levels):
    """Mean squares, df and moment estimates for a balanced nested design."""
    groupings = levels + [np.arange(y.size).astype(str)]
    means, parent_mean = [], np.full(y.size, y.mean())
    ss, df = [], []
    prev_count = 1
    for g in groupings:
        uniq, inv = np.unique(g, return_inverse=True)
        cell_mean = np.bincount(inv, weights=y) / np.bincount(inv)
        m = cell_mean[inv]
        ss.append(float(np.sum((m - parent_mean) ** 2)))
        df.append(len(uniq) - prev_count)
        prev_count = len(uniq)
        means.append(m)
        parent_mean = m
    ms = [s / d for s, d in zip(ss, df, strict=True)]
    per_cell = [y.size // len(np.unique(g)) for g in levels]  # observations per cell
    raw = [(ms[i] - ms[i + 1]) / per_cell[i] for i in range(len(levels))] + [ms[-1]]
    return ms, df, per_cell, raw


def variance_components(
    values, factors: dict, *,
    method: str = "reml",
    conf_level: float = 0.95,
) -> VarianceComponentsSolution:
    """Estimate nested variance components and assay precision.

    Parameters
    ----------
    values : array
        Measurements.
    factors : dict
        ``{factor_name: labels}`` in nesting order, outermost first (e.g.
        ``{'day': day, 'run': run}``). Labels of an inner factor only need to
        be unique within their parent.
    method : {'reml', 'anova'}
    conf_level : float
        Confidence level of the precision intervals (``'anova'`` only).

    Returns
    -------
    VarianceComponentsSolution
    """
    y = finite_1d("values", values, min_len=3)
    method = choice("method", method, METHODS)
    conf = probability("conf_level", conf_level)
    names, levels = _nested_labels(factors, y.size)
    for name, lv in zip(names, levels, strict=True):
        if len(np.unique(lv)) < 2:
            raise ValidationError(f"factor {name!r} needs at least 2 levels")
    if len(np.unique(levels[-1])) == y.size:
        raise ValidationError("the innermost factor has one value per level; the residual "
                              "variance is not estimable (replicates are needed)")
    balanced = _is_balanced(levels)
    warnings = []
    rep_ci = ip_ci = total_df = None

    if method == "anova":
        if not balanced:
            raise ValidationError("method='anova' needs a balanced nested design; "
                                  "use method='reml' for unbalanced data")
        ms, df, per_cell, raw = _anova(y, levels)
        variances = [max(v, 0.0) for v in raw]
        for name, v in zip(names + ("residual",), raw, strict=True):
            if v < 0:
                warnings.append(f"the ANOVA estimate for {name!r} is negative ({v:.4g}); "
                                "reported as 0")
        a = 1 - conf
        rep_ci = (float(np.sqrt(df[-1] * ms[-1] / chi2.ppf(1 - a / 2, df[-1]))),
                  float(np.sqrt(df[-1] * ms[-1] / chi2.ppf(a / 2, df[-1]))))
        # total = sum_i c_i MS_i with c_i from the moment estimators
        coef = np.zeros(len(ms))
        for i, k in enumerate(per_cell):
            coef[i] += 1 / k
            coef[i + 1] -= 1 / k
        coef[-1] += 1
        total_raw = float(coef @ ms)
        terms = (coef * np.array(ms)) ** 2 / np.array(df)
        total_df = float(total_raw**2 / terms.sum())
        if total_raw > 0:
            ip_ci = (float(np.sqrt(total_df * total_raw / chi2.ppf(1 - a / 2, total_df))),
                     float(np.sqrt(total_df * total_raw / chi2.ppf(a / 2, total_df))))
    else:
        # tol=1e-12: variance components sit on a flat REML surface; the
        # library default (1e-8) leaves ~1e-5 relative error in them.
        fit = lmm(y, np.ones((y.size, 1)), dict(zip(names, levels, strict=True)),
                  compute_satterthwaite=False, tol=1e-12)
        if not fit.converged:
            raise ConvergenceError("REML fit of the variance components did not converge",
                                   iterations=fit.n_iter)
        by_group = {vc.group: vc.variance for vc in fit.var_components}
        raw = [float(by_group[n]) for n in names] + [float(fit.params.residual_variance)]
        variances = raw
        if fit.is_singular:
            zero = [n for n, v in zip(names, raw[:-1], strict=True) if v <= 1e-10 * max(raw)]
            warnings.append(f"REML fit is singular: component(s) {zero} estimated at 0")

    total = float(sum(variances))
    mean = float(y.mean())
    comps = tuple(
        Component(name=n, variance=float(v), raw_variance=float(r),
                  std_dev=float(np.sqrt(v)),
                  percent_of_total=float(100 * v / total) if total > 0 else 0.0,
                  cv_percent=float(100 * np.sqrt(v) / abs(mean)) if mean != 0 else float("nan"))
        for n, v, r in zip(names + ("residual",), variances, raw, strict=True))
    params = VarianceComponentsParams(
        method=method, factors=names, components=comps, mean=mean, total_variance=total,
        repeatability_sd=float(np.sqrt(variances[-1])),
        intermediate_precision_sd=float(np.sqrt(total)),
        repeatability_ci=rep_ci, intermediate_precision_ci=ip_ci, total_df=total_df,
        conf_level=conf, n_obs=int(y.size), balanced=balanced)
    return VarianceComponentsSolution(cpu_result(params, {"method": method}, tuple(warnings)))
