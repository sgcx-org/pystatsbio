"""ICH Q1E shelf-life estimation from long-term stability data.

Procedure (ICH Q1E, Appendix B):

1. **Poolability.** Test equality of slopes (separate lines vs common slope);
   if not rejected at ``poolability_alpha`` (0.25 by Q1E), test equality of
   intercepts (common slope vs fully pooled). Each test uses the larger
   model's mean squared error. The chosen model is the most pooled one not
   rejected.
2. **Bound.** For each batch, the confidence bound of the mean response —
   one-sided at ``conf_level`` for a one-sided specification, two-sided (each
   side at ``1 − (1 − conf_level)/2``) when both limits are given.
3. **Shelf life.** The earliest month at which any batch's bound crosses a
   specification limit, then capped at the Q1E extrapolation limit
   ``min(2 × data span, data span + 12 months)``. Which of the two applies is
   reported in ``limited_by`` — the cap is never applied silently.

Time must be in **months** (the Q1E unit for the extrapolation rule).

Validates against: R ``lm()`` + ``anova()`` + ``predict(se.fit = TRUE)``.
"""

from __future__ import annotations

import numpy as np
from pystatistics.core.exceptions import ValidationError
from scipy.optimize import brentq

from pystatsbio._solution import cpu_result
from pystatsbio._validate import finite_1d, finite_scalar, labels_1d, probability
from pystatsbio.stability._ancova import fit_lines, nested_test
from pystatsbio.stability._common import (
    BatchShelfLife,
    ShelfLifeParams,
    ShelfLifeSolution,
    bound_quantile,
    mean_bounds,
)

#: Crossings are searched up to this multiple of the data span; beyond it, inf.
_SEARCH_SPAN_MULTIPLE = 20.0


def _first_crossing(margin, horizon: float) -> float:
    """Earliest ``t >= 0`` with ``margin(t) < 0`` (inf if none up to ``horizon``)."""
    if margin(0.0) < 0:
        return 0.0
    grid = np.linspace(0.0, horizon, 4001)
    values = np.array([margin(t) for t in grid])
    below = np.nonzero(values < 0)[0]
    if below.size == 0:
        return float("inf")
    j = int(below[0])
    return float(brentq(margin, grid[j - 1], grid[j], xtol=1e-10))


def shelf_life(
    month, response, batch, *,
    lower_spec: float | None = None,
    upper_spec: float | None = None,
    conf_level: float = 0.95,
    poolability_alpha: float = 0.25,
) -> ShelfLifeSolution:
    """Estimate shelf life by ICH Q1E regression with poolability testing.

    Parameters
    ----------
    month : array
        Time of each result, in months (>= 0).
    response : array
        Measured attribute (e.g. potency, % label claim).
    batch : array
        Batch (lot) label of each result.
    lower_spec, upper_spec : float or None
        Acceptance limits; at least one is required.
    conf_level : float
        Confidence level of the bound (Q1E: 0.95).
    poolability_alpha : float
        Significance level of the poolability tests (Q1E: 0.25).

    Returns
    -------
    ShelfLifeSolution
    """
    t = finite_1d("month", month, min_len=3)
    y = finite_1d("response", response, min_len=3)
    if t.size != y.size:
        raise ValidationError("month and response must have the same length")
    if np.any(t < 0):
        raise ValidationError("month must be >= 0")
    labels_raw = labels_1d("batch", batch, t.size)
    if lower_spec is None and upper_spec is None:
        raise ValidationError("give lower_spec, upper_spec, or both")
    lo = None if lower_spec is None else finite_scalar("lower_spec", lower_spec)
    hi = None if upper_spec is None else finite_scalar("upper_spec", upper_spec)
    if lo is not None and hi is not None and not lo < hi:
        raise ValidationError("lower_spec must be below upper_spec")
    conf = probability("conf_level", conf_level)
    alpha = probability("poolability_alpha", poolability_alpha)

    labels = tuple(dict.fromkeys(str(v) for v in labels_raw))
    idx = np.array([labels.index(str(v)) for v in labels_raw])
    span = float(t.max())
    if span <= 0:
        raise ValidationError("month must include at least one time after 0")

    slope_test = intercept_test = None
    if len(labels) == 1:
        chosen = fit_lines("pooled", t, y, idx, labels)
    else:
        sep = fit_lines("separate", t, y, idx, labels)
        com = fit_lines("common_slope", t, y, idx, labels)
        slope_test = nested_test(com, sep)
        if slope_test.p_value < alpha:
            chosen = sep
        else:
            pool = fit_lines("pooled", t, y, idx, labels)
            intercept_test = nested_test(pool, com)
            chosen = com if intercept_test.p_value < alpha else pool

    q = bound_quantile(conf, lo is not None and hi is not None, chosen.df_resid)

    rows, warnings = [], []
    for b_i, b in enumerate(labels):
        def margin(m, b_i=b_i):
            _, lower, upper = mean_bounds(chosen.model, chosen.coef, chosen.cov, q,
                                          b_i, len(labels), [m])
            gaps = [lower[0] - lo] if lo is not None else []
            gaps += [hi - upper[0]] if hi is not None else []
            return min(gaps)
        crossing = _first_crossing(margin, _SEARCH_SPAN_MULTIPLE * span)
        if crossing == 0.0:
            warnings.append(f"batch {b}: the confidence bound is outside the "
                            "specification already at month 0")
        intercept, slope = _line(chosen, b_i, len(labels))
        rows.append(BatchShelfLife(batch=b, intercept=intercept, slope=slope,
                                   crossing_month=crossing))

    worst = min(rows, key=lambda r: r.crossing_month)
    limit = min(2.0 * span, span + 12.0)
    params = ShelfLifeParams(
        model=chosen.model, slope_test=slope_test, intercept_test=intercept_test,
        poolability_alpha=alpha, batches=tuple(rows),
        crossing_month=worst.crossing_month, limiting_batch=worst.batch,
        extrapolation_limit=limit, shelf_life=min(worst.crossing_month, limit),
        limited_by="crossing" if worst.crossing_month <= limit else "extrapolation",
        lower_spec=lo, upper_spec=hi, conf_level=conf,
        bound_sidedness="two-sided" if lo is not None and hi is not None else "one-sided",
        t_quantile=q, residual_std=float(np.sqrt(chosen.rss / chosen.df_resid)),
        df_resid=chosen.df_resid, coef_names=chosen.coef_names, coef=chosen.coef,
        cov=chosen.cov, batch_labels=labels, data_span=span,
    )
    info = {"method": "ICH Q1E ANCOVA", "unit": "months"}
    return ShelfLifeSolution(cpu_result(params, info, tuple(warnings)))


def _line(fit, b_i: int, k: int) -> tuple[float, float]:
    if fit.model == "separate":
        return float(fit.coef[b_i]), float(fit.coef[k + b_i])
    if fit.model == "common_slope":
        return float(fit.coef[b_i]), float(fit.coef[-1])
    return float(fit.coef[0]), float(fit.coef[1])

