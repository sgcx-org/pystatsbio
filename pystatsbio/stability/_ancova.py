"""ANCOVA fits for ICH Q1E poolability: batch-wise lines with a common variance.

Three nested models of ``response ~ month`` by batch, each fitted by ordinary
least squares (``pystatistics.regression.fit``) with the coefficient covariance
``s²·(XᵀX)⁻¹`` taken from the fit's ``vcov``:

* ``'separate'``     — own intercept and slope per batch (cell-means form);
* ``'common_slope'`` — own intercept per batch, one shared slope;
* ``'pooled'``       — one intercept and one slope for all batches.

The bound calculation needs ``Var(ŷ(t)) = s²·x₀ᵀ(XᵀX)⁻¹x₀`` for arbitrary
``t``; it uses the covariance pystatistics returns. Estimability is checked here
first, so an unestimable design raises pystatsbio's own message rather than
pystatistics' singular-matrix error.

Internal module: inputs are validated by the public caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import NumericalError
from pystatistics.regression import fit as ols_fit
from scipy.stats import f as f_dist

MODELS = ("separate", "common_slope", "pooled")


@dataclass(frozen=True)
class LineFit:
    """One fitted ANCOVA model."""

    model: str
    coef: NDArray[np.float64]
    cov: NDArray[np.float64]
    coef_names: tuple[str, ...]
    rss: float
    df_resid: int


def design_row(model: str, batch_index: int, n_batches: int, month: float) -> NDArray:
    """Design-matrix row of ``model`` for one batch at one time."""
    if model == "separate":
        row = np.zeros(2 * n_batches)
        row[batch_index], row[n_batches + batch_index] = 1.0, month
    elif model == "common_slope":
        row = np.zeros(n_batches + 1)
        row[batch_index], row[-1] = 1.0, month
    else:
        row = np.array([1.0, month])
    return row


def _names(model: str, labels: tuple[str, ...]) -> tuple[str, ...]:
    if model == "separate":
        return tuple(f"intercept[{b}]" for b in labels) + tuple(f"slope[{b}]" for b in labels)
    if model == "common_slope":
        return tuple(f"intercept[{b}]" for b in labels) + ("slope",)
    return ("intercept", "slope")


def fit_lines(model: str, month: NDArray, response: NDArray, batch_index: NDArray,
              labels: tuple[str, ...]) -> LineFit:
    """Ordinary least squares fit of ``model``; raises if not estimable."""
    k = len(labels)
    x = np.vstack([design_row(model, int(b), k, float(t))
                   for b, t in zip(batch_index, month, strict=True)])
    p = x.shape[1]
    df_resid = response.size - p
    if df_resid < 1:
        raise NumericalError(
            f"'{model}' stability model has {p} coefficients but only {response.size} "
            "observations; add replicate pulls or time points")
    if np.linalg.matrix_rank(x) < p:
        raise NumericalError(
            f"'{model}' stability model is not estimable: every batch needs results at "
            "two or more distinct times")
    fit = ols_fit(x, response, backend="cpu")
    return LineFit(model=model, coef=np.asarray(fit.coefficients, dtype=np.float64),
                   cov=np.asarray(fit.vcov, dtype=np.float64),
                   coef_names=_names(model, labels), rss=float(fit.rss),
                   df_resid=int(df_resid))


@dataclass(frozen=True)
class NestedTest:
    """Extra-sum-of-squares F-test of a reduced model against a larger one."""

    f_statistic: float
    df_numerator: int
    df_denominator: int
    p_value: float


def nested_test(reduced: LineFit, larger: LineFit) -> NestedTest:
    """F-test of ``reduced`` against ``larger`` using the larger model's MSE."""
    df_num = reduced.df_resid - larger.df_resid
    mse = larger.rss / larger.df_resid
    f_stat = max((reduced.rss - larger.rss) / df_num / mse, 0.0) if mse > 0 else np.inf
    return NestedTest(f_statistic=float(f_stat), df_numerator=int(df_num),
                      df_denominator=larger.df_resid,
                      p_value=float(f_dist.sf(f_stat, df_num, larger.df_resid)))
