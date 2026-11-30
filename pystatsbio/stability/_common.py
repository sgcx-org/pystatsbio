"""Result types for ICH Q1E shelf-life estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import ValidationError
from scipy.stats import t as t_dist

from pystatsbio._solution import ParamsSolution
from pystatsbio.stability._ancova import NestedTest, design_row


@dataclass(frozen=True)
class BatchShelfLife:
    """Fitted line and specification crossing for one batch."""

    batch: str
    intercept: float
    slope: float
    crossing_month: float  # first month the confidence bound leaves spec; inf if never


@dataclass(frozen=True)
class ShelfLifeParams:
    """Computed payload of an ICH Q1E shelf-life analysis."""

    model: str  # 'separate' | 'common_slope' | 'pooled'
    slope_test: NestedTest | None  # None with a single batch
    intercept_test: NestedTest | None  # None if slopes differ or a single batch
    poolability_alpha: float
    batches: tuple[BatchShelfLife, ...]
    crossing_month: float  # min over batches
    limiting_batch: str
    extrapolation_limit: float  # min(2 x data span, data span + 12)
    shelf_life: float  # min(crossing_month, extrapolation_limit)
    limited_by: str  # 'crossing' | 'extrapolation'
    lower_spec: float | None
    upper_spec: float | None
    conf_level: float
    bound_sidedness: str  # 'one-sided' | 'two-sided'
    t_quantile: float
    residual_std: float
    df_resid: int
    coef_names: tuple[str, ...]
    coef: NDArray[np.float64]
    cov: NDArray[np.float64]
    batch_labels: tuple[str, ...]
    data_span: float


class ShelfLifeSolution(ParamsSolution[ShelfLifeParams]):
    """Public result of :func:`shelf_life`."""

    @property
    def model(self) -> str:
        return self._p.model

    @property
    def slope_test(self) -> NestedTest | None:
        return self._p.slope_test

    @property
    def intercept_test(self) -> NestedTest | None:
        return self._p.intercept_test

    @property
    def poolability_alpha(self) -> float:
        return self._p.poolability_alpha

    @property
    def batches(self) -> tuple[BatchShelfLife, ...]:
        return self._p.batches

    @property
    def crossing_month(self) -> float:
        return self._p.crossing_month

    @property
    def limiting_batch(self) -> str:
        return self._p.limiting_batch

    @property
    def extrapolation_limit(self) -> float:
        return self._p.extrapolation_limit

    @property
    def shelf_life(self) -> float:
        return self._p.shelf_life

    @property
    def limited_by(self) -> str:
        return self._p.limited_by

    @property
    def lower_spec(self) -> float | None:
        return self._p.lower_spec

    @property
    def upper_spec(self) -> float | None:
        return self._p.upper_spec

    @property
    def conf_level(self) -> float:
        return self._p.conf_level

    @property
    def bound_sidedness(self) -> str:
        return self._p.bound_sidedness

    @property
    def residual_std(self) -> float:
        return self._p.residual_std

    @property
    def df_resid(self) -> int:
        return self._p.df_resid

    @property
    def coef_names(self) -> tuple[str, ...]:
        return self._p.coef_names

    @property
    def coef(self) -> NDArray[np.float64]:
        return self._p.coef

    @property
    def cov(self) -> NDArray[np.float64]:
        return self._p.cov

    def confidence_bounds(self, batch: str, months) -> tuple[NDArray, NDArray, NDArray]:
        """Fitted mean and the Q1E confidence bounds for ``batch`` at ``months``.

        Returns ``(fitted, lower, upper)`` arrays, using the same t-quantile
        (one- or two-sided) as the shelf-life estimate.
        """
        p = self._p
        if batch not in p.batch_labels:
            raise ValidationError(f"unknown batch {batch!r}; batches are {p.batch_labels}")
        return mean_bounds(p.model, p.coef, p.cov, p.t_quantile,
                           p.batch_labels.index(batch), len(p.batch_labels), months)

    def summary(self) -> str:
        p = self._p
        lines = ["ICH Q1E shelf-life estimate", ""]
        if p.slope_test is not None:
            s = p.slope_test
            lines.append(f"  Equal slopes:     F({s.df_numerator}, {s.df_denominator}) = "
                         f"{s.f_statistic:.4g}, p = {s.p_value:.4g}")
        if p.intercept_test is not None:
            s = p.intercept_test
            lines.append(f"  Equal intercepts: F({s.df_numerator}, {s.df_denominator}) = "
                         f"{s.f_statistic:.4g}, p = {s.p_value:.4g}")
        lines.append(f"  Model (poolability alpha {p.poolability_alpha:g}): {p.model}")
        spec = " / ".join(f"{k} {v:g}" for k, v in
                          (("lower", p.lower_spec), ("upper", p.upper_spec)) if v is not None)
        lines += [f"  Specification: {spec}; {p.bound_sidedness} "
                  f"{round(100 * p.conf_level)}% confidence bound", ""]
        for b in p.batches:
            lines.append(f"    {b.batch:<12s} slope {b.slope:+.4g}/month  "
                         f"crosses at {b.crossing_month:.3g} months")
        lines += ["", f"  Shelf life = {p.shelf_life:.3g} months (limited by {p.limited_by}; "
                  f"batch {p.limiting_batch}; extrapolation limit {p.extrapolation_limit:.3g})"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"ShelfLifeSolution(model={self._p.model!r}, "
                f"shelf_life={self._p.shelf_life:.3g}, limited_by={self._p.limited_by!r})")


def bound_quantile(conf_level: float, two_sided: bool, df: int) -> float:
    """t-quantile of the Q1E bound: one-sided, or two-sided for a two-sided spec."""
    tail = (1 - conf_level) / 2 if two_sided else 1 - conf_level
    return float(t_dist.ppf(1 - tail, df))


def mean_bounds(model: str, coef: NDArray, cov: NDArray, t_quantile: float,
                batch_index: int, n_batches: int, months) -> tuple[NDArray, NDArray, NDArray]:
    """Fitted mean ± ``t_quantile``·SE for one batch at ``months``."""
    t = np.atleast_1d(np.asarray(months, dtype=np.float64))
    rows = np.vstack([design_row(model, batch_index, n_batches, float(m)) for m in t])
    fitted = rows @ coef
    se = np.sqrt(np.einsum("ij,jk,ik->i", rows, cov, rows))
    return fitted, fitted - t_quantile * se, fitted + t_quantile * se
