"""Result types for variance-component (precision) analysis."""

from __future__ import annotations

from dataclasses import dataclass

from pystatsbio._solution import ParamsSolution


@dataclass(frozen=True)
class Component:
    """One variance component (a nested factor, or the residual)."""

    name: str
    variance: float  # truncated at 0 (see raw_variance)
    raw_variance: float  # the unconstrained estimate; negative only for method='anova'
    std_dev: float
    percent_of_total: float
    cv_percent: float  # std_dev / |mean| x 100


@dataclass(frozen=True)
class VarianceComponentsParams:
    """Computed payload of a nested variance-components analysis."""

    method: str  # 'reml' | 'anova'
    factors: tuple[str, ...]  # outermost first
    components: tuple[Component, ...]  # factors in order, then 'residual'
    mean: float
    total_variance: float
    repeatability_sd: float  # residual (within-run) SD
    intermediate_precision_sd: float  # sqrt of the total variance
    repeatability_ci: tuple[float, float] | None  # SD; anova only (exact chi-square)
    intermediate_precision_ci: tuple[float, float] | None  # SD; anova only (Satterthwaite)
    total_df: float | None  # Satterthwaite df of the total; anova only
    conf_level: float
    n_obs: int
    balanced: bool


class VarianceComponentsSolution(ParamsSolution[VarianceComponentsParams]):
    """Public result of :func:`variance_components`."""

    @property
    def method(self) -> str:
        return self._p.method

    @property
    def factors(self) -> tuple[str, ...]:
        return self._p.factors

    @property
    def components(self) -> tuple[Component, ...]:
        return self._p.components

    def component(self, name: str) -> Component:
        """The component called ``name`` (a factor name or ``'residual'``)."""
        from pystatistics.core.exceptions import ValidationError

        for c in self._p.components:
            if c.name == name:
                return c
        names = tuple(c.name for c in self._p.components)
        raise ValidationError(f"unknown component {name!r}; components are {names}")

    @property
    def mean(self) -> float:
        return self._p.mean

    @property
    def total_variance(self) -> float:
        return self._p.total_variance

    @property
    def repeatability_sd(self) -> float:
        return self._p.repeatability_sd

    @property
    def intermediate_precision_sd(self) -> float:
        return self._p.intermediate_precision_sd

    @property
    def repeatability_ci(self) -> tuple[float, float] | None:
        return self._p.repeatability_ci

    @property
    def intermediate_precision_ci(self) -> tuple[float, float] | None:
        return self._p.intermediate_precision_ci

    @property
    def total_df(self) -> float | None:
        return self._p.total_df

    @property
    def n_obs(self) -> int:
        return self._p.n_obs

    @property
    def balanced(self) -> bool:
        return self._p.balanced

    @property
    def conf_level(self) -> float:
        return self._p.conf_level

    def summary(self) -> str:
        p = self._p
        lines = [f"Variance components ({p.method.upper()}; nesting: "
                 f"{' > '.join(p.factors)} > residual)", "",
                 f"  {'Component':<14s} {'Variance':>11s} {'SD':>9s} {'% total':>8s} {'CV %':>7s}"]
        for c in p.components:
            lines.append(f"  {c.name:<14s} {c.variance:11.5g} {c.std_dev:9.4g} "
                         f"{c.percent_of_total:8.1f} {c.cv_percent:7.3g}")
        pct = round(100 * p.conf_level)
        rep = (f"  ({pct}% CI {p.repeatability_ci[0]:.4g} to {p.repeatability_ci[1]:.4g})"
               if p.repeatability_ci else "")
        ip = (f"  ({pct}% CI {p.intermediate_precision_ci[0]:.4g} to "
              f"{p.intermediate_precision_ci[1]:.4g})" if p.intermediate_precision_ci else "")
        lines += ["", f"  Repeatability SD          = {p.repeatability_sd:.4g}{rep}",
                  f"  Intermediate precision SD = {p.intermediate_precision_sd:.4g}{ip}"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"VarianceComponentsSolution(method={self._p.method!r}, "
                f"intermediate_precision_sd={self._p.intermediate_precision_sd:.4g})")
