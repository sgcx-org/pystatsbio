"""Shewhart control charts: individuals/moving range, X̄-R and X̄-S.

Phase I (default): the center line and process sigma are estimated from the
data — ``MR̄/d2(2)`` (individuals), ``R̄/d2(n)`` (X̄-R) or ``s̄/c4(n)`` (X̄-S).
Phase II: pass ``center`` and ``sigma`` established earlier, and the chart
judges new data against them.

The location chart is checked against the requested Nelson rules; the
dispersion chart (MR, R or S) is checked for points beyond its 3σ limits.

Validates against: ASTM STP-15D / Montgomery control-chart formulas
(``D3``/``D4``, ``B3``/``B4`` limits), recomputed in base R.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import ValidationError

from pystatsbio._solution import ParamsSolution, cpu_result
from pystatsbio._validate import choice, finite_1d, finite_scalar, labels_1d
from pystatsbio.process_control._constants import c4, d2, d3
from pystatsbio.process_control._rules import RULES, check_rules, validate_rules

CHARTS = ("individuals", "xbar-r", "xbar-s")


@dataclass(frozen=True)
class ChartLimits:
    """Center line and 3σ control limits of one chart."""

    center: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ControlChartParams:
    """Computed payload of a control chart."""

    chart: str
    subgroup_size: int  # 1 for individuals
    points: NDArray[np.float64]  # individual values or subgroup means
    point_labels: tuple[str, ...]
    location_limits: ChartLimits
    dispersion: NDArray[np.float64]  # moving ranges, ranges or standard deviations
    dispersion_limits: ChartLimits
    sigma: float  # process (within) sigma used for the limits
    sigma_source: str  # 'MR-bar/d2', 'R-bar/d2', 's-bar/c4' or 'given'
    phase: str  # 'I' (estimated) or 'II' (given center and sigma)
    rules: tuple[int, ...]
    violations: dict[int, tuple[int, ...]]  # Nelson rule -> indices into points
    dispersion_violations: tuple[int, ...]  # indices into dispersion

    @property
    def in_control(self) -> bool:
        return not any(self.violations.values()) and not self.dispersion_violations


class ControlChartSolution(ParamsSolution[ControlChartParams]):
    """Public result of :func:`control_chart`."""

    @property
    def chart(self) -> str:
        return self._p.chart

    @property
    def subgroup_size(self) -> int:
        return self._p.subgroup_size

    @property
    def points(self) -> NDArray[np.float64]:
        return self._p.points

    @property
    def point_labels(self) -> tuple[str, ...]:
        return self._p.point_labels

    @property
    def location_limits(self) -> ChartLimits:
        return self._p.location_limits

    @property
    def dispersion(self) -> NDArray[np.float64]:
        return self._p.dispersion

    @property
    def dispersion_limits(self) -> ChartLimits:
        return self._p.dispersion_limits

    @property
    def sigma(self) -> float:
        return self._p.sigma

    @property
    def sigma_source(self) -> str:
        return self._p.sigma_source

    @property
    def phase(self) -> str:
        return self._p.phase

    @property
    def rules(self) -> tuple[int, ...]:
        return self._p.rules

    @property
    def violations(self) -> dict[int, tuple[int, ...]]:
        return self._p.violations

    @property
    def dispersion_violations(self) -> tuple[int, ...]:
        return self._p.dispersion_violations

    @property
    def in_control(self) -> bool:
        return self._p.in_control

    def summary(self) -> str:
        p = self._p
        loc, dis = p.location_limits, p.dispersion_limits
        names = {"individuals": ("Individuals", "Moving range"),
                 "xbar-r": ("X-bar", "Range"), "xbar-s": ("X-bar", "Std dev")}[p.chart]
        lines = [f"{names[0]} / {names[1]} chart (Phase {p.phase}, n = {p.subgroup_size})", "",
                 f"  {names[0]:<13s} CL {loc.center:.5g}  LCL {loc.lower:.5g}  UCL {loc.upper:.5g}",
                 f"  {names[1]:<13s} CL {dis.center:.5g}  LCL {dis.lower:.5g}  UCL {dis.upper:.5g}",
                 f"  sigma = {p.sigma:.5g} ({p.sigma_source})", ""]
        for rule in p.rules:
            hits = p.violations[rule]
            if hits:
                shown = ", ".join(p.point_labels[i] for i in hits[:10])
                more = f" (+{len(hits) - 10} more)" if len(hits) > 10 else ""
                lines.append(f"  Rule {rule}: {shown}{more}")
        if p.dispersion_violations:
            lines.append(f"  {names[1]} beyond limits at positions {list(p.dispersion_violations)}")
        lines.append("  In control" if p.in_control else "  OUT OF CONTROL")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"ControlChartSolution(chart={self._p.chart!r}, in_control={self._p.in_control})"


def _subgroup(x, subgroups):
    labels = labels_1d("subgroups", subgroups, x.size)
    order = tuple(dict.fromkeys(str(v) for v in labels))
    groups = [x[np.array([str(v) == g for v in labels])] for g in order]
    sizes = {g.size for g in groups}
    if len(sizes) != 1:
        raise ValidationError(f"all subgroups must have the same size; got sizes {sorted(sizes)}")
    n = sizes.pop()
    if n < 2:
        raise ValidationError("subgroups need at least 2 values each; use chart='individuals'")
    return np.vstack(groups), order, n


def control_chart(
    values, *,
    chart: str = "individuals",
    subgroups=None,
    rules=RULES,
    center: float | None = None,
    sigma: float | None = None,
) -> ControlChartSolution:
    """Shewhart control chart with Nelson run rules.

    Parameters
    ----------
    values : array
        Measurements in time order.
    chart : {'individuals', 'xbar-r', 'xbar-s'}
    subgroups : array or None
        Subgroup label of each value (required for X̄ charts, equal sizes
        2..25, in time order of first appearance).
    rules : iterable of int
        Nelson rules to apply to the location chart (default: all eight).
    center, sigma : float or None
        Phase II: an established process mean and within-process sigma. Give
        both or neither.

    Returns
    -------
    ControlChartSolution
    """
    chart = choice("chart", chart, CHARTS)
    x = finite_1d("values", values, min_len=2)
    rules = validate_rules(rules)
    if (center is None) != (sigma is None):
        raise ValidationError("give both center and sigma (Phase II) or neither (Phase I)")
    if sigma is not None:
        sigma = finite_scalar("sigma", sigma)
        if sigma <= 0:
            raise ValidationError("sigma must be > 0")
        center = finite_scalar("center", center)

    if chart == "individuals":
        if subgroups is not None:
            raise ValidationError("an individuals chart takes no subgroups")
        n, points, labels = 1, x, tuple(str(i + 1) for i in range(x.size))
        dispersion = np.abs(np.diff(x))
        est, source, k = dispersion.mean() / d2(2), "MR-bar/d2", 2
    else:
        if subgroups is None:
            raise ValidationError(f"chart={chart!r} needs subgroups")
        mat, labels, n = _subgroup(x, subgroups)
        points = mat.mean(axis=1)
        if chart == "xbar-r":
            dispersion = mat.max(axis=1) - mat.min(axis=1)
            est, source = dispersion.mean() / d2(n), "R-bar/d2"
        else:
            dispersion = mat.std(axis=1, ddof=1)
            est, source = dispersion.mean() / c4(n), "s-bar/c4"
        k = n
    if sigma is None and not est > 0:
        raise ValidationError("the data show no within-process variation; limits are undefined")

    phase = "I" if sigma is None else "II"
    s = est if sigma is None else sigma
    cl = float(points.mean()) if center is None else center
    se = s / np.sqrt(n)
    loc = ChartLimits(center=cl, lower=cl - 3 * se, upper=cl + 3 * se)
    if chart == "xbar-s":
        c = c4(k)
        spread = 3 * s * np.sqrt(1 - c**2)
        dis = ChartLimits(center=c * s, lower=max(0.0, c * s - spread), upper=c * s + spread)
    else:
        dd2, dd3 = d2(k), d3(k)
        dis = ChartLimits(center=dd2 * s, lower=max(0.0, (dd2 - 3 * dd3) * s),
                          upper=(dd2 + 3 * dd3) * s)
    out_dis = tuple(int(i) for i in np.nonzero((dispersion > dis.upper) |
                                               (dispersion < dis.lower))[0])
    params = ControlChartParams(
        chart=chart, subgroup_size=n, points=points, point_labels=labels,
        location_limits=loc, dispersion=dispersion, dispersion_limits=dis,
        sigma=float(s), sigma_source=source if phase == "I" else "given", phase=phase,
        rules=rules, violations=check_rules(points, cl, se, rules),
        dispersion_violations=out_dis)
    return ControlChartSolution(cpu_result(params, {"chart": chart, "phase": phase}))
