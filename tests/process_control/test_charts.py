"""Tests for control charts, Nelson rules and chart constants.

Limits are checked against the published table constants (A2, A3, D4, B4,
E2; Montgomery, Appendix VI) applied in base R —
``tests/process_control/r_reference/process_control.R``. Those constants are
rounded to 3 decimals, so limit checks use ``rel=1e-3``; exact constants
(d2 by integration, c4 by the gamma formula) are checked to 1e-9.
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.process_control import c4, control_chart, d2, d3

X = np.array([10.00, 10.52, 10.37, 10.36, 10.81, 9.40, 9.69, 9.34, 9.95, 10.50, 9.99, 10.25,
              9.04, 10.07, 9.55, 10.89, 10.44, 10.47, 9.97, 10.31, 10.33, 9.83, 9.75, 9.94,
              9.70, 9.70, 9.86, 9.64, 10.38, 9.20, 10.41, 9.69, 9.73, 9.32, 9.93, 9.88,
              10.10, 9.73, 10.05, 10.91])
SUB = np.repeat(np.arange(8), 5)


# --- constants ----------------------------------------------------------------

def test_constants_match_r_and_tables():
    assert [d2(n) for n in (2, 5, 10, 25)] == pytest.approx(
        [1.128379167, 2.325928947, 3.077505462, 3.93062922], rel=1e-9)
    assert [c4(n) for n in (2, 5, 10, 25)] == pytest.approx(
        [0.7978845608, 0.939985603, 0.9726592741, 0.9896403756], rel=1e-9)
    assert d3(5) == 0.864


@pytest.mark.parametrize("n", [1, 26, 2.5])
def test_constants_reject_bad_sizes(n):
    with pytest.raises(ValidationError, match="subgroup size"):
        d2(n)


# --- limits vs R ------------------------------------------------------------------

def test_individuals_limits_match_r():
    r = control_chart(X)
    loc, dis = r.location_limits, r.dispersion_limits
    assert (loc.center, loc.lower, loc.upper) == pytest.approx(
        (10, 8.726610256, 11.27338974), rel=1e-3)
    assert dis.center == pytest.approx(0.4787179487, rel=1e-9)
    assert (dis.lower, dis.upper) == (0.0, pytest.approx(1.563971538, rel=1e-3))
    assert r.sigma_source == "MR-bar/d2" and r.phase == "I"


def test_xbar_r_limits_match_r():
    r = control_chart(X, chart="xbar-r", subgroups=SUB)
    assert (r.location_limits.lower, r.location_limits.upper) == pytest.approx(
        (9.4100175, 10.5899825), rel=1e-3)
    assert r.dispersion_limits.center == pytest.approx(1.0225, rel=1e-9)
    assert r.dispersion_limits.upper == pytest.approx(2.161565, rel=1e-3)
    assert r.subgroup_size == 5 and r.points.size == 8


def test_xbar_s_limits_match_r():
    r = control_chart(X, chart="xbar-s", subgroups=SUB)
    assert (r.location_limits.lower, r.location_limits.upper) == pytest.approx(
        (9.443802448, 10.55619755), rel=1e-3)
    assert r.dispersion_limits.center == pytest.approx(0.3897670301, rel=1e-9)
    assert r.dispersion_limits.upper == pytest.approx(0.8142233258, rel=1e-3)


def test_phase_two_uses_given_center_and_sigma():
    r = control_chart(X, center=9.0, sigma=0.4)
    assert (r.location_limits.center, r.location_limits.upper) == (9.0, pytest.approx(10.2))
    assert r.phase == "II" and r.sigma_source == "given"
    assert r.violations[1]  # the data sit far above the old center


# --- Nelson rules -------------------------------------------------------------------

def _rule_hits(values, rule):
    return control_chart(values, rules=[rule], center=0.0, sigma=1.0).violations[rule]


@pytest.mark.parametrize("rule, values, expected", [
    (1, [0, 0.5, 3.5, 0, -3.2], (2, 4)),
    (2, [0.5] * 8 + [-0.5] + [0.4] * 9, (17,)),
    (3, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.2], (5,)),
    (4, [0.1, -0.1] * 7, (13,)),
    (5, [0, 2.5, 0, 2.2, 0, 0, -2.1, 0.0, -2.3], (3, 8)),
    (6, [1.5, 1.2, 0, 1.1, 1.3, 0], (4,)),
    (7, [0.1, -0.1] * 7 + [0.2], (14,)),
    (8, [1.5, -1.5] * 4, (7,)),
])
def test_each_nelson_rule_fires_where_expected(rule, values, expected):
    assert _rule_hits(np.array(values, dtype=float), rule) == expected


def test_rule_patterns_one_short_do_not_fire():
    assert _rule_hits(np.full(8, 0.5), 2) == ()
    assert _rule_hits(np.array([0, 0.1, 0.2, 0.3, 0.4]), 3) == ()
    assert _rule_hits(np.array([0.1, -0.1] * 6 + [0.1]), 4) == ()
    assert _rule_hits(np.array([1.5, -1.5] * 3 + [1.5]), 8) == ()


def test_rule_one_false_alarm_rate_is_about_0_27_percent():
    z = np.random.default_rng(13).normal(0, 1, 200_000)
    rate = len(control_chart(z, rules=[1], center=0, sigma=1).violations[1]) / z.size
    assert rate == pytest.approx(0.0027, rel=0.1)


def test_shifted_process_is_flagged_and_stable_one_is_not():
    rng = np.random.default_rng(14)
    stable = control_chart(rng.normal(0, 1, 30), rules=[1])
    assert stable.in_control
    shifted = np.concatenate([rng.normal(0, 1, 25), rng.normal(2.5, 1, 15)])
    r = control_chart(shifted, center=0, sigma=1)
    assert not r.in_control and r.violations[2]
    assert "OUT OF CONTROL" in r.summary()


def test_range_beyond_limits_is_reported():
    vals = np.concatenate([np.tile([0.0, 0.1, 0.2, 0.1, 0.0], 9), [0, 5, -5, 0, 1]])
    r = control_chart(vals, chart="xbar-r", subgroups=np.repeat(np.arange(10), 5), rules=[1])
    assert r.dispersion_violations == (9,)


# --- failure cases --------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    ({"chart": "p"}, "chart"),
    ({"chart": "xbar-r"}, "needs subgroups"),
    ({"subgroups": SUB}, "takes no subgroups"),
    ({"rules": [9]}, "subset"),
    ({"rules": []}, "subset"),
    ({"center": 10.0}, "both center and sigma"),
    ({"center": 10.0, "sigma": 0}, "> 0"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        control_chart(X, **kwargs)


def test_invalid_subgroups_raise():
    with pytest.raises(ValidationError, match="same size"):
        unequal = np.r_[np.repeat(0, 6), np.repeat(np.arange(1, 18), 2)]
        control_chart(X, chart="xbar-r", subgroups=unequal)
    with pytest.raises(ValidationError, match="at least 2"):
        control_chart(X, chart="xbar-s", subgroups=np.arange(40))
    with pytest.raises(ValidationError, match="no within-process variation"):
        control_chart(np.ones(10))
