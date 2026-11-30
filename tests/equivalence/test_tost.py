"""Tests for TOST equivalence (equivalence/_tost.py).

Reference numbers: base R ``t.test()`` run as two one-sided tests with shifted
``mu`` — ``tests/equivalence/r_reference/tost.R`` (8 significant figures).
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.equivalence import tost

X = np.array([98.2, 101.4, 99.7, 100.9, 97.8, 100.3, 99.1, 102.0, 98.9, 100.6])
Y = np.array([99.5, 100.8, 101.9, 100.2, 99.0, 102.3, 100.7, 101.1, 99.8, 101.6, 100.4, 102.8])
XP = np.array([10.2, 11.5, 9.8, 12.1, 10.9, 11.3, 10.4, 12.6])
YP = np.array([10.0, 11.9, 9.5, 12.4, 11.2, 11.0, 10.9, 12.2])


def _check(r, t_lo, p_lo, t_hi, p_hi, df, lo, hi):
    assert (r.t_lower, r.t_upper) == pytest.approx((t_lo, t_hi), rel=1e-6)
    assert (r.p_lower, r.p_upper) == pytest.approx((p_lo, p_hi), rel=1e-5)
    assert r.df == pytest.approx(df, rel=1e-7)
    assert (r.ci_lower, r.ci_upper) == pytest.approx((lo, hi), rel=1e-6, abs=1e-9)


# --- normal cases: agreement with R ---------------------------------------------

def test_welch_two_sample_matches_r():
    r = tost(X, Y, lower_margin=-2, upper_margin=2)
    _check(r, 1.9047167, 0.036650881, -5.3628828, 2.3023988e-05, 17.590006,
           -1.9072812, 0.0039478793)
    assert r.equivalent and r.p_value == pytest.approx(0.036650881, rel=1e-5)


def test_pooled_two_sample_matches_r():
    r = tost(X, Y, lower_margin=-2, upper_margin=2, equal_var=True)
    _check(r, 1.9380934, 0.033429299, -5.4568576, 1.2136201e-05, 20,
           -1.8845833, -0.018750013)


def test_paired_matches_r():
    r = tost(XP, YP, lower_margin=-0.5, upper_margin=0.5, design="paired")
    _check(r, 3.5347041, 0.0047686985, -4.1078993, 0.0022639238, 7,
           -0.28539702, 0.21039702)


def test_one_sample_matches_r():
    r = tost(X, lower_margin=-2, upper_margin=2, reference_value=100)
    assert (r.t_lower, r.t_upper) == pytest.approx((4.3121923, -4.8141406), rel=1e-6)
    assert (r.p_lower, r.p_upper) == pytest.approx((0.00097769978, 0.00047736489), rel=1e-5)
    # R reports the interval on the data scale (100 + delta)
    assert (100 + r.ci_lower, 100 + r.ci_upper) == pytest.approx((99.086561, 100.69344), rel=1e-7)


def test_ratio_scale_matches_r():
    r = tost(X, Y, lower_margin=0.98, upper_margin=1 / 0.98, scale="ratio")
    assert r.estimate == pytest.approx(0.99053622, rel=1e-7)
    assert (r.ci_lower, r.ci_upper) == pytest.approx((0.9811336, 1.000029), rel=1e-6)
    assert (r.p_lower, r.p_upper) == pytest.approx((0.033868213, 2.1300593e-05), rel=1e-5)


def test_ci_inside_margins_iff_equivalent():
    for margin in (0.5, 1.0, 1.9, 2.5, 4.0):
        r = tost(X, Y, lower_margin=-margin, upper_margin=margin)
        inside = -margin < r.ci_lower and r.ci_upper < margin
        assert r.equivalent == inside


# --- edge cases ------------------------------------------------------------------

def test_asymmetric_margins():
    r = tost(X, Y, lower_margin=-3, upper_margin=0.1)
    assert r.p_upper > r.p_lower


def test_two_observations_per_group():
    r = tost([1.0, 2.0], [1.5, 2.5], lower_margin=-10, upper_margin=10)
    assert np.isfinite(r.p_value)


# --- failure cases ---------------------------------------------------------------

@pytest.mark.parametrize("args, kwargs, match", [
    ((X, Y), {"lower_margin": 2, "upper_margin": -2}, "below upper_margin"),
    ((X, Y), {"lower_margin": -2, "upper_margin": 2, "alpha": 0.6}, "alpha"),
    ((X, Y), {"lower_margin": -2, "upper_margin": 2, "scale": "log"}, "scale"),
    ((X, Y), {"lower_margin": -2, "upper_margin": 2, "design": "crossover"}, "design"),
    ((X,), {"lower_margin": -2, "upper_margin": 2, "design": "paired"}, "needs y"),
    ((X, Y), {"lower_margin": -2, "upper_margin": 2, "design": "one-sample"}, "takes no y"),
    ((X, Y), {"lower_margin": -2, "upper_margin": 2, "design": "paired"}, "same length"),
    ((X, Y), {"lower_margin": -0.1, "upper_margin": 2, "scale": "ratio"}, "> 0"),
    ((-X, Y), {"lower_margin": 0.8, "upper_margin": 1.25, "scale": "ratio"}, "> 0"),
    ((np.ones(4),), {"lower_margin": -1, "upper_margin": 1, "reference_value": 1}, "zero variance"),
])
def test_invalid_inputs_raise(args, kwargs, match):
    with pytest.raises(ValidationError, match=match):
        tost(*args, **kwargs)


def test_margins_are_required():
    with pytest.raises(TypeError):
        tost(X, Y)  # no default margins by design
