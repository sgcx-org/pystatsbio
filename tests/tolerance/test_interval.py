"""Tests for tolerance intervals (tolerance/_interval.py).

Reference numbers: base R ``qt(ncp=)``, ``integrate()`` and ``pbeta()`` —
``tests/tolerance/r_reference/tolerance.R`` (10 significant figures). The
two-sided normal factors also agree with published Odeh/Owen tables
(e.g. n = 10, 90% coverage, 95% confidence: 2.856).
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.tolerance import k_one_sided, k_two_sided, tolerance_interval

K_R = [  # n, coverage, confidence, k one-sided, k two-sided
    (10, 0.90, 0.95, 2.354640132, 2.856310849),
    (10, 0.99, 0.95, 3.981117845, 4.436908729),
    (30, 0.95, 0.99, 2.515486155, 2.85092982),
    (100, 0.99, 0.95, 2.683957856, 2.935549241),
    (5, 0.95, 0.90, 3.399833958, 4.14246444),
]
X = np.random.default_rng(8).normal(50.0, 2.0, 100)


# --- normal cases --------------------------------------------------------------

@pytest.mark.parametrize("n, p, g, k1, k2", K_R)
def test_exact_k_factors_match_r(n, p, g, k1, k2):
    assert k_one_sided(n, p, g) == pytest.approx(k1, rel=1e-8)
    assert k_two_sided(n, p, g) == pytest.approx(k2, rel=1e-8)


def test_normal_interval_is_mean_plus_minus_k_sd():
    r = tolerance_interval(X, coverage=0.99, conf_level=0.95)
    k = 2.935549241
    assert (r.lower, r.upper) == pytest.approx((X.mean() - k * X.std(ddof=1),
                                                X.mean() + k * X.std(ddof=1)), rel=1e-8)
    up = tolerance_interval(X, coverage=0.99, sides="upper")
    assert up.lower is None and up.upper == pytest.approx(
        X.mean() + 2.683957856 * X.std(ddof=1), rel=1e-8)


def test_nonparametric_ranks_match_r_pbeta():
    # n = 100, 90% coverage, 95% confidence: R pbeta gives r = 2 (0.99216) for
    # two-sided (r = 3 drops to 0.94242) and r = 6 (0.94242 < 0.95, so r = 5) one-sided.
    two = tolerance_interval(X, coverage=0.90, method="nonparametric")
    xs = np.sort(X)
    assert two.ranks == (2, 99)
    assert two.achieved_confidence == pytest.approx(0.9921635129, rel=1e-8)
    assert (two.lower, two.upper) == (xs[1], xs[98])
    low = tolerance_interval(X, coverage=0.90, method="nonparametric", sides="lower")
    assert low.ranks == (5, None) and low.lower == xs[4]
    assert low.achieved_confidence == pytest.approx(0.9762889173, rel=1e-8)


def test_normal_coverage_by_simulation():
    """~95% of 95/90 intervals cover >= 90% of the true N(0, 1)."""
    from scipy.stats import norm
    rng = np.random.default_rng(9)
    hits = 0
    for _ in range(400):
        r = tolerance_interval(rng.normal(0, 1, 15), coverage=0.90)
        hits += norm.cdf(r.upper) - norm.cdf(r.lower) >= 0.90
    assert 0.92 <= hits / 400 <= 0.98


# --- edge cases ------------------------------------------------------------------

def test_minimum_sample_sizes():
    assert np.isfinite(tolerance_interval([1.0, 2.0], coverage=0.9).k_factor)
    # 93 is the smallest n for a two-sided 95/95 nonparametric interval (R: 0.95002)
    r = tolerance_interval(np.arange(93.0), coverage=0.95, method="nonparametric")
    assert r.ranks == (1, 93)


def test_higher_confidence_widens_the_interval():
    a = tolerance_interval(X, coverage=0.95, conf_level=0.90)
    b = tolerance_interval(X, coverage=0.95, conf_level=0.99)
    assert b.upper - b.lower > a.upper - a.lower


# --- failure cases ---------------------------------------------------------------

def test_nonparametric_with_too_few_points_says_how_many_are_needed():
    with pytest.raises(ValidationError, match="at least 93 needed"):
        tolerance_interval(np.arange(59.0), coverage=0.95, method="nonparametric")
    with pytest.raises(ValidationError, match="at least 59 needed"):
        tolerance_interval(np.arange(20.0), coverage=0.95, method="nonparametric", sides="upper")


@pytest.mark.parametrize("kwargs, match", [
    ({"coverage": 1.0}, "coverage"),
    ({"coverage": 0.9, "conf_level": 0}, "conf_level"),
    ({"coverage": 0.9, "sides": "both"}, "sides"),
    ({"coverage": 0.9, "method": "bootstrap"}, "method"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        tolerance_interval(X, **kwargs)


def test_invalid_data_raise():
    with pytest.raises(ValidationError, match="at least 2"):
        tolerance_interval([1.0], coverage=0.9)
    with pytest.raises(ValidationError, match="zero variance"):
        tolerance_interval(np.ones(5), coverage=0.9)
    with pytest.raises(ValidationError, match="non-finite"):
        tolerance_interval([1.0, np.nan, 2.0], coverage=0.9)


def test_coverage_is_required():
    with pytest.raises(TypeError):
        tolerance_interval(X)
