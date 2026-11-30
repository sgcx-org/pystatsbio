"""Tests for two-curve LL.4 parallelism (doseresponse/_parallelism.py).

Reference numbers come from base R ``nls()`` + ``anova()`` on the same data and
model: ``tests/doseresponse/r_reference/parallelism.R`` (R 4.x, 8 significant
figures).
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.doseresponse import ll4, parallelism

DOSE = np.repeat([0.5, 1, 2, 4, 8, 16, 32, 64], 3).astype(float)
REF = np.array([10.096, 13.026, 12.624, 19.483, 12.114, 9.755, 20.093, 21.614, 21.273,
                33.457, 32.739, 40.490, 55.447, 51.942, 52.853, 75.317, 80.436, 71.295,
                91.020, 90.662, 86.128, 95.956, 94.120, 95.263])
TST = np.array([13.794, 17.269, 9.962, 20.593, 14.149, 15.596, 15.077, 17.696, 23.737,
                28.794, 31.056, 35.355, 47.506, 43.451, 45.928, 62.630, 66.176, 66.874,
                80.303, 82.013, 74.289, 84.663, 86.269, 87.392])

R = {
    "F": 6.6009409, "p": 0.00099387912, "rss_full": 358.83711, "rss_par": 536.4868,
    "slope_ratio": (0.99059574, 0.74349203, 1.2376994),
    "bottom_difference": (2.8430284, -1.5201951, 7.206252),
    "top_difference": (-8.5887048, -15.941248, -1.2361614),
    "rp": (0.71514722, 0.63530938, 0.8050181),
    "par": (1.3531821, 11.17054, 97.594534, 7.8509918),
}


@pytest.fixture(scope="module")
def result():
    return parallelism(DOSE, REF, DOSE, TST)


# --- normal cases: agreement with R nls -------------------------------------------

def test_f_test_matches_r(result):
    assert result.f_statistic == pytest.approx(R["F"], rel=1e-6)
    assert result.p_value == pytest.approx(R["p"], rel=1e-5)
    assert (result.df_numerator, result.df_denominator) == (3, 40)
    assert result.rss_full == pytest.approx(R["rss_full"], rel=1e-7)
    assert result.rss_parallel == pytest.approx(R["rss_par"], rel=1e-7)


@pytest.mark.parametrize("name", ["slope_ratio", "bottom_difference", "top_difference"])
def test_equivalence_intervals_match_r(result, name):
    c = result.criterion(name)
    est, lo, hi = R[name]
    assert (c.estimate, c.ci_lower, c.ci_upper) == pytest.approx((est, lo, hi), rel=1e-5)
    assert c.equivalent is None  # no margins given


def test_parallel_model_relative_potency_matches_r(result):
    est, lo, hi = R["rp"]
    assert result.relative_potency == pytest.approx(est, rel=1e-6)
    assert (result.rp_ci_lower, result.rp_ci_upper) == pytest.approx((lo, hi), rel=1e-5)
    assert (result.parallel_hill, result.parallel_bottom, result.parallel_top,
            result.parallel_ec50_reference) == pytest.approx(R["par"], rel=1e-6)


def test_margins_decide_verdict():
    wide = parallelism(DOSE, REF, DOSE, TST, equivalence_margins={
        "slope_ratio": (0.7, 1.43), "bottom_difference": (-10, 10)})
    assert wide.parallel is True
    tight = parallelism(DOSE, REF, DOSE, TST, equivalence_margins={
        "slope_ratio": (0.7, 1.43), "top_difference": (-5, 5)})
    assert tight.criterion("top_difference").equivalent is False
    assert tight.parallel is False


def test_no_margins_means_no_verdict(result):
    assert result.parallel is None
    assert "no margin" in result.summary()


def test_null_calibration_of_f_test_and_rp_interval():
    """Identical true curves: F-test size ~5% and RP CI covers 1 ~95% of the time."""
    rng = np.random.default_rng(1)
    base = ll4(DOSE, 10, 100, 8.0, 1.4)
    reps = 200
    rejections = covered = 0
    for _ in range(reps):
        noise = rng.normal(0, 3, (2, DOSE.size))
        r = parallelism(DOSE, base + noise[0], DOSE, base + noise[1])
        rejections += r.p_value < 0.05
        covered += r.rp_ci_lower < 1.0 < r.rp_ci_upper
    assert 0.01 <= rejections / reps <= 0.10
    assert 0.90 <= covered / reps <= 0.99


def test_potency_orientation_more_potent_test_above_one():
    rng = np.random.default_rng(2)
    ref = ll4(DOSE, 10, 100, 8.0, 1.4) + rng.normal(0, 1, DOSE.size)
    tst = ll4(DOSE, 10, 100, 4.0, 1.4) + rng.normal(0, 1, DOSE.size)  # half the EC50
    assert parallelism(DOSE, ref, DOSE, tst).relative_potency == pytest.approx(2.0, rel=0.1)


# --- edge cases ------------------------------------------------------------------

def test_zero_dose_and_unequal_designs_are_accepted():
    rng = np.random.default_rng(3)
    d_ref = np.concatenate([[0.0, 0.0], DOSE])
    ref = ll4(d_ref, 10, 100, 8.0, 1.4) + rng.normal(0, 1, d_ref.size)
    d_tst = DOSE[::2]
    tst = ll4(d_tst, 10, 100, 8.0, 1.4) + rng.normal(0, 1, d_tst.size)
    r = parallelism(d_ref, ref, d_tst, tst)
    assert np.isfinite(r.f_statistic) and r.df_denominator == d_ref.size + d_tst.size - 8


def test_decreasing_curves():
    rng = np.random.default_rng(4)
    ref = ll4(DOSE, 10, 100, 8.0, -1.4) + rng.normal(0, 1, DOSE.size)
    tst = ll4(DOSE, 10, 100, 8.0, -1.4) + rng.normal(0, 1, DOSE.size)
    assert parallelism(DOSE, ref, DOSE, tst).criterion("slope_ratio").estimate > 0


# --- failure cases ---------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    ({"equivalence_margins": {"hill": (0.8, 1.25)}}, "unknown equivalence criterion"),
    ({"equivalence_margins": {"slope_ratio": (1.25, 0.8)}}, "lower < upper"),
    ({"equivalence_margins": {"slope_ratio": (0, 1.25)}}, "positive"),
    ({"equivalence_margins": {"slope_ratio": 0.8}}, r"\(lower, upper\)"),
    ({"equivalence_alpha": 0.5}, "< 0.5"),
    ({"conf_level": 1.0}, "conf_level"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        parallelism(DOSE, REF, DOSE, TST, **kwargs)


def test_invalid_data_raise():
    with pytest.raises(ValidationError, match="length"):
        parallelism(DOSE, REF[:-1], DOSE, TST)
    with pytest.raises(ValidationError, match="non-finite"):
        parallelism(DOSE, np.where(DOSE == 8, np.nan, REF), DOSE, TST)
    with pytest.raises(ValidationError, match=">= 0"):
        parallelism(-DOSE, REF, DOSE, TST)
    with pytest.raises(ValidationError, match="at least 5"):
        parallelism(DOSE[:4], REF[:4], DOSE, TST)


def test_unknown_criterion_lookup_raises(result):
    with pytest.raises(ValidationError):
        result.criterion("hill")
