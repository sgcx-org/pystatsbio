"""Tests for nested variance components (variance_components/_estimate.py).

Reference numbers: R ``nlme::lme(y ~ 1, random = ~1 | day/run)`` and base R
``aov(y ~ day/run)`` mean squares —
``tests/variance_components/r_reference/variance_components.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.variance_components import variance_components

Y = np.array([99.285, 100.439, 100.111, 99.708, 99.191, 99.602, 101.281, 101.800, 101.416,
              102.887, 101.707, 102.330, 98.872, 98.190, 98.032, 99.167, 98.919, 98.579,
              100.697, 100.163, 100.619, 100.284, 100.681, 101.080, 100.871, 101.465,
              100.523, 100.487, 99.949, 100.581, 100.768, 100.630, 100.594, 100.717,
              100.759, 99.439])
DAY = np.repeat(np.arange(1, 7), 6)
RUN = np.tile(np.repeat([1, 2], 3), 6)  # run labels repeat across days: nesting is implied
FACTORS = {"day": DAY, "run": RUN}
ANOVA_R = (1.1178238, 0.075334713, 0.19097294)


def _variances(r):
    return [c.variance for c in r.components]


# --- normal cases --------------------------------------------------------------

def test_anova_matches_r_aov():
    r = variance_components(Y, FACTORS, method="anova")
    assert _variances(r) == pytest.approx(ANOVA_R, rel=1e-7)
    assert r.repeatability_ci == pytest.approx((0.34122552, 0.60793978), rel=1e-7)
    assert r.intermediate_precision_ci == pytest.approx((0.77341858, 2.435476), rel=1e-7)
    assert r.total_df == pytest.approx(6.7595045, rel=1e-7)
    assert r.balanced


def test_reml_matches_nlme():
    r = variance_components(Y, FACTORS)
    assert _variances(r) == pytest.approx((1.117822889, 0.07533470191, 0.1909729754), rel=5e-6)
    assert r.repeatability_ci is None  # REML gives point estimates only


def test_reml_equals_anova_on_balanced_data():
    reml = variance_components(Y, FACTORS)
    anova = variance_components(Y, FACTORS, method="anova")
    assert _variances(reml) == pytest.approx(_variances(anova), rel=2e-6)


def test_reml_unbalanced_matches_nlme():
    keep = np.ones(Y.size, bool)
    keep[[1, 8, 9, 19, 32]] = False  # R rows 2, 9, 10, 20, 33
    r = variance_components(Y[keep], {"day": DAY[keep], "run": RUN[keep]})
    assert not r.balanced
    assert _variances(r) == pytest.approx((1.107190069, 0.02581600949, 0.1829244813), rel=1e-4)


def test_precision_summary_quantities():
    r = variance_components(Y, FACTORS, method="anova")
    assert r.total_variance == pytest.approx(sum(ANOVA_R), rel=1e-7)
    assert r.intermediate_precision_sd == pytest.approx(np.sqrt(sum(ANOVA_R)), rel=1e-7)
    assert r.repeatability_sd == pytest.approx(np.sqrt(ANOVA_R[2]), rel=1e-7)
    assert sum(c.percent_of_total for c in r.components) == pytest.approx(100)
    assert r.component("run").cv_percent == pytest.approx(100 * np.sqrt(ANOVA_R[1]) / Y.mean())


def test_single_factor_design():
    r = variance_components(Y, {"day": DAY}, method="anova")
    assert [c.name for c in r.components] == ["day", "residual"]


# --- edge cases ------------------------------------------------------------------

def test_negative_anova_estimate_is_truncated_and_reported():
    # no real day or run effect, so a moment estimate goes negative for some seeds
    found = False
    for seed in range(40):
        y = 100 + np.random.default_rng(seed).normal(0, 1, 36)
        r = variance_components(y, FACTORS, method="anova")
        neg = [c for c in r.components if c.raw_variance < 0]
        if neg:
            found = True
            assert neg[0].variance == 0.0
            assert any("negative" in w for w in r.warnings)
            break
    assert found


@pytest.mark.filterwarnings("ignore:boundary \\(singular\\) fit:RuntimeWarning")
def test_singular_reml_fit_warns():
    """pystatistics warns at fit time; the result must carry its own warning too."""
    for seed in range(40):
        y = 100 + np.random.default_rng(seed).normal(0, 1, 36)
        r = variance_components(y, FACTORS)
        if r.warnings:
            assert "singular" in r.warnings[0]
            return
    pytest.fail("no singular fit found in 40 null datasets")


# --- failure cases ---------------------------------------------------------------

def test_anova_refuses_unbalanced_data():
    with pytest.raises(ValidationError, match="balanced"):
        variance_components(Y[1:], {"day": DAY[1:], "run": RUN[1:]}, method="anova")


@pytest.mark.parametrize("factors, match", [
    ({}, "non-empty dict"),
    ([DAY], "non-empty dict"),
    ({"day": DAY[:-1]}, "36 entries"),
    ({"residual": DAY}, "reserved"),
    ({"day": np.ones(36)}, "at least 2 levels"),
    ({"obs": np.arange(36)}, "replicates are needed"),
])
def test_invalid_factors_raise(factors, match):
    with pytest.raises(ValidationError, match=match):
        variance_components(Y, factors)


def test_invalid_options_raise():
    with pytest.raises(ValidationError, match="method"):
        variance_components(Y, FACTORS, method="ml")
    with pytest.raises(ValidationError, match="conf_level"):
        variance_components(Y, FACTORS, conf_level=95)
    with pytest.raises(ValidationError, match="unknown component"):
        variance_components(Y, FACTORS).component("analyst")
