"""Tests for capability indices (process_control/_capability.py).

Reference numbers: base R recomputation of the same formulas —
``tests/process_control/r_reference/process_control.R`` (10 significant figures).
"""

from __future__ import annotations

import numpy as np
import pytest
from pystatistics.core.exceptions import ValidationError

from pystatsbio.process_control import capability
from tests.process_control.test_charts import SUB, X


def test_individuals_capability_matches_r():
    r = capability(X, lower_spec=8.5, upper_spec=11.5)
    assert (r.cp, r.cpk) == pytest.approx((1.178542783, 1.178542783), rel=1e-8)
    assert (r.pp, r.ppk) == pytest.approx((1.112188967, 1.112188967), rel=1e-8)
    assert r.pp_ci == pytest.approx((0.8661668431, 1.357717154), rel=1e-8)
    assert r.ppk_ci == pytest.approx((0.8446248487, 1.379753086), rel=1e-8)
    assert r.ppm_below + r.ppm_above == pytest.approx(848.2001133, rel=1e-8)
    assert r.normality_p_value == pytest.approx(0.7236329419, rel=1e-6)
    assert r.warnings == ()


def test_subgrouped_within_sigma_matches_r():
    r = capability(X, lower_spec=8.5, upper_spec=11.5, subgroups=SUB)
    assert r.cp == pytest.approx(1.205830061, rel=1e-8)
    assert r.pp == pytest.approx(1.112188967, rel=1e-8)  # overall sigma is unchanged


def test_one_sided_spec_has_no_cp_or_pp():
    r = capability(X, lower_spec=8.5)
    assert r.cp is None and r.pp is None and r.pp_ci is None and r.ppm_above is None
    assert r.cpk == pytest.approx((X.mean() - 8.5) / (3 * r.sigma_within))


def test_off_center_process_has_cpk_below_cp():
    r = capability(X + 0.8, lower_spec=8.5, upper_spec=11.5)
    assert r.cpk < r.cp


def test_non_normal_data_warn():
    skewed = np.random.default_rng(15).exponential(1.0, 200)
    r = capability(skewed, upper_spec=6)
    assert any("Shapiro-Wilk" in w for w in r.warnings)


def test_ppk_interval_coverage_by_simulation():
    rng = np.random.default_rng(16)
    true_ppk, hits = (11.5 - 10) / (3 * 0.5), 0
    for _ in range(400):
        r = capability(rng.normal(10, 0.5, 50), lower_spec=8.5, upper_spec=11.5)
        hits += r.ppk_ci[0] < true_ppk < r.ppk_ci[1]
    assert 0.91 <= hits / 400 <= 0.98


@pytest.mark.parametrize("kwargs, match", [
    ({}, "lower_spec, upper_spec, or both"),
    ({"lower_spec": 12, "upper_spec": 8}, "below upper_spec"),
    ({"lower_spec": 8, "conf_level": 2}, "conf_level"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        capability(X, **kwargs)


def test_invalid_data_raise():
    with pytest.raises(ValidationError, match="no variation"):
        capability(np.ones(10), lower_spec=0)
    with pytest.raises(ValidationError, match="at least 3"):
        capability([1.0, 2.0], lower_spec=0)
