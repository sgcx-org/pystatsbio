"""Tests for ICH Q1E shelf-life estimation (stability/_shelf_life.py).

Reference numbers come from base R ``lm()`` / ``anova()`` /
``predict(se.fit = TRUE)`` + ``uniroot()``:
``tests/stability/r_reference/shelf_life.R`` (8 significant figures).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from pystatistics.core.exceptions import NumericalError, ValidationError

from pystatsbio.stability import shelf_life

_CSV = Path(__file__).parent / "r_reference" / "stability_potency.csv"
_ROWS = list(csv.DictReader(_CSV.open()))
MONTH = np.array([float(r["month"]) for r in _ROWS])
POTENCY = np.array([float(r["potency_pct_label_claim"]) for r in _ROWS])
LOT = [r["lot"] for r in _ROWS]

M3 = np.tile(np.repeat([0, 3, 6, 9, 12, 18], 2), 3).astype(float)
B3 = np.repeat(["A", "B", "C"], 12)
Y_COMMON = np.array([101.07, 100.82, 100.41, 99.70, 100.73, 100.50, 99.54, 99.92, 99.30,
                     99.01, 98.64, 98.19, 98.88, 98.72, 98.71, 98.52, 98.29, 97.89, 97.69,
                     97.34, 97.49, 97.27, 96.42, 96.44, 100.15, 100.77, 100.77, 99.48, 98.99,
                     99.07, 99.44, 99.20, 99.08, 98.95, 97.87, 97.90])
Y_POOLED = np.array([100.07, 99.82, 99.41, 98.70, 99.73, 99.50, 98.54, 98.92, 98.30, 98.01,
                     97.64, 97.19, 99.88, 99.72, 99.71, 99.52, 99.29, 98.89, 98.69, 98.34,
                     98.49, 98.27, 97.42, 97.44, 99.65, 100.27, 100.27, 98.98, 98.49, 98.57,
                     98.94, 98.70, 98.58, 98.45, 97.37, 97.40])


# --- normal cases: agreement with R ---------------------------------------------

def test_separate_lines_one_sided_matches_r():
    r = shelf_life(MONTH, POTENCY, LOT, lower_spec=95)
    assert r.model == "separate"
    assert r.slope_test.f_statistic == pytest.approx(7.3524649, rel=1e-6)
    assert r.slope_test.p_value == pytest.approx(0.0021015593, rel=1e-5)
    assert r.intercept_test is None
    crossings = [b.crossing_month for b in r.batches]
    assert crossings == pytest.approx([27.418165, 26.490058, 17.463981], rel=1e-6)
    assert r.residual_std == pytest.approx(0.42347911, rel=1e-6)
    assert (r.shelf_life, r.limiting_batch, r.limited_by) == (
        pytest.approx(17.463981, rel=1e-6), "DS-2403", "crossing")
    assert r.bound_sidedness == "one-sided"


def test_two_sided_spec_uses_two_sided_bound_matches_r():
    r = shelf_life(MONTH, POTENCY, LOT, lower_spec=90, upper_spec=105)
    assert r.bound_sidedness == "two-sided"
    assert [b.crossing_month for b in r.batches] == pytest.approx(
        [50.540795, 45.279259, 34.700935], rel=1e-6)
    assert r.shelf_life == pytest.approx(34.700935, rel=1e-6)  # below the 36-month cap


def test_common_slope_model_matches_r():
    r = shelf_life(M3, Y_COMMON, B3, lower_spec=95)
    assert r.model == "common_slope"
    assert r.slope_test.p_value == pytest.approx(0.99643737, rel=1e-6)
    assert r.intercept_test.f_statistic == pytest.approx(112.9306, rel=1e-6)
    assert [b.crossing_month for b in r.batches] == pytest.approx(
        [39.691808, 26.25908, 36.277699], rel=1e-6)
    assert len({b.slope for b in r.batches}) == 1


def test_pooled_model_matches_r_and_is_capped():
    r = shelf_life(M3, Y_POOLED, B3, lower_spec=95)
    assert r.model == "pooled"
    assert r.intercept_test.p_value == pytest.approx(0.99350792, rel=1e-6)
    assert r.crossing_month == pytest.approx(33.206483, rel=1e-6)
    # 18 months of data: Q1E cap is min(2 x 18, 18 + 12) = 30 < 33.2
    assert (r.extrapolation_limit, r.shelf_life, r.limited_by) == (30.0, 30.0, "extrapolation")


def test_confidence_bounds_reproduce_the_crossing():
    r = shelf_life(MONTH, POTENCY, LOT, lower_spec=95)
    _, lower, _ = r.confidence_bounds("DS-2403", [r.shelf_life])
    assert lower[0] == pytest.approx(95.0, abs=1e-8)


def test_poolability_alpha_changes_the_model():
    default = shelf_life(M3, Y_COMMON, B3, lower_spec=95, poolability_alpha=0.25)
    assert default.model == "common_slope"
    # an absurdly strict level keeps pooling the intercepts too
    assert shelf_life(M3, Y_COMMON, B3, lower_spec=95, poolability_alpha=1e-20).model == "pooled"


def test_upper_spec_for_an_increasing_attribute():
    impurity = 0.1 + 0.02 * M3 + np.random.default_rng(5).normal(0, 0.01, M3.size)
    r = shelf_life(M3, impurity, B3, upper_spec=0.5)
    assert 0 < r.crossing_month < 20


# --- edge cases ------------------------------------------------------------------

def test_single_batch_has_no_poolability_tests():
    keep = B3 == "A"
    r = shelf_life(M3[keep], Y_POOLED[keep], B3[keep], lower_spec=95)
    assert r.model == "pooled" and r.slope_test is None and r.intercept_test is None


def test_flat_attribute_never_crosses():
    r = shelf_life(M3, 100 + np.random.default_rng(6).normal(0, 0.1, M3.size), B3, lower_spec=90)
    assert r.crossing_month == float("inf")
    assert r.limited_by == "extrapolation" and r.shelf_life == 30.0


def test_out_of_spec_at_release_warns_and_returns_zero():
    r = shelf_life(MONTH, POTENCY, LOT, lower_spec=101)
    assert r.shelf_life == 0.0
    assert any("month 0" in w for w in r.warnings)


def test_numeric_batch_labels_are_accepted():
    r = shelf_life(M3, Y_COMMON, np.repeat([2401, 2402, 2403], 12), lower_spec=95)
    assert [b.batch for b in r.batches] == ["2401", "2402", "2403"]


# --- failure cases ---------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    ({}, "lower_spec, upper_spec, or both"),
    ({"lower_spec": 105, "upper_spec": 95}, "below upper_spec"),
    ({"lower_spec": float("nan")}, "finite"),
    ({"lower_spec": 95, "conf_level": 0}, "conf_level"),
    ({"lower_spec": 95, "poolability_alpha": 1.5}, "poolability_alpha"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        shelf_life(MONTH, POTENCY, LOT, **kwargs)


def test_invalid_data_raise():
    with pytest.raises(ValidationError, match="same length"):
        shelf_life(MONTH[:-1], POTENCY, LOT, lower_spec=95)
    with pytest.raises(ValidationError, match=">= 0"):
        shelf_life(-MONTH, POTENCY, LOT, lower_spec=95)
    with pytest.raises(ValidationError, match="missing labels"):
        shelf_life(MONTH, POTENCY, [None] + LOT[1:], lower_spec=95)
    with pytest.raises(ValidationError, match="after 0"):
        shelf_life(np.zeros(5), np.ones(5), ["A"] * 5, lower_spec=95)


def test_batch_with_one_time_point_is_not_estimable():
    month = np.concatenate([M3[:12], [0.0, 0.0]])
    batch = np.concatenate([B3[:12], ["Z", "Z"]])
    y = np.concatenate([Y_COMMON[:12], [100.0, 100.2]])
    with pytest.raises(NumericalError, match="two or more distinct times"):
        shelf_life(month, y, batch, lower_spec=95)


def test_unknown_batch_in_bounds_raises():
    r = shelf_life(MONTH, POTENCY, LOT, lower_spec=95)
    with pytest.raises(ValidationError, match="unknown batch"):
        r.confidence_bounds("DS-9999", [0])
