"""Joint least-squares fits of two LL.4 curves (reference + test).

Two models are fitted to the stacked data with one common residual variance:

* **full** (8 parameters): each curve has its own ``hill``, ``bottom``, ``top``
  and ``log ec50``;
* **parallel** (5 parameters): shared ``hill``, ``bottom``, ``top`` and
  ``log ec50_ref``, plus ``log_rp`` with ``log ec50_test = log ec50_ref - log_rp``
  so that ``rp = ec50_ref / ec50_test`` (> 1: the test is more potent).

The covariance is the Gauss-Newton form ``s²·(JᵀJ)⁻¹`` with
``s² = RSS/(n − p)`` — what R ``nls()`` / ``vcov()`` report for the same model.

Internal module: inputs are validated by the public caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import ConvergenceError, NumericalError
from scipy.optimize import least_squares

from pystatsbio.doseresponse._models import _safe_log_dose


@dataclass(frozen=True)
class JointFit:
    """Parameter vector, covariance and fit statistics of one joint model."""

    theta: NDArray[np.float64]
    cov: NDArray[np.float64]
    rss: float
    df_resid: int


def _ll4_parts(log_dose, hill, bottom, top, log_ec50):
    """Model value and derivatives w.r.t. (hill, bottom, top, log_ec50)."""
    with np.errstate(over="ignore", invalid="ignore"):
        z = -hill * (log_dose - log_ec50)
        u = 1.0 / (1.0 + np.exp(z))
        w = u * (1.0 - u)
        d_hill = np.where(np.isfinite(log_dose), (top - bottom) * w * (log_dose - log_ec50), 0.0)
        d_loge = np.where(np.isfinite(log_dose), -(top - bottom) * w * hill, 0.0)
    value = bottom + (top - bottom) * u
    return value, np.column_stack([d_hill, 1.0 - u, u, d_loge])


def _full_model(theta, log_dose, is_test):
    ref, tst = theta[:4], theta[4:]
    fr, jr = _ll4_parts(log_dose, *ref)
    ft, jt = _ll4_parts(log_dose, *tst)
    value = np.where(is_test, ft, fr)
    jac = np.zeros((log_dose.size, 8))
    jac[~is_test, :4] = jr[~is_test]
    jac[is_test, 4:] = jt[is_test]
    return value, jac


def _parallel_model(theta, log_dose, is_test):
    hill, bottom, top, log_e_ref, log_rp = theta
    log_e = np.where(is_test, log_e_ref - log_rp, log_e_ref)
    value, j4 = _ll4_parts(log_dose, hill, bottom, top, log_e)
    jac = np.column_stack([j4[:, 0], j4[:, 1], j4[:, 2], j4[:, 3],
                           np.where(is_test, -j4[:, 3], 0.0)])
    return value, jac


_MODELS = {"full": (_full_model, 8), "parallel": (_parallel_model, 5)}


def fit_joint(kind: str, dose: NDArray, response: NDArray, is_test: NDArray,
              start: NDArray) -> JointFit:
    """Fit the ``kind`` ('full' | 'parallel') model by Levenberg-Marquardt."""
    model, n_par = _MODELS[kind]
    log_dose = _safe_log_dose(dose)

    def resid(theta):
        return model(theta, log_dose, is_test)[0] - response

    def jac(theta):
        return model(theta, log_dose, is_test)[1]

    sol = least_squares(resid, start, jac=jac, method="lm", xtol=1e-12,
                        ftol=1e-12, gtol=1e-12, max_nfev=20000)
    if not sol.success:
        raise ConvergenceError(
            f"{kind} two-curve LL.4 fit did not converge: {sol.message}",
            iterations=int(sol.nfev), reason=str(sol.message),
        )
    j = jac(sol.x)
    rss = float(np.sum(sol.fun**2))
    df_resid = int(response.size - n_par)
    jtj = j.T @ j
    if np.linalg.matrix_rank(jtj) < n_par:
        raise NumericalError(
            f"{kind} two-curve LL.4 fit is not identifiable (rank-deficient Jacobian); "
            "the doses do not span both asymptotes of each curve"
        )
    cov = (rss / df_resid) * np.linalg.inv(jtj)
    return JointFit(theta=sol.x, cov=cov, rss=rss, df_resid=df_resid)
