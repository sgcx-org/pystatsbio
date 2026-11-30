"""Boundary validation helpers shared by the quality/CMC modules.

Each helper either returns a clean float64 array / scalar or raises
``ValidationError`` naming the offending argument (Rule 1: fail loud).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import ValidationError


def finite_1d(name: str, values: object, *, min_len: int = 1) -> NDArray[np.float64]:
    """Return ``values`` as a 1-D finite float64 array of at least ``min_len``."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValidationError(f"{name} needs at least {min_len} values, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValidationError(f"{name} contains {bad} missing or non-finite value(s)")
    return arr


def probability(name: str, value: float) -> float:
    """Return ``value`` if it lies strictly inside (0, 1)."""
    v = float(value)
    if not (0.0 < v < 1.0) or math.isnan(v):
        raise ValidationError(f"{name} must be in (0, 1), got {value}")
    return v


def finite_scalar(name: str, value: float) -> float:
    """Return ``value`` as a finite float."""
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a number: {exc}") from exc
    if not math.isfinite(v):
        raise ValidationError(f"{name} must be finite, got {value}")
    return v


def choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    """Return ``value`` if it is one of ``allowed``."""
    if value not in allowed:
        raise ValidationError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def labels_1d(name: str, values: object, n: int) -> NDArray[np.object_]:
    """Return group labels as a 1-D object array of length ``n`` with no missing."""
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1 or arr.size != n:
        raise ValidationError(f"{name} must be 1-D with {n} entries, got shape {arr.shape}")
    for v in arr:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            raise ValidationError(f"{name} contains missing labels")
    return arr
