"""Nelson run rules for a plotted statistic with center line and sigma.

Rule numbering follows Nelson (1984), as used by most SPC software:

1. one point more than 3σ from the center line;
2. nine points in a row on the same side of the center line;
3. six points in a row steadily increasing or decreasing;
4. fourteen points in a row alternating up and down;
5. two of three points more than 2σ from the center, same side;
6. four of five points more than 1σ from the center, same side;
7. fifteen points in a row within 1σ of the center (either side);
8. eight points in a row more than 1σ from the center (either side).

Each violation is reported at the index of the point that completes the
pattern (0-based), so a long run flags every point from where it first
qualifies onward.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pystatistics.core.exceptions import ValidationError

RULES = (1, 2, 3, 4, 5, 6, 7, 8)


def _runs(flags: NDArray[np.bool_], length: int) -> list[int]:
    """Indices ending a run of ``length`` consecutive True flags."""
    out, count = [], 0
    for i, f in enumerate(flags):
        count = count + 1 if f else 0
        if count >= length:
            out.append(i)
    return out


def _k_of_m(flags: NDArray[np.bool_], k: int, m: int) -> list[int]:
    """Indices i where at least k of points i-m+1..i are flagged and i is flagged."""
    out = []
    for i in range(m - 1, flags.size):
        if flags[i] and np.count_nonzero(flags[i - m + 1:i + 1]) >= k:
            out.append(i)
    return out


def check_rules(values: NDArray, center: float, sigma: float,
                rules: tuple[int, ...]) -> dict[int, tuple[int, ...]]:
    """Violations of each requested rule: ``{rule: (indices...)}``."""
    z = (values - center) / sigma
    diff = np.diff(values)
    found: dict[int, list[int]] = {}
    for rule in rules:
        if rule == 1:
            idx = list(np.nonzero(np.abs(z) > 3)[0])
        elif rule == 2:
            idx = sorted(_runs(z > 0, 9) + _runs(z < 0, 9))
        elif rule == 3:
            # six points steadily rising/falling = five consecutive same-sign steps
            idx = [i + 1 for i in sorted(_runs(diff > 0, 5) + _runs(diff < 0, 5))]
        elif rule == 4:
            alt = np.sign(diff[1:]) * np.sign(diff[:-1]) < 0
            idx = [i + 2 for i in _runs(alt, 12)]  # 14 points = 12 sign alternations
        elif rule == 5:
            idx = sorted(_k_of_m(z > 2, 2, 3) + _k_of_m(z < -2, 2, 3))
        elif rule == 6:
            idx = sorted(_k_of_m(z > 1, 4, 5) + _k_of_m(z < -1, 4, 5))
        elif rule == 7:
            idx = _runs(np.abs(z) < 1, 15)
        elif rule == 8:
            idx = _runs(np.abs(z) > 1, 8)
        else:
            raise ValidationError(f"rules must be drawn from {RULES}, got {rule!r}")
        found[rule] = tuple(int(i) for i in idx)
    return found


def validate_rules(rules) -> tuple[int, ...]:
    """Return ``rules`` as a sorted tuple of distinct Nelson rule numbers."""
    try:
        out = tuple(sorted({int(r) for r in rules}))
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"rules must be drawn from {RULES}") from exc
    if not out or any(r not in RULES for r in out):
        raise ValidationError(f"rules must be a non-empty subset of {RULES}, got {rules!r}")
    return out
