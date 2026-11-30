"""Shared ``…Solution`` envelope base for pystatsbio result classes.

Every public return wraps a frozen ``…Params`` payload in
``pystatistics.core.result.Result`` and exposes the uniform metadata accessors
(``.backend_name`` / ``.timing`` / ``.warnings`` / ``.info``) plus ``summary()``
and ``_repr_html_`` (``pystatsbio/CONVENTIONS.md`` B2). This base supplies the
metadata half once; subclasses add a read-only property per payload field and a
``summary()``.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from pystatistics.core.result import Result, SolutionReprMixin

P = TypeVar("P")


class ParamsSolution(SolutionReprMixin, Generic[P]):
    """Base for a Solution wrapping ``Result[P]``.

    Subclasses must implement ``summary()`` (required by
    :class:`SolutionReprMixin`) and expose each payload field as a property.
    """

    def __init__(self, result: Result[P]) -> None:
        self._result = result

    @property
    def backend_name(self) -> str:
        return self._result.backend_name

    @property
    def timing(self) -> dict[str, float] | None:
        return self._result.timing

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._result.warnings

    @property
    def info(self) -> dict:
        return self._result.info

    @property
    def _p(self) -> P:
        return self._result.params


def cpu_result(params: P, info: dict, warnings: tuple[str, ...] = ()) -> Result[P]:
    """Build the ``Result`` envelope for a CPU-only (float64) computation."""
    return Result(
        params=params, info=info, timing=None, backend_name="cpu", warnings=warnings
    )
