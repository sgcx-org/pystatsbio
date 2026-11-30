"""
PyStatsBio: Biotech and pharmaceutical statistical computing for Python.

Built on top of pystatistics for the general statistical computing layer.
PyStatsBio provides domain-specific methods for the drug development pipeline:
dose-response modeling, sample size/power, diagnostic accuracy, pharmacokinetics,
and quality/CMC statistics (stability, equivalence, tolerance intervals, process
control, variance components).

Usage:
    from pystatsbio import power, doseresponse, diagnostic, pk
"""

__version__ = "4.0.3"
__author__ = "Hai-Shuo"
__email__ = "contact@sgcx.org"

from pystatsbio import (
    diagnostic,
    doseresponse,
    epi,
    equivalence,
    gee,
    meta,
    pk,
    power,
    process_control,
    stability,
    tolerance,
    variance_components,
)

__all__ = [
    "__version__",
    "power",
    "doseresponse",
    "diagnostic",
    "pk",
    "epi",
    "meta",
    "gee",
    "stability",
    "equivalence",
    "tolerance",
    "process_control",
    "variance_components",
]
