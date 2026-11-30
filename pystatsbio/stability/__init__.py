"""
Stability analysis for shelf-life determination (ICH Q1E).

Regression of a stability-indicating attribute on time with batch poolability
testing, confidence bounds of the mean, and the earliest specification
crossing as the shelf-life estimate.

Validates against: R ``lm()`` / ``anova()`` / ``predict()``.
"""

from pystatsbio.stability._ancova import NestedTest
from pystatsbio.stability._common import BatchShelfLife, ShelfLifeParams, ShelfLifeSolution
from pystatsbio.stability._shelf_life import shelf_life

__all__ = [
    "BatchShelfLife",
    "NestedTest",
    "ShelfLifeParams",
    "ShelfLifeSolution",
    "shelf_life",
]
