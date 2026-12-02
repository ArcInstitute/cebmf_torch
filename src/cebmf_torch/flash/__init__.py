"""flashier-style empirical Bayes matrix factorization on PyTorch.

See :class:`Flash` and :func:`flash`.
"""

from .ebnm import (
    EBNM,
    EBNMResult,
    GroupPrior,
    Normal,
    NormalScaleMixture,
    PointExponential,
    PointLaplace,
    PointNormal,
    get_prior,
    set_compile,
)
from .flash import Flash, FlashResult, flash

__all__ = [
    "EBNM",
    "EBNMResult",
    "Flash",
    "FlashResult",
    "GroupPrior",
    "Normal",
    "NormalScaleMixture",
    "PointExponential",
    "PointLaplace",
    "PointNormal",
    "flash",
    "get_prior",
    "set_compile",
]
