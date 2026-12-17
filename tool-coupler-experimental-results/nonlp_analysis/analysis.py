"""Paired BFCL accuracy contrasts on scored case IDs."""

import numpy as np
import pandas as pd


def interval(differences: pd.Series, draws: np.ndarray) -> tuple[float, float]:
    """Bootstrap the case-weighted change by resampling whole families.

    :param differences: Per-case change indexed by family, NA if unmatched.
    :param draws: Shared matrix of zero-based family indices.
    :return: Pointwise percentile limits in percentage points.
    """
    families = differences.groupby(level=0, sort=True)
    totals = families.sum().to_numpy()[draws].sum(axis=1)
    counts = families.count().to_numpy()[draws].sum(axis=1)
    low, high = np.percentile(100 * totals / counts, [2.5, 97.5])
    return float(low), float(high)


SEED = 20261215
RESAMPLES = 10_000
