from __future__ import annotations

import numpy as np
from statsmodels.tsa.stattools import kpss

MAX_D = 2
PQ_MAX = 2
ARIMA_TREND = {0: "c", 1: "t", 2: "n"}


def ndiffs_kpss(y: np.ndarray) -> int:
    def rejects(x: np.ndarray) -> bool | None:
        try:
            stat, _, _, crit = kpss(x, regression="c", nlags="auto")
        except Exception:
            return None
        return bool(stat > crit["5%"])

    x = np.asarray(y, dtype=float)
    d = 0
    if np.all(x == x[0]):
        return d
    dodiff = rejects(x)
    if dodiff is None:
        return d
    while dodiff and d < MAX_D:
        d += 1
        x = np.diff(x)
        if np.all(x == x[0]):
            return d
        dodiff = rejects(x)
        if dodiff is None:
            return d - 1
    return d
