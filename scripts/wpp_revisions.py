from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VINTAGES = ROOT / "data" / "wpp_revisions_20_24.csv.gz"
WPP2008_PROJ = ROOT / "data" / "wpp2008_projection_20_24.csv.gz"

ALL_VINTAGES = [2008, 2010, 2012, 2015, 2017, 2019, 2022, 2024]
PUBLISHED = {2008: 2009, 2010: 2011, 2012: 2013, 2015: 2015, 2017: 2017,
             2019: 2019, 2022: 2022, 2024: 2024}
ENRL_LAG = 1


def load_vintages() -> pd.DataFrame:
    v = pd.read_csv(VINTAGES)
    p = pd.read_csv(WPP2008_PROJ)
    p = p[(p.vintage == 2008) & (p.year > 2010)]
    out = pd.concat([v, p[v.columns]], ignore_index=True)
    assert not out.duplicated(["vintage", "country_code", "year", "age_group"]).any(), \
        "duplicates after adding the WPP 2008 projection"
    return out


def vintage_for(origin: int, lag: int = ENRL_LAG) -> int:
    return max(v for v in ALL_VINTAGES if PUBLISHED[v] <= origin + lag)


def annual_population(vint: pd.DataFrame, method: str = "loglinear") -> dict:
    out: dict[int, pd.DataFrame] = {}
    for v, g in vint.groupby("vintage"):
        w = g.pivot(index="year", columns="country_code", values="pop")
        w = w.reindex(range(int(w.index.min()), int(w.index.max()) + 1))
        if method == "loglinear":
            filled = np.exp(np.log(w).interpolate(method="index", limit_area="inside"))
        elif method == "pchip":
            filled = w.interpolate(method="pchip", limit_area="inside")
        else:
            raise ValueError(method)
        out[int(v)] = filled
    return out


def pop_at(pops: dict, vintage: int, country: int, year: int) -> float:
    w = pops.get(vintage)
    if w is None or country not in w.columns or year not in w.index:
        return np.nan
    val = w.at[year, country]
    return float(val) if pd.notna(val) and val > 0 else np.nan
