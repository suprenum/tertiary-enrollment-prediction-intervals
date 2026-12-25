from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    v = pd.read_csv(ROOT / "data" / "uis_enrollment_versions.csv.gz")
    rows = []
    for (ver, rel), g in v.groupby(["version", "release"]):
        year = int(rel[:4])
        last = g.groupby("geoUnit").year.max()
        last = last[last >= year - 10]
        lag = year - last
        rows.append(dict(version=ver, release=rel, countries=len(last),
                         lag1_n=int((lag <= 1).sum()),
                         lag1=float((lag <= 1).mean() * 100),
                         lag2=float((lag == 2).mean() * 100),
                         lag3plus=float((lag >= 3).mean() * 100),
                         median_last=float(last.median())))
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "uis_lag.csv", index=False)
    print("Share of countries by lag of the last reported year, %:")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
