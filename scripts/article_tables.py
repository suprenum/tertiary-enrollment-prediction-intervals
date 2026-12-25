import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import intervals as BI
import extended_methods as R

OUT = ROOT / "results"


def diff(d: pd.DataFrame, a: str, b: str, w: np.ndarray) -> tuple:
    return R.clustered((d[a] - d[b]).to_numpy(float), w, d.country_code,
                       d.target)


def pool_variants() -> pd.DataFrame:
    x = pd.read_csv(OUT / "forecasts_intervals.csv.gz")
    base = x[[c for c in x.columns if not c.startswith("E_")]]
    err = BI.errors_long(base)
    origins = sorted(base.origin.unique())
    glob = BI.add_scores(x)
    sens = pd.read_csv(OUT / "T_sensitivity.csv")
    rows = []
    for var, label, kw in [
            ("pool: equal weights per country", "Countries weighted equally in the archive",
             dict(weights="country")),
            ("pool: same region", "Archive from the same continent",
             dict(group="area"))]:
        q = BI.pool_quantiles(err, origins, **kw)
        z = BI.add_scores(BI.attach_empirical(base, q, group=kw.get("group")))
        z = z[BI.common_sample(z)]
        w = R.cw(z)
        s = sens[sens.variant == var].set_index("method")
        for m in ("P-damped", "E-damped", "E-naive", "E-coh"):
            assert len(z) == s.loc[m, "n"], (var, m)
            assert abs(R.wmean(z[f"msis95_{m}"], w)
                       - s.loc[m, "msis95_mean"]) < 1e-6, (var, m)
            assert abs(100 * R.wmean(z[f"hit95_{m}"], w)
                       - s.loc[m, "cov95"]) < 1e-6, (var, m)
        r = dict(variant=label, n=len(z), countries=z.country_code.nunique(),
                 coh_cov95=s.loc["E-coh", "cov95"],
                 P_cov95=s.loc["P-damped", "cov95"],
                 Ed_cov95=s.loc["E-damped", "cov95"])
        r["C1_delta"], r["C1_se"], r["C1_p"] = diff(
            z, "msis95_E-damped", "msis95_P-damped", w)
        r["C4_delta"], r["C4_se"], r["C4_p"] = diff(
            z, "msis95_E-coh", "msis95_E-naive", w)
        g = glob.set_index(["country_code", "origin", "h"]).loc[
            pd.MultiIndex.from_frame(z[["country_code", "origin", "h"]])
        ].reset_index()
        r["C1_global"], r["C1_global_se"], r["C1_global_p"] = diff(
            g, "msis95_E-damped", "msis95_P-damped", w)
        r["Ed_cov95_global"] = 100 * R.wmean(g["hit95_E-damped"], w)
        rows.append(r)
    return pd.DataFrame(rows)


def thirds() -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_csv(OUT / "R2_forecasts.csv.gz")
    ok = x.in_eval_r2 & R.defined(x, [f"E-{m}" for m in R.E_MODELS], "G")
    z = x[ok].copy()
    z = R.score(z, ["E-coh"], "E")
    z = R.score(z, ["E-coh"], "G", "·G")
    ref = pd.read_csv(OUT / "R2_groups.csv")
    rows = []
    for g in [*sorted(z.group.dropna().unique()), "All"]:
        d = z if g == "All" else z[z.group == g]
        w = R.cw(d)
        r = dict(group=g, n=len(d), countries=d.country_code.nunique())
        for sfx, nm in [("", "global"), ("·G", "third")]:
            for k in ("hit95", "below95", "above95", "hit80"):
                r[f"{k}_{nm}"] = 100 * R.wmean(d[f"{k}|E-coh{sfx}"], w)
            r[f"msis95_{nm}"] = R.wmean(d[f"msis95|E-coh{sfx}"], w)
        r["delta"], r["se"], r["p"] = diff(d, "msis95|E-coh·G", "msis95|E-coh", w)
        r["dcov95"], r["dcov95_se"], r["dcov95_p"] = diff(
            d, "hit95|E-coh·G", "hit95|E-coh", w)
        rows.append(r)
    return pd.DataFrame(rows), ref


def main() -> None:
    pv = pool_variants()
    r4 = pd.read_csv(OUT / "R4_robustness.csv")
    keep = ["variant", "n", "countries", "coh_cov95", "P_cov95", "Ed_cov95",
            "C1_delta", "C1_se", "C1_p", "C4_delta", "C4_se", "C4_p"]
    rob = pd.concat([r4[~r4.variant.str.startswith("Pool ")][keep], pv],
                    ignore_index=True)
    rob.to_csv(OUT / "A_robustness.csv", index=False, float_format="%.10g")
    th, ref = thirds()
    th.to_csv(OUT / "A_thirds.csv", index=False, float_format="%.10g")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("Sensitivity (n and countries are in the table):")
    print(rob.round(3).to_string())
    print("\nBy third of participation, cohort model:")
    print(th.round(3).to_string())
    print("\nCheck against R2_groups (E-coh):")
    print(ref[ref.method.astype(str).str.startswith("E-coh")].round(2)
          .to_string())


if __name__ == "__main__":
    main()
