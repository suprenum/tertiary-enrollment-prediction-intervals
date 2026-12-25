#!/usr/bin/env python3
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as BI
import extended_methods as R
import logrw_boosting as B3

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
HORIZONS = BI.HORIZONS
BOUNDS = {"lo95": .025, "lo80": .10, "hi80": .90, "hi95": .975}
E_METHODS = [f"E-{m}" for m in R.E_MODELS]
OMAN = 512


def archives(x: pd.DataFrame, models, lag: int = 0) -> dict[str, pd.DataFrame]:
    err = R.errors(x, models=models)
    origins = sorted(x.origin.unique())
    out = {}
    for m, e_m in err.groupby("model"):
        rows = []
        for h, e in e_m.groupby("h"):
            for org in origins:
                p = e[e.target <= org - lag]
                n, nc = len(p), p.country_code.nunique()
                r = dict(h=h, origin=org, pool_n=n, pool_countries=nc)
                if n >= BI.POOL_MIN_N and nc >= BI.POOL_MIN_COUNTRIES:
                    v = p.q.to_numpy(float)
                    for k, pr in BOUNDS.items():
                        r[f"qE_{k}"] = float(np.quantile(v, pr,
                                                         method="inverted_cdf"))
                    r["mu"], r["sd"] = float(v.mean()), float(v.std(ddof=1))
                rows.append(r)
        out[m] = pd.DataFrame(rows)
    return out


def attach_normal(x: pd.DataFrame, arch: dict[str, pd.DataFrame],
                  tag_e: str = "E", tag_n: str = "N",
                  check: bool = True) -> tuple[pd.DataFrame, float]:
    x = x.copy()
    worst = 0.0
    for m, q in arch.items():
        z = x[["origin", "h"]].merge(q, on=["origin", "h"], how="left")
        f = x[f"f_{m}"].where(x[f"f_{m}"] > 0).to_numpy(float)
        for k, pr in BOUNDS.items():
            e = f * np.exp(z[f"qE_{k}"].to_numpy(float))
            if check:
                old = x[f"E_{m}_{k}"].to_numpy(float)
                assert np.array_equal(np.isnan(e), np.isnan(old)), (m, k)
                ok = ~np.isnan(e)
                rel = np.abs(e[ok] / old[ok] - 1)
                worst = max(worst, float(rel.max()) if ok.any() else 0.0)
            else:
                x[f"{tag_e}_{m}_{k}"] = e
            x[f"{tag_n}_{m}_{k}"] = f * np.exp(z.mu.to_numpy(float)
                                               + norm.ppf(pr) * z.sd.to_numpy(float))
    return x, worst


def msis(d: pd.DataFrame, lo: str, hi: str, level: int) -> np.ndarray:
    a = 1 - level / 100
    L, U, y = d[lo], d[hi], d.actual
    return (((U - L) + 2 / a * (L - y) * (y < L) + 2 / a * (y - U) * (y > U))
            / d.scale).to_numpy(float)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def normal_vs_empirical(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = [(f"N-{m}", f"E-{m}", f"E-{m}·N", False) for m in R.E_MODELS]
    cmp = R.compare(main, pairs)
    w_all = R.cw(main)
    rows = []
    for m in R.E_MODELS:
        for h in list(HORIZONS) + ["All"]:
            sel = (main.h == h).to_numpy() if h != "All" else np.ones(len(main), bool)
            d, w = main[sel], w_all[sel]
            r = dict(model=m, h=h, n=len(d), countries=d.country_code.nunique())
            for tag, sfx in [("E", ""), ("N", "·N")]:
                lab = f"E-{m}{sfx}"
                for lev in (80, 95):
                    r[f"{tag}_cov{lev}"] = 100 * R.wmean(d[f"hit{lev}|{lab}"], w)
                    r[f"{tag}_below{lev}"] = 100 * R.wmean(d[f"below{lev}|{lab}"], w)
                    r[f"{tag}_above{lev}"] = 100 * R.wmean(d[f"above{lev}|{lab}"], w)
                    pre = "E" if tag == "E" else "N"
                    r[f"{tag}_msis{lev}"] = R.wmean(
                        msis(d, f"{pre}_{m}_lo{lev}", f"{pre}_{m}_hi{lev}", lev), w)
                r[f"{tag}_msis95_med"] = BI.wquantile(
                    d[f"msis95|{lab}"].to_numpy(float), w, 0.5)
            c = cmp[(cmp.model == f"E-{m}") & (cmp.h.astype(str) == str(h))].iloc[0]
            assert abs(c.msis_a - r["E_msis95"]) < 1e-8
            assert abs(c.msis_b - r["N_msis95"]) < 1e-8
            r["delta"], r["se_2w"], r["p_2w"] = c.delta, c.se_2w, c.p_2w
            r["dcov95"] = c.dcov95
            dv = (msis(d, f"E_{m}_lo80", f"E_{m}_hi80", 80)
                  - msis(d, f"N_{m}_lo80", f"N_{m}_hi80", 80))
            r["delta80"], r["se80_2w"], r["p80_2w"] = R.clustered(
                dv, w, d.country_code, d.target)
            rows.append(r)
    t = pd.DataFrame(rows)
    a = t[t.h == "All"].copy()
    zb = norm.ppf(1 - 0.05 / (2 * len(a)))
    a["p_holm"] = holm(a.p_2w.to_numpy())
    a["ci_lo"], a["ci_hi"] = a.delta - 1.96 * a.se_2w, a.delta + 1.96 * a.se_2w
    a["ci_bonf_lo"] = a.delta - zb * a.se_2w
    a["ci_bonf_hi"] = a.delta + zb * a.se_2w
    a["z_bonf"] = zb
    return t, a


def groups_by_horizon(zg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for grp in [1.0, 2.0, 3.0, "All"]:
        dg = zg if grp == "All" else zg[zg.group == grp]
        for h in list(HORIZONS) + ["All"]:
            d = dg if h == "All" else dg[dg.h == h]
            if d.empty:
                continue
            w = R.cw(d)
            for pool, sfx in [("global", ""), ("same third", "·G")]:
                lab = f"E-coh{sfx}"
                r = dict(group=grp if grp == "All" else int(grp), h=h,
                         pool=pool, n=len(d),
                         countries=d.country_code.nunique(),
                         target_years=d.target.nunique())
                for lev in (80, 95):
                    cov, se, _ = R.clustered(d[f"hit{lev}|{lab}"], w,
                                             d.country_code, d.target)
                    r[f"cov{lev}"] = 100 * cov
                    r[f"cov{lev}_se2w"] = 100 * se
                    r[f"below{lev}"] = 100 * R.wmean(d[f"below{lev}|{lab}"], w)
                    r[f"above{lev}"] = 100 * R.wmean(d[f"above{lev}|{lab}"], w)
                r["msis95"] = R.wmean(d[f"msis95|{lab}"], w)
                rows.append(r)
    return pd.DataFrame(rows)


def contrast(d: pd.DataFrame, a: str, b: str, w: np.ndarray) -> tuple:
    dv = (d[f"msis95|{a}"] - d[f"msis95|{b}"]).to_numpy(float)
    return R.clustered(dv, w, d.country_code, d.target)


def robustness(main: pd.DataFrame, lagged: pd.DataFrame,
               sens: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(label, d, weights="pair", cohort="E-coh", c14=True):
        w = R.cw(d) if weights == "pair" else np.ones(len(d))
        r = dict(variant=label, n=len(d), countries=d.country_code.nunique(),
                 weights=weights)
        for lev in (80, 95):
            r[f"coh_cov{lev}"] = 100 * R.wmean(d[f"hit{lev}|{cohort}"], w)
        r["coh_msis95"] = R.wmean(d[f"msis95|{cohort}"], w)
        for meth, k in [("P-damped", "P"), ("E-damped", "Ed"), ("E-naive", "En")]:
            r[f"{k}_cov95"] = 100 * R.wmean(d[f"hit95|{meth}"], w)
        if c14:
            for cid, a, b in [("C1", "E-damped", "P-damped"),
                              ("C4", "E-coh", "E-naive")]:
                r[f"{cid}_delta"], r[f"{cid}_se"], r[f"{cid}_p"] = contrast(
                    d, a, b, w)
        rows.append(r)

    add("Main analysis", main)
    add("Equal weight per forecast", main, weights="forecast")
    add("Origins from 2000", main[main.origin >= 2000])
    add("Without outcome years 2020–2022",
        main[~main.target.between(2020, 2022)])
    add("Positive ETS(M,Ad,N) forecasts only", main[main.f_etsm > 0])
    for lag in (0, 1, 2):
        sfx = "" if lag == 0 else f"·L{lag}"
        add(f"Archive lagged {lag} year{'s' if lag != 1 else ''}"
            + (" (subsample)" if lag == 0 else ""), lagged,
            cohort="E-coh" + sfx, c14=False)
        rows[-1]["C4_delta"], rows[-1]["C4_se"], rows[-1]["C4_p"] = contrast(
            lagged, "E-coh" + sfx, "E-naive" + sfx, R.cw(lagged))
    t = pd.DataFrame(rows)
    for var, lab in [("pool: equal weights per country",
                      "Pool weighting countries equally (plan sample)"),
                     ("pool: same region",
                      "Pool from the same continent (plan sample)")]:
        s = sens[sens.variant == var].set_index("method")
        t = pd.concat([t, pd.DataFrame([dict(
            variant=lab, n=int(s.loc["E-coh", "n"]),
            countries=int(s.loc["E-coh", "countries"]), weights="pair",
            coh_cov80=s.loc["E-coh", "cov80"], coh_cov95=s.loc["E-coh", "cov95"],
            coh_msis95=s.loc["E-coh", "msis95_mean"],
            P_cov95=s.loc["P-damped", "cov95"], Ed_cov95=s.loc["E-damped", "cov95"],
            En_cov95=s.loc["E-naive", "cov95"],
            C1_delta=s.loc["E-damped", "msis95_mean"] - s.loc["P-damped", "msis95_mean"],
            C4_delta=s.loc["E-coh", "msis95_mean"] - s.loc["E-naive", "msis95_mean"])])],
            ignore_index=True)
    return t


def influential(main: pd.DataFrame, methods) -> pd.DataFrame:
    rows = []
    w = R.cw(main)
    for meth in methods:
        s = main[f"msis95|{meth}"].to_numpy(float)
        contr = w * s
        i = int(np.argmax(contr))
        row = main.iloc[i]
        d = main[main.country_code != row.country_code]
        wd = R.cw(d)
        rows.append(dict(
            method=meth, country=row.country, origin=int(row.origin),
            target=int(row.target), share=100 * contr[i] / contr.sum(),
            msis95_all=R.wmean(s, w), cov95_all=100 * R.wmean(main[f"hit95|{meth}"], w),
            n_without=len(d), countries_without=d.country_code.nunique(),
            msis95_without=R.wmean(d[f"msis95|{meth}"], wd),
            cov95_without=100 * R.wmean(d[f"hit95|{meth}"], wd)))
    return pd.DataFrame(rows)


def equal_forecast_weights(main: pd.DataFrame, methods) -> pd.DataFrame:
    rows = []
    for meth in methods:
        for h in list(HORIZONS) + ["All"]:
            d = main if h == "All" else main[main.h == h]
            pair = R.cw(d)
            rows.append(dict(method=meth, h=h, n=len(d),
                             cov95_pair=100 * R.wmean(d[f"hit95|{meth}"], pair),
                             cov95_forecast=100 * d[f"hit95|{meth}"].mean(),
                             cov80_pair=100 * R.wmean(d[f"hit80|{meth}"], pair),
                             cov80_forecast=100 * d[f"hit80|{meth}"].mean(),
                             msis95_pair=R.wmean(d[f"msis95|{meth}"], pair),
                             msis95_forecast=d[f"msis95|{meth}"].mean()))
    return pd.DataFrame(rows)


def main() -> None:
    a = R.panel()
    x = pd.read_csv(OUT / "R2_forecasts.csv.gz")
    assert len(x) == 13867 and int(x.in_eval_r2.sum()) == 10809
    log = []

    print("1. Archives: E (checked against R2) and N …")
    arch = archives(x, R.E_MODELS)
    x, worst = attach_normal(x, arch)
    assert worst < 1e-8, worst
    log.append(f"empirical bounds of 7 models × 4 levels, recomputed with "
               f"numpy (inverted_cdf), match R2_forecasts (max rel. "
               f"deviation {worst:.1e})")
    x = B3.rw_log(x, a)
    methods = R.METHODS + ["P-rwlog"]
    xs = R.score(x, methods)
    xs = R.score(xs, E_METHODS, tag="N", suffix="·N")
    main = xs[xs.in_eval_r2.astype(bool)].copy()
    assert R.defined(x, methods)[x.in_eval_r2.astype(bool)].all()

    t0 = R.summarize(main, R.METHODS)
    t2 = pd.read_csv(OUT / "R2_intervals.csv", dtype={"h": str})
    z = t0.assign(h=t0.h.astype(str)).merge(t2, on=["method", "h"],
                                            suffixes=("", "_r2"))
    assert len(z) == len(t2)
    for c in ["n", "cov80", "cov95", "msis95_mean", "msis95_med"]:
        assert np.allclose(z[c], z[f"{c}_r2"], rtol=1e-8, atol=1e-8), c
    log.append("coverage and MSIS of 12 methods on the common sample match "
               "R2_intervals.csv")

    t_n, t_na = normal_vs_empirical(main)
    t_n_sum = R.summarize(main, E_METHODS, suffix="·N")
    t_n_sum["method"] = t_n_sum.method.str.replace("E-", "N-", regex=False)

    print("2. Thirds of participation by horizon …")
    xg = R.score(xs, E_METHODS, tag="G", suffix="·G")
    okg = xs.in_eval_r2.astype(bool) & R.defined(x, E_METHODS, tag="G")
    zg = xg[okg].copy()
    assert len(zg) == 9437 and zg.country_code.nunique() == 146
    t_g = groups_by_horizon(zg)
    chk = t_g[(t_g.group == "All") & (t_g.h == "All")].set_index("pool")
    g2 = pd.read_csv(OUT / "R2_groups.csv", dtype={"group": str})
    for pool, p2 in [("global", "global (subsample)"),
                     ("same third", "tercile (subsample)")]:
        ref = g2[(g2.pool == p2) & (g2.group == "All")
                 & (g2.method == "E-coh")].iloc[0]
        assert abs(chk.loc[pool, "cov95"] - ref.cov95) < 1e-8
        assert abs(chk.loc[pool, "msis95"] - ref.msis95) < 1e-8
    log.append("the subsample of thirds (9,437 forecasts, 146 countries) and its "
               "totals match R2_groups.csv")

    print("3. Robustness …")
    lag_cols = {}
    for lag in (1, 2):
        arl = archives(x, ["coh", "naive"], lag=lag)
        for m in ("coh", "naive"):
            zz = x[["origin", "h"]].merge(arl[m], on=["origin", "h"], how="left")
            f = x[f"f_{m}"].where(x[f"f_{m}"] > 0).to_numpy(float)
            for k in BOUNDS:
                lag_cols[f"L{lag}_{m}_{k}"] = f * np.exp(
                    zz[f"qE_{k}"].to_numpy(float))
    xl = pd.concat([xs, pd.DataFrame(lag_cols, index=xs.index)], axis=1)
    for lag in (1, 2):
        xl = R.score(xl, ["E-coh", "E-naive"], tag=f"L{lag}",
                     suffix=f"·L{lag}")
    okl = xl.in_eval_r2.astype(bool)
    for lag in (1, 2):
        okl &= R.defined(xl, ["E-coh", "E-naive"], tag=f"L{lag}")
    lagged = xl[okl].copy()
    sens = pd.read_csv(OUT / "T_sensitivity.csv")
    t_rob = robustness(main, lagged, sens)
    ref = pd.read_csv(OUT / "R2_comparisons.csv", dtype={"h": str})
    for cid in ("C1", "C4"):
        r2 = ref[(ref.comparison == cid) & (ref.h == "All")].iloc[0]
        r4 = t_rob[t_rob.variant == "Main analysis"].iloc[0]
        assert abs(r2.delta - r4[f"{cid}_delta"]) < 1e-8
        assert abs(r2.se_2w - r4[f"{cid}_se"]) < 1e-8
    log.append("C1 and C4 of the main variant match R2_comparisons.csv")
    t_inf = influential(main, ["B-dlog", "P-dlog", "P-etsm"])
    t_eqw = equal_forecast_weights(main, methods)

    print("4. Facts used in the text …")
    wl = main.origin - main.window_first + 1
    nonpos = main.f_etsm <= 0
    w = R.cw(main)
    relw_pos = BI.wquantile(main.loc[~nonpos, "relw95|P-etsm"].to_numpy(float),
                            w[~nonpos.to_numpy()], 0.5)
    relw_all = BI.wquantile(main["relw95|P-etsm"].to_numpy(float), w, 0.5)
    facts = pd.DataFrame([
        dict(key="window_min", value=int(wl.min())),
        dict(key="window_max", value=int(wl.max())),
        dict(key="pairs_country_h", value=main.groupby(["country_code", "h"]).ngroups),
        dict(key="etsm_nonpositive", value=int(nonpos.sum())),
        dict(key="etsm_relw95_med_all", value=relw_all),
        dict(key="etsm_relw95_med_positive", value=relw_pos),
        dict(key="target_years", value=main.target.nunique()),
        dict(key="oman_forecasts", value=int((main.country_code == OMAN).sum())),
        dict(key="lag_n", value=len(lagged)),
        dict(key="lag_countries", value=lagged.country_code.nunique()),
    ])

    for df, nm in [(t_n, "R4_normal_h"), (t_na, "R4_normal"),
                   (t_n_sum, "R4_normal_intervals"), (t_g, "R4_groups_h"),
                   (t_rob, "R4_robustness"), (t_inf, "R4_influential"),
                   (t_eqw, "R4_equal_weights"), (facts, "R4_facts")]:
        df.to_csv(OUT / f"{nm}.csv", index=False, float_format="%.10g")

    print("Checks passed:")
    for s in log:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
