#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import gzip
import io
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as BI
import arima_utils as BX
import wpp_revisions as RT

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
FI = OUT / "forecasts_intervals.csv.gz"
EXTRA = ROOT / "data" / "reference" / "auto_arima_forecasts.csv.gz"

HORIZONS = BI.HORIZONS
PHI = (BI.PHI_LOWER, BI.PHI_UPPER)
NSIM = 1000
K_SHARE = 2.0
PROBS = {"lo95": 0.025, "lo80": 0.10, "med": 0.50, "hi80": 0.90,
         "hi95": 0.975}
RT_ORIGINS = list(range(2008, 2021))

E_OLD = ["naive", "damped", "coh", "driftm"]
E_NEW = ["share", "dlog", "arima"]
E_MODELS = E_OLD + E_NEW
P_METHODS = [("P-damped", "P"), ("P-dlog", "Plog"), ("B-dlog", "Blog"),
             ("P-etsm", "Pmul"), ("P-arima", "Parima")]
LABEL = {
    "P-damped": "ETS(A,Ad,N) on levels, analytical (planned benchmark)",
    "P-dlog": "ETS(A,Ad,N) on logs, analytical",
    "B-dlog": "ETS(A,Ad,N) on logs, residual bootstrap",
    "P-etsm": "ETS(M,Ad,N), simulated",
    "P-arima": "auto-ARIMA, analytical",
    "E-naive": "naive, empirical", "E-damped": "damped trend, empirical",
    "E-coh": "cohort, empirical", "E-driftm": "drift × M, empirical",
    "E-share": "participation trend (logit) × P, empirical",
    "E-dlog": "damped trend on logs, empirical", "E-arima": "auto-ARIMA, empirical",
}
METHODS = [m for m, _ in P_METHODS] + [f"E-{m}" for m in E_MODELS]


def panel() -> pd.DataFrame:
    a = pd.read_csv(BI.ENTRANTS).dropna(subset=["enrl_uis_k", "pop18_22"])
    return a[(a.enrl_uis_k > 0) & (a.pop18_22 > 0)].drop_duplicates(
        ["country_code", "year"])


def windows(x: pd.DataFrame, a: pd.DataFrame) -> dict[int, list]:
    s = a.set_index(["country_code", "year"]).enrl_uis_k
    out: dict[int, list] = {}
    keys = x[["country_code", "origin", "window_first"]].drop_duplicates()
    for cc, org, first in keys.itertuples(index=False):
        y = s.loc[cc].loc[first:org].to_numpy(float)
        assert len(y) == org - first + 1 >= BI.MIN_HIST, (cc, org)
        out.setdefault(int(cc), []).append((int(org), y))
    return out


def fit_arima_full(y: np.ndarray):
    n = len(y)
    d = BX.ndiffs_kpss(y)
    trend = BX.ARIMA_TREND[d]
    best = None
    for p in range(BX.PQ_MAX + 1):
        for q in range(BX.PQ_MAX + 1):
            if n - d <= p + q + 3:
                continue
            try:
                res = ARIMA(y, order=(p, d, q), trend=trend).fit()
            except Exception:
                continue
            rv = res.mle_retvals or {}
            if not rv.get("converged", False) or not np.isfinite(res.llf):
                continue
            k = len(res.params)
            if n - d - k - 1 <= 0:
                continue
            aicc = -2.0 * res.llf + 2.0 * k + 2.0 * k * (k + 1) / (n - d - k - 1)
            if best is None or aicc < best[0]:
                best = (aicc, res)
    if best is None:
        raise RuntimeError("no ARIMA model could be fitted")
    return best[1]


def fit_window(cc: int, org: int, y: np.ndarray) -> dict:
    H = max(HORIZONS)
    n = len(y)
    seed = int(cc) * 10_000 + int(org)
    rec: dict = {"country_code": cc, "origin": org}
    try:
        fit = ETSModel(pd.Series(np.log(y)), error="add", trend="add",
                       damped_trend=True,
                       bounds={"damping_trend": PHI}).fit(disp=False)
        for lev in (80, 95):
            fr = fit.get_prediction(start=n, end=n + H - 1).summary_frame(
                alpha=1 - lev / 100)
            rec["f_dlog"] = np.exp(fr["mean"].to_numpy(float))
            rec[f"Plog_lo{lev}"] = np.exp(fr["pi_lower"].to_numpy(float))
            rec[f"Plog_hi{lev}"] = np.exp(fr["pi_upper"].to_numpy(float))
        sim = fit.simulate(nsimulations=H, repetitions=NSIM, anchor="end",
                           random_errors="bootstrap",
                           rng=np.random.default_rng(seed))
        sim = np.exp(np.asarray(sim, float))
        for k, p in [("lo95", .025), ("lo80", .10), ("hi80", .90),
                     ("hi95", .975)]:
            rec[f"Blog_{k}"] = np.quantile(sim, p, axis=1)
    except Exception:
        pass
    try:
        fm = ETSModel(pd.Series(y), error="mul", trend="add",
                      damped_trend=True,
                      bounds={"damping_trend": PHI}).fit(disp=False)
        for lev in (80, 95):
            fr = fm.get_prediction(start=n, end=n + H - 1, method="simulated",
                                   simulate_repetitions=NSIM,
                                   rng=np.random.default_rng(seed)
                                   ).summary_frame(alpha=1 - lev / 100)
            rec["f_etsm"] = fr["mean"].to_numpy(float)
            rec[f"Pmul_lo{lev}"] = fr["pi_lower"].to_numpy(float)
            rec[f"Pmul_hi{lev}"] = fr["pi_upper"].to_numpy(float)
    except Exception:
        pass
    try:
        res = fit_arima_full(y)
        fc = res.get_forecast(H)
        rec["f_arima"] = np.asarray(fc.predicted_mean, float)
        for lev in (80, 95):
            ci = np.asarray(fc.conf_int(alpha=1 - lev / 100), float)
            rec[f"Parima_lo{lev}"] = ci[:, 0]
            rec[f"Parima_hi{lev}"] = ci[:, 1]
        rec["spec_arima"] = (f"({res.model.order[0]},{res.model.order[1]},"
                             f"{res.model.order[2]})")
    except Exception:
        pass
    for k, v in list(rec.items()):
        if isinstance(v, np.ndarray) and not np.all(np.isfinite(v)):
            del rec[k]
    return rec


def country_task(args) -> list[dict]:
    warnings.filterwarnings("ignore")
    cc, wins = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [fit_window(cc, org, y) for org, y in wins]


def parametric(x: pd.DataFrame, wins: dict) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        recs = [r for part in ex.map(country_task, sorted(wins.items()))
                for r in part]
    cols = sorted({k for r in recs for k in r
                   if k not in ("country_code", "origin", "spec_arima")})
    rows = []
    for r in recs:
        for h in HORIZONS:
            row = dict(country_code=r["country_code"], origin=r["origin"],
                       h=h, spec_arima=r.get("spec_arima"))
            for c in cols:
                row[c] = r[c][h - 1] if c in r else np.nan
            rows.append(row)
    p = pd.DataFrame(rows)
    return x.merge(p, on=["country_code", "origin", "h"], how="left")


def check_extra(x: pd.DataFrame) -> str:
    fx = pd.read_csv(EXTRA)
    names = x[["country_code", "country"]].drop_duplicates()
    fx = fx.merge(names, left_on="name", right_on="country", how="inner")
    z = x.merge(fx[["country_code", "origin", "h", "f_autoarima",
                    "f_dampedlog"]], on=["country_code", "origin", "h"])
    msg = []
    for a, b in [("f_arima", "f_autoarima"), ("f_dlog", "f_dampedlog")]:
        ok = z[a].notna() & z[b].notna()
        rel = (z.loc[ok, a] / z.loc[ok, b] - 1).abs()
        share = float((rel < 1e-6).mean())
        msg.append(f"{a} against {b}: {ok.sum()} pairs, equal (rel. 1e-6) "
                   f"{100 * share:.2f}%, median deviation "
                   f"{rel.median():.2e}")
        if a == "f_arima":
            assert share > 0.99, msg[-1]
    return "; ".join(msg)


def share_forecasts(x: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    s = a.set_index(["country_code", "year"])
    r_all = s.enrl_uis_k / s.pop18_22
    assert r_all.max() < K_SHARE, r_all.max()
    x = x.copy()
    idx_o = pd.MultiIndex.from_arrays([x.country_code, x.origin])
    idx_f = pd.MultiIndex.from_arrays([x.country_code, x.window_first])
    idx_t = pd.MultiIndex.from_arrays([x.country_code, x.target])
    r0 = r_all.reindex(idx_o).to_numpy()
    rf = r_all.reindex(idx_f).to_numpy()
    pt = s.pop18_22.reindex(idx_t).to_numpy()
    z = lambda r: np.log(r / K_SHARE / (1 - r / K_SHARE))
    k = (x.origin - x.window_first).to_numpy(float)
    zt = z(r0) + x.h.to_numpy(float) * (z(r0) - z(rf)) / k
    x["r_origin"] = r0
    x["pop_target"] = pt
    x["f_share"] = pt * K_SHARE / (1 + np.exp(-zt))
    p0 = s.pop18_22.reindex(idx_o).to_numpy()
    assert np.allclose(x.f_coh, x.f_naive * pt / p0, rtol=1e-10)
    return x


def errors(x: pd.DataFrame, models=E_MODELS) -> pd.DataFrame:
    parts = []
    for m in models:
        f = x[f"f_{m}"]
        z = x[["country_code", "origin", "h", "target", "r_origin"]].copy()
        z["model"] = m
        z["q"] = np.log(x.actual / f.where(f > 0))
        parts.append(z.dropna(subset=["q"]))
    return pd.concat(parts, ignore_index=True)


def tercile_cuts(x: pd.DataFrame, origins=None) -> pd.DataFrame:
    rows = []
    origins = sorted(x.origin.unique()) if origins is None else origins
    for h, g in x.groupby("h"):
        for org in origins:
            r = g.loc[g.target <= org, "r_origin"].to_numpy(float)
            if len(r) < 3:
                continue
            c1, c2 = np.quantile(r, [1 / 3, 2 / 3])
            rows.append(dict(h=h, origin=org, cut1=c1, cut2=c2))
    return pd.DataFrame(rows)


def group_of(r: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    return np.where(r <= c1, 1, np.where(r <= c2, 2, 3)).astype(float)


def pools(err: pd.DataFrame, origins, cuts: pd.DataFrame | None = None
          ) -> pd.DataFrame:
    cut = (cuts.set_index(["h", "origin"]) if cuts is not None else None)
    out = []
    for (m, h), e in err.groupby(["model", "h"]):
        for org in origins:
            p = e[e.target <= org]
            if cut is None:
                groups = [(np.nan, p)]
            else:
                if (h, org) not in cut.index:
                    continue
                c1, c2 = cut.loc[(h, org)]
                gp = group_of(p.r_origin.to_numpy(float), c1, c2)
                groups = [(g, p[gp == g]) for g in (1.0, 2.0, 3.0)]
            for g, pp in groups:
                n, nc = len(pp), pp.country_code.nunique()
                row = dict(model=m, h=h, origin=org, group=g, pool_n=n,
                           pool_countries=nc)
                ok = n >= BI.POOL_MIN_N and nc >= BI.POOL_MIN_COUNTRIES
                v = pp.q.to_numpy(float)
                w = np.ones(len(v))
                for k, pr in PROBS.items():
                    row[f"q_{k}"] = BI.wquantile(v, w, pr) if ok else np.nan
                out.append(row)
    return pd.DataFrame(out)


def attach(x: pd.DataFrame, qt: pd.DataFrame, tag: str,
           grouped: bool = False) -> pd.DataFrame:
    x = x.copy()
    keys = ["origin", "h"] + (["group"] if grouped else [])
    for m in E_MODELS:
        q = qt[qt.model == m][keys + [f"q_{k}" for k in PROBS]]
        q = q.rename(columns={f"q_{k}": f"_q_{k}" for k in PROBS})
        x = x.merge(q, on=keys, how="left")
        f = x[f"f_{m}"].where(x[f"f_{m}"] > 0)
        for k in PROBS:
            x[f"{tag}_{m}_{k}"] = f * np.exp(x[f"_q_{k}"])
        x = x.drop(columns=[f"_q_{k}" for k in PROBS])
    return x


def cols_of(meth: str, tag: str = "E") -> tuple[str, str, str, str]:
    if meth.startswith("E-"):
        m = meth[2:]
        return (f"{tag}_{m}_lo80", f"{tag}_{m}_hi80", f"{tag}_{m}_lo95",
                f"{tag}_{m}_hi95")
    pre = dict(P_METHODS)[meth]
    return (f"{pre}_lo80", f"{pre}_hi80", f"{pre}_lo95", f"{pre}_hi95")


def point_of(meth: str) -> str:
    m = {"P-damped": "damped", "P-dlog": "dlog", "B-dlog": "dlog",
         "P-etsm": "etsm", "P-arima": "arima"}.get(meth, meth[2:])
    return f"f_{m}"


def score(x: pd.DataFrame, methods, tag: str = "E", suffix: str = ""
          ) -> pd.DataFrame:
    x = x.copy()
    a95 = 0.05
    for meth in methods:
        lo80, hi80, lo95, hi95 = cols_of(meth, tag)
        lab = meth + suffix
        y = x.actual
        for lev, lo, hi in [(80, lo80, hi80), (95, lo95, hi95)]:
            L, U = x[lo], x[hi]
            x[f"hit{lev}|{lab}"] = ((y >= L) & (y <= U)).astype(float)
            x[f"below{lev}|{lab}"] = (y < L).astype(float)
            x[f"above{lev}|{lab}"] = (y > U).astype(float)
        L, U = x[lo95], x[hi95]
        x[f"relw95|{lab}"] = (U - L) / x[point_of(meth)]
        x[f"msis95|{lab}"] = ((U - L) + 2 / a95 * (L - y) * (y < L)
                              + 2 / a95 * (y - U) * (y > U)) / x.scale
    return x


def defined(x: pd.DataFrame, methods, tag: str = "E") -> pd.Series:
    ok = pd.Series(True, index=x.index)
    for meth in methods:
        for c in cols_of(meth, tag):
            ok &= x[c].notna()
        if meth.startswith("E-"):
            ok &= x[point_of(meth)] > 0
    return ok


def cw(z: pd.DataFrame) -> np.ndarray:
    return (1.0 / z.groupby(["h", "country_code"]).h.transform("size")
            ).to_numpy(float)


def wmean(v, w) -> float:
    v, w = np.asarray(v, float), np.asarray(w, float)
    return float(np.sum(v * w) / np.sum(w))


def clustered(v: np.ndarray, w: np.ndarray, cc: np.ndarray,
              ty: np.ndarray | None = None) -> tuple[float, float, float]:
    z = pd.DataFrame({"y": np.asarray(v, float), "w": np.asarray(w, float)})
    g1 = pd.factorize(cc)[0]
    g2 = None if ty is None else pd.factorize(ty)[0]
    n1, n2 = len(set(g1)), (0 if g2 is None else len(set(g2)))
    if g2 is not None and n1 > 1 and n2 > 1:
        groups = np.column_stack([g1, g2])
    elif n1 > 1:
        groups = g1
    elif n2 > 1:
        groups = g2
    else:
        return wmean(z.y, z.w), np.nan, np.nan
    f = smf.wls("y ~ 1", data=z, weights=z.w).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    return (float(f.params.iloc[0]), float(f.bse.iloc[0]),
            float(f.pvalues.iloc[0]))


def summarize(z: pd.DataFrame, methods, suffix: str = "",
              horizons=HORIZONS, ci: bool = False) -> pd.DataFrame:
    z = z.copy()
    z["w"] = cw(z)
    rows = []
    for meth in methods:
        lab = meth + suffix
        for h in list(horizons) + ["All"]:
            d = z if h == "All" else z[z.h == h]
            if d.empty:
                continue
            w = d.w.to_numpy(float)
            r = dict(method=meth, h=h, n=len(d),
                     countries=d.country_code.nunique())
            for lev in (80, 95):
                r[f"cov{lev}"] = 100 * wmean(d[f"hit{lev}|{lab}"], w)
                r[f"below{lev}"] = 100 * wmean(d[f"below{lev}|{lab}"], w)
                r[f"above{lev}"] = 100 * wmean(d[f"above{lev}|{lab}"], w)
                if ci:
                    _, se, _ = clustered(d[f"hit{lev}|{lab}"], w,
                                         d.country_code, d.target)
                    r[f"cov{lev}_se2"] = 100 * se
            s = d[f"msis95|{lab}"].to_numpy(float)
            r["relw95_med"] = BI.wquantile(d[f"relw95|{lab}"].to_numpy(float),
                                           w, 0.5)
            r["msis95_mean"] = wmean(s, w)
            for q, nm in [(0.5, "med"), (0.9, "p90"), (0.95, "p95")]:
                r[f"msis95_{nm}"] = BI.wquantile(s, w, q)
            rows.append(r)
    t = pd.DataFrame(rows)
    for meth in methods:
        tt = t[t.method == meth]
        by = tt[tt.h != "All"]
        if by.empty:
            continue
        wh = by.countries.to_numpy(float)
        for c in ["cov80", "cov95", "msis95_mean"]:
            assert abs(wmean(by[c], wh) - float(tt[tt.h == "All"][c].iloc[0])
                       ) < 1e-9, (meth, c)
    return t


def compare(z: pd.DataFrame, pairs, horizons=HORIZONS) -> pd.DataFrame:
    z = z.copy()
    z["w"] = cw(z)
    rows = []
    for cid, a, b, pre in pairs:
        for h in list(horizons) + ["All"]:
            d = z if h == "All" else z[z.h == h]
            w = d.w.to_numpy(float)
            r = dict(comparison=cid, model=a, benchmark=b, prespecified=pre,
                     h=h, n=len(d), countries=d.country_code.nunique(),
                     msis_a=wmean(d[f"msis95|{a}"], w),
                     msis_b=wmean(d[f"msis95|{b}"], w))
            dv = (d[f"msis95|{a}"] - d[f"msis95|{b}"]).to_numpy(float)
            r["delta"], r["se_c"], r["p_c"] = clustered(dv, w, d.country_code)
            _, r["se_2w"], r["p_2w"] = clustered(dv, w, d.country_code,
                                                 d.target)
            r["skill"] = 100 * (1 - r["msis_a"] / r["msis_b"])
            dh = (d[f"hit95|{a}"] - d[f"hit95|{b}"]).to_numpy(float)
            dc, se, p = clustered(dh, w, d.country_code, d.target)
            r["dcov95"], r["dcov95_se2w"], r["dcov95_p2w"] = 100 * dc, 100 * se, p
            rows.append(r)
    return pd.DataFrame(rows)


def point_table(z: pd.DataFrame, cols: dict[str, str],
                horizons=HORIZONS) -> pd.DataFrame:
    z = z.copy()
    z["w"] = cw(z)
    rows = []
    for lab, c in cols.items():
        ape = ((z[c] - z.actual).abs() / z.actual).to_numpy(float)
        ase = ((z[c] - z.actual).abs() / z.scale).to_numpy(float)
        alog = np.abs(np.log(z[c] / z.actual)).to_numpy(float)
        for h in list(horizons) + ["All"]:
            sel = (z.h == h).to_numpy() if h != "All" else np.ones(len(z), bool)
            w = z.w.to_numpy(float)[sel]
            r = dict(model=lab, h=h, n=int(sel.sum()),
                     countries=z.country_code[sel].nunique(),
                     mape=100 * wmean(ape[sel], w), mase=wmean(ase[sel], w),
                     mean_abs_log=wmean(alog[sel], w),
                     bias_log=wmean(-np.log(z[c] / z.actual).to_numpy(float)
                                    [sel], w))
            for q, nm in [(0.5, "ape_med"), (0.75, "ape_p75"),
                          (0.9, "ape_p90"), (0.95, "ape_p95")]:
                r[nm] = 100 * BI.wquantile(ape[sel], w, q)
            rows.append(r)
    return pd.DataFrame(rows)


def realtime(x: pd.DataFrame, a: pd.DataFrame, err_main: pd.DataFrame
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    vint = RT.load_vintages()
    pops = {"loglinear": RT.annual_population(vint),
            "pchip": RT.annual_population(vint, method="pchip")}
    s = a.set_index(["country_code", "year"]).enrl_uis_k
    v = x[x.origin.isin(RT_ORIGINS)].copy()
    v["vintage"] = v.origin.map(RT.vintage_for)
    assert (v.vintage.map(RT.PUBLISHED) <= v.origin + RT.ENRL_LAG).all()
    yf = s.reindex(pd.MultiIndex.from_arrays([v.country_code, v.window_first])
                   ).to_numpy()
    drift = v.f_naive + v.h * (v.f_naive - yf) / (v.origin - v.window_first)
    m_main = v.f_coh / v.f_naive
    assert np.allclose(drift * m_main, v.f_driftm, rtol=1e-10)
    for meth, pp in pops.items():
        sfx = "" if meth == "loglinear" else "_pchip"
        for col, vin in [("rt", None), ("24", 2024)]:
            mo = [RT.pop_at(pp, vin or vv, cc, o) for cc, o, vv in
                  zip(v.country_code, v.origin, v.vintage)]
            mt = [RT.pop_at(pp, vin or vv, cc, t) for cc, t, vv in
                  zip(v.country_code, v.target, v.vintage)]
            v[f"M_{col}{sfx}"] = np.array(mt) / np.array(mo)
        v[f"f_coh_rt{sfx}"] = v.f_naive * v[f"M_rt{sfx}"]
        v[f"f_driftm_rt{sfx}"] = drift * v[f"M_rt{sfx}"]
        v[f"f_coh_24{sfx}"] = v.f_naive * v[f"M_24{sfx}"]
        v[f"f_driftm_24{sfx}"] = drift * v[f"M_24{sfx}"]
    v = v.dropna(subset=["M_rt", "M_24", "M_rt_pchip"])

    fv = pd.read_csv(BI.FVINT)
    chk = []
    for m in ["coh_rt", "driftm_rt"]:
        q = fv[fv.model == m][["country_code", "origin", "h", "forecast"]]
        zz = v.merge(q, on=["country_code", "origin", "h"])
        rel = (zz[f"f_{m}"] / zz.forecast - 1).abs().max()
        assert rel < 1e-9, (m, rel)
        chk.append(f"{m}: {len(zz)} forecasts at h = 5, 10 match "
                   f"historical_revision_forecasts.csv.gz (max {rel:.1e})")

    qt = pools(err_main[err_main.model.isin(["coh", "driftm"])],
               sorted(v.origin.unique()))
    variants = []
    for base in ["coh", "driftm"]:
        q = qt[qt.model == base][["origin", "h"] + [f"q_{k}" for k in PROBS]]
        z = v.merge(q, on=["origin", "h"], how="left")
        for var in ["rt", "24", "rt_pchip"]:
            f = z[f"f_{base}_{var}"]
            for k in ("lo80", "hi80", "lo95", "hi95"):
                z[f"V_{base}_{var}_{k}"] = f * np.exp(z[f"q_{k}"])
        for k in ("lo80", "hi80", "lo95", "hi95"):
            z[f"V_{base}_main_{k}"] = z[f"E_{base}_{k}"]
        variants.append(z[["country_code", "origin", "h"]
                          + [c for c in z.columns if c.startswith("V_")]])
    vv = v.merge(variants[0], on=["country_code", "origin", "h"]).merge(
        variants[1], on=["country_code", "origin", "h"])

    e_rt = vv[["country_code", "origin", "h", "target", "r_origin"]].copy()
    e_rt["model"] = "coh_rt"
    e_rt["q"] = np.log(vv.actual / vv.f_coh_rt)
    q_rt = pools(e_rt, sorted(vv.origin.unique()))
    q_rt = q_rt[["origin", "h"] + [f"q_{k}" for k in PROBS]].rename(
        columns={f"q_{k}": f"qrt_{k}" for k in PROBS})
    vv = vv.merge(q_rt, on=["origin", "h"], how="left")
    for k in ("lo80", "hi80", "lo95", "hi95"):
        vv[f"V_coh_rtpool_{k}"] = vv.f_coh_rt * np.exp(vv[f"qrt_{k}"])

    rows = []
    a95 = 0.05

    def block(z, tag, base, var, label):
        lo80, hi80 = z[f"V_{base}_{var}_lo80"], z[f"V_{base}_{var}_hi80"]
        lo95, hi95 = z[f"V_{base}_{var}_lo95"], z[f"V_{base}_{var}_hi95"]
        y = z.actual
        w = cw(z)
        hit95 = ((y >= lo95) & (y <= hi95)).astype(float)
        cov95, se95, _ = clustered(hit95, w, z.country_code, z.target)
        msis = ((hi95 - lo95) + 2 / a95 * (lo95 - y) * (y < lo95)
                + 2 / a95 * (y - hi95) * (y > hi95)) / z.scale
        return dict(sample=tag, model=base, variant=var, label=label,
                    n=len(z), countries=z.country_code.nunique(),
                    cov80=100 * wmean(((y >= lo80) & (y <= hi80)), w),
                    cov95=100 * cov95, cov95_se2w=100 * se95,
                    below95=100 * wmean(y < lo95, w),
                    above95=100 * wmean(y > hi95, w),
                    msis95=wmean(msis, w))

    labels = {"rt": "revision available at issue, 20-24",
              "rt_pchip": "same, PCHIP interpolation",
              "24": "WPP 2024, 20–24", "main": "WPP 2024, 18-22 (main)"}
    for h in list(HORIZONS) + ["All"]:
        z = vv if h == "All" else vv[vv.h == h]
        if z.empty:
            continue
        for base in ["coh", "driftm"]:
            for var in ["rt", "rt_pchip", "24", "main"]:
                r = block(z, "all", base, var, labels[var])
                r["h"] = h
                rows.append(r)
        for base in ["coh", "driftm"]:
            ms = {}
            for var in ["rt", "main"]:
                lo95, hi95 = z[f"V_{base}_{var}_lo95"], z[f"V_{base}_{var}_hi95"]
                y = z.actual
                ms[var] = ((hi95 - lo95) + 2 / a95 * (lo95 - y) * (y < lo95)
                           + 2 / a95 * (y - hi95) * (y > hi95)) / z.scale
            d, se, p = clustered(ms["rt"] - ms["main"], cw(z), z.country_code,
                                 z.target)
            rows.append(dict(sample="all", model=base, variant="rt − main",
                             label="MSIS difference", h=h, n=len(z),
                             countries=z.country_code.nunique(), msis95=d,
                             msis95_se2w=se, msis95_p2w=p))
    zr_all = vv[vv.qrt_lo95.notna() & (vv.h <= 5)]
    for h in [hh for hh in HORIZONS if (zr_all.h == hh).any()] + ["All"]:
        z = zr_all if h == "All" else zr_all[zr_all.h == h]
        for var, lab in [("rtpool", "M and pool from historical revisions"),
                         ("rt", "M from historical revisions, main pool"),
                         ("main", "WPP 2024, 18-22 (main)")]:
            r = block(z, "pool rt", "coh", var, lab)
            r["h"] = h
            rows.append(r)
    t = pd.DataFrame(rows)

    d = np.log(vv.M_rt / vv.M_24)
    rev = []
    for h in list(HORIZONS) + ["All"]:
        dd = d if h == "All" else d[vv.h == h]
        qe = (np.log(vv.actual / vv.f_coh) if h == "All"
              else np.log(vv.actual / vv.f_coh)[vv.h == h])
        rev.append(dict(h=h, n=len(dd), med_abs=100 * np.median(np.abs(dd)),
                        p90_abs=100 * np.quantile(np.abs(dd), 0.9),
                        sd=100 * np.std(dd),
                        err_iqr=100 * (np.quantile(qe, .75)
                                       - np.quantile(qe, .25))))
    return t, pd.DataFrame(rev), vv, "; ".join(chk)


def application(a: pd.DataFrame, err: pd.DataFrame, x: pd.DataFrame
                ) -> pd.DataFrame:
    pop = BI.projected_pop(a).set_index(["country_code", "year"]).pop_wpp
    cut = tercile_cuts(x, origins=[BI.APP_ORIGIN]).set_index("h")
    q_glob = pools(err, [BI.APP_ORIGIN])
    q_grp = pools(err, [BI.APP_ORIGIN], cuts=cut.reset_index())
    rows = []
    for cc, nm in BI.APP_COUNTRIES.items():
        g = (a[a.country_code == cc].set_index("year").sort_index())
        hy = [int(v) for v in g.index]
        run = BI.window(hy)
        y = g.enrl_uis_k.to_numpy(float)[-run:]
        p0 = float(pop.loc[(cc, BI.APP_ORIGIN)])
        r0 = y[-1] / p0
        rf = y[0] / float(g.pop18_22.iloc[-run])
        ets = BI.ets_paths(y, max(HORIZONS))
        rec = fit_window(cc, BI.APP_ORIGIN, y)
        zf = lambda r: np.log(r / K_SHARE / (1 - r / K_SHARE))
        for h in HORIZONS:
            pt = float(pop.loc[(cc, BI.APP_ORIGIN + h)])
            f = BI.point_forecasts(y, p0, pt, h, ets)
            zt = zf(r0) + h * (zf(r0) - zf(rf)) / (run - 1)
            f["share"] = pt * K_SHARE / (1 + np.exp(-zt))
            f["dlog"] = float(rec["f_dlog"][h - 1])
            grp = float(group_of(np.array([r0]), cut.loc[h, "cut1"],
                                 cut.loc[h, "cut2"])[0])
            for m in ["coh", "share", "driftm", "damped", "dlog"]:
                for pool, qt, gg in [("global", q_glob, np.nan),
                                     ("tercile", q_grp, grp)]:
                    q = qt[(qt.model == m) & (qt.h == h)]
                    q = q[q.group.isna()] if pool == "global" else q[q.group == gg]
                    q = q.iloc[0]
                    r = dict(country=nm, window=f"{hy[-run]}-{BI.APP_ORIGIN}",
                             y_2025=y[-1], r_2025=r0, year=BI.APP_ORIGIN + h,
                             h=h, model=m, pool=pool, group=gg,
                             cut1=cut.loc[h, "cut1"], cut2=cut.loc[h, "cut2"],
                             pop18_22=pt, forecast=f[m],
                             pool_n=int(q.pool_n),
                             pool_countries=int(q.pool_countries))
                    for k in PROBS:
                        r[f"E_{k}"] = f[m] * np.exp(q[f"q_{k}"])
                        r[f"ratio_{k}"] = r[f"E_{k}"] / pt
                    if m == "damped":
                        for lev in (80, 95):
                            r[f"P_lo{lev}"] = ets[f"lo{lev}"][h - 1]
                            r[f"P_hi{lev}"] = ets[f"hi{lev}"][h - 1]
                    if m == "dlog":
                        for lev in (80, 95):
                            r[f"P_lo{lev}"] = rec[f"Plog_lo{lev}"][h - 1]
                            r[f"P_hi{lev}"] = rec[f"Plog_hi{lev}"][h - 1]
                    rows.append(r)
    return pd.DataFrame(rows)


def retrospective(z: pd.DataFrame, methods) -> pd.DataFrame:
    rows = []
    for cc, g in z[z.country_code.isin(BI.APP_COUNTRIES)].groupby(
            "country_code"):
        for meth in methods:
            for lev in (80, 95):
                hit = g[f"hit{lev}|{meth}"].to_numpy(float)
                cov = 100 * hit.mean()
                if hit.std() > 0 and g.target.nunique() > 1:
                    _, se, _ = clustered(hit, np.ones(len(hit)), g.target)
                    se *= 100
                else:
                    se = np.nan
                rows.append(dict(country=BI.APP_COUNTRIES[cc], method=meth,
                                 level=lev, n=len(g),
                                 target_years=g.target.nunique(),
                                 origins=f"{g.origin.min()}-{g.origin.max()}",
                                 cov=cov, se_target=se,
                                 below=100 * g[f"below{lev}|{meth}"].mean(),
                                 above=100 * g[f"above{lev}|{meth}"].mean()))
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def main() -> None:
    a = panel()
    x = pd.read_csv(FI)
    assert len(x) == 13867 and int(x.in_eval.sum()) == 10816, \
        "the experiment does not match stage 1"
    log = []

    print("1. Model-based intervals: ETS on logs, bootstrap, "
          "ETS(M,Ad,N), auto-ARIMA …")
    wins = windows(x, a)
    x = parametric(x, wins)
    log.append(check_extra(x))
    print("   " + log[-1])
    x = share_forecasts(x, a)

    print("2. Error pools …")
    err = errors(x)
    origins = sorted(x.origin.unique())
    qg = pools(err, origins)
    x = attach(x, qg, "E")
    for m in E_OLD:
        for k in ("lo80", "hi80", "lo95", "hi95"):
            old = pd.read_csv(FI, usecols=[f"E_{m}_{k}"])[f"E_{m}_{k}"]
            new = x[f"E_{m}_{k}"]
            assert ((old.isna() & new.isna())
                    | ((old - new).abs() <= 1e-9 * old.abs())).all(), (m, k)
    log.append("empirical intervals of naive, damped, coh, driftm match "
               "forecasts_intervals.csv.gz of stage 1")
    print("   " + log[-1])

    cuts = tercile_cuts(x)
    x = x.merge(cuts, on=["h", "origin"], how="left")
    x["group"] = group_of(x.r_origin.to_numpy(float), x.cut1.to_numpy(float),
                          x.cut2.to_numpy(float))
    x.loc[x.cut1.isna(), "group"] = np.nan
    qt = pools(err, origins, cuts=cuts)
    x = attach(x, qt, "G", grouped=True)

    print("3. Samples and metrics …")
    base = x.in_eval.astype(bool)
    ok_all = base & defined(x, METHODS)
    lost = x[base & ~ok_all]
    lost_by = {meth: int((base & ~defined(x, [meth])).sum()) for meth in METHODS}
    xs = score(x, METHODS)
    main = xs[ok_all].copy()
    print(f"   common sample of all {len(METHODS)} methods: {len(main)} "
          f"forecasts, {main.country_code.nunique()} countries "
          f"(of {int(base.sum())} in the planned sample; {len(lost)} dropped)")
    t_int = summarize(main, METHODS, ci=True)
    plan = xs[base].copy()
    old_methods = ["P-damped"] + [f"E-{m}" for m in E_OLD]
    t_plan = summarize(plan, old_methods, ci=True)
    t1 = pd.read_csv(OUT / "T_intervals.csv", dtype={"h": str})
    for meth in old_methods:
        for h in ["1", "15", "All"]:
            o = t1[(t1.method == meth) & (t1.h == h)].iloc[0]
            n_ = t_plan[(t_plan.method == meth) & (t_plan.h.astype(str) == h)
                        ].iloc[0]
            assert abs(o.cov95 - n_.cov95) < 1e-9 and \
                abs(o.msis95_mean - n_.msis95_mean) < 1e-9, (meth, h)
    log.append("on the planned sample, coverage and MSIS of the original methods "
               "match T_intervals.csv of stage 1")

    pairs = [("C1", "E-damped", "P-damped", True),
             ("C2", "E-driftm", "E-damped", True),
             ("C3", "E-coh", "E-damped", True),
             ("C4", "E-coh", "E-naive", False),
             ("C5", "E-driftm", "E-naive", False),
             ("C6", "E-damped", "E-naive", False),
             ("C7", "E-dlog", "E-naive", False),
             ("C8", "E-arima", "E-naive", False),
             ("C9", "E-share", "E-naive", False),
             ("C10", "E-share", "E-coh", False),
             ("C11", "E-dlog", "P-dlog", False),
             ("C12", "E-dlog", "B-dlog", False),
             ("C13", "E-arima", "P-arima", False),
             ("C14", "E-damped", "P-etsm", False)]
    t_cmp = compare(main, pairs)
    t_cmp_plan = compare(plan, pairs[:5])

    pt_cols = {}
    for m in ["naive", "damped", "dlog", "arima", "coh", "driftm", "share"]:
        pt_cols[m] = f"f_{m}"
        pt_cols[f"{m}·med"] = f"E_{m}_med"
    t_point = point_table(main, pt_cols)

    main["wlen"] = main.origin - main.window_first + 1
    main["wgroup"] = pd.cut(main.wlen, [0, 14, 24, 100],
                            labels=["10–14", "15–24", "25+"])
    rows = []
    for wg, d in main.groupby("wgroup", observed=True):
        for a_, b_ in [("E-damped", "E-naive"), ("E-dlog", "E-naive"),
                       ("E-damped", "E-dlog")]:
            w = cw(d)
            dv = (d[f"msis95|{a_}"] - d[f"msis95|{b_}"]).to_numpy(float)
            dd, se, p = clustered(dv, w, d.country_code, d.target)
            rows.append(dict(window=wg, model=a_, benchmark=b_, n=len(d),
                             countries=d.country_code.nunique(), delta=dd,
                             se_2w=se, p_2w=p))
    t_win = pd.DataFrame(rows)

    print("4. Thirds of participation …")
    rows = []
    for grp, d in main.groupby("group"):
        for meth in METHODS:
            w = cw(d)
            cov, se, _ = clustered(d[f"hit95|{meth}"], w, d.country_code,
                                   d.target)
            rows.append(dict(pool="global", group=int(grp), method=meth,
                             n=len(d), countries=d.country_code.nunique(),
                             r_med=float(d.r_origin.median()),
                             cov80=100 * wmean(d[f"hit80|{meth}"], w),
                             cov95=100 * cov, cov95_se2w=100 * se,
                             below80=100 * wmean(d[f"below80|{meth}"], w),
                             above80=100 * wmean(d[f"above80|{meth}"], w),
                             below95=100 * wmean(d[f"below95|{meth}"], w),
                             above95=100 * wmean(d[f"above95|{meth}"], w),
                             msis95=wmean(d[f"msis95|{meth}"], w),
                             relw95_med=BI.wquantile(
                                 d[f"relw95|{meth}"].to_numpy(float), w, .5)))
    e_meths = [f"E-{m}" for m in E_MODELS]
    xg = score(xs, e_meths, tag="G", suffix="·G")
    okg = ok_all & defined(x, e_meths, tag="G")
    zg = xg[okg].copy()
    for grp, d in list(zg.groupby("group")) + [("All", zg)]:
        for meth in e_meths:
            for suf, pool in [("", "global"), ("·G", "tercile")]:
                w = cw(d)
                cov, se, _ = clustered(d[f"hit95|{meth}{suf}"], w,
                                       d.country_code, d.target)
                rows.append(dict(pool=pool + " (subsample)", group=grp,
                                 method=meth, n=len(d),
                                 countries=d.country_code.nunique(),
                                 r_med=float(d.r_origin.median()),
                                 cov80=100 * wmean(d[f"hit80|{meth}{suf}"], w),
                                 cov95=100 * cov, cov95_se2w=100 * se,
                                 below80=100 * wmean(d[f"below80|{meth}{suf}"], w),
                                 above80=100 * wmean(d[f"above80|{meth}{suf}"], w),
                                 below95=100 * wmean(d[f"below95|{meth}{suf}"], w),
                                 above95=100 * wmean(d[f"above95|{meth}{suf}"], w),
                                 msis95=wmean(d[f"msis95|{meth}{suf}"], w),
                                 relw95_med=BI.wquantile(
                                     d[f"relw95|{meth}{suf}"].to_numpy(float),
                                     w, .5)))
    t_grp = pd.DataFrame(rows)
    t_grp_h = summarize(zg, e_meths, suffix="·G")
    t_grp_h_glob = summarize(zg, e_meths)
    t_cmp_g = compare(zg, [(f"G-{m}", f"E-{m}·G", f"E-{m}", False)
                           for m in ["coh", "share", "driftm", "naive"]])
    t_point_g = point_table(zg, {"coh": "f_coh", "coh·med": "E_coh_med",
                                 "coh·medG": "G_coh_med", "naive": "f_naive",
                                 "driftm": "f_driftm",
                                 "driftm·medG": "G_driftm_med"})
    print(f"   same-third pool defined for {len(zg)} forecasts, "
          f"{zg.country_code.nunique()} countries")

    print("5. Historical-revision check …")
    t_rt, t_rev, vv, msg = realtime(xs[ok_all], a, err)
    log.append(msg)
    print("   " + msg)

    print("6. Application and retrospective coverage …")
    t_app = application(a, err, x)
    t_retro = retrospective(main, ["P-damped", "P-dlog", "E-naive", "E-damped",
                                   "E-coh", "E-driftm", "E-share"])
    t_retro_g = retrospective(zg, ["E-coh·G", "E-share·G"])

    t_lost = pd.DataFrame([dict(method=k, not_defined_in_plan_sample=v)
                           for k, v in lost_by.items()])
    arima_spec = (main.drop_duplicates(["country_code", "origin"])
                  .spec_arima.value_counts(normalize=True).head(6) * 100)

    for df, nm in [(t_int, "R2_intervals"), (t_plan, "R2_intervals_plan"),
                   (t_cmp, "R2_comparisons"), (t_cmp_plan, "R2_comparisons_plan"),
                   (t_point, "R2_point"), (t_point_g, "R2_point_group"),
                   (t_win, "R2_window"),
                   (t_grp, "R2_groups"), (t_grp_h, "R2_groups_h"),
                   (t_grp_h_glob, "R2_groups_h_global"),
                   (t_cmp_g, "R2_groups_compare"), (t_rt, "R2_realtime"),
                   (t_rev, "R2_revision_M"), (t_app, "R2_application"),
                   (t_retro, "R2_retrospective"),
                   (t_retro_g, "R2_retrospective_group"), (t_lost, "R2_lost"),
                   (cuts, "R2_tercile_cuts")]:
        save(df, nm)
    keep = (["country_code", "country", "origin", "h", "target", "actual",
             "scale", "window_first", "r_origin", "group", "in_eval"]
            + [c for c in x.columns if c.startswith(("f_", "P", "Blog_", "E_",
                                                     "G_"))])
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(x.assign(in_eval_r2=ok_all)[keep + ["in_eval_r2"]]
                 .to_csv(index=False, float_format="%.12g").encode())
    (OUT / "R2_forecasts.csv.gz").write_bytes(buf.getvalue())

    print("Auto-ARIMA specifications, % of windows:")
    print(arima_spec.round(1).to_string())
    print("Checks passed:")
    for s in log:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
