#!/usr/bin/env python3
from __future__ import annotations

import gzip
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ENTRANTS = ROOT / "data" / "enrollment_panel.csv.gz"
POP = ROOT / "data" / "wpp2024_pop_age18_22.csv.gz"
FLONG = ROOT / "data" / "reference" / "point_forecasts.csv.gz"
FVINT = (ROOT / "data" / "reference"
         / "historical_revision_forecasts.csv.gz")
OUT = ROOT / "results"

HORIZONS = (1, 3, 5, 8, 10, 12, 15)
MIN_HIST = 10
PHI_LOWER, PHI_UPPER = 0.8, 0.98
MODELS = ["naive", "damped", "coh", "driftm"]
BENCHMARK = "damped"
LEVELS = (0.80, 0.95)
POOL_MIN_N, POOL_MIN_COUNTRIES = 100, 20
APP_ORIGIN = 2025
APP_COUNTRIES = {398: "Kazakhstan", 417: "Kyrgyzstan", 860: "Uzbekistan"}

LABELS = {"naive": "naive", "damped": "damped trend", "coh": "cohort",
          "driftm": "drift × M"}


def window(years: list[int]) -> int:
    run = 1
    for i in range(len(years) - 1, 0, -1):
        if years[i] - years[i - 1] == 1:
            run += 1
        else:
            break
    return run


def ets_paths(y: np.ndarray, hmax: int) -> dict[str, np.ndarray] | None:
    try:
        fit = ETSModel(pd.Series(y), error="add", trend="add",
                       damped_trend=True,
                       bounds={"damping_trend": (PHI_LOWER, PHI_UPPER)}
                       ).fit(disp=False)
        out = {}
        for lev in LEVELS:
            fr = fit.get_prediction(start=len(y), end=len(y) + hmax - 1
                                    ).summary_frame(alpha=1 - lev)
            out["mean"] = fr["mean"].to_numpy(float)
            out[f"lo{int(lev * 100)}"] = fr["pi_lower"].to_numpy(float)
            out[f"hi{int(lev * 100)}"] = fr["pi_upper"].to_numpy(float)
        if not all(np.all(np.isfinite(v)) for v in out.values()):
            return None
        return out
    except Exception:
        return None


def point_forecasts(y: np.ndarray, pop_org: float, pop_tgt: float, h: int,
                    ets: dict | None) -> dict[str, float]:
    k = len(y) - 1
    drift = y[-1] + h * (y[-1] - y[0]) / k
    m = pop_tgt / pop_org
    return {"naive": float(y[-1]),
            "damped": float(ets["mean"][h - 1]) if ets else np.nan,
            "coh": float(y[-1] * m),
            "driftm": float(drift * m)}


def build_experiment(ent: pd.DataFrame) -> pd.DataFrame:
    a = ent.dropna(subset=["enrl_uis_k", "pop18_22"])
    a = a[(a.enrl_uis_k > 0) & (a.pop18_22 > 0)]
    rows = []
    for cc, g in a.groupby("country_code"):
        g = g.drop_duplicates("year").set_index("year").sort_index()
        for org in [int(v) for v in g.index]:
            hist = g.loc[:org, "enrl_uis_k"]
            hy = [int(v) for v in hist.index]
            if len(hy) < MIN_HIST or hy[-1] != org:
                continue
            run = window(hy)
            if run < MIN_HIST:
                continue
            y = hist.to_numpy(float)[-run:]
            scale = float(np.mean(np.abs(np.diff(y))))
            if not np.isfinite(scale) or scale <= 0:
                continue
            targets = [h for h in HORIZONS if org + h in g.index]
            if not targets:
                continue
            ets = ets_paths(y, max(HORIZONS))
            for h in targets:
                tgt = org + h
                f = point_forecasts(y, float(g.loc[org, "pop18_22"]),
                                    float(g.loc[tgt, "pop18_22"]), h, ets)
                row = dict(country_code=int(cc), country=g["name"].iloc[0],
                           area=g["area_name"].iloc[0], origin=org, h=h,
                           target=tgt, actual=float(g.loc[tgt, "enrl_uis_k"]),
                           scale=scale, window_first=hy[-run])
                for m in MODELS:
                    row[f"f_{m}"] = f[m]
                for lev in LEVELS:
                    p = int(lev * 100)
                    row[f"P_lo{p}"] = ets[f"lo{p}"][h - 1] if ets else np.nan
                    row[f"P_hi{p}"] = ets[f"hi{p}"][h - 1] if ets else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def check_against_flong(r: pd.DataFrame, fl: pd.DataFrame) -> pd.DataFrame:
    keys = ["country_code", "origin", "h"]
    flags = (fl[fl.model == "naive"]
             [keys + ["in_log_sample", "target_2020_2022", "origin_ge_2000",
                      "mase_scale"]])
    wide = fl[fl.model.isin(["naive", "coh", "driftm"])].pivot_table(
        index=keys, columns="model", values="forecast").reset_index()
    wide.columns = keys + [f"fl_{c}" for c in wide.columns[3:]]
    x = r.merge(flags, on=keys, how="inner").merge(wide, on=keys, how="left")
    assert len(x) == len(flags) == 13867, (len(x), len(flags))
    for m in ["naive", "coh", "driftm"]:
        rel = np.abs(x[f"f_{m}"] / x[f"fl_{m}"] - 1)
        assert rel.max() < 1e-9, (m, rel.max())
    rel = np.abs(x.scale / x.mase_scale - 1)
    assert rel.max() < 1e-9, rel.max()
    return x.drop(columns=[c for c in x.columns if c.startswith("fl_")]
                  + ["mase_scale"])


QUANTS = {80: (0.10, 0.90), 95: (0.025, 0.975)}


def wquantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(cw, q), len(v) - 1)])


def pool_quantiles(err: pd.DataFrame, origins, weights: str = "forecast",
                   group: str | None = None) -> pd.DataFrame:
    out = []
    gcols = ["model", "h"] + ([group] if group else [])
    for key, e in err.groupby(gcols):
        e = e.sort_values("target")
        for org in origins:
            p = e[e.target <= org]
            n, nc = len(p), p.country_code.nunique()
            row = dict(zip(gcols, key if isinstance(key, tuple) else (key,)))
            row.update(origin=org, pool_n=n, pool_countries=nc)
            ok = n >= POOL_MIN_N and nc >= POOL_MIN_COUNTRIES
            v = p.q.to_numpy(float)
            if weights == "country":
                w = 1.0 / p.groupby("country_code").q.transform("size"
                                                                ).to_numpy(float)
            else:
                w = np.ones(len(v))
            for lev, (ql, qh) in QUANTS.items():
                row[f"qlo{lev}"] = wquantile(v, w, ql) if ok else np.nan
                row[f"qhi{lev}"] = wquantile(v, w, qh) if ok else np.nan
            out.append(row)
    return pd.DataFrame(out)


def errors_long(x: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for m in MODELS:
        z = x[["country_code", "area", "origin", "h", "target"]].copy()
        z["model"] = m
        z["q"] = np.where(x[f"f_{m}"] > 0,
                          np.log(x.actual / x[f"f_{m}"].where(x[f"f_{m}"] > 0)),
                          np.nan)
        parts.append(z.dropna(subset=["q"]))
    return pd.concat(parts, ignore_index=True)


def attach_empirical(x: pd.DataFrame, qt: pd.DataFrame, tag: str = "E",
                     group: str | None = None) -> pd.DataFrame:
    x = x.copy()
    keys = ["origin", "h"] + ([group] if group else [])
    for m in MODELS:
        q = qt[qt.model == m].drop(columns=["model", "pool_n",
                                            "pool_countries"])
        q = q.rename(columns={c: f"{c}_{m}" for c in q.columns
                              if c.startswith("q")})
        x = x.merge(q, on=keys, how="left")
        f = x[f"f_{m}"].where(x[f"f_{m}"] > 0)
        for lev in QUANTS:
            x[f"{tag}_{m}_lo{lev}"] = f * np.exp(x[f"qlo{lev}_{m}"])
            x[f"{tag}_{m}_hi{lev}"] = f * np.exp(x[f"qhi{lev}_{m}"])
        x = x.drop(columns=[c for c in x.columns if c.startswith("q")
                            and c.endswith(f"_{m}")])
    return x


METHODS = [("P", "damped")] + [("E", m) for m in MODELS]


def mlabel(meth: str, m: str) -> str:
    return f"{meth}-{m}"


def common_sample(x: pd.DataFrame, tag: str = "E") -> pd.Series:
    ok = pd.Series(True, index=x.index)
    for m in MODELS:
        ok &= x[f"f_{m}"] > 0
        for lev in QUANTS:
            ok &= x[f"{tag}_{m}_lo{lev}"].notna()
    for lev in QUANTS:
        ok &= x[f"P_lo{lev}"].notna()
    return ok


def interval_cols(meth: str, m: str, lev: int, tag: str = "E") -> tuple[str, str]:
    if meth == "P":
        return f"P_lo{lev}", f"P_hi{lev}"
    return f"{tag}_{m}_lo{lev}", f"{tag}_{m}_hi{lev}"


def add_scores(x: pd.DataFrame, tag: str = "E") -> pd.DataFrame:
    x = x.copy()
    for meth, m in METHODS:
        lab = mlabel(meth if meth == "P" else tag, m)
        for lev in QUANTS:
            lo, hi = interval_cols(meth, m, lev, tag)
            L, U, y = x[lo], x[hi], x.actual
            a = 1 - lev / 100
            x[f"hit{lev}_{lab}"] = ((y >= L) & (y <= U)).astype(float)
            x[f"below{lev}_{lab}"] = (y < L).astype(float)
            x[f"above{lev}_{lab}"] = (y > U).astype(float)
            x[f"relw{lev}_{lab}"] = (U - L) / x[f"f_{m}"]
            x[f"msis{lev}_{lab}"] = ((U - L) + 2 / a * (L - y) * (y < L)
                                     + 2 / a * (y - U) * (y > U)) / x.scale
    return x


def country_weights(x: pd.DataFrame) -> pd.Series:
    return 1.0 / x.groupby(["h", "country_code"]).h.transform("size")


def wmean(v, w) -> float:
    v, w = np.asarray(v, float), np.asarray(w, float)
    return float(np.sum(v * w) / np.sum(w))


def summarize(x: pd.DataFrame, tag: str = "E") -> pd.DataFrame:
    x = x.copy()
    x["w"] = country_weights(x)
    rows = []
    for meth, m in METHODS:
        lab = mlabel(meth if meth == "P" else tag, m)
        for h in list(HORIZONS) + ["All"]:
            z = x if h == "All" else x[x.h == h]
            if z.empty:
                continue
            w = z.w.to_numpy(float)
            r = dict(method=lab, h=h, n=len(z),
                     countries=z.country_code.nunique())
            for lev in QUANTS:
                r[f"cov{lev}"] = 100 * wmean(z[f"hit{lev}_{lab}"], w)
                r[f"below{lev}"] = 100 * wmean(z[f"below{lev}_{lab}"], w)
                r[f"above{lev}"] = 100 * wmean(z[f"above{lev}_{lab}"], w)
            r["relw95_med"] = wquantile(z[f"relw95_{lab}"].to_numpy(float),
                                        w, 0.5)
            s = z[f"msis95_{lab}"].to_numpy(float)
            r["msis95_mean"] = wmean(s, w)
            for q, nm in [(0.5, "med"), (0.9, "p90"), (0.95, "p95")]:
                r[f"msis95_{nm}"] = wquantile(s, w, q)
            rows.append(r)
    t = pd.DataFrame(rows)
    for lab in t.method.unique():
        tt = t[t.method == lab]
        by = tt[tt.h != "All"]
        wh = by.countries.to_numpy(float)
        for c in ["cov80", "cov95", "msis95_mean"]:
            assert abs(wmean(by[c], wh) - float(tt[tt.h == "All"][c].iloc[0])
                       ) < 1e-9, (lab, c)
    return t


def point_table(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x["w"] = country_weights(x)
    rows = []
    for m in MODELS:
        ape = (x[f"f_{m}"] - x.actual).abs() / x.actual
        ase = (x[f"f_{m}"] - x.actual).abs() / x.scale
        alog = np.log(x[f"f_{m}"] / x.actual).abs()
        for h in list(HORIZONS) + ["All"]:
            sel = (x.h == h) if h != "All" else pd.Series(True, index=x.index)
            w = x.w[sel].to_numpy(float)
            a = ape[sel].to_numpy(float)
            r = dict(model=m, h=h, n=int(sel.sum()),
                     countries=x.country_code[sel].nunique(),
                     mape=100 * wmean(a, w), mase=wmean(ase[sel], w),
                     mean_abs_log=wmean(alog[sel], w))
            for q, nm in [(0.5, "ape_med"), (0.75, "ape_p75"),
                          (0.9, "ape_p90"), (0.95, "ape_p95")]:
                r[nm] = 100 * wquantile(a, w, q)
            rows.append(r)
    return pd.DataFrame(rows)


def clustered(y: pd.Series, w: pd.Series, groups: pd.Series) -> dict:
    z = pd.DataFrame({"y": y.to_numpy(float), "w": w.to_numpy(float)})
    g = pd.factorize(groups)[0]
    f = smf.wls("y ~ 1", data=z, weights=z.w).fit(
        cov_type="cluster", cov_kwds={"groups": g})
    return dict(delta=float(f.params["Intercept"]),
                se=float(f.bse["Intercept"]),
                p=float(f.pvalues["Intercept"]))


COMPARISONS = [("C1", "E-damped", "P-damped"),
               ("C2", "E-driftm", "E-damped"),
               ("C3", "E-coh", "E-damped")]


def comparisons(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x["w"] = country_weights(x)
    rows = []
    for cid, a, b in COMPARISONS:
        for h in list(HORIZONS) + ["All"]:
            z = x if h == "All" else x[x.h == h]
            r = dict(comparison=cid, model=a, benchmark=b, h=h, n=len(z),
                     countries=z.country_code.nunique())
            c = clustered(z[f"msis95_{a}"] - z[f"msis95_{b}"], z.w,
                          z.country_code)
            r.update({f"msis95_{k}": v for k, v in c.items()})
            ca = 100 * wmean(z[f"hit95_{a}"], z.w)
            cb = 100 * wmean(z[f"hit95_{b}"], z.w)
            r["cov95_model"], r["cov95_bench"] = ca, cb
            c = clustered(z[f"hit95_{a}"] - z[f"hit95_{b}"], z.w,
                          z.country_code)
            r.update({f"dcov95_{k}": (100 * v if k != "p" else v)
                      for k, v in c.items()})
            rows.append(r)
    return pd.DataFrame(rows)


def vintage_validation(fv: pd.DataFrame, err: pd.DataFrame,
                       x_main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for vm, base in [("driftm_rt", "driftm"), ("coh_rt", "coh")]:
        v = fv[(fv.model == vm) & (fv.forecast > 0)].copy()
        qt = pool_quantiles(err[err.model == base], sorted(v.origin.unique()))
        v = v.merge(qt.drop(columns="model"), on=["origin", "h"], how="left")
        v = v.dropna(subset=["qlo95"])
        mm = x_main[["country_code", "origin", "h", f"hit95_E-{base}",
                     f"hit80_E-{base}"]]
        v = v.merge(mm, on=["country_code", "origin", "h"], how="left")
        for h in sorted(v.h.unique()) + ["All"]:
            z = v if h == "All" else v[v.h == h]
            w = 1.0 / z.groupby(["h", "country_code"]).h.transform("size")
            r = dict(model=vm, h=h, n=len(z), countries=z.country_code.nunique())
            for lev in QUANTS:
                L = z.forecast * np.exp(z[f"qlo{lev}"])
                U = z.forecast * np.exp(z[f"qhi{lev}"])
                hit = ((z.actual >= L) & (z.actual <= U)).astype(float)
                r[f"cov{lev}"] = 100 * wmean(hit, w)
                if lev == 95:
                    r["below95"] = 100 * wmean((z.actual < L).astype(float), w)
                    r["above95"] = 100 * wmean((z.actual > U).astype(float), w)
            pair = z[f"hit95_E-{base}"].notna()
            r["n_pair_latest"] = int(pair.sum())
            r["cov95_latest_same"] = (
                100 * wmean(z.loc[pair, f"hit95_E-{base}"], w[pair])
                if pair.any() else np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def sensitivity(x_all: pd.DataFrame, err: pd.DataFrame,
                main: pd.DataFrame) -> pd.DataFrame:
    origins = sorted(x_all.origin.unique())
    variants = {}
    variants["main"] = main
    variants["without target years 2020-2022"] = main[~main.target_2020_2022]
    variants["origins >= 2000 only"] = main[main.origin_ge_2000]
    qc = pool_quantiles(err, origins, weights="country")
    xc = add_scores(attach_empirical(x_all, qc))
    variants["pool: equal weights per country"] = xc[common_sample(xc)]
    qr = pool_quantiles(err, origins, group="area")
    xr = add_scores(attach_empirical(x_all, qr, group="area"))
    variants["pool: same region"] = xr[common_sample(xr)]
    rows = []
    for name, z in variants.items():
        t = summarize(z)
        for _, r in t[t.h == "All"].iterrows():
            rows.append(dict(variant=name, method=r.method, n=r.n,
                             countries=r.countries, cov80=r.cov80,
                             cov95=r.cov95, msis95_mean=r.msis95_mean))
        for _, r in t[t.h.isin([10, 15])].iterrows():
            rows.append(dict(variant=f"{name}, h={r.h}", method=r.method,
                             n=r.n, countries=r.countries, cov80=r.cov80,
                             cov95=r.cov95, msis95_mean=r.msis95_mean))
    return pd.DataFrame(rows)


def projected_pop(ent: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv(POP)
    p = (w[w.age.between(18, 22)].groupby(["country_code", "year"]).pop.sum()
         .rename("pop_wpp").reset_index())
    chk = ent[["country_code", "year", "pop18_22"]].dropna().merge(
        p, on=["country_code", "year"])
    chk = chk[chk.country_code.isin(APP_COUNTRIES)]
    rel = (chk.pop18_22 / chk.pop_wpp - 1).abs().max()
    assert rel < 1e-6, f"population aged 18-22 differs from the panel: {rel}"
    return p


def application(ent: pd.DataFrame, err: pd.DataFrame) -> pd.DataFrame:
    pop = projected_pop(ent).set_index(["country_code", "year"]).pop_wpp
    qt = pool_quantiles(err, [APP_ORIGIN])
    rows = []
    for cc, nm in APP_COUNTRIES.items():
        g = (ent[(ent.country_code == cc) & ent.enrl_uis_k.notna()]
             .drop_duplicates("year").set_index("year").sort_index())
        hy = [int(v) for v in g.index]
        assert hy[-1] == APP_ORIGIN, (nm, hy[-1])
        run = window(hy)
        assert run >= MIN_HIST, (nm, run)
        y = g.enrl_uis_k.to_numpy(float)[-run:]
        ets = ets_paths(y, max(HORIZONS))
        assert ets is not None, nm
        for h in HORIZONS:
            f = point_forecasts(y, float(pop.loc[(cc, APP_ORIGIN)]),
                                float(pop.loc[(cc, APP_ORIGIN + h)]), h, ets)
            for m in ["damped", "coh", "driftm"]:
                q = qt[(qt.model == m) & (qt.h == h)].iloc[0]
                r = dict(country=nm, window=f"{hy[-run]}-{APP_ORIGIN}",
                         y_2025=y[-1], year=APP_ORIGIN + h, h=h, model=m,
                         pop18_22=float(pop.loc[(cc, APP_ORIGIN + h)]),
                         forecast=f[m], pool_n=int(q.pool_n),
                         pool_countries=int(q.pool_countries))
                for lev in QUANTS:
                    r[f"E_lo{lev}"] = f[m] * np.exp(q[f"qlo{lev}"])
                    r[f"E_hi{lev}"] = f[m] * np.exp(q[f"qhi{lev}"])
                    r[f"P_lo{lev}"] = ets[f"lo{lev}"][h - 1] if m == "damped" else np.nan
                    r[f"P_hi{lev}"] = ets[f"hi{lev}"][h - 1] if m == "damped" else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def retrospective(main: pd.DataFrame) -> pd.DataFrame:
    z = main[main.country_code.isin(APP_COUNTRIES)]
    rows = []
    for cc, g in z.groupby("country_code"):
        for meth, m in METHODS:
            lab = mlabel(meth, m)
            rows.append(dict(country=APP_COUNTRIES[cc], method=lab, n=len(g),
                             origins=f"{g.origin.min()}-{g.origin.max()}",
                             cov80=100 * g[f"hit80_{lab}"].mean(),
                             cov95=100 * g[f"hit95_{lab}"].mean()))
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ent = pd.read_csv(ENTRANTS)
    fl = pd.read_csv(FLONG)
    fv = pd.read_csv(FVINT)

    print("1. Rolling-origin forecasts and ETS(A,Ad,N) …")
    r = build_experiment(ent)
    x = check_against_flong(r, fl)
    print(f"   {len(x)} forecasts, {x.country_code.nunique()} countries; "
          f"naive, coh, driftm and the MASE scale match "
          f"the reference file")
    print(f"   ETS(A,Ad,N) fitted for {x.P_lo95.notna().sum()} of {len(x)}")

    print("2. Empirical intervals …")
    err = errors_long(x)
    qt = pool_quantiles(err, sorted(x.origin.unique()))
    xa = add_scores(attach_empirical(x, qt))
    ok = common_sample(xa)
    main_s = xa[ok].copy()
    print(f"   common evaluation sample: {len(main_s)} forecasts, "
          f"{main_s.country_code.nunique()} countries")
    save(qt, "pool_quantiles")

    print("3. Metrics and comparisons …")
    t_point = point_table(main_s)
    t_int = summarize(main_s)
    t_cmp = comparisons(main_s)
    for df, nm in [(t_point, "T_point"), (t_int, "T_intervals"),
                   (t_cmp, "T_comparisons")]:
        save(df, nm)

    print("4. Historical revisions and sensitivity …")
    t_vint = vintage_validation(fv, err, main_s)
    t_sens = sensitivity(x, err, main_s)
    save(t_vint, "T_vintage")
    save(t_sens, "T_sensitivity")

    print("5. Application: Central Asia …")
    t_app = application(ent, err)
    t_retro = retrospective(main_s)
    save(t_app, "T_application")
    save(t_retro, "T_retrospective")

    keep = (["country_code", "country", "area", "origin", "h", "target",
             "actual", "scale", "window_first", "in_log_sample",
             "target_2020_2022", "origin_ge_2000"]
            + [f"f_{m}" for m in MODELS]
            + [c for c in xa.columns if c.startswith(("P_", "E_"))])
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(xa.assign(in_eval=ok)[keep + ["in_eval"]]
                 .to_csv(index=False, float_format="%.15g").encode())
    (OUT / "forecasts_intervals.csv.gz").write_bytes(buf.getvalue())

    print(f"Done: {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
