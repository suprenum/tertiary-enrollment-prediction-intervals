#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervals as BI
import extended_methods as R

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
HORIZONS = BI.HORIZONS

GBM = dict(loss="absolute_error", learning_rate=0.05, max_iter=300,
           max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
           early_stopping=False, random_state=0)
FEATURES = ["log_M", "g1", "g3", "g5", "g_win", "log_r", "gP5", "sd_dlog",
            "win_len"]

R.P_METHODS.append(("P-rwlog", "Prw"))
R.LABEL["P-rwlog"] = "random walk on logs, analytical"
R.LABEL["E-gbm"] = "global boosting, empirical"


def rw_log(x: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    wins = R.windows(x, a)
    sig = {(cc, org): float(np.sqrt(np.mean(np.diff(np.log(y)) ** 2)))
           for cc, lst in wins.items() for org, y in lst}
    x = x.copy()
    s = np.array([sig[(int(c), int(o))] for c, o in
                  zip(x.country_code, x.origin)])
    assert np.all(s > 0), "window with a constant series"
    x["sigma_rw"] = s
    x["f_rwlog"] = x.f_naive
    for lev in (80, 95):
        z = norm.ppf(1 - (1 - lev / 100) / 2)
        half = z * s * np.sqrt(x.h.to_numpy(float))
        x[f"Prw_lo{lev}"] = x.f_naive * np.exp(-half)
        x[f"Prw_hi{lev}"] = x.f_naive * np.exp(half)
    return x


def features(x: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    s = a.set_index(["country_code", "year"])
    y, P = s.enrl_uis_k, s.pop18_22

    def at(ser, lag):
        idx = pd.MultiIndex.from_arrays([x.country_code, x.origin - lag])
        return ser.reindex(idx).to_numpy(float)

    yO = at(y, 0)
    assert np.allclose(yO, x.f_naive, rtol=1e-12)
    yf = y.reindex(pd.MultiIndex.from_arrays(
        [x.country_code, x.window_first])).to_numpy(float)
    k = (x.origin - x.window_first).to_numpy(float)
    f = pd.DataFrame(index=x.index)
    f["log_M"] = np.log(x.f_coh / x.f_naive)
    f["g1"] = np.log(yO / at(y, 1))
    f["g3"] = np.log(yO / at(y, 3)) / 3
    f["g5"] = np.log(yO / at(y, 5)) / 5
    f["g_win"] = np.log(yO / yf) / k
    f["log_r"] = np.log(x.r_origin)
    f["gP5"] = np.log(at(P, 0) / at(P, 5)) / 5
    wins = R.windows(x, a)
    sd = {(cc, org): float(np.std(np.diff(np.log(v)), ddof=1))
          for cc, lst in wins.items() for org, v in lst}
    f["sd_dlog"] = [sd[(int(c), int(o))] for c, o in
                    zip(x.country_code, x.origin)]
    f["win_len"] = k + 1
    assert np.isfinite(f[FEATURES].to_numpy()).all(), "missing values in the features"
    return f


def gbm_horizon(args) -> list[tuple]:
    h, X, yv, org, tgt, cc = args
    out = []
    for O in sorted(np.unique(org)):
        tr = tgt <= O
        n, nc = int(tr.sum()), len(np.unique(cc[tr]))
        if n < BI.POOL_MIN_N or nc < BI.POOL_MIN_COUNTRIES:
            continue
        m = HistGradientBoostingRegressor(**GBM).fit(X[tr], yv[tr])
        te = np.flatnonzero(org == O)
        for i, p in zip(te, m.predict(X[te])):
            out.append((int(i), float(p), n, nc))
    return out


def gbm_forecasts(x: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    target = np.log(x.actual / x.f_naive).to_numpy(float)
    tasks = []
    for h in HORIZONS:
        sel = np.flatnonzero((x.h == h).to_numpy())
        tasks.append((h, f[FEATURES].to_numpy(float)[sel], target[sel],
                      x.origin.to_numpy()[sel], x.target.to_numpy()[sel],
                      x.country_code.to_numpy()[sel]))
    pos = {h: np.flatnonzero((x.h == h).to_numpy()) for h in HORIZONS}
    pred = np.full(len(x), np.nan)
    ntr = np.full(len(x), np.nan)
    with ProcessPoolExecutor(max_workers=min(len(HORIZONS),
                                             os.cpu_count() or 1)) as ex:
        for h, res in zip(HORIZONS, ex.map(gbm_horizon, tasks)):
            for i, p, n, _ in res:
                pred[pos[h][i]] = p
                ntr[pos[h][i]] = n
    x["f_gbm"] = x.f_naive * np.exp(pred)
    x["gbm_train_n"] = ntr
    return x


def attach_models(x: pd.DataFrame, qt: pd.DataFrame, models) -> pd.DataFrame:
    x = x.copy()
    for m in models:
        q = qt[qt.model == m][["origin", "h"] + [f"q_{k}" for k in R.PROBS]]
        q = q.rename(columns={f"q_{k}": f"_q_{k}" for k in R.PROBS})
        x = x.merge(q, on=["origin", "h"], how="left")
        fm = x[f"f_{m}"].where(x[f"f_{m}"] > 0)
        for k in R.PROBS:
            x[f"E_{m}_{k}"] = fm * np.exp(x[f"_q_{k}"])
        x = x.drop(columns=[f"_q_{k}" for k in R.PROBS])
    return x


def main() -> None:
    a = R.panel()
    x = pd.read_csv(OUT / "R2_forecasts.csv.gz")
    assert len(x) == 13867 and int(x.in_eval_r2.sum()) == 10809
    log = []

    base_methods = list(R.METHODS)
    main0 = R.score(x[x.in_eval_r2], base_methods)
    t0 = R.summarize(main0, base_methods, ci=True)
    t2 = pd.read_csv(OUT / "R2_intervals.csv", dtype={"h": str})
    t0["h"] = t0.h.astype(str)
    for c in ["n", "cov80", "cov95", "msis95_mean", "msis95_med",
              "relw95_med", "cov95_se2"]:
        z = t0.merge(t2, on=["method", "h"], suffixes=("", "_r2"))
        assert len(z) == len(t2)
        assert np.allclose(z[c], z[f"{c}_r2"], rtol=1e-8, atol=1e-8), c
    log.append(f"R2_forecasts.csv.gz reproduces R2_intervals.csv "
               f"({len(t2)} rows, all coverage and MSIS columns)")
    print("   " + log[-1])

    print("1. Random walk on logarithms …")
    x = rw_log(x, a)

    print("2. Global boosting: features and training at every origin …")
    f = features(x, a)
    x = pd.concat([x, f], axis=1)
    x = gbm_forecasts(x, f)
    err = R.errors(x, models=["gbm"])
    origins = sorted(x.origin.unique())
    qg = R.pools(err, origins)
    x = attach_models(x, qg, ["gbm"])
    first_fc = x[x.f_gbm.notna()].groupby("h").origin.min()
    first_iv = x[x.E_gbm_lo95.notna()].groupby("h").origin.min()

    methods = base_methods + ["P-rwlog"]
    ok = x.in_eval_r2.astype(bool) & R.defined(x, methods)
    assert int(ok.sum()) == 10809, "P-rwlog reduced the common sample"
    xs = R.score(x, methods + ["E-gbm"])
    main = xs[ok].copy()
    t_int = R.summarize(main, ["P-rwlog"], ci=True)
    pairs = [("C15", "E-naive", "P-rwlog", False),
             ("C16", "E-coh", "P-rwlog", False)]
    t_cmp = R.compare(main, pairs)

    okg = ok & R.defined(x, ["E-gbm"])
    zg = xs[okg].copy()
    hs_g = [h for h in HORIZONS if (zg.h == h).sum() > 0]
    gm = ["E-gbm", "E-naive", "E-coh", "E-damped", "P-damped", "P-rwlog"]
    t_gbm = R.summarize(zg, gm, horizons=hs_g, ci=True)
    t_gbm_cmp = R.compare(zg, [("G1", "E-gbm", "E-naive", False),
                               ("G2", "E-gbm", "E-coh", False),
                               ("G3", "E-coh", "E-naive", False)],
                          horizons=hs_g)
    t_gbm_pt = R.point_table(zg, {"gbm": "f_gbm", "naive": "f_naive",
                                  "coh": "f_coh", "damped": "f_damped"},
                             horizons=hs_g)
    zp = xs[ok & x.f_gbm.notna()].copy()
    hs_p = [h for h in HORIZONS if (zp.h == h).sum() > 0]
    t_gbm_pt_all = R.point_table(zp, {"gbm": "f_gbm", "naive": "f_naive",
                                      "coh": "f_coh", "damped": "f_damped"},
                                 horizons=hs_p)
    avail = pd.DataFrame(dict(
        h=list(HORIZONS),
        first_origin_forecast=[first_fc.get(h, np.nan) for h in HORIZONS],
        first_origin_interval=[first_iv.get(h, np.nan) for h in HORIZONS],
        n_common=[int((ok & (x.h == h)).sum()) for h in HORIZONS],
        n_gbm_interval=[int((okg & (x.h == h)).sum()) for h in HORIZONS]))
    print(avail.to_string(index=False))

    rows = []
    for h in hs_g:
        ev = x[okg & (x.h == h)]
        last = int(ev.origin.max())
        ar = x[(x.h == h) & x.f_gbm.notna() & (x.target <= last)]
        rows.append(dict(
            h=h, eval_origin_min=int(ev.origin.min()), eval_origin_max=last,
            archive_origin_min=int(ar.origin.min()),
            archive_origin_max=int(ar.origin.max()), archive_n=len(ar),
            train_n_med_archive=float(ar.gbm_train_n.median()),
            train_n_med_eval=float(ev.gbm_train_n.median()),
            mean_logerr_archive=float(np.log(ar.actual / ar.f_gbm).mean()),
            mean_logerr_eval=float(np.log(ev.actual / ev.f_gbm).mean())))
    t_arch = pd.DataFrame(rows)

    for df, nm in [(t_int, "R3_intervals"), (t_cmp, "R3_comparisons"),
                   (t_arch, "R3_gbm_archive"),
                   (t_gbm, "R3_gbm_intervals"), (t_gbm_cmp, "R3_gbm_comparisons"),
                   (t_gbm_pt, "R3_gbm_point"), (t_gbm_pt_all, "R3_gbm_point_all"),
                   (avail, "R3_gbm_availability")]:
        df.to_csv(OUT / f"{nm}.csv", index=False, float_format="%.10g")

    print(f"scikit-learn {sklearn.__version__}")
    print("Checks passed:")
    for s in log:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
