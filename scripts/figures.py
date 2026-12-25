#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"

W = 15 / 2.54
HS = [1, 3, 5, 8, 10, 12, 15]
PROBS = {"lo95": .025, "lo80": .10, "med": .50, "hi80": .90, "hi95": .975}

C_CONV, C_POOL = "#257de0", "#9c2f63"
INK, INK2, INK3, GRID = "#191919", "#666666", "#a6a6a6", "#e5e5e5"
DASH = (0, (4, 2))

CONV = {"P-damped": "Damped (levels)", "P-dlog": "Damped (logs)",
        "B-dlog": "Damped (logs), bootstrap", "P-etsm": "ETS(M,Ad,N)",
        "P-arima": "Auto-ARIMA", "P-rwlog": "Log random walk"}
POOL = {"E-naive": "Naive", "E-damped": "Damped (levels)",
        "E-dlog": "Damped (logs)", "E-arima": "Auto-ARIMA", "E-coh": "Cohort",
        "E-driftm": "Drift × M", "E-share": "Participation trend × P"}


def style(ax, grid: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, width=0.6, length=3)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(ax, s: str, letter: str, dy: float = -25,
          x: float = 0.5) -> None:
    ax.set_title(s, color=INK, fontsize=8.5, loc="left", pad=5)
    ax.annotate(f"({letter})", (x, 0), (0, dy), xycoords="axes fraction",
                textcoords="offset points", ha="center", va="top",
                fontsize=8.5, color=INK)


def save(fig, name: str) -> None:
    out = FIG / name
    fig.savefig(out, dpi=400)
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}")


def wq(v: np.ndarray, q: float, w: np.ndarray | None = None) -> float:
    w = np.ones(len(v)) if w is None else w
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(cw, q), len(v) - 1)])


def fig_method(x: pd.DataFrame, cc: int = 860, org: int = 2010,
               h: int = 10) -> None:
    e = x[(x.h == h) & (x.f_coh > 0) & (x.actual > 0)]
    e = e.assign(q=np.log(e.actual / e.f_coh))
    used, later = e[e.target <= org], e[e.target > org]
    qs = {k: wq(used.q.to_numpy(float), p) for k, p in PROBS.items()}
    r = x[(x.country_code == cc) & (x.origin == org)].sort_values("h")
    r10 = r[r.h == h].iloc[0]
    for k, v in qs.items():
        assert abs(r10.f_coh * np.exp(v) / r10[f"E_coh_{k}"] - 1) < 1e-9, k
    assert r.in_eval_r2.all() and list(r.h) == HS
    n, nc = len(used), used.country_code.nunique()
    print(f"  Figure 1: archive h = {h}, O = {org}: n = {n}, countries {nc}; "
          f"not yet resolved {len(later)}")
    assert (n, nc) == (950, 97)

    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.57),
                               gridspec_kw=dict(width_ratios=[1.12, 1]))
    lim = (-1.6, 2.6)
    shown = e.q.between(*lim)
    print(f"  Figure 1a: outside the axis {int((~shown).sum())} of {len(e)} points "
          f"(from the archive {int((~used.q.between(*lim)).sum())})")
    rng = np.random.default_rng(1)
    for z, kw in ((later, dict(color=INK3, alpha=.45)),
                  (used, dict(color=C_POOL, alpha=.45))):
        a.scatter(z.target + rng.uniform(-.3, .3, len(z)), z.q, s=4,
                  linewidth=0, **kw)
    a.axvline(org + .5, color=INK, linewidth=0.9)
    a.text(org + .1, lim[1], "resolved by 2010:\nin the archive", ha="right",
           va="top", fontsize=7, color=INK)
    a.text(org + .9, lim[1], "resolved later:\nnot used", ha="left", va="top",
           fontsize=7, color=INK2)
    x0 = e.target.min() - .5
    for k, lab in (("hi95", "97.5%"), ("hi80", "90%"), ("med", "50%"),
                   ("lo80", "10%"), ("lo95", "2.5%")):
        a.plot([x0, org + .5], [qs[k]] * 2, color=INK, linewidth=0.9,
               linestyle="-" if k == "med" else (DASH if "80" in k
                                                 else (0, (1, 1.5))))
        a.text(x0 - .3, qs[k], lab, ha="right", va="center", fontsize=6.5,
               color=INK)
    a.set_ylim(*lim)
    a.set_xlim(x0 - 5.2, 2026)
    a.set_xticks([1990, 2000, 2010, 2020])
    a.set_yticks([-1, 0, 1, 2])
    a.set_xlabel("Outcome year of the past forecast")
    a.set_ylabel("Log error, 10 years ahead")
    style(a)
    title(a, "Archive of errors and its quantiles", "a")

    ent = pd.read_csv(ROOT / "data" / "enrollment_panel.csv.gz")
    y = (ent[(ent.country_code == cc) & ent.enrl_uis_k.notna()]
         .drop_duplicates("year").set_index("year").enrl_uis_k.sort_index())
    y = y.loc[int(r.window_first.iloc[0]):]
    for t, v in zip(r.target, r.actual):
        assert abs(y.loc[t] / v - 1) < 1e-6
    yrs, y0 = np.r_[org, r.target], y.loc[org]
    g = lambda c: np.r_[y0, r[c]]
    b.fill_between(yrs, g("E_coh_lo95"), g("E_coh_hi95"), facecolor="#f3f3f3",
                   edgecolor="#888888", linewidth=0.45)
    b.fill_between(yrs, g("E_coh_lo80"), g("E_coh_hi80"), facecolor="#ffffff",
                   edgecolor="#9a9a9a", hatch="//////", linewidth=0.45)
    b.plot(yrs, g("E_coh_med"), color=C_POOL, linewidth=1.5, marker="^",
           markersize=3.6, markeredgecolor="white", markeredgewidth=0.5)
    for c in ("P_lo95", "P_hi95"):
        b.plot(yrs, g(c), color=C_CONV, linewidth=1.3, linestyle=DASH)
    b.plot(y.loc[:org].index, y.loc[:org], color=INK, linewidth=1.5)
    b.plot(y.loc[org:].index, y.loc[org:], color=INK, linewidth=0.9)
    b.plot(r.target, r.actual, linestyle="none", marker="o", markersize=3.4,
           color=INK, markeredgecolor="white", markeredgewidth=0.5)
    b.plot([org, org], [140, 420], color=INK, linewidth=0.6)
    b.set_yscale("log")
    b.set_ylim(140, 2100)
    b.set_xlim(1998, 2026)
    b.set_xticks([2000, 2005, 2010, 2015, 2020, 2025])
    b.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [200, 500, 1000, 2000]))
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}"))
    b.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xlabel("Year")
    b.set_ylabel("Students, thousands (log scale)")
    style(b)
    title(b, "Uzbekistan, forecasts from 2010", "b")
    b.legend(handles=[
        Line2D([], [], color=INK, linewidth=1.2, marker="o", markersize=3.4,
               markeredgecolor="white", label="Observed"),
        Line2D([], [], color=C_POOL, linewidth=1.5, marker="^", markersize=3.6,
               markeredgecolor="white", label="Pool median"),
        Patch(facecolor="#ffffff", edgecolor="#9a9a9a", hatch="//////",
              linewidth=.45, label="Pooled 80%"),
        Patch(facecolor="#f3f3f3", edgecolor="#888888", linewidth=.45,
              label="Pooled 95%"),
        Line2D([], [], color=C_CONV, linewidth=1.3, linestyle=DASH,
               label="Damped, analytical 95%")],
        loc="upper left", fontsize=6.5, frameon=False, handlelength=2.1,
        labelspacing=0.28, borderaxespad=0.1)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig1_method.png")
    print("  Figure 1b:", r[["target", "actual", "E_coh_lo80", "E_coh_hi80",
                           "E_coh_lo95", "E_coh_hi95", "P_lo95", "P_hi95"]]
          .round(0).to_string(index=False).replace("\n", "\n    "))


def fig_coverage(x: pd.DataFrame) -> None:
    t = pd.concat([pd.read_csv(RES / "R2_intervals.csv", dtype={"h": str}),
                   pd.read_csv(RES / "R3_intervals.csv", dtype={"h": str})])
    c = t.pivot(index="method", columns="h", values="cov95")
    wid = t.pivot(index="method", columns="h", values="relw95_med")["10"]
    z = x[(x.h == 10) & x.in_eval_r2 & (x.f_etsm > 0)]
    w = 1 / z.groupby("country_code").h.transform("size").to_numpy(float)
    wid["P-etsm"] = wq(((z.Pmul_hi95 - z.Pmul_lo95) / z.f_etsm).to_numpy(float),
                       .5, w)
    assert round(wid["P-etsm"], 2) == 0.93
    assert round(c.loc["P-damped", "1"], 1) == 67.1
    assert round(c.loc["P-damped", "10"], 1) == 45.2
    assert round(c.loc["P-rwlog", "15"], 1) == 61.1
    assert round(c.loc["E-coh", "All"], 1) == 95.2
    assert (round(wid["E-coh"], 1), round(wid["P-damped"], 1)) == (3.3, 0.5)

    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.72),
                               gridspec_kw=dict(width_ratios=[1.05, 1]))
    key = {"P-damped", "P-rwlog", "E-damped", "E-coh"}
    for fam, col, ls, mk in ((CONV, C_CONV, DASH, "o"),
                             (POOL, C_POOL, "-", "^")):
        for m in fam:
            k = m in key
            a.plot(HS, c.loc[m, [str(h) for h in HS]], color=col, linestyle=ls,
                   linewidth=1.7 if k else 0.8, alpha=1 if k else .45,
                   marker=mk if k else None, markersize=4.2,
                   markeredgecolor="white", markeredgewidth=0.5,
                   zorder=3 if k else 2)
    a.axhline(95, color=INK2, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=1)
    a.text(15.5, 98.4, "Cohort", fontsize=7, va="center", color=INK)
    a.text(15.5, 85.7, "Damped\n(levels)", fontsize=7, va="center", color=INK)
    a.text(15.5, 61.1, "Log random\nwalk", fontsize=7, va="center", color=INK)
    a.text(15.5, 44.5, "Damped\n(levels)", fontsize=7, va="center", color=INK)
    a.set_xlim(0.3, 19.6)
    a.set_xticks(HS)
    a.spines["bottom"].set_bounds(0.3, 15.3)
    a.set_xlabel("Horizon, years", x=.4)
    a.set_ylabel("Coverage of 95% interval, %")
    title(a, "Coverage by horizon", "a", x=.4)

    for fam, col, mk in ((CONV, C_CONV, "o"), (POOL, C_POOL, "^")):
        for m in fam:
            b.plot(wid[m], c.loc[m, "10"], marker=mk, color=col, markersize=5,
                   markeredgecolor="white", markeredgewidth=0.5,
                   linestyle="none", zorder=3)
    b.axhline(95, color=INK2, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=1)
    lab = {"P-rwlog": (1.25, 76.5, "center"), "P-etsm": (0.80, 65.9, "right"),
           "P-damped": (0.72, 48.0, "left"), "P-arima": (0.72, 43.0, "left"),
           "P-dlog": (0.72, 38.0, "left"), "B-dlog": (0.72, 33.0, "left"),
           "E-share": (2.1, 103.0, "right"), "E-coh": (2.1, 98.2, "right"),
           "E-driftm": (2.1, 90.6, "right"), "E-dlog": (7.4, 92.1, "left"),
           "E-damped": (7.4, 87.1, "left"), "E-arima": (7.4, 82.1, "left"),
           "E-naive": (7.4, 77.1, "left")}
    for m, (lx, ly, ha) in lab.items():
        lead = m not in ("P-rwlog", "P-etsm")
        b.annotate({**CONV, **POOL}[m], (wid[m], c.loc[m, "10"]), (lx, ly),
                   fontsize=6.5, color=INK, va="center", ha=ha,
                   arrowprops=dict(arrowstyle="-", color=INK3, linewidth=0.5,
                                   shrinkA=0, shrinkB=3) if lead else None)
    b.set_xscale("log")
    b.set_xlim(0.24, 24)
    b.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [.25, .5, 1, 2, 4, 8]))
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}"))
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xlabel("Median width / point forecast (log scale)")
    title(b, "Coverage and width at 10 years", "b")
    for ax in (a, b):
        ax.set_ylim(30, 107)
        ax.set_yticks([40, 60, 80, 100])
        style(ax)
    fig.legend(handles=[
        Line2D([], [], color=C_CONV, linewidth=1.7, linestyle=DASH, marker="o",
               markersize=4.2, markeredgecolor="white",
               label="Conventional model-based intervals"),
        Line2D([], [], color=C_POOL, linewidth=1.7, marker="^", markersize=4.2,
               markeredgecolor="white",
               label="Intervals from pooled forecast errors"),
        Line2D([], [], color=INK2, linewidth=0.9, linestyle=(0, (1, 1.5)),
               label="Nominal 95%")],
        loc="upper center", ncol=3, frameon=False, fontsize=7.2,
        bbox_to_anchor=(0.5, 1.015), handlelength=3, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, .93), w_pad=1.2)
    save(fig, "fig2_coverage.png")


def fig_population() -> None:
    t = pd.read_csv(RES / "R2_comparisons.csv", dtype={"h": str})
    t = t[(t.model == "E-coh") & (t.benchmark == "E-naive")]
    al = t[t.h == "All"].iloc[0]
    t = t[t.h != "All"].assign(hh=lambda z: z.h.astype(int)).sort_values("hh")
    assert t.hh.tolist() == HS and t.comparison.nunique() == 1
    assert (round(al.delta, 1), round(t.delta.iloc[-1], 1)) == (-21.0, -69.6)
    assert (round(t.dcov95.iloc[1], 1), round(t.dcov95.iloc[-1], 1)) == (2.3,
                                                                         13.0)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.17))
    for ax, v, se, lab, nm, let in (
            (axes[0], "delta", "se_2w", "Difference in MSIS",
             "Interval score: negative favors cohort", "a"),
            (axes[1], "dcov95", "dcov95_se2w", "Difference, percentage points",
             "Coverage of the 95% interval", "b")):
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.errorbar(t.hh, t[v], yerr=1.96 * t[se], color=C_POOL, linewidth=1.5,
                    elinewidth=1.0, capsize=2.5, capthick=1.0, marker="^",
                    markersize=4.8, markeredgecolor="white",
                    markeredgewidth=0.5)
        ax.set_xticks(HS)
        ax.set_xlim(0, 16)
        ax.set_xlabel("Horizon, years")
        ax.set_ylabel(lab)
        style(ax)
        title(ax, nm, let)
        for _, r in t.iterrows():
            print(f"  Figure 3, {v}, h = {r.h}: {r[v]:.1f} "
                  f"[{r[v] - 1.96 * r[se]:.1f}; {r[v] + 1.96 * r[se]:.1f}]")
    axes[0].set_yticks([-100, -75, -50, -25, 0])
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x:g}".replace("-", "\u2212")))
    axes[1].set_yticks([0, 5, 10, 15, 20])
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3_population.png")


def fig_misses(small: int = 100) -> None:
    t = pd.read_csv(RES / "R4_groups_h.csv", dtype={"h": str, "group": str})
    t = t[(t.group != "All") & (t.h != "All")]
    v = t.set_index(["group", "h", "pool"])
    top = v.loc[("3", "15", "same third")]
    assert (round(top.below80, 1), round(top.above80, 1)) == (28.7, 7.6)
    top = v.loc[("3", "5", "same third")]
    assert (round(top.below80, 1), round(top.above80, 1)) == (17.6, 11.8)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.27), sharey=True)
    st = {"global": dict(color=INK2, linestyle=DASH, marker="s"),
          "same third": dict(color=C_POOL, linestyle="-", marker="o")}
    names = {"1": ("Lowest third", "a"), "2": ("Middle third", "b"),
             "3": ("Top third", "c")}
    for ax, (g, (nm, let)) in zip(axes, names.items()):
        ax.axhline(0, color=INK, linewidth=0.8)
        for s in (10, -10):
            ax.axhline(s, color=INK2, linewidth=0.9, linestyle=(0, (1, 1.5)))
        for pool, kw in st.items():
            z = t[(t.group == g) & (t.pool == pool)]
            z = z.assign(hh=z.h.astype(int)).sort_values("hh")
            few = (z.n < small).to_numpy()
            for col, sgn in (("above80", 1), ("below80", -1)):
                yy = sgn * z[col].to_numpy()
                ax.plot(z.hh, yy, color=kw["color"], linestyle=kw["linestyle"],
                        linewidth=1.5)
                for sel, face in ((~few, kw["color"]), (few, "white")):
                    ax.plot(z.hh[sel], yy[sel], linestyle="none",
                            marker=kw["marker"], markersize=4, color=face,
                            markeredgewidth=.8 if face == "white" else .5,
                            markeredgecolor=kw["color"] if face == "white"
                            else "white")
            print(f"  Figure 4, third {g}, {pool}: n by horizon "
                  f"{z.n.tolist()}, countries {z.countries.tolist()}")
        ax.set_xticks(HS)
        ax.set_xlabel("Horizon, years")
        style(ax)
        title(ax, nm, let)
    axes[0].set_ylim(-36, 36)
    axes[0].set_yticks([-30, -20, -10, 0, 10, 20, 30])
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{abs(v):g}"))
    axes[0].set_ylabel("Outcomes outside the\n80% interval, %")
    for yy, lab in ((33.5, "above the interval"), (-33.5, "below the interval")):
        axes[2].text(.6, yy, lab, ha="left", va="center", fontsize=7,
                     color=INK2)
    fig.legend(handles=[
        Line2D([], [], linewidth=1.5, markersize=4, markeredgecolor="white",
               label="Global pool", **st["global"]),
        Line2D([], [], linewidth=1.5, markersize=4, markeredgecolor="white",
               label="Same-third pool", **st["same third"]),
        Line2D([], [], color=INK2, linewidth=0.9, linestyle=(0, (1, 1.5)),
               label="Nominal (10% on each side)"),
        Line2D([], [], linestyle="none", marker="o", markersize=4,
               color="white", markeredgecolor=INK2, markeredgewidth=.8,
               label=f"Fewer than {small} forecasts")],
        loc="upper center", ncol=4, frameon=False, fontsize=7.2,
        bbox_to_anchor=(0.5, 1.02), handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, .93), w_pad=1.0)
    save(fig, "fig4_misses.png")


def fig_central_asia() -> None:
    ta = pd.read_csv(RES / "R2_application.csv")
    ent = pd.read_csv(ROOT / "data" / "enrollment_panel.csv.gz")
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.25))
    for ax, let, (c_, cc) in zip(axes, "abc", {
            "Kazakhstan": 398, "Kyrgyzstan": 417, "Uzbekistan": 860}.items()):
        y = (ent[(ent.country_code == cc) & ent.enrl_uis_k.notna()]
             .drop_duplicates("year").set_index("year").enrl_uis_k
             .sort_index().loc[1995:])
        full = y.reindex(range(int(y.index.min()), 2026))
        assert full.notna().iloc[-1]
        gaps = full.index[full.isna()]
        w0 = int(gaps.max()) + 1 if len(gaps) else int(full.index.min())
        a = ta[(ta.country == c_) & (ta.model == "coh")]
        te = a[a.pool == "tercile"].sort_values("year")
        gl = a[a.pool == "global"].sort_values("year")
        yrs, y0 = np.r_[2025, te.year.values], float(te.y_2025.iloc[0])
        ax.fill_between(yrs, np.r_[y0, te.E_lo95], np.r_[y0, te.E_hi95],
                        facecolor="#f3f3f3", edgecolor="#888888",
                        linewidth=0.45, label="95% interval, same-third pool")
        ax.fill_between(yrs, np.r_[y0, te.E_lo80], np.r_[y0, te.E_hi80],
                        facecolor="#ffffff", edgecolor="#9a9a9a",
                        hatch="//////", linewidth=0.45,
                        label="80% interval, same-third pool")
        for k in ("E_lo80", "E_hi80"):
            ax.plot(yrs, np.r_[y0, gl[k]], color=INK2, linewidth=1.1,
                    linestyle=DASH, label="80% interval, global pool"
                    if k == "E_lo80" else None)
        ax.plot(yrs, np.r_[y0, te.E_med], color=C_POOL, linewidth=1.5,
                marker="^", markersize=3.6, markeredgecolor="white",
                markeredgewidth=0.5, label="Pool median, same third")
        ax.plot(yrs, np.r_[y0, te.forecast], color=INK, linewidth=1.1,
                linestyle=(0, (1, 1.2)), label="Cohort model forecast")
        ax.plot(full.loc[w0:].index, full.loc[w0:], color=INK, linewidth=1.5,
                label="Observed, training window")
        out = full.loc[:w0 - 1].dropna()
        ax.plot(out.index, out, linestyle="none", marker="o", markersize=2.6,
                color=INK2, label="Observed, outside the window")
        ax.set_yscale("log")
        ax.set_xticks([2000, 2010, 2020, 2030, 2040])
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(
            base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        style(ax)
        title(ax, c_, let, dy=-15)
        ax.tick_params(axis="x", labelsize=7)
        r40 = te[te.year == 2040].iloc[0]
        print(f"  Figure 5, {c_}: 2040, 80% {r40.E_lo80:,.0f}–{r40.E_hi80:,.0f}")
    axes[0].set_ylabel("Students, thousands (log scale)")
    hd, lb = axes[0].get_legend_handles_labels()
    order = [lb.index(s) for s in (
        "Observed, training window", "Observed, outside the window",
        "Cohort model forecast", "Pool median, same third",
        "80% interval, same-third pool", "95% interval, same-third pool",
        "80% interval, global pool")]
    fig.legend([hd[i] for i in order], [lb[i] for i in order],
               loc="upper center", ncol=4, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 1.02), columnspacing=1.0,
               handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, .89), w_pad=0.8)
    save(fig, "fig5_central_asia.png")


def main() -> None:
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 7.5,
        "axes.labelsize": 7.5, "axes.labelcolor": INK, "text.color": INK,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "hatch.linewidth": 0.38, "mathtext.fontset": "stix"})
    FIG.mkdir(parents=True, exist_ok=True)
    x = pd.read_csv(RES / "R2_forecasts.csv.gz")
    assert (len(x), int(x.in_eval_r2.sum())) == (13867, 10809)
    fig_method(x)
    fig_coverage(x)
    fig_population()
    fig_misses()
    fig_central_asia()


if __name__ == "__main__":
    main()
