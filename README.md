# Empirical prediction intervals for tertiary enrollment forecasting across 149 education systems

Data, code and full results for the article by Adilzhan Kulmagambetov and
Assemgul Tynykulova.

The article tests how often tertiary enrollment falls inside the prediction
intervals of forecasts made 1 to 15 years ahead. It compares model-based
intervals with intervals built from the past forecast errors of many countries
(Algorithm 1 in the article), on 10,809 rolling-origin forecasts for 149
education systems.

## Reproduce the results

Python 3.11 and the packages in `requirements.txt` are needed.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python bash run_all.sh
```

The full run takes two to three minutes on a 10-core machine and needs no internet
connection after the packages are installed. It rebuilds the panel in `data/`
and overwrites `results/` and `figures/`. The scripts check key numbers against
earlier steps and stop if something does not match. Random seeds are fixed.

## Scripts

`run_all.sh` runs these scripts in order.

| Script | What it does | Output |
|---|---|---|
| `build_panel.py` | Joins UIS enrollment with WPP population | `data/enrollment_panel.csv.gz` |
| `uis_lag.py` | Publication lag of UIS enrollment | `uis_lag.csv` |
| `intervals.py` | Stage 1: forecasts, analytical and empirical intervals, comparisons C1–C3, sensitivity, application | `T_*.csv`, `pool_quantiles.csv`, `forecasts_intervals.csv.gz` |
| `extended_methods.py` | Stage 2, post hoc: further models and intervals, participation thirds, historical WPP revisions, two-way clustering | `R2_*.csv`, `R2_forecasts.csv.gz` |
| `logrw_boosting.py` | Stage 3, post hoc: log random walk, gradient boosting | `R3_*.csv` |
| `robustness.py` | Stage 4, post hoc: normal quantiles, thirds by horizon, robustness, lagged archives | `R4_*.csv` |
| `article_tables.py` | Standard errors for Tables 4 and 5 | `A_*.csv` |
| `figures.py` | Figures 1–5 | `figures/*.png` |

`arima_utils.py` and `wpp_revisions.py` are helper modules.

## Where the numbers of the article come from

| Article | File in `results/` | Rows |
|---|---|---|
| Table 2 | `R2_intervals.csv`; `R3_intervals.csv` (log random walk); `R4_normal_intervals.csv` (cohort, normal quantiles: `N-coh`) | `h` = 1, 5, 10, 15, All |
| Table 3 | `R2_comparisons.csv` (C1–C3; cohort − naive is C4); `R3_comparisons.csv` (C15); `R3_gbm_comparisons.csv` (G1, G2) | `h` = 5, 10, 15, All; `delta`, `se_2w`, `p_2w` |
| Table 4 | `A_robustness.csv` | C4 is cohort − naive |
| Table 5 | `A_thirds.csv` | `group` 1 = lowest, 3 = highest |
| Table 6 | `R2_application.csv` | `model` = coh; `pool` = tercile or global |
| Figure 1 | `R2_forecasts.csv.gz` | Uzbekistan, origin 2010 |
| Figure 2 | `R2_intervals.csv`, `R3_intervals.csv` | |
| Figure 3 | `R2_comparisons.csv` | C4 |
| Figure 4 | `R4_groups_h.csv` | |
| Figure 5 | `R2_application.csv` | |
| Coverage of gradient boosting | `R3_gbm_intervals.csv` | |
| Coverage by participation third, global pool | `R2_groups.csv` | |
| Historical WPP revisions | `R2_realtime.csv`, `R2_revision_M.csv` | |
| Influential forecast (Oman) | `R4_influential.csv` | |
| Publication lag of UIS data | `uis_lag.csv` | release 2025-09 |

Method codes: `P-` analytical or simulated intervals of the model, `B-`
residual bootstrap, `E-` empirical intervals, `N-` normal quantiles of the same
error archive. Models: `naive`, `damped` (ETS(A,Ad,N) on levels), `dlog` (the
same on logarithms), `etsm` (ETS(M,Ad,N)), `arima`, `rwlog` (log random walk),
`coh` (cohort), `driftm` (drift × M), `share` (participation trend × P), `gbm`
(gradient boosting). The suffix `·G` marks the pool of the same participation
third.

## Comparisons chosen in advance and post hoc

Comparisons C1–C3 were chosen before the results were computed but were not
registered. Everything from stages 2–4 is post hoc. The column `prespecified`
in the comparison tables of stages 2 and 3 marks C1–C3.

## Data and licences

[data/README.md](data/README.md) describes every file, its source and terms of
use. The code is released under the [MIT licence](LICENSE). The data belong to
the UNESCO Institute for Statistics and the United Nations and keep their own
licences.
