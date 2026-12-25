# Data

## Source files

| File | Contents | Source |
|---|---|---|
| `uis_enrollment_versions.csv.gz` | Tertiary enrollment, all programmes (ISCED 5–8), number of students, 1970–2025; five data versions released from 2024-09 to 2026-05 | UNESCO Institute for Statistics (UIS), indicator 25053, UIS data API |
| `wpp2024_pop_age18_22.csv.gz` | Population by single year of age, 18 to 22, thousands, 1949–2100 (estimates, then projections) | UN World Population Prospects (WPP) 2024, from the R package `wpp2024` (github.com/PPgp/wpp2024) |
| `wpp_revisions_20_24.csv.gz` | Population aged 20–24, thousands, in the WPP revisions of 2008, 2010, 2012, 2015, 2017, 2019, 2022 and 2024 | R packages `wpp2008` to `wpp2019` (github.com/cran) and `wpp2022`, `wpp2024` (github.com/PPgp) |
| `wpp2008_projection_20_24.csv.gz` | Projections of the 2008 revision, ages 20–24 (the `wpp2008` package has estimates only) | UN Population Division archive, WPP2008-CSV-data.zip, medium variant |
| `countries.csv` | 236 countries and territories: UN M49 code, ISO 3166 alpha-3 code, name, continent | WPP 2024 names and regions |

The article uses UIS data version `20260507-91260335`. The other four versions
serve only to measure the publication lag. The WPP files contain only the ages
that the analysis needs.

## Built file

`enrollment_panel.csv.gz` is written by `scripts/build_panel.py` from the
files above. It has one row per country and year.

| Column | Meaning |
|---|---|
| `country_code` | UN M49 code |
| `iso3` | ISO 3166 alpha-3 code (empty for Kosovo) |
| `name`, `area_name` | Country or territory, continent |
| `year` | Year |
| `enrl_uis_k` | Tertiary enrollment, thousands; empty where UIS has no value |
| `pop18_22` | Population aged 18–22, thousands |

No missing enrollment value is filled in.

## `reference/`

Forecasts computed by the authors at an earlier stage of the project with
separate code. The scripts recompute them and stop if the results differ.

| File | Contents | Use |
|---|---|---|
| `point_forecasts.csv.gz` | Naive, cohort and drift × M point forecasts for the 13,867 combinations of country, origin and horizon, the MASE scale and sample flags | Check and sample flags in `intervals.py` |
| `historical_revision_forecasts.csv.gz` | Cohort and drift × M forecasts at 5 and 10 years with the multiplier M from the WPP revision available at the time of issue | Input of `T_vintage.csv`; check in `extended_methods.py` |
| `auto_arima_forecasts.csv.gz` | Auto-ARIMA forecasts with the selected orders, and damped trend forecasts on logarithms | Check in `extended_methods.py` |

## Terms of use

The data belong to their producers, and the MIT licence of the code does not
cover them.

- **UIS:** Creative Commons Attribution-ShareAlike 4.0 International, according
  to the terms of the UIS Data Browser
  (https://databrowser.uis.unesco.org/terms-and-conditions). Files with UIS
  values here, including `enrollment_panel.csv.gz`, fall under the same licence.
  Source: UNESCO Institute for Statistics (UIS),
  https://databrowser.uis.unesco.org, data version 20260507-91260335.
- **WPP:** United Nations, Department of Economic and Social Affairs,
  Population Division, World Population Prospects. The 2024 revision is
  published under Creative Commons Attribution 3.0 IGO
  (http://creativecommons.org/licenses/by/3.0/igo/). See
  https://population.un.org/wpp for the current terms.

UIS and WPP values were subset and combined as described above; the
producers have not endorsed this work.
