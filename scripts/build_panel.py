from __future__ import annotations

import gzip
import io
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
UIS_VERSION = "20260507-91260335"


def main() -> None:
    countries = pd.read_csv(DATA / "countries.csv")
    pop = pd.read_csv(DATA / "wpp2024_pop_age18_22.csv.gz")
    uis = pd.read_csv(DATA / "uis_enrollment_versions.csv.gz")

    pop = (pop.groupby(["country_code", "year"])["pop"]
           .agg(["sum", "size"]).reset_index())
    assert (pop["size"] == 5).all()
    pop = pop.rename(columns={"sum": "pop18_22"}).drop(columns="size")

    uis = uis[(uis.version == UIS_VERSION) & (uis.indicatorId == 25053)]
    uis = uis.rename(columns={"geoUnit": "iso3"})[["iso3", "year", "value"]]
    assert not uis.duplicated(["iso3", "year"]).any()

    panel = (pop.merge(countries, on="country_code", how="left",
                       validate="many_to_one")
             .merge(uis, on=["iso3", "year"], how="left",
                    validate="many_to_one"))
    panel["enrl_uis_k"] = panel.value / 1000.0
    panel = (panel[["country_code", "iso3", "name", "area_name", "year",
                    "enrl_uis_k", "pop18_22"]]
             .sort_values(["country_code", "year"]))

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(panel.to_csv(index=False).encode())
    (DATA / "enrollment_panel.csv.gz").write_bytes(buf.getvalue())

    e = panel[panel.enrl_uis_k.notna()]
    print(f"data/enrollment_panel.csv.gz: {len(panel)} rows; enrollment for "
          f"{len(e)} country-years, {e.country_code.nunique()} countries, "
          f"{e.year.min()}-{e.year.max()}")


if __name__ == "__main__":
    main()
