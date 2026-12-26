"""Population-weighted Gini and income concentration indices (Figures 6 and S8).

Python 3.11, numpy, pandas, openpyxl. No plotting or downloads.
Run in the project tree or pass --root PATH. To use the processed review
data alone, pass --benchmark-csv data/inequality/benchmark_regions.csv.
The latter input already contains the common sample selected in Table S5.
Use --out PATH to also save indices and cumulative curve coordinates.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = (2000, 2010, 2020)
GROUPS = {"All regions": 153, "Developed": 39, "Developing": 114}
ACCOUNTS = {"PBA": "production_ha", "CBA": "consumption_ha"}


def project_root():
    for p in Path(__file__).resolve().parents:
        if (p / "Section3.4/inputs/macro.xlsx").is_file():
            return p
    raise FileNotFoundError("Specify --root or --benchmark-csv.")


def common_sample(root):
    """Positive population for 21 years and positive GDP per capita at all benchmarks."""
    source = root / "Section3.4/inputs"
    detail = pd.read_csv(root / "Section3.3/Results/地区年度明细.csv")
    classes = pd.read_csv(source / "regions.csv").set_index("gloria_iso3")
    macro = pd.read_excel(source / "macro.xlsx", sheet_name=1)
    # Remove the duplicate historical Yemen entry and harmonize South Sudan.
    gd = macro.loc[macro.Lfd_Nr.ne(46), ["Region_acronyms", "年份", "人均GDP"]].copy()
    gd.columns = ["region", "year", "gdp_per_capita"]
    gd["region"] = gd.region.replace({"SSD": "SDS"})
    if (len(detail) != 164 * 21 or detail.duplicated(["year", "region"]).any()
            or set(detail.year) != set(range(2000, 2021))
            or set(detail.region) != set(classes.index)):
        raise ValueError("Expected one record per region and year, 2000–2020.")
    pop_ok = detail.pop_k.gt(0).groupby(detail.region).sum().eq(21)
    panel = detail[detail.year.isin(YEARS)].merge(
        gd, on=["region", "year"], how="left", validate="one_to_one")
    gdp_ok = panel.gdp_per_capita.gt(0).groupby(panel.region).sum().eq(len(YEARS))
    panel = panel[panel.region.isin(pop_ok.index[pop_ok & gdp_ok])].copy()
    panel["development"] = panel.region.map(classes.dev_status)
    return panel


def validate_panel(panel):
    if len(panel) != 459 or panel.duplicated(["region", "year"]).any():
        raise ValueError("Expected 153 regions at each of three benchmarks.")
    if (set(panel.year) != set(YEARS) or panel.region.nunique() != 153
            or panel.development.isna().any()
            or not panel.groupby("region").development.nunique().eq(1).all()):
        raise ValueError("The regional panel and classifications must be fixed.")
    vals = panel[["pop_k", "gdp_per_capita", *ACCOUNTS.values()]].to_numpy(float)
    if (not np.isfinite(vals).all() or (vals[:, :2] <= 0).any()
            or (vals[:, 2:] < 0).any()):
        raise ValueError("Check population, GDP per capita and footprint areas.")
    labels = panel.development.replace({"Developed region": "Developed",
                                        "Developing region": "Developing",
                                        "Least developed region": "Developing",
                                        "Emerging region": "Developing"})
    if set(labels) != {"Developed", "Developing"}:
        raise ValueError("Unexpected development group.")
    return panel.assign(group=labels, population=panel.pop_k * 1000.0)


def curve(sample, field, metric):
    """Integrate the Lorenz or concentration curve from lowest to highest rank."""
    key = sample[field] / sample.population if metric == "Gini" else sample.gdp_per_capita
    # Tied ranks enter the concentration curve as one population block.
    ranked = sample.groupby(key, sort=True)[["population", field]].sum()
    pop, area = ranked.population.to_numpy(float), ranked[field].to_numpy(float)
    if area.sum() <= 0:
        raise ValueError("An index is undefined for zero total area.")
    weights = pop / pop.sum()
    x = np.r_[0., np.cumsum(weights)]
    y = np.r_[0., np.cumsum(area) / area.sum()]
    value = 1.0 - np.dot(np.diff(x), y[1:] + y[:-1])
    # Independent check by pairwise differences or fractional population ranks.
    if metric == "Gini":
        pc = area / pop
        check = (weights @ np.abs(np.subtract.outer(pc, pc)) @ weights
                 / (2 * (weights @ pc)))
    else:
        check = 2 * (area @ (x[1:] - weights / 2)) / area.sum() - 1
    np.testing.assert_allclose(value, check, rtol=0, atol=1e-12)
    return value, x, y


def calculate(panel):
    panel = validate_panel(panel)
    rows, curves = [], []
    for year in YEARS:
        annual = panel.loc[panel.year.eq(year)]
        for group, n in GROUPS.items():
            view = annual if group == "All regions" else annual[annual.group.eq(group)]
            if len(view) != n:
                raise ValueError(f"Check Table S5 membership for {group} in {year}.")
            for account, field in ACCOUNTS.items():
                for metric in ("Gini", "CI"):
                    value, x, y = curve(view, field, metric)
                    rows.append((year, group, account, metric, n, value))
                    curves.append(pd.DataFrame({
                        "year": year, "group": group, "account": account, "index": metric,
                        "cumulative_population_share": x, "cumulative_footprint_share": y}))
    cols = ["year", "group", "account", "index", "n", "value"]
    return pd.DataFrame(rows, columns=cols), pd.concat(curves, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Project containing Section3.3 and Section3.4")
    source.add_argument("--benchmark-csv", type=Path, help="Preselected regional panel")
    parser.add_argument("--out", type=Path, help="Optional results directory")
    args = parser.parse_args()
    panel = (pd.read_csv(args.benchmark_csv) if args.benchmark_csv
             else common_sample(args.root or project_root()))
    results, points = calculate(panel)
    print(results.to_csv(index=False, lineterminator="\n"), end="")
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        results.to_csv(args.out / "inequality_indices.csv", index=False)
        points.to_csv(args.out / "inequality_curves.csv", index=False)


if __name__ == "__main__":
    main()
