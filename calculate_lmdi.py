"""Additive LMDI decomposition of cross-border cropland expansion in hectares.

Default: Figure 5, four five-year changes, based on the annual sector flows.
Use --step 1 for annual changes (needs Section3.2/Results for intervening\nyears) or --step 20 for a single endpoint comparison.
For Figure S4 use --q-dir DIR (annual induced output) or --gloria DIR
(prepared GLORIA 060 HDF5, as in calculate_tce.py). For the separate task
of aggregating existing S4 contributions use --wdi-summary.
Inputs are read only. Use --out DIR to save results as CSV.

Python 3.11 with numpy, pandas, pyarrow, openpyxl. The HDF5 solve also
requires scipy, h5py and the accompanying calculate_tce.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ["intensity", "geography", "crop", "dependence", "affluence", "population"]
AREAS = ["start_ha", "end_ha", "covered_start", "covered_end"]
METRICS = AREAS + FACTORS + ["uncovered", "multiple_zero_abs_ha"]
SECTORS = [f"S{i:02d}" for i in range(1, 15)]


def project_root():
    for p in Path(__file__).resolve().parents:
        if (p / "Section3.4/inputs/macro.xlsx").is_file():
            return p
    raise FileNotFoundError("Specify --root for the project containing Section3.4.")


def read_wdi(path, regions):
    panel = pd.read_csv(path).set_index(["year", "region"])
    years = range(2000, 2021)
    panel = panel.reindex(pd.MultiIndex.from_product([years, regions], names=["year", "region"]))
    kd, cd = panel["NY.GDP.MKTP.KD"], panel["NY.GDP.MKTP.CD"]
    ok = (kd.gt(0) & cd.gt(0) & np.isfinite(kd) & np.isfinite(cd))
    complete = ok.groupby(level="region").transform("all")
    if complete.sum() != 154 * 21:
        raise ValueError("The fixed WDI panel should contain 154 regions in all 21 years.")
    return pd.DataFrame({"price": (cd / kd).where(complete), "gdp": kd.where(complete)})


def induced_output(year, regions, q_dir, gloria):
    """Current-price crop output by producer, crop sector and destination."""
    if q_dir:
        with np.load(q_dir / f"{year}.npz", allow_pickle=False) as h:
            if list(h["regs"].astype(str)) != list(regions):
                raise ValueError("Region order in the output cache differs from the flow data.")
            q = h["q"]
    else:
        import h5py
        from calculate_tce import solve_shares
        with h5py.File(gloria / str(year) / f"Z_{year}.h5", "r") as h:
            if list(h["metadata/region_code"].asstr()[:]) != list(regions):
                raise ValueError("Inconsistent GLORIA region order.")
            labels = h["metadata/final_demand_label"].asstr()[:].reshape(164, 6)
            if any(f"({region})" not in v for region, row in zip(regions, labels) for v in row):
                raise ValueError("Inconsistent final-demand column order.")
            # Output = gross output times the destination shares in Equation 4.
            share = solve_shares(h, 164, 120)
            q = (share * h["x/data"][:].reshape(-1, 1)).reshape(164, 120, 164)[:, :14, :]
    if q.shape != (164, 14, 164) or not np.isfinite(q).all() or q.min() < -1e-9:
        raise ValueError(f"Invalid induced output for {year}.")
    return np.maximum(q, 0.0)


def factors(flow, area, output, price, gdp_pc, population, q=None):
    """Producer × crop × destination. Domestic output enters the share denominators."""
    with np.errstate(invalid="ignore", divide="ignore"):
        price = price[:, None, None]
        intensity = np.where(output > 0, area * price / output, np.nan)
        if q is None:
            # Figure 5 uses identifiable crop output and the additional GDP adjustment.
            intensity = np.where(intensity > 0, intensity, np.nan)
            real = flow / intensity
        else:
            # Figure S4 includes positive output even when mapped gains are zero.
            real = q / price
        real = np.where(np.isfinite(real), real, 0.0)
        crop = real.sum(axis=0, keepdims=True)
        total = crop.sum(axis=1, keepdims=True)
        return (intensity, real / crop, crop / total,
                total / (gdp_pc * population), gdp_pc, population)


def state(year, raw, regions, macro, prices, wdi, q_dir, gloria):
    rows = pd.MultiIndex.from_product([regions, SECTORS])
    folder = raw / str(year)
    # Section3.4 stores the five-year benchmarks. The complete series is in Section3.2.
    if not (folder / "direct_accounts.csv").is_file():
        folder = raw.parents[1] / "Section3.2/Results" / str(year)
    df = pd.read_parquet(folder / "sector_transfer_ha.parquet").loc[rows, regions]
    flow = df.to_numpy(float).reshape(164, 14, 164)
    acc = pd.read_csv(folder / "direct_accounts.csv").set_index(["gloria_iso3", "sector_code"]).loc[rows]
    area = acc.area_ha.to_numpy(float).reshape(164, 14, 1)
    output = acc.gross_output_thousand_USD.to_numpy(float).reshape(164, 14, 1)
    if any(not np.isfinite(x).all() or x.min() < 0 for x in (flow, area, output)):
        raise ValueError(f"Check the sector accounts for {year}.")
    m = macro.loc[year].reindex(regions)
    population = m["人口 CII.POP"].where(m["人口 CII.POP"] > 0).to_numpy(float)
    if wdi is None:
        price = (prices[year] / prices[2015]).to_numpy(float)
        price[~np.isfinite(price) | (price <= 0)] = np.nan
        gdp_pc = m["人均GDP"].where(m["人均GDP"] > 0).to_numpy(float) / price
        q = None
    else:
        w = wdi.loc[year].reindex(regions)
        price = w.price.to_numpy(float)
        gdp_pc = w.gdp.to_numpy(float) / (1000 * population)
        q = induced_output(year, regions, q_dir, gloria)
        # Area is in ha and monetary output in thousands of current USD.
        check = q * np.divide(area, output, out=np.zeros_like(area), where=output > 0)
        np.testing.assert_allclose(check, flow, atol=1e-6, rtol=1e-10)
    return flow, factors(flow, area, output, price, gdp_pc, population, q)


def decompose(old, new):
    """Log-mean weights, analytical zero limits and uncovered change by destination."""
    a, left = old
    b, right = new
    cross = ~np.eye(a.shape[0], dtype=bool)[:, None, :]
    good = np.broadcast_to(cross, a.shape).copy()
    zeros = np.zeros_like(a, dtype=np.int8)
    for p, q in zip(left, right):
        good &= np.isfinite(p) & np.isfinite(q) & (p >= 0) & (q >= 0)
        zeros += (p == 0) ^ (q == 0)
    positive = good & (a > 0) & (b > 0)
    boundary = good & ((a == 0) ^ (b == 0)) & (zeros > 0)
    covered = positive | boundary
    change = b - a
    weight = np.zeros_like(a, dtype=float)
    equal = positive & (a == b)
    near = positive & ~equal & (abs(change) < a / 2)
    far = positive & ~equal & ~near
    weight[equal] = a[equal]
    weight[near] = change[near] / np.log1p(change[near] / a[near])
    weight[far] = change[far] / (np.log(b[far]) - np.log(a[far]))

    def aggregate(values):
        return np.where(cross, values, 0.0).sum(axis=(0, 1))

    result = {}
    total = np.zeros_like(weight)
    for label, p, q in zip(FACTORS, left, right):
        with np.errstate(invalid="ignore", divide="ignore"):
            effect = weight * np.where(positive, np.log(q) - np.log(p), 0.0)
        take = boundary & ((p == 0) ^ (q == 0))
        effect[take] = change[take] / zeros[take]
        total += effect
        result[label] = aggregate(effect)
    np.testing.assert_allclose(total, np.where(covered, change, 0), rtol=0, atol=1e-5)
    result.update(start_ha=aggregate(a), end_ha=aggregate(b),
                  covered_start=aggregate(a * covered), covered_end=aggregate(b * covered),
                  uncovered=aggregate(change * ~covered),
                  multiple_zero_abs_ha=aggregate(np.where(boundary & (zeros > 1), abs(change), 0)))
    return result


def calculate(root, step, q_dir=None, gloria=None, wdi_path=None):
    raw = root / "Section3.4/inputs"
    classes = pd.read_csv(raw / "regions.csv").sort_values("gloria_id").set_index("gloria_iso3")
    regions = classes.index
    macro = pd.read_excel(raw / "macro.xlsx", sheet_name=1)
    macro = macro.loc[macro.Lfd_Nr.ne(46)].replace({"Region_acronyms": {"SSD": "SDS"}})
    macro = macro.set_index(["年份", "Region_acronyms"])
    prices = pd.read_excel(raw / "macro.xlsx", sheet_name=2)
    prices = prices.replace({"Region_acronyms": {"SSD": "SDS"}}).set_index("Region_acronyms").reindex(regions)
    wdi = None
    if q_dir or gloria:
        wdi = read_wdi(wdi_path or root / "重投整理/复核数据/02_WDI.csv", regions)
    previous, tables = None, []
    for year in range(2000, 2021, step):
        current = state(year, raw, regions, macro, prices, wdi, q_dir, gloria)
        if previous is not None:
            table = pd.DataFrame(decompose(previous, current), index=regions)
            table = table.assign(start=year-step, end=year, step=step,
                                 income=classes.income_group_c4,
                                 mode="D_WDI_common" if wdi is not None else "A_original")
            tables.append(table.reset_index())
        previous = current
    return pd.concat(tables, ignore_index=True)


def summarize(df, step):
    if (len(df) != 164 * (20 // step) or df.duplicated(["start", "gloria_iso3"]).any()
            or df.income.isna().any() or not np.isfinite(df[METRICS].to_numpy()).all()):
        raise ValueError("Incomplete or duplicate decomposition rows.")
    error = df[FACTORS + ["uncovered"]].sum(axis=1) - (df.end_ha - df.start_ha)
    # The fixed-panel calculation retains the original 1e-5 ha closure tolerance.
    tolerance = 1e-5 if df["mode"].eq("D_WDI_common").all() else 1e-6
    np.testing.assert_allclose(error, 0, rtol=0, atol=tolerance)
    keys = ["step", "mode", "start", "end"]
    result = {"regions": df}
    for key, extra in (("global", []), ("income_groups", ["income"])):
        table = df.groupby(keys + extra, as_index=False)[METRICS].sum()
        table["delta_ha"] = table.end_ha - table.start_ha
        table["closure_error_ha"] = table[FACTORS + ["uncovered"]].sum(axis=1) - table.delta_ha
        np.testing.assert_allclose(table.closure_error_ha, 0, rtol=0, atol=1e-5)
        result[key] = table
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Project containing Section3.4/inputs")
    parser.add_argument("--step", type=int, choices=[1, 5, 20], default=5)
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--q-dir", type=Path, help="Figure S4, YEAR.npz with q and regs")
    source.add_argument("--gloria", type=Path, help="Figure S4, ROOT/YEAR/Z_YEAR.h5")
    source.add_argument("--wdi-summary", action="store_true",
                        help="Aggregate archived Figure S4 destination contributions only")
    parser.add_argument("--wdi-csv", type=Path, help="Optional WDI input for --q-dir or --gloria")
    args = parser.parse_args()
    if args.wdi_csv and not (args.q_dir or args.gloria):
        parser.error("--wdi-csv needs --q-dir or --gloria")
    root = args.root or project_root()
    if args.wdi_summary:
        df = pd.read_csv(root / "重投整理/复核数据/03_消费地.csv")
        df = df.loc[df["mode"].eq("D_WDI_common") & df.step.eq(args.step)].copy()
        label = "S4_aggregated"
    else:
        df = calculate(root, args.step, args.q_dir, args.gloria, args.wdi_csv)
        label = "S4_recalculated" if args.q_dir or args.gloria else "Fig5"
    results = summarize(df, args.step)
    print(results["global"].assign(source=label).to_csv(index=False, lineterminator="\n"), end="")
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        for key, table in results.items():
            table.to_csv(args.out / f"lmdi_{label}_{args.step}yr_{key}.csv", index=False)


if __name__ == "__main__":
    main()
