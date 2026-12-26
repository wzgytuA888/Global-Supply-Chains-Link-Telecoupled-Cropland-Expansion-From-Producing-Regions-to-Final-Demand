"""Telecoupled cropland expansion (TCE), manuscript equations 4–8.

With no arguments, aggregate the supplied annual producer-by-destination
matrices (equations 7–8). Use --gloria to solve equations 4–6 first.
See README.md for the external GLORIA release 060 HDF5 layout.
"""
import argparse
import csv
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
YEARS = range(2000, 2021)


def read_matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        codes = next(reader)[1:]
        rows = list(reader)
    if len(codes) != 164 or len(set(codes)) != 164 or [r[0] for r in rows] != codes:
        raise ValueError(f"Region labels do not agree in {path}")
    return codes, [[float(v) for v in row[1:]] for row in rows]


def solve_shares(h, n_regions, n_sectors):
    """Solve (I - DZ)S = DY in row blocks for building the dense system."""
    import numpy as np
    from scipy.linalg import lu_factor, lu_solve
    from scipy.sparse import csr_matrix

    n = n_regions * n_sectors
    x = np.asarray(h["x/data"][:], dtype=float).ravel()
    if x.size != n or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Invalid gross outputs")
    inv = np.divide(1., x, out=np.zeros_like(x), where=x > 0)
    y = h["Y/data"][:].reshape(n, n_regions, 6).sum(axis=2)
    rhs = y * inv[:, None]
    m = np.empty((n, n), order="F")
    ptr = h["Z/indptr"][:]
    if len(ptr) != n + 1 or ptr[0] != 0:
        raise ValueError("Use a zero-based CSR matrix for Z")
    for i in range(0, n, 480):
        j = min(i + 480, n)
        block = slice(ptr[i], ptr[j])
        z = csr_matrix((h["Z/data"][block], h["Z/indices"][block],
                        ptr[i:j+1] - ptr[i]), shape=(j - i, n)).toarray()
        m[i:j] = -z * inv[i:j, None]
    m.flat[::n+1] += 1
    lu, piv = lu_factor(m.copy(order="F"), overwrite_a=True)
    share = lu_solve((lu, piv), rhs)
    residual = float(np.max(np.abs(m @ share - rhs)))
    if not math.isfinite(residual) or residual >= 1e-8:
        raise ArithmeticError(f"Maximum absolute residual {residual}")
    return share


def calculate_matrix(root, year, area):
    """Use the first 14 accounts of each 120-sector region for direct gains."""
    import h5py
    import numpy as np
    import pandas as pd

    with h5py.File(root / str(year) / f"Z_{year}.h5", "r") as h:
        codes = list(h["metadata/region_code"].asstr()[:])
        labels = h["metadata/final_demand_label"].asstr()[:].reshape(164, 6)
        if len(set(codes)) != 164 or len(codes) != 164 or not all(
                f"({code})" in label for code, row in zip(codes, labels) for label in row):
            raise ValueError("Check region order and final-demand columns")
        g = area.loc[area.year == year].set_index(["gloria_iso3", "sector_id"])
        order = pd.MultiIndex.from_product([codes, range(1, 15)])
        if not g.index.is_unique or len(g) != len(order):
            raise ValueError(f"Expected 164 × 14 direct gains for {year}")
        gains = g.loc[order, "area_ha"].to_numpy(dtype=float).reshape(164, 14)
        if not np.isfinite(gains).all() or (gains < 0).any():
            raise ValueError("Invalid cropland gains")
        share = solve_shares(h, 164, 120)
    crop = share.reshape(164, 120, 164)[:, :14, :]
    return codes, (gains[:, :, None] * crop).sum(axis=1)


def totals(matrix):
    """The diagonal is domestic. Count every off-diagonal flow once."""
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Expected a square area matrix")
    if not all(math.isfinite(v) for row in matrix for v in row):
        raise ValueError("Missing or nonfinite area")
    domestic = math.fsum(matrix[i][i] for i in range(n))
    tce = math.fsum(v for i, row in enumerate(matrix) for j, v in enumerate(row) if i != j)
    return domestic, tce


def report(period, domestic, tce):
    total = domestic + tce
    if total <= 0:
        raise ValueError("The attributed area must be positive")
    print(f"{period},{domestic:.6f},{tce:.6f},{total:.6f},{100 * tce / total:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloria", type=Path, help="Root of external annual GLORIA HDF5 inputs")
    parser.add_argument("--year", type=int, choices=YEARS, help="Start year of a single interval")
    args = parser.parse_args()
    years = [args.year] if args.year is not None else YEARS
    if args.gloria:
        import pandas as pd
        area = pd.read_csv(DATA / "cropland_by_region_sector.csv")
    domestic, cross = [], []
    print("period,domestic_ha,TCE_ha,attributed_ha,TCE_share_percent")
    for year in years:
        if args.gloria:
            _, matrix = calculate_matrix(args.gloria, year, area)
        else:
            _, matrix = read_matrix(DATA / "flows" / f"transfer_{year}_ha.csv")
        d, x = totals(matrix)
        report(year, d, x)
        domestic.append(d)
        cross.append(x)
    if args.year is None:
        report("2000-2020", math.fsum(domestic), math.fsum(cross))


if __name__ == "__main__":
    main()
