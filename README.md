# Global Supply Chains Link Telecoupled Cropland Expansion From Producing Regions to Final Demand

Python scripts for attributing cropland expansion to final demand, measuring regional inequality and decomposing changes in cross-border footprints. The study covers 21 annual transitions, from 2000–2001 through 2020–2021. The year in a file name denotes the start of the transition.

This repository contains the calculation code. Running the analyses requires external inputs. The research data, GLORIA economic tables and plotting scripts are outside this repository.

| Script | What it calculates |
| --- | --- |
| `calculate_tce.py` | Domestic and cross-border area in hectares, total attributed area and the cross-border share in percent |
| `calculate_inequality.py` | Population-weighted Gini coefficients, income concentration indices and cumulative curves for production and consumption footprints |
| `calculate_lmdi.py` | Additive logarithmic mean Divisia index (LMDI) contributions by destination, income group and globally |

## Setup

Use Python 3.11. The dependency list records the versions used in the analysis. Run the commands below from the repository root.

~~~sh
python -m pip install -r requirements.txt
python calculate_tce.py --help
python calculate_inequality.py --help
python calculate_lmdi.py --help
~~~

## Cross-border attribution

Place annual files in the `data/flows` directory, using the naming pattern shown below. Each CSV contains a 164 × 164 matrix of hectares. The first column identifies producing regions. The other columns are the same regions in the same order, as final-demand destinations.

~~~text
data/flows/transfer_2000_ha.csv
data/flows/transfer_2001_ha.csv
...
data/flows/transfer_2020_ha.csv
~~~

~~~sh
python calculate_tce.py --year 2020
python calculate_tce.py
~~~

The default calculation only uses the Python standard library. The diagonal measures domestic demand. Summing each off-diagonal entry once gives telecoupled cropland expansion (TCE). The pooled share divides the sum of cross-border hectares by the sum of all attributed hectares across the 21 intervals.

To solve the multiregional input–output system first, supply the direct gains in data/cropland_by_region_sector.csv with columns year, gloria_iso3, sector_id and area_ha. Each year needs 164 regions and 14 crop sectors numbered 1–14. Obtain [GLORIA release 060](https://ielab.info/resources/gloria) separately. The solver expects prepared HDF5 files under GLORIA_ROOT/YEAR/Z_YEAR.h5. For example, the first file is GLORIA_ROOT/2000/Z_2000.h5.

~~~sh
python calculate_tce.py --gloria GLORIA_ROOT --year 2000
~~~

| HDF5 dataset | Layout |
| --- | --- |
| metadata/region_code | 164 region strings in account order |
| metadata/final_demand_label | Six consecutive categories per destination, with each region code in parentheses |
| x/data | Gross output for 19,680 accounts, ordered by region and then sector |
| Y/data | 19,680 rows and 984 final-demand columns |
| Z/data, Z/indices, Z/indptr | Intermediate transactions as a zero-based compressed sparse row matrix, with supplying accounts in rows |

All monetary inputs use the same units. The dense linear solve needs substantial memory. Allow at least 12 GB of available RAM.

## Inequality

Use either the benchmark panel CSV or the project directory structure below. Replace PROJECT_ROOT with the path to the local data project. The benchmark panel contains 153 regions for 2000, 2010 and 2020. Required fields are year, region, development, pop_k (population in thousands), gdp_per_capita, production_ha and consumption_ha.

~~~sh
python calculate_inequality.py --benchmark-csv data/inequality/benchmark_regions.csv --out results
python calculate_inequality.py --root PROJECT_ROOT --out results
~~~

The project route uses Section3.3/Results/地区年度明细.csv and Section3.4/inputs/{macro.xlsx, regions.csv}. The script ranks regions by footprint per person for the Gini coefficient and by GDP per person for the income concentration index.

## LMDI decomposition

~~~sh
python calculate_lmdi.py --root PROJECT_ROOT --step 5 --out results
~~~

The six contributions are expansion intensity, producer geography, crop mix, agricultural dependence, GDP per capita and population. The calculation reports uncovered change separately. Contributions plus uncovered change must equal the change in TCE.

The main analysis uses Section3.4/inputs/regions.csv, macro.xlsx and annual subdirectories containing direct_accounts.csv and sector_transfer_ha.parquet. Intermediate years for annual calculations can also come from Section3.2/Results/YEAR. The step can be 1, 5 or 20 years.

For the fixed-panel sensitivity analysis, use --q-dir with annual YEAR.npz files containing induced output q and region codes regs, or --gloria with the prepared HDF5 inputs above. Supply the World Development Indicators table with --wdi-csv. This table uses region, year, NY.GDP.MKTP.KD and NY.GDP.MKTP.CD. The separate --wdi-summary option aggregates existing destination contributions from 重投整理/复核数据/03_消费地.csv. It does not recompute the underlying decomposition.
