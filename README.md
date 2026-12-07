# Background climate and the informal-settlement surface heat penalty in four Southern African cities (2014–2025)

Code, result tables and figures for the paper:

> Katabarwa Murenzi Gilbert, Qian Shi. *Background Climate Modulates the Informal-Settlement Surface Heat Penalty: Twelve Warm Seasons of Landsat Observations in Four Southern African Cities.* Submitted to the *International Journal of Climatology*.

**Data DOI (Zenodo):** https://doi.org/10.5281/zenodo.24818789
**Contact:** Qian Shi (corresponding author), qianshi@tongji.edu.cn, Tongji University, Shanghai, China

## What the study does

We compare daytime land surface temperature (LST) in informal and formal built-up areas of Johannesburg, Windhoek, Gaborone and Maputo. The analysis uses twelve warm seasons (October–March, 2014–2025) of Landsat 8/9 data and 2025 informal-settlement probability maps from Sentinel-2. We then ask whether the informal–formal contrast depends on the seasonal background climate and on ENSO.

| Step | Method |
|---|---|
| LST | Landsat 8/9 Collection 2 Level-2 surface temperature, warm-season median, ≥ 3 clear observations, 90 m grid |
| Settlement masks | Informal: P > 0.7 and Dynamic World built ≥ 0.3; formal: P < 0.3 and built ≥ 0.5 |
| Heat metrics | Seasonal SUHI (5/10/15 km rural rings); informal heat penalty (informal − formal median LST) with 1 km block-bootstrap 95% CI and 5 sensitivity variants |
| Persistence | 12 seasons; sign test; Sen's slope + Mann–Kendall |
| Climate sensitivity | Seasonal informal–formal contrast regressed on seasonal rural-reference LST (anomalies, 48 city-seasons); 95% CI from 5,000 season resamples within cities |
| ENSO | October–March Oceanic Niño Index (NOAA CPC, ERSSTv6); Pearson and Spearman correlation, 10,000-permutation test, Mann–Whitney test; 2015/16 excluded as a check |
| Modelling | Random forest (13 predictors); random, 1 km block, buffered-block and leave-one-city-out validation; residual Moran's I; 10 seeds; independent-year test |
| Explanation | SHAP, permutation importance, VIF, partial dependence |
| Exposure | Getis–Ord Gi* hotspots; GHS-POP population shares; MODIS night-time and ERA5-Land checks |

## Main results

- **A persistent but city-dependent penalty.** Informal areas were hotter than formal areas in all 12 seasons in Johannesburg (mean +2.56 °C), in 11 of 12 in Gaborone (+0.92 °C) and in 9 of 12 in Maputo (+0.57 °C, not significant). Windhoek's informal areas were not hotter (mean −0.45 °C; hotter in only 3 of 12 seasons).
- **Background climate modulates the penalty.** Within cities, the contrast narrowed by 0.17 °C (95% CI 0.08–0.26) for each 1 °C warmer seasonal rural surface background. Across cities, it was largest in the coolest setting (Johannesburg) and absent in the hottest, most arid one (Windhoek).
- **ENSO.** Rural backgrounds were warmest in El Niño seasons (r = 0.76 with the October–March ONI, n = 12). The direct association between ENSO and the contrast depended on the 2015/16 event.
- **Other results.** City-scale SUHI did not indicate the penalty, vegetation deficit explained it, and the models did not transfer between cities.

## Repository structure

```
├── README.md
├── LICENSE                  MIT licence (code)
├── environment.yml          conda environment
├── gee/                     Google Earth Engine script (JavaScript)
├── code/                    Python scripts and notebooks as run
├── results_tables/          all result tables (CSV), run logs, summaries (JSON)
└── figures/                 figures (PNG)
```

| File | Purpose |
|---|---|
| `gee/M3_GEE_allcities.js` | Exports the LST series 2014–2025, 2025 predictors, MODIS LST and ERA5-Land tables for the four cities |
| `code/00_environment_check.ipynb` | Checks that rasterio, geopandas and shap import |
| `code/01_verify_GEE_exports.ipynb` | Quality checks of every GEE export for the four cities |
| `code/02_build_90m_datasets.ipynb` | Settings; builds the 90 m city datasets |
| `code/03_run_analysis_R2-R11_F1-F5.ipynb` | Main run and follow-up run as executed (writes the T_R* and T_F* tables) |
| `code/M3_analysis.py` | Script version of the main analysis: LST checks, SUHI, informal heat penalty, trends, random forest validation, SHAP, Gi* hotspots, population shares, night-time LST |
| `code/M3_followup.py` | Penalty persistence 2014–2025; leave-one-city-out on relative LST; reduced predictors; SHAP and partial dependence |
| `code/M3_robustness.py` | 10 random seeds; permutation importance and VIF; independent-year test |
| `code/<CLIMATE_ENSO_SCRIPT>` | Climate sensitivity of the contrast and ENSO analysis (Figures 3–4, Table S17) |
| `code/M3_figures.py`, `code/M3_figures_fix.py` | Figures |
| `results_tables/T_*.csv` | One table per analysis (e.g. `T_R4_penalty.csv`) |
| `results_tables/<ONI_TABLE>.csv` | October–March ONI per warm season used in the ENSO analysis |
| `results_tables/S2_RF_sample.csv` | Random-forest sample: 16,467 cells × 13 predictors + LST |

## Data

Large spatial files are on Zenodo (DOI above), split into 11 zip files (4.4 GB in total). Unzip them all into one folder to get the folders below; download only the parts you need.

| Folder | Content | Zenodo file(s) |
|---|---|---|
| `probability_2025/` | 2025 informal-settlement probability maps (Sentinel-2, 10 m, DeepLabV3–ResNet-50) | `M3_spatial_probability_boundaries_tables.zip` |
| `city_boundaries/` | Analysis boundaries: OpenStreetMap (Gaborone, Windhoek), Who's On First (Johannesburg), GADM level 1 (Maputo City) | `M3_spatial_probability_boundaries_tables.zip` |
| `gee_exports/` | Earth Engine exports: 30 m LST series, predictors, MODIS (.tif); GEE logs, manifests and ERA5-Land table (.csv) | `M3_spatial_gee_<CITY>_*.zip` (9 files: JNB, MPM, GBE, WDH); .csv in `M3_spatial_probability_boundaries_tables.zip` |
| `stacks_90m/` | Analysis-ready 90 m stacks (`stack90_<CITY>.npz`), one per city | `M3_spatial_stacks_90m.zip` |

City codes: JNB = Johannesburg, MPM = Maputo, GBE = Gaborone, WDH = Windhoek.

All source datasets are public in Google Earth Engine: Landsat 8/9 C2 L2, Sentinel-2 L2A + Cloud Score+, Dynamic World, SRTM, JRC Global Surface Water, GHS-POP R2023A, MODIS MOD11A1/MYD11A1, ERA5-Land. The Oceanic Niño Index (ERSSTv6) is from the NOAA Climate Prediction Center: https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/index.php

## How to reproduce

1. Install the environment:
   ```
   conda env create -f environment.yml
   conda activate m3b
   ```
2. Get the inputs: either run `gee/M3_GEE_allcities.js` in the Earth Engine Code Editor (upload the four city boundaries as assets and set their paths at the top of the script) or download the `M3_spatial_*.zip` files from Zenodo and unzip them into one folder.
3. Set paths: put the GEE exports in `Desktop/M3_GEE/exports`, or edit the paths at the top of each script.
4. Run, in order: the notebooks 01 → 02 → 03, or the scripts:
   ```
   python code/M3_analysis.py
   python code/M3_followup.py
   python code/M3_robustness.py
   python code/<CLIMATE_ENSO_SCRIPT>
   python code/M3_figures.py
   ```

Outputs are written to `Desktop/M3_RESULTS` (tables) and `Desktop/M3_RESULTS/FIGURES` (figures). If you start from the Zenodo stacks (`stacks_90m/`), copy them to `Desktop/M3_RESULTS`; the scripts reuse them instead of rebuilding.

Tested on Windows 11 with Python 3.11 (conda-forge) and 8 GB RAM. The full run takes about 1 hour.

## Limitations

- The 2025 informal-settlement probability maps were not assessed against an independent reference sample.
- The 2025 informal footprint is applied to all seasons; results describe the thermal contrast at locations informal in 2025.
- Landsat LST is daytime surface temperature (about 10:00–10:30 local time), not air temperature or heat stress.
- Twelve seasons are too few to detect a warming trend or to establish a direct ENSO effect on the contrast.

## Citation

If you use this code or data, please cite the paper (reference to be updated on publication) and the Zenodo record:

```
Katabarwa Murenzi Gilbert, Qian Shi (2026). Code and data for "Background climate modulates
the informal-settlement surface heat penalty: twelve warm seasons of Landsat observations in
four Southern African cities". Zenodo. https://doi.org/10.5281/zenodo.24818789
```

## Licence

Code: MIT (see LICENSE). Tables, figures and derived data: CC BY 4.0. Source datasets keep their own licences (Landsat/USGS, Copernicus, Dynamic World, SRTM, JRC, GHS-POP, MODIS, ERA5-Land, NOAA CPC, OpenStreetMap ODbL, GADM, Who's On First).

## Funding

National Natural Science Foundation of China (grant T2261129476).
