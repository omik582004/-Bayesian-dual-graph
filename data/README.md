# Data guide

## Public files

The reference files are UTF-8 CSVs with headers. The simulation files contain synthetic results. The Tehran tables contain summaries across stations or evaluation cases. File checksums are listed in `SHA256SUMS`. To verify them on Linux, run `sha256sum -c data/SHA256SUMS` from the repository root.

### Simulations

| Files in `simulations/` | Contents |
| --- | --- |
| `simulation_known_risk_*.csv` | Known loss distributions under alternative reporting groups |
| `dynamic_sim_29_*.csv`, `dynamic_sim_50_*.csv` | Persistent disruption experiments with 29 and 50 stations |
| `misspec_*.csv` | Ring experiment with misspecified reporting dependence |
| `ring_diag.csv` | Chain diagnostics for the ring experiment |

The suffix `reps` denotes replicate-level records, `scores` denotes aggregated evaluations and `gains` denotes paired comparisons. The generator and seeds for each experiment are in the Python file.

### Tehran evaluation

| Files in `tehran/` | Contents |
| --- | --- |
| `annual.csv`, `pooled.csv` | Annual and pooled loss summaries for the fixed station sets |
| `risk_pooled.csv`, `risk_bootstrap.csv` | Performance by eligibility rule and block bootstrap comparisons |
| `risk_calibration_pooled.csv`, `qmc_sensitivity.csv` | Calibration and sensitivity to the quasi-Monte Carlo sample size |
| `backup_counts.csv` | Gap days and availability of local auxiliary measurements |
| `scores.csv`, `byyear.csv`, `paired.csv` | Primary subindex forecasts and paired score differences |
| `interval.csv` | Interval coverage, mean width and score by target and feedback step |
| `spatial1.csv`, `domain.csv` | Held-out station performance overall and by location relative to the city boundary |
| `s6_pooled.csv` | Dense and graph-constrained process comparisons in Supplement S6 |

Years are Solar Hijri. The evaluation years are 1401–1403. The response is the PM2.5 air quality subindex, with NO2 as the auxiliary subindex. These are index values, not concentrations. Information loss is measured in squared subindex units.

In the primary forecast files, `h` is lead time in days and `n` is the number of scored observations. Model 13 includes graph predictors and model 9 is the reduced fit. The columns `graph` and `validation_CRPS` report scores for the minimum-CRPS regression and the validation-selected filter, respectively. The `natural` evaluation uses the observed reporting pattern. In `both_masked`, both subindices are withheld at selected stations. The `both_masked_late` subset covers positions 4–7 in the withdrawal blocks.

Lower continuous ranked probability scores (CRPS), Brier scores and root mean squared errors indicate better predictions. In `paired.csv`, positive gains favor model 13 over the indicated reference. In `scores.csv` and `byyear.csv`, coverage is a percentage. In `interval.csv`, `hits` is a proportion. In `spatial1.csv`, columns ending in `sq` contain root mean squared errors after aggregation.

## Authorized inputs

The Tehran Air Quality Control Company (AQCC) supplied the monitoring records. Request access to the underlying records from AQCC. For the precise study extract and the provenance of the station and boundary files, contact Omid Karimi at omid.karimi@semnan.ac.ir. Redistribution permission for these inputs has not been confirmed. No raw observations, station coordinates or boundary vertices are distributed here.

Place the following files together in the directory passed to `--data`.

| Filename | Required content |
| --- | --- |
| `AQI_93_1403_final.xlsx` | First worksheet with columns `Stations`, `تاریخ`, `CO`, `O3`, `NO2`, `SO2`, `PM10`, `PM2.5`, `AQI`. Dates are zero-padded Solar Hijri text in YYYY/MM/DD format. Keep missing readings blank. |
| `Stations38_final.csv` | Station identifiers in `Stations` and decimal longitude and latitude in `long`, `lat`, with one row per station. |
| `boundary.csv` | Ordered city polygon vertices in the same longitude and latitude system, in columns `long`, `lat`. |

The study extract has 38 station identifiers on each of 4,017 dates from 1393/01/01 through 1403/12/29, including rows with no readings. Preserve the original identifiers and record order. The program checks the duplicate histories for Sharif and Shahrdari-2, retains Sharif and excludes Shahrdari-2 before fitting. Pre-removing the duplicate will cause this check to fail. The analysis is a retrospective evaluation using expanding training windows and a separate tuning year.
