# Research Design: Sensor Robustness Under Simulated Data Faults

**Date:** 20 December 2026  
**Status:** Approved working design  
**Target MVP completion:** 25–26 December 2026

## Research question

How does room-occupancy classification performance change when multivariate sensor inputs are affected by simulated missing observations, contiguous sensor outages, and gradual measurement drift, under a leakage-conscious chronological evaluation?

## Dataset

UCI Room Occupancy Estimation, DOI: [10.24432/C5P605](https://doi.org/10.24432/C5P605). The official release contains 10,129 observations and 19 columns: Date, Time, 15 measured sensor channels, one derived CO2 slope, and the target. Date/Time are used only to order observations. The supplied `S5_CO2_Slope` is excluded because its precise temporal alignment is not sufficiently documented for this study.

## Target and features

- Target: `Room_Occupancy_Count`, four ordered classes 0–3.
- Predictors: 15 measured sensor channels (temperature, light, sound, CO2, PIR).
- Date/Time: temporal index only, not predictors.
- `S5_CO2_Slope`: excluded pending causal-alignment verification.

## Experimental design

1. Audit the raw dataset, timestamps, class balance, duplicates, missingness, and inter-observation gaps.
2. Use whole-calendar-day chronological train/validation/test partitions; publish exact date boundaries and class counts. This avoids splitting adjacent readings from the same day across partitions.
3. Train a majority-class baseline, class-weighted Logistic Regression, and class-weighted Random Forest.
4. Evaluate on clean validation and clean final test data.
5. Apply paired stress tests to the same held-out test rows:
   - independent cell missingness at 5%, 10%, and 20%, with multiple seeds;
   - contiguous 10% outage of selected sensor channels/nodes;
   - gradual ramp drift on selected continuous channels at 0.5, 1.0, and 2.0 training standard deviations.
6. Compare a Logistic Regression model trained with simulated missingness augmentation and missingness indicators against clean-trained baselines.
7. Report accuracy, balanced accuracy, macro-F1, per-class recall, confusion matrices, and occupancy-count MAE.

## Methodological controls

- No random row split.
- Fit imputation and scaling only on training data.
- Never use target-derived columns as predictors.
- Corrupt only the held-out sensor inputs; preserve labels for paired comparison.
- Derive drift magnitudes from training-only standard deviations.
- Make all random seeds and intervention parameters explicit.
- Distinguish injected corruption from naturally observed faults.

## Scope and limitations

This is a reproducible robustness case study on one short, controlled room deployment. The released CSV has no missing cells because incomplete vectors were removed during original preprocessing. The source paper describes a four-day collection, while the CSV spans seven distinct calendar dates with gaps; the actual timestamps must drive the audit and split. Simulated missingness and drift do not establish natural fault rates, real-world concept drift, or generalisation to other buildings. The study will not claim a novel anomaly-detection algorithm or production-ready reliability system.

## Completion criteria

- Dataset loader and audit work on the official CSV.
- All data transforms have unit tests.
- Experiments run end-to-end with fixed seeds.
- Results and figures are generated from real UCI data.
- Limitations and research decisions are documented.
- README explains exact setup, execution, provenance and interpretation.
