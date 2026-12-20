# Final Study Protocol and Result Map

## Objective

Assess occupancy-model robustness to simulated sensor corruption and investigate whether label-blind sensor-distribution monitors can detect selected changes without absorbing persistent changes into adaptive references.

## Dataset

UCI Room Occupancy Estimation, DOI 10.24432/C5P605. Expected raw file: `data/raw/Occupancy_Estimation.csv`. SHA-256 for the analysed file: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.

## Feature policy

Use the 15 measured sensor columns only. Use `Date` and `Time` for ordering. Exclude `S5_CO2_Slope` pending independent verification of its temporal alignment. Do not include occupancy labels in the label-blind monitor.

## Chronological blocks

Blocks are created when the gap between consecutive observations is strictly greater than 120 seconds. This is an analytic heuristic, not a ground-truth session definition.

- Train: blocks 1–5 (3,390 rows; classes 0–3).
- Validation: block 6 (1,915 rows; classes 0, 2, 3).
- Empty-room diagnostic: block 7 (2,779 rows; class 0 only).
- Later block 8 (2,045 rows; classes 0, 2, 3), exploratory and previously inspected.

Class 1 is absent from validation and block 8, so future-block class-1 performance is not evaluable.

## Model robustness experiments

- Majority baseline, class-weighted Logistic Regression, class-weighted Random Forest, and missingness-augmented Logistic Regression.
- Independent cell masking at nominal rates 5%, 10%, 20%, with three intervention seeds.
- Contiguous node-S1 outage (three channels) and S5-CO2 outage, each covering 10% of the block duration.
- Ramp shifts on S1_Temp and S5_CO2 at 0.5, 1, and 2 training-standard deviations.
- Metrics: accuracy, balanced accuracy, class-present macro-F1, per-class support/recall, occupancy-count MAE, perturbation magnitude, prediction flip rate, and probability total variation.

## Targeted lighting sensitivity

Validation-only downward ramps on S1_Light, S2_Light, S3_Light individually and jointly at 0.5, 1, 2 training-SD offsets. Onsets are deliberately aligned to just before the validation class-3 interval, and the full offset is reached by the last class-3 row. This is an outcome-conditioned sensitivity diagnostic; it is not a prospective label-blind detector evaluation.

## Label-blind monitor

Rolling windows: 60 rows, stride 15. Score: per-feature 1-D Wasserstein distance scaled by reference standard deviation; global statistic: max feature score; sustained alert: two successive threshold crossings. Fit/score inputs are sensor features and timestamps only. `*_POSTHOC.csv` outputs are audit-only and are not detector inputs.

Protocol v1: early reference blocks, later calibration block and natural monitoring block; initial downward-light synthetic scenario limited by zero-floor clipping.

Protocol v1.1: reference blocks 1–3; first 70% of block 5 calibrates; suffix of block 5 is an unmodified control candidate; block 6 is a natural stream with unknown fault truth. Includes global and targeted-light monitors.

## Adaptive reference protocol v2.0

- Reference blocks 1–3.
- Calibration: first 70% of block 5.
- Control candidate: remaining 30% of block 5 (not verified fault-free).
- Natural block: block 6 (fault truth unknown).
- Threshold quantiles Q90, Q95, Q99 for fixed monitoring; Q95 for adaptive comparisons.
- Policies: fixed; guarded α=.01/gate=.25; guarded α=.02/gate=.50; guarded α=.05/gate=.75; unguarded α=.05.
- Four synthetic interventions: slow S4-light ramp 4 SD, abrupt S4-light step 3 SD, slow S1-temperature ramp 4 SD, abrupt S1-temperature step 4 SD.
- Score each window against the current reference before updates; update only on newly arriving rows so overlapping windows are not counted repeatedly.

## Integrity and limits

- Synthetic interventions are not observed natural faults.
- One room and a single dataset do not support cross-building claims.
- A zero-alert result on the short control/natural streams is not a field false-alarm rate.
- The later block was inspected; it is not a pristine final holdout.
- Permutation importance is predictive sensitivity, not causal attribution.
- AI-assisted coding/review was used; experimental decisions and interpretations must be checked against saved evidence.
