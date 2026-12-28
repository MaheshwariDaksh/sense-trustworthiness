# Robustness of Room Occupancy Estimation to Simulated Sensor Perturbations

> **Archived template — superseded.** This early outline is retained for research history and is not the active report. The completed report is [Technical Research Report](technical-research-report.md).

**Author:** Daksh P. Maheshwari  
**Dataset:** UCI Room Occupancy Estimation (DOI: 10.24432/C5P605)  
**Status:** Archived historical outline — do not populate or use as the active report. Refer to the completed [Technical Research Report](technical-research-report.md).

## Abstract

[State the question, dataset, chronological evaluation design, fault interventions, main measured findings, and most important limitation. Do not write results before the experiment has run.]

## 1. Introduction

- Explain why sensor-based occupancy estimation is relevant to building operation.
- Explain why reliable predictions depend on data integrity.
- Distinguish sensor measurement corruption from statistical concept drift.
- State the research question and scope.

## 2. Dataset and Data Audit

- Cite UCI dataset and original paper.
- Describe the single-room deployment and manually observed occupancy labels.
- Report actual row count, features, target class balance, unique recording dates, timestamp gaps, duplicates and missing values from `results/data_audit.json`.
- Explain why `Date` and `Time` are ordering fields, not model predictors.
- Explain why `S5_CO2_Slope` was excluded.

## 3. Experimental Method

### 3.1 Chronological evaluation

Report the exact gap-defined block IDs, timestamps, row counts and class counts from `results/run_manifest.json`. Explain that complete timestamp blocks are held out using a 120-second gap threshold; these are heuristic segments, not verified independent sessions. State clearly that the validation and later chronological holdout lack class 1, so only classes 0, 2 and 3 are evaluated for future-block generalisation. Report block 7 separately as an all-zero false-alarm diagnostic, not as part of the multi-class score. The later holdout has already been inspected in this exploratory study and must not be described as untouched for future model selection.

### 3.2 Models

Describe majority-class, class-weighted Logistic Regression, class-weighted Random Forest, and missingness-augmented Logistic Regression.

### 3.3 Simulated interventions

Describe independent cell missingness, contiguous channel/node outages, and ramp drift. State seeds, severities, affected columns, drift onset, measured shift magnitudes and realised corruption rates. Compare hard prediction flips and probability total-variation shifts with clean-holdout predictions. Clearly state these are synthetic stress tests.

### 3.4 Evaluation metrics

Define accuracy, balanced accuracy, macro-F1 over the classes represented in each block, per-class support/recall, unsupported-prediction rate and occupancy-count MAE. Explain why absent classes are marked unevaluated rather than assigned zero recall/F1, and why predictions into absent classes are still visible through other metrics.

## 4. Results

Populate from actual `results/metrics.csv`, `results/scenario_summary.csv` and generated figures.

- Clean validation and test baseline performance.
- Performance across independent missingness rates.
- Performance under contiguous outages.
- Performance under generic sensor ramp drift, alongside realized feature shifts and prediction/probability change diagnostics.
- A separate class-3-targeted downward lighting-shift sensitivity analysis on validation block 6: report individual S1/S2/S3 light shifts and the combined three-channel intervention, including class-3 recall, class-3 prediction flips and class-3 probability total-variation changes. Clearly label this as outcome-conditioned rather than prospective or label-blind.
- Comparison with missingness-augmented training.
- Per-class confusion matrices and error patterns.
- Per-class prediction support, precision, recall and mean probability assigned to the true class from `results/prediction_diagnostics.csv`.
- Class-conditional feature distribution shifts from `results/class_conditional_feature_shift.csv`; interpret these descriptively, not causally.

## 5. Discussion

- Which scenarios caused the largest observed degradation?
- Did missingness augmentation help, hurt or have mixed effects?
- Were minority occupancy classes disproportionately affected?
- What do results suggest about model sensitivity?
- Which conclusions are specific to this dataset and intervention design?

## 6. Limitations

- One controlled room and one deployment.
- Occupancy range 0–3 and manual ground truth.
- Class 1 does not appear in the chronological validation or final-test blocks, so future-block performance for that class is not measurable.
- The 120-second segmentation threshold is heuristic; blocks are not verified independent deployment sessions.
- Temporal dependence and relatively short recording coverage.
- Incomplete vectors were removed before the public CSV was released.
- Faults were simulated; natural packet-loss/drift mechanisms were not observed.
- The targeted lighting sensitivity experiment uses the validation class-3 interval to place its onset/ramp endpoint. It is an outcome-conditioned diagnostic, not an independent prospective drift evaluation; the three seeds vary onset placement, not model fitting.
- The later chronological holdout has already been examined; it is exploratory, not an untouched benchmark for subsequent tuning.
- No independent building/site validation.

## 7. Conclusion and Next Steps

Summarise only findings supported by the experiments. Suggest validation on multiple buildings and naturally observed sensor-fault logs as future work.

## References

1. Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.
2. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops (GC Wkshps)*. https://doi.org/10.1109/GLOCOMW.2018.8644432.
