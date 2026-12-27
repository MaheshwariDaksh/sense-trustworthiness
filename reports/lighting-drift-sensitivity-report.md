# Class-3 Sensitivity to Downward Lighting Shifts

**Research project:** Trustworthy Sensor Analytics Under Sensor Drift and Data Loss  
**Prepared:** 20 December 2026  
**Updated:** 27 December 2026  
**Dataset:** UCI Room Occupancy Estimation, DOI [10.24432/C5P605](https://doi.org/10.24432/C5P605)  
**Dataset SHA-256:** `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`

## Executive summary

A focused sensitivity experiment shows that the three light channels were more disruptive when shifted downward together than when shifted individually in the saved sensitivity run. At a requested 2-training-standard-deviation downward ramp on `S1_Light`, `S2_Light` and `S3_Light`, Logistic Regression class-3 recall fell from **100.00% to 78.46% ± 1.66 percentage points**, and missingness-augmented Logistic Regression from **99.23% to 76.41% ± 4.46 pp**. The historical Random Forest sensitivity output reports a shifted mean of **24.36% ± 3.46 pp** from a clean value of 79.23%, but the baseline artifact reports 85.38% clean recall (111/130) on the same validation support. The cause is unresolved, so the RF clean-to-shift decline and the related RF sensitivity comparisons are provisional and must not be cited as final until the baseline and lighting studies are rerun in one recorded environment. All shifted means and SDs are from three onset placements, not model retraining replicates.

On true class-3 observations, the combined 2-SD intervention changed the predicted class for **21.5%**, **54.9%** and **22.8%** of rows respectively. Mean probability total-variation change on those class-3 rows was **0.323**, **0.555** and **0.316**. The effect is considerably larger than most single-channel interventions.

This supports a narrow conclusion: **the fitted models are sensitive to a sufficiently large, simultaneous downward shift across the three light channels in this validation interval.** It does not prove that natural light-sensor drift caused the January block-8 failure. This is an outcome-conditioned, simulated sensitivity diagnostic, not a prospective label-blind evaluation.

## 1. Data and evaluation partition

The checksum-verified UCI CSV contains 10,129 rows and 15 measured sensor features. The chronological recording-block split is defined by gaps greater than 120 seconds:

| Partition | Blocks | Rows | Occupancy classes |
|---|---:|---:|---|
| Training | 1–5 | 3,390 | 0, 1, 2, 3 |
| Validation | 6 | 1,915 | 0, 2, 3 |
| Empty-room diagnostic | 7 | 2,779 | 0 only |
| Later chronological holdout | 8 | 2,045 | 0, 2, 3 |

All model fitting in this sensitivity study used blocks 1–5. The three lighting interventions were applied only to validation block 6. The January block 8 was not used for intervention selection or model fitting in this focused runner. It has, however, already been examined in earlier exploratory analysis and must not be described as an untouched benchmark for subsequent model selection.

Validation block 6 contains 130 class-3 observations. They occur from 17:34:25 to 18:41:18 on 23 December 2017, at row positions 105–234 within the 1,915-row validation sequence.

## 2. Experimental design

Three measured channels were selected: `S1_Light`, `S2_Light` and `S3_Light`. Four intervention variants were run: each channel independently and all three together. For each variant, the requested maximum downward offset was 0.5, 1.0 or 2.0 times that channel's standard deviation calculated on training blocks only. Values were clipped at zero to preserve the sensors' non-negative measurement domain.

The first attempted design chose drift onset between 20% and 50% of validation rows. Inspection of the labels revealed that this began after every class-3 observation. That design was unsuitable for the question and its unchanged class-3 metrics are superseded. The corrected design randomizes onset within the 3% of validation rows immediately before the first class-3 row, ramps to the requested offset at the last class-3 row, then holds that offset for subsequent rows. Three seeds vary the onset position; they do not retrain the models.

The experiment generated 36 scenarios (four intervention variants × three severities × three onset placements) and 108 model/scenario metric rows for:

- Class-weighted Logistic Regression.
- Class-weighted Random Forest (300 trees).
- Missingness-augmented Logistic Regression.

The fitted models used a fixed random state of 42. Random Forest was run with one worker in the focused runner to avoid parallel oversubscription; its estimator count and other model settings were unchanged.

## 3. Results

### 3.1 Clean validation baseline

| Model | Macro-F1 | Accuracy | Class-3 recall |
|---|---:|---:|---:|
| Logistic Regression | 0.7621 | 0.9305 | 1.0000 |
| Random Forest | 0.7248 | 0.9144 | 0.7923 |
| Missingness-augmented Logistic Regression | 0.8407 | 0.9530 | 0.9923 |

Class-3 support is 130 in every validation scenario.

### 3.2 Class-3 recall by lighting intervention

![Class-3 recall under downward lighting shifts](figures/class3_recall_by_lighting_intervention.png)

At 2 SD, the class-3 recall for each single-channel intervention was:

| Intervention | Logistic Regression | Random Forest | Missingness-augmented Logistic |
|---|---:|---:|---:|
| `S1_Light` only | 1.0000 | 0.7462 | 1.0000 |
| `S2_Light` only | 0.9744 | 0.7846 | 0.8436 |
| `S3_Light` only | 1.0000 | 0.7769 | 0.9744 |
| All three light channels | **0.7846** | **0.2436** | **0.7641** |

The all-three intervention is the clearest degradation case. The single-channel effects are smaller and model-dependent; some aggregate metrics improve under a single-channel shift because predictions for other occupancy classes also change. Those increases should not be interpreted as evidence that the perturbation improves model reliability.

### 3.3 Combined downward lighting shift

| Model | Clean recall | 0.5 SD | 1.0 SD | 2.0 SD, mean ± population SD | Clean-to-shift drop | Macro-F1 at 2 SD | Class-3 prediction-flip rate at 2 SD | Class-3 mean probability TV at 2 SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 100.00% | 100.00% | 100.00% | **78.46% ± 1.66 pp** | **21.54 pp** | 0.8078 | 21.5% | 0.323 |
| Random Forest | 79.23% (historical run; unreconciled) | 77.95% (provisional) | 74.87% (provisional) | **24.36% ± 3.46 pp** (provisional) | **Withheld** | 0.6215 (provisional) | 54.9% (provisional) | 0.555 (provisional) |
| Missingness-augmented Logistic Regression | 99.23% | 99.23% | 97.69% | **76.41% ± 4.46 pp** | **22.82 pp** | 0.8003 | 22.8% | 0.316 |

> **Random Forest reconciliation pending:** `results-baseline/metrics.csv` contains 111/130 correct (85.38%), while this lighting study's `clean_validation_metrics.csv` contains 103/130 (79.23%) for class 3 on the same 130-row validation support. The reason has not been established. All RF values shown in this report are retained as historical outputs from the lighting run but are provisional; the clean-to-shift drop is withheld. The baseline and sensitivity runners now use a shared fit helper and identical one-worker RF configuration. Rerun both studies from the checksum-pinned data in the same environment before reporting the RF comparison.

The combined 2-SD condition was repeated with onset-placement seeds 17, 31 and 47. The models were fitted once with fixed random state 42; the seeds vary onset positions and do not represent three retraining runs. Each run has class-3 support 130. The correct class-3 predictions by seed were LR **101, 105, 100**; RF **29, 38, 28**; augmented LR **98, 107, 93** (each out of 130). The reported SD is the population SD (`ddof=0`) across these three recalls. It is not a confidence interval and does not represent variation across model fits. The clean counts are taken directly from `clean_validation_metrics.csv`, not inferred from rounded percentages.

The combined 2-SD condition also changed approximately 8.4%–8.9% of predictions across all validation rows, but the effect was much more concentrated on true class-3 observations. For Logistic Regression, macro-F1 rose from 0.7621 to 0.8078 even though class-3 recall fell from 1.0000 to 0.7846; the aggregate score therefore obscures a material class-specific loss. The class-3 probability total-variation measure is the mean, over true class-3 rows, of one-half the L1 distance between the clean and perturbed class-probability vectors.

### 3.4 What this says about individual sensors

The three channels are not interchangeable. `S1_Light` alone had little effect on Logistic Regression and missingness-augmented Logistic Regression class-3 recall, while `S2_Light` alone produced a larger decline for the missingness-augmented model. `S3_Light` alone changed probabilities and some predictions, but left class-3 recall comparatively stable. A simultaneous downward shift across all three channels caused a much larger class-3 loss, indicating that the combined intervention is more disruptive than any single-channel result in this experiment.

## 4. Interpretation

The earlier feature analysis showed that the January block has substantially lower class-3 light readings than the training block. The new sensitivity study adds a complementary result: models trained on earlier blocks can lose class-3 recall when the three light channels are jointly shifted downward during the validation class-3 interval.

These facts are consistent with sensitivity to multi-channel distribution shift. They do not establish a causal explanation for the January failure. The public dataset does not provide calibration histories, lighting-control logs or independent sensor ground truth sufficient to distinguish sensor degradation from genuine environmental changes, sensor reconfiguration or other acquisition differences.

This lighting focus is also consistent with, but not established by, the associated occupancy-estimation literature. Singh et al. (2018) report 97.3% accuracy and 0.929 macro-F1 for a light-only feature set, compared with 93.4% and 0.793 for their best feature set without light. Their headline 98.4% accuracy / 0.953 macro-F1 result used an RBF SVM with 16 features and unshuffled 10-fold cross-validation. Because that evaluation does not enforce chronological separation, a training fold can contain observations later than a test fold; the figures are not directly comparable with this report's chronological evaluation. Singh et al. also warn that systems relying heavily on light can be vulnerable when occupants' lighting habits change. The current intervention complements that observation by testing joint downward light shifts, but remains an outcome-conditioned simulation rather than a real sensor-fault experiment.

## 5. Limitations

1. **Outcome-conditioned placement.** The ramp onset and endpoint are aligned to class-3 labels in validation. This deliberately tests sensitivity where class 3 occurs; it is not a label-blind prospective detector evaluation.
2. **Simulated perturbations.** The interventions are synthetic additive offsets clipped at zero. They do not reproduce a verified physical sensor failure or a measured field-drift process.
3. **One room and one validation block.** This is not evidence of cross-building or cross-site generalisation.
4. **Replicates are not independent model fits.** The three seeds vary onset placement only; all models use the same training split and fixed fit seed. The reported standard deviations in the CSV describe onset-placement variation, not training uncertainty.
5. **Class coverage.** Class 1 is absent from validation and the later holdout, so future-block performance for class 1 cannot be assessed from this dataset release.
6. **Prior holdout inspection.** The January block 8 has already been examined in exploratory work; it is not an untouched final benchmark for subsequent tuning.

## 6. Recommended next steps

- Keep this result as a sensitivity finding, not a root-cause claim about the January block.
- Add label-blind temporal drift scenarios with pre-registered onset positions and report class-conditional impacts after the intervention is fixed.
- Seek calibration, lighting-control or maintenance records before attributing the observed block shift to sensor degradation.
- Validate the same intervention design on additional buildings or independently collected sensor streams.
- Preserve the existing split and avoid tuning models against the already-inspected block 8.

## 7. Reproducibility

Run from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_validation_lighting_sensitivity.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-lighting-sensitivity
```

The script writes `clean_validation_metrics.csv`, `validation_lighting_drift_metrics.csv`, `validation_lighting_drift_summary.csv`, `class3_recall_plot_data.csv`, a run manifest and figures. The dataset itself is not included in the project ZIP.

## References

1. Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5P605](https://doi.org/10.24432/C5P605).
2. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops (GC Wkshps)*. [https://doi.org/10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).
