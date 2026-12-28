# Trustworthy Occupancy Sensor Streams: Robustness, Temporal Shift, and Label-Blind Monitoring

**Research report · initially prepared 21 December 2026; updated 27 December 2026**\
**Author:** Daksh P. Maheshwari, undergraduate, Singapore University of Technology and Design\
**Project status:** Exploratory, reproducible single-room case study; not a validated deployment system.

## Executive summary

This project examines how occupancy-estimation models and simple sensor-stream monitors behave when multivariate building telemetry is incomplete, interrupted, shifted, or slowly changing. Using the UCI Room Occupancy Estimation dataset (10,129 observations from one room), I built a chronological evaluation pipeline and ran five connected investigations: supervised baseline and fault stress tests; forensic analysis of a later recording block; targeted lighting-shift sensitivity tests; label-blind distribution monitoring; and fixed-versus-adaptive reference comparisons.

A separate supplementary study now extends the project with an interpretable, label-blind unsupervised anomaly comparison; it is documented independently in [Interpretable Anomaly Study Report](interpretable-anomaly-study-report.md) so its methods and evidence are not conflated with the five core investigations summarized here. Its pairwise affine residuals have a conceptual connection to numerical conformance constraints such as those studied by Fariha et al. (2021), but are a much narrower two-variable construction and are not presented as a new constraint-discovery method.

A further, deliberately modest finite-state transition pilot tested whether the short reference chronology supports recurring sensor states and observed state edges. It did not: even with 15-observation windows, the three fitted clusters had support counts 61, 1 and 1, and only 0–1 of 10 synthetic placements per scenario triggered a candidate alert at onset. The negative result and full protocol are documented separately in [Finite-State Transition Diagnostic Report](state-transition-diagnostic-report.md); this is not a reproduction of the group’s STAD method.

The strongest finding is a large temporal generalisation gap for the highest occupancy class. On the later chronological block, the class-3 recall was 3.48% for Logistic Regression, 1.00% for Random Forest, and 3.98% for a missingness-augmented Logistic Regression model. The majority-class baseline still achieved 85.62% accuracy, illustrating why accuracy alone is misleading under the dataset's class imbalance. The class-3 sensor distributions in the later block differed sharply from training, especially in the light channels and CO₂. This is evidence of a distribution shift, but not evidence that a sensor physically failed: legitimate environmental change, sensor calibration, acquisition differences, and label timing remain possible explanations.

A refreshed, deliberately outcome-conditioned validation experiment found that a simultaneous 2-training-standard-deviation downward perturbation to three light channels reduced class-3 recall to **78.46% ± 1.66 pp** for Logistic Regression, **20.77% ± 3.26 pp** for Random Forest, and **76.41% ± 4.46 pp** for the missingness-augmented model. In the same Python 3.12.16 environment, the refreshed baseline and focused lighting runner both recorded **85.38% (111/130)** clean RF class-3 recall. The previous 85.38% versus 79.23% discrepancy is not reproduced, but its historical cause remains **unexplained**. The refreshed RF clean-to-shift decline is **64.62 percentage points**. All reported spreads are population SD across three onset placements (seeds 17, 31 and 47), not confidence intervals or retraining variability. This remains a label-aligned sensitivity diagnostic, not a prospective fault-detection test.

The label-blind monitor used rolling sensor-only distribution scores. A global monitor was conservative and missed the tested light-only shifts; a targeted light-channel monitor detected some large upward shifts but was direction- and channel-dependent. In the adaptive-reference study, the most conservative guarded policy matched the fixed monitor on four synthetic shifts, while the unguarded negative control missed all four, consistent with a risk that its reference updates followed sustained shifts and reduced alerting. No sustained alerts occurred on two short unmodified/natural streams, but these observations do not establish a field false-alarm rate; one stream is only a control candidate, and the natural stream's fault status is unknown.

The contribution is therefore a carefully documented robustness and monitoring case study, not a novel detector or a claim of generalisable building intelligence. It demonstrates why class-specific evaluation, chronological splits, sensor-only monitoring, adaptation safeguards, and explicit limitations matter in trustworthy data science.

## 1. Motivation and research questions

Building-management systems depend on streams from multiple environmental sensors. A model may perform well under the conditions represented in training and fail when a sensor becomes unavailable, an acquisition process changes, or environmental conditions move the feature distribution. A monitoring system faces a related problem: it should detect meaningful changes without using target labels that may not be available at run time, and an adaptive reference must not quietly learn persistent faults as normal behaviour.

The study asks:

1. How do occupancy classifiers respond to independent missing cells, contiguous outages, and gradual measurement shifts under a chronological evaluation?
2. What changed in the later block where high-occupancy predictions deteriorated?
3. How sensitive are the fitted models to targeted perturbations of the light channels?
4. Can a label-blind distribution monitor detect selected changes in sensor streams?
5. What trade-off appears when the monitor adapts its reference distribution?

These are exploratory questions. The project does not claim that the chosen monitor is new, optimal, or suitable for deployment.

## 2. Dataset and audit

### 2.1 Source and measurement setting

The study uses the UCI Machine Learning Repository's *Room Occupancy Estimation* dataset (dataset ID 864; DOI [10.24432/C5P605](https://doi.org/10.24432/C5P605)). The file contains 10,129 rows and 19 columns: `Date`, `Time`, 15 measured sensor channels, `S5_CO2_Slope`, and `Room_Occupancy_Count`. The UCI description places the testbed in a single 6 m × 4.6 m room with seven sensor nodes and one edge/receiving node; data were transmitted at approximately 30-second intervals. The UCI dataset page specifically reports manual calibration for CO₂, sound and PIR sensors; the associated 2018 paper names CO₂ and sound. **No HVAC system was operating during collection**, so the findings are about a controlled room-sensing dataset rather than telemetry from an operating HVAC plant. See the [UCI dataset page](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) and the associated paper by Singh et al. (2018).

The associated occupancy-estimation paper provides useful historical context, but not a directly comparable benchmark. Singh et al. report 98.4% accuracy and 0.953 macro-F1 for an RBF SVM with 16 features under 10-fold cross-validation; Section III states that the time-series data were not shuffled before folding. Because folds are not chronologically isolated, a training fold can include observations later than a test fold. Table II reports 97.3% accuracy / 0.929 macro-F1 for the light-only feature set and 93.4% / 0.793 for the second-last, no-light feature set; the paper also warns that lighting-habit changes can undermine systems relying on light. These results reinforce the relevance of examining light channels, but they should not be compared numerically with this study's chronological holdout and outcome-conditioned intervention.

The 15 model inputs are four temperature channels, four light channels, four sound channels, one CO₂ channel, and two PIR channels. `Date` and `Time` are used for ordering only. `S5_CO2_Slope` is excluded because its precise temporal alignment cannot be independently established from the available documentation. The CSV checksum used for the analyses is:

```text
c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c
```

### 2.2 Class balance and data quality

| Occupancy count | Rows | Share |
|---:|---:|---:|
| 0 | 8,228 | 81.23% |
| 1 | 459 | 4.53% |
| 2 | 748 | 7.38% |
| 3 | 694 | 6.85% |
| **Total** | **10,129** | **100%** |

The released file contains no missing sensor cells and no duplicate timestamps. This does not mean that the original stream was complete: the source methodology reports that incomplete sensor vectors were removed during preprocessing. Missingness and outage tests in this project are therefore simulated stress tests, not measurements of natural packet loss. The UCI source describes a four-day controlled collection, whereas the released CSV spans seven distinct calendar dates with large gaps. The analysis follows the observed timestamps and does not treat the file as one continuous four-day recording.

## 3. Evaluation design

### 3.1 Gap-defined chronological blocks

A new analytic block begins whenever the timestamp gap is strictly greater than 120 seconds. This is a reproducible segmentation heuristic, not a ground-truth recording-session label. The eight blocks were partitioned as follows:

| Partition | Blocks | Rows | Class support |
|---|---|---:|---|
| Train | 1–5 | 3,390 | 0: 2,155; 1: 459; 2: 413; 3: 363 |
| Validation | 6 | 1,915 | 0: 1,543; 2: 242; 3: 130 |
| Empty-room diagnostic | 7 | 2,779 | 0: 2,779 |
| Later chronological block | 8 | 2,045 | 0: 1,751; 2: 93; 3: 201 |

All rows are assigned exactly once. Class 1 is present in training but absent in validation and block 8; future-block class-1 recall is therefore not estimable. Metrics explicitly mark this class as unevaluated rather than treating absence as zero recall. Block 7 is retained separately because its all-empty-room distribution is useful for false-occupied alarms but would distort a multi-class pooled score.

Block 8 was examined in the forensic analysis and subsequent sensitivity experiments. It must now be described as an **exploratory, previously inspected holdout**, not as an untouched test set for further model selection. The primary model-development signal comes from training and validation; block 8 is used to document temporal shift and retrospective model failure.

### 3.2 Models and measures

The supervised baselines are a majority-class predictor, class-weighted Logistic Regression, and class-weighted Random Forest. A Logistic Regression variant is additionally trained with missingness augmentation and missingness indicators. Reported measures include accuracy, balanced accuracy, macro-F1 over classes represented in the evaluated block, class-specific support and recall, occupancy-count MAE, prediction flips and probability total-variation changes where applicable.

Preprocessing is fitted on training data only. Random row splits are avoided. The model comparison is a baseline case study; it is not an exhaustive architecture search.

## 4. Phase I — baseline performance and simulated sensor perturbations

### 4.1 Clean chronological performance

| Model | Validation accuracy | Validation macro-F1 | Later-block accuracy | Later-block macro-F1 | Later-block class-3 recall |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 80.57% | 0.297 | 85.62% | 0.308 | 0.00% |
| Logistic Regression | 93.05% | 0.762 | 87.53% | 0.492 | 3.48% |
| Random Forest | 91.85% | 0.743 | 86.55% | 0.412 | 1.00% |
| Missingness-augmented Logistic Regression | 95.30% | 0.841 | 88.02% | 0.530 | 3.98% |

The validation scores are materially stronger than the later-block scores. The high later-block accuracy is not reassuring: the majority baseline is already at 85.62% because class 0 dominates. In the 201 true class-3 later-block rows, Logistic Regression identified 7, Random Forest identified 2, and the missingness-augmented model identified 8.

![Class distribution](../results-baseline-v2/figures/class_distribution.png)

![Later-block confusion matrices](../results-baseline-v2/figures/clean_test_confusion_matrices.png)

### 4.2 Missing cells and burst outages

Independent cell masking was evaluated at 5%, 10% and 20% nominal rates, with three intervention seeds. The realised overall missing-cell rates were approximately 4.98%, 10.06%, and 19.83%. Mean macro-F1 did not consistently decline; for example, Logistic Regression's later-block macro-F1 moved from 0.492 clean to 0.548 at 20% cell masking, and Random Forest from 0.412 to 0.497. This counterintuitive result should not be interpreted as missingness improving models. It may reflect interactions with class composition, the specific masking mechanism, model decision boundaries, or the small number of intervention seeds. It motivates broader missingness mechanisms and more replicates.

A contiguous outage affecting the S1 node masked three sensor channels and produced about 2.00% missing cells across the full sensor matrix; masking the S5 CO₂ channel produced about 0.665%. The S1 outage caused larger but still modest changes than the single-channel CO₂ outage in the tested models. These results are specific to the chosen interval and held-out block.

![Macro-F1 under independent missingness](../results-baseline-v2/figures/macro_f1_cell_missingness.png)

![Burst dropout comparison](../results-baseline-v2/figures/burst_dropout_comparison.png)

### 4.3 Ramp perturbations

Ramp offsets of 0.5, 1.0 and 2.0 training-set standard deviations were applied to S1 temperature and S5 CO₂ on the later block. The actual maximum feature shifts were verified. Hard predicted labels did not change in these scenarios, although small probability changes were measurable. This is a narrow result: unchanged hard labels under two selected channel perturbations do not establish general robustness, especially when the baseline model already performs poorly on the later block.

![Macro-F1 under ramp perturbations](../results-baseline-v2/figures/macro_f1_ramp_drift.png)

## 5. Phase II — forensic analysis of class-3 generalisation

Block 8 contains 201 class-3 observations. Of these, 199 form one continuous sequence from approximately 15:25 to 17:08 on 10 January 2018. During the sequence, the occupancy label remains 3 while the light-channel readings decline substantially and later rise again; the CO₂ signal increases over the same interval.

For class 3, the training-to-block-8 mean shifts include:

| Feature | Training mean | Block-8 mean | Shift in training SDs |
|---|---:|---:|---:|
| S2_Light | 240.47 | 26.21 | −13.87 |
| S1_Light | 152.96 | 18.35 | −9.89 |
| S4_Temp | 26.34 | 25.81 | −4.98 |
| S3_Light | 206.74 | 46.55 | −3.83 |
| S1_Temp | 26.19 | 25.73 | −2.92 |
| S5_CO2 | 998.17 | 553.56 | −2.70 |

![Class-3 light time series in block 8](../results-block8-forensics/figures/block8_class3_light_time_series.png)

![Class-3 CO2 time series in block 8](../results-block8-forensics/figures/block8_class3_co2_time_series.png)

PIR activity was present in 78.1% of class-3 rows and 83.9% of class-2 rows, compared with 0.1% of class-0 rows. This suggests PIR is useful for separating empty from occupied states in this dataset, but less informative for distinguishing two from three occupants.

Permutation importance on validation data indicated that CO₂ and light channels were important to class-3 recall for the fitted models. For Logistic Regression, shuffling S5_CO2 or S2_Light produced particularly large recall reductions. This is a predictive sensitivity result, not causal evidence that those sensors caused the later failure.

The forensic findings are consistent with a substantial covariate/sensor-distribution shift. They do **not** establish whether it arose from legitimate lighting/environment changes, calibration, sensor deterioration, data acquisition differences, or label timing. The available data lack environmental logs and independent calibration records needed to distinguish these explanations.

## 6. Phase III — targeted lighting-shift sensitivity diagnostic

To test model sensitivity more directly, downward ramps were applied to S1_Light, S2_Light and S3_Light separately and jointly on validation block 6. The perturbations were 0.5, 1.0 and 2.0 training-standard-deviation offsets. The onset was deliberately placed shortly before the first class-3 validation row, and the full offset was reached by the last class-3 validation row. This means the intervention is **outcome-conditioned**: occupancy labels influenced the timing of the synthetic perturbation. It is not a label-blind detection experiment or a prospective operational simulation.

At the strongest joint 2-SD shift, class-3 recall changed as follows:

| Model | Clean validation | All-three-light 2-SD shift, mean ± population SD | Drop |
|---|---:|---:|---:|
| Logistic Regression | 100.00% (130/130) | **78.46% ± 1.66 pp** | **21.54 pp** |
| Random Forest | **85.38% (111/130)** | **20.77% ± 3.26 pp** | **64.62 pp** |
| Missingness-augmented Logistic Regression | 99.23% (129/130) | **76.41% ± 4.46 pp** | **22.82 pp** |

The refreshed baseline and focused lighting outputs both report 85.38% (111/130) clean RF class-3 recall on the same validation support. The older 85.38% versus 79.23% discrepancy is not reproduced, but its original cause is **unexplained**. The refreshed shifted RF recalls were 24/130, 33/130 and 24/130, corresponding to 20.77% ± 3.26 pp and a 64.62 pp clean-to-shift decline. This agreement establishes the values for the refreshed outputs; it does not retroactively establish why the two historical runs differed.

The shifted means and population standard deviations are calculated across onset-placement seeds 17, 31 and 47 (`ddof=0`); the models were fit once with random state 42, and each placement has class-3 support 130. The correct counts by seed were LR 101/130, 105/130 and 100/130; RF 24/130, 33/130 and 24/130; augmented LR 98/130, 107/130 and 93/130. The SDs describe placement sensitivity, not retraining variability or confidence intervals. Single-channel perturbations were generally less disruptive. At 2 SD, the refreshed Random Forest class-3 recall was 74.62% for S1_Light, 85.38% for S2_Light and 83.33% for S3_Light, versus 20.77% ± 3.26 pp for the combined intervention. Logistic Regression and the missingness-augmented model also deteriorated under the combined shift. Notably, Logistic Regression's aggregate macro-F1 rose slightly even as class-3 recall fell, demonstrating that aggregate scores can conceal a critical class-specific failure.

![Class-3 recall under targeted lighting shifts](../results-lighting-sensitivity-v2/figures/class3_recall_by_lighting_intervention.png)

The result establishes sensitivity of these fitted models to a strong, label-aligned joint light-channel perturbation. It does not reproduce a verified field fault or prove that lighting changes caused the block-8 failure.

## 7. Phase IV — label-blind distribution monitoring

A sensor-only monitor was implemented using rolling 60-observation windows and a 15-observation stride. It calculates per-feature one-dimensional Wasserstein distances normalised by reference standard deviation, takes a maximum feature score, and requires two consecutive threshold crossings for a sustained alert. The fit and scoring interfaces receive sensor measurements and timestamps, not occupancy labels or model outputs. Post-hoc label audits are stored separately and are not detector inputs.

### 7.1 Protocol versions and results

Protocol v1 used blocks 1–3 as reference, block 5 for calibration, and block 6 as a natural monitoring stream. The global monitor raised no sustained alerts on block 6. However, the first synthetic downward-light scenarios were compromised by physical lower-bound clipping: the recorded light values were already near zero, so nominal 2-SD shifts often realised as much smaller changes. The absence of alerts in those cases is not evidence of adequate sensitivity.

Protocol v1.1 added a chronological split within block 5: its first 70% calibrated the monitor, while the suffix served as an unmodified control candidate; block 6 remained a separate natural stream with unknown fault status. The 15-channel global monitor detected 0 of 72 tested synthetic light-only shifts. A targeted three-light-channel monitor detected all three onset placements for a 2-SD upward S1_Light shift and for the combined 2-SD upward shift, 1 of 3 S2_Light shifts, and none of the S3_Light shifts. It did not establish sensitivity to all directions or magnitudes. Targeted channel selection was informed by the earlier supervised analysis, although labels were not used by the monitor at fit or scoring time.

![Natural block-6 sensor-only monitor scores](../results-label-blind-drift-v1.1/figures/natural_block6_scores.png)

The study shows a sensitivity-versus-conservatism trade-off. The global maximum statistic was conservative for the tested light-only changes; the targeted monitor was more sensitive to selected large upward shifts but missed other interventions. The dataset contains only one natural monitoring stream with unknown fault ground truth, so its zero observed alerts cannot be converted into a field false-alarm rate.

## 8. Phase V — fixed versus adaptive references

Protocol v2.0 compares a fixed reference, guarded exponential reference updates, and an unguarded adaptive negative control. Blocks 1–3 define the initial reference; the first 70% of block 5 calibrates thresholds; the block-5 suffix is an unmodified control candidate; and block 6 is a separate natural stream. The global monitor uses Q90, Q95 and Q99 thresholds; the adaptive policy comparison is evaluated at Q95. Overlapping windows are scored against the reference as it exists before the current update, and only newly arriving rows are consumed once by the updater. For the 1,702-row calibration prefix, 110 regular 15-row-stride windows are followed by an end-aligned final window at row 1,642, producing 111 total; the last pair overlaps by 53/60 rows (88.3%) rather than the regular 45/60 (75%). Rejected feature update chunks are discarded and not queued for a later passing gate. The score APIs use row-position windows and do not split at timestamp gaps; the scripts call them separately for each contiguous analytical block.

At Q95, four sensor-only synthetic interventions were evaluated: a slow 4-SD S4-light ramp, an abrupt 3-SD S4-light step, a slow 4-SD S1-temperature ramp, and an abrupt 4-SD S1-temperature step. The fixed monitor detected all four with no pre-onset alerts. The most conservative guarded policy (update rate 0.01, update gate 0.25) also detected all four at the same measured delays. An intermediate guarded policy detected all four, with two alert episodes for one scenario. A more permissive guarded policy missed the abrupt S4-light step and delayed another abrupt shift. The unguarded adaptive negative control detected none of the four, consistent with the changes being incorporated into its reference. This is not proof that every change was fully absorbed or a field fault detector was defeated; it is an observed result on four selected synthetic scenarios.

| Policy | Synthetic shifts detected (Q95) | Key observation |
|---|---:|---|
| Fixed reference | 4/4 | Detected all four scenarios |
| Guarded, α=0.01 / gate=0.25 | 4/4 | Matched fixed-policy delays in these tests |
| Guarded, α=0.02 / gate=0.50 | 4/4 | Multiple episodes for one abrupt scenario |
| Guarded, α=0.05 / gate=0.75 | 3/4 | Missed abrupt S4-light shift |
| Unguarded, α=0.05 | 0/4 | No detections; consistent with possible assimilation, not proof of complete absorption |

The detection delays for the fixed and most conservative guarded policies were 9,436 seconds for the slow S4-light ramp, 2,543 seconds for the abrupt S4-light step, 11,764 seconds for the slow S1-temperature ramp, and 2,084 seconds for the abrupt S1-temperature step. These are delays in this specific 30-second-sampled stream/window setup, not universal guarantees.

A recent smart-building comparator is Le et al. (e-Energy 2026). Their TCN-VAE uses gradient-profile clustering to distinguish normal operation, normal drift and attacks, then applies selective updates. The evaluation uses manually labelled BMS telemetry from three datasets in a 16-storey facility: one office and two meeting rooms. Its signals include airflow/damper, room-temperature/setpoint, valve-feedback and chilled-water pump variables, and labels are based on AHU/pump operating conditions and setpoints. This differs substantially from the present single-room, no-HVAC occupancy dataset. In Table 2 (author-hosted full-text PDF, p. 10), selective and full updating have similar contamination rates (0.54% vs 0.55%, 2.81% vs 3.10%, and 0.29% vs 0.35%); F2 is marginally higher for selective updating in L4 (0.950 vs 0.949), the same in L14-MR1 (0.788), and lower in L14-MR2 (0.701 vs 0.709). The clearer gain is over no updating, not a consistent advantage over unrestricted updating. The paper motivates drift-aware adaptation but does not establish contamination-free updates.

No sustained episodes occurred on the 46-window unmodified block-5 suffix or the 125-window natural block-6 stream across the tested policies at Q95. The suffix is not verified fault-free, and block 6 has unknown fault ground truth. These observations are not a statistical false-alarm guarantee. The corrected v3 run now reports both per-window incremental reference movement and cumulative displacement from the initial reference. Across **2,117** saved window/policy rows, **860** had no accepted feature update and every such row had exactly **0** incremental movement. The cumulative displacement metric remains nonzero between updates by design. In the four selected synthetic scenarios, maximum cumulative displacement was 0.000 SD for the fixed reference, 0.134 SD for guarded α=.01/gate=.25, 0.483 SD for guarded α=.02/gate=.50, 1.100 SD for guarded α=.05/gate=.75 and 3.410 SD for unguarded α=.05. These are scenario-specific measurements, not field estimates or a universal policy ranking. The v2 movement values remain invalid and withdrawn; the v3 results replace them without changing the prior alert/detection decisions.

![Synthetic alert episodes by adaptive policy](../results-adaptive-reference-v3/figures/synthetic_alert_episodes_q95.png)

![Cumulative reference displacement from the initial reference at Q95](../results-adaptive-reference-v3/figures/reference_movement_q95.png)

The movement plot is explicitly cumulative displacement from the initial reference. Per-window incremental movement is stored in `max_reference_movement_training_sd`; it is exactly zero on rows where `reference_updated_feature_count == 0`. The separate cumulative field is `max_reference_displacement_from_initial_training_sd` and is not expected to reset to zero between updates. See the [v3 audit](../results-adaptive-reference-v3/rerun_audit.json) and [v2 preservation notice](../results-adaptive-reference-v2/RESULTS_NOTICE.md).

## 9. Overall interpretation

The analyses support three restrained conclusions:

1. **Temporal generalisation is a serious issue in this dataset.** A later gap-defined block exhibits large class-conditional sensor distribution changes and a severe decline in class-3 recall. The physical cause is undetermined.
2. **Fault sensitivity depends on the intervention and the metric.** Independent missingness did not consistently lower aggregate macro-F1; selected burst and ramp tests produced modest changes; a targeted joint light shift caused a large class-3 recall reduction. This argues for reporting class-specific outcomes and perturbation realisation, not only an aggregate score.
3. **Adaptive monitoring can learn changes into its reference.** Guarded updates mitigated that failure for the small synthetic scenario set, while unguarded adaptation missed all four. The tested conservative policy matched rather than exceeded the fixed monitor, so the study does not justify replacing a fixed guardrail with adaptive monitoring.

## 10. Limitations and threats to validity

- **Single room and one dataset.** No cross-building, cross-season, or cross-site generalisation can be claimed.
- **Restricted target range.** Occupancy is observed only from zero to three people; later blocks lack class 1, so that class cannot be evaluated for future-block generalisation.
- **Class imbalance.** More than 81% of rows are class 0. Accuracy alone hides failures on occupied classes.
- **Temporal dependence.** Adjacent observations are correlated. A gap-defined block split reduces direct row leakage but does not guarantee independent distributions or represent every deployment target.
- **Exploratory holdout.** Block 8 has been inspected and used in analysis; it is not pristine for future model selection.
- **Missingness provenance.** The released CSV has no missing values because of source preprocessing. Missingness and outages are synthetic.
- **Outcome-conditioned sensitivity study.** Lighting ramp timing was aligned to class-3 labels in validation; it is not a prospective test.
- **Synthetic drift scope.** Synthetic direction, magnitude, clipping, onset, and affected channels determine the results; they are not calibrated to field fault frequencies.
- **Monitor calibration.** Rolling windows overlap. Empirical quantiles and two-window persistence do not constitute formal false-alarm control.
- **Fault attribution.** Marginal feature shifts cannot distinguish sensor failure from legitimate environmental change, calibration differences, or data collection changes.
- **Model scope.** Logistic Regression and Random Forest are baselines, not an exhaustive or optimized comparison.

## 10.1 Supplementary finite-state transition pilot

A supplementary pilot explored a reference-only finite-state summary motivated by state-transition-aware anomaly detection. Using 15-row windows, per-channel medians/IQRs and K-means, the reference blocks produced 63 windows, but the three cluster support counts were 61, 1 and 1. The transition graph was dominated by the self-transition of the largest cluster; each singleton state had one observed outgoing transition, back to the dominant state 0. Across four synthetic intervention families, only 0–1 of 10 placements per family generated a candidate alert at onset. The model therefore does not provide a credible multi-state representation on this dataset. The earlier 60-row pilot, with 15 reference windows and support 13/1/1, is retained as a separate v1 output. The v2 window-length change was a post-pilot exploratory adjustment, not a confirmatory analysis. See the [separate pilot report](state-transition-diagnostic-report.md), [protocol](../docs/research/state-transition-study-protocol.md) and saved [v1](../results-state-transition-v1/) / [v2](../results-state-transition-v2/) outputs.

This finding supports a data-sufficiency conclusion, not a general conclusion that finite-state or state-transition-aware monitoring cannot work. The single-room reference chronology and chosen median/IQR representation are inadequate for a meaningful state graph. More independent rooms, richer representation and explicit statistical drift tests are needed.

## 11. Next research steps

1. Evaluate on multiple rooms/buildings and independent recording periods, retaining site-level holdouts.
2. Add sensor metadata, calibration logs, lighting/environmental logs, and acquisition-system event records to separate environmental change from device faults.
3. Expand the label-blind monitor to test seasonal references, multivariate dependence, missingness/availability signals, and sensor-specific fault directions.
4. Calibrate alert thresholds with longer verified healthy streams and explicit false-alert-per-hour or per-day targets; account for overlapping windows.
5. Compare adaptive updates with a fixed parallel guardrail, a quarantine period after alerts, and auditable rollback to previous references.
6. Evaluate detection delay, missed detection, false alerts, probability calibration, and occupancy-class recall together.
7. Pre-register synthetic intervention direction, onset and severity before evaluation; keep outcome labels out of detector tuning.

## 12. Reproducibility and research integrity

The repository contains source code, tests, scripts, manifests, CSV summaries and figures. The raw UCI file is not included. By default, `scripts/download_dataset.py` verifies the downloaded file against the SHA-256 of the dataset analysed in this study (`c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`) and rejects a mismatch before writing either the CSV or its checksum sidecar. Accepting a reviewed upstream version requires `--allow-dataset-version-change`; `--force` is a separate permission to replace an existing destination and never bypasses the checksum guard.

The historical main-branch baseline manifest records a different Python environment; it should not be conflated with the refreshed final studies. The three refreshed experiments were rerun together under **Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1 and Matplotlib 3.11.2**. Their manifests and the `results-adaptive-reference-v3/rerun_audit.json` record the environment and dataset SHA-256. The final exact-results commit also passed the separate CI verification matrix on Python 3.10, 3.11 and 3.12; that matrix checks software compatibility and is not a substitute for the single recorded research environment. See `docs/reproducibility.md`.

A supplementary interpretable, label-blind anomaly study is documented separately in `reports/interpretable-anomaly-study-report.md`, with its protocol in `docs/research/interpretable-anomaly-protocol.md`, fit analysis in `docs/research/rc-trust-research-alignment.md` and regenerated outputs in `results-interpretable-anomaly-v1/`. It compares five unsupervised methods on a shared chronological reference/calibration design and seven synthetic intervention types. Its continuous-score ranking metrics exclude rows with missing or non-finite scores, while the shared binary missingness alert is reported separately. The pairwise global model shows high sensitivity on selected interventions but a substantial alert burden on unverified streams; the three-regime variant reduces alerts while missing much of several interventions. These results are another exploratory single-room analysis, not field false-alarm evidence, physical fault diagnosis, or a reproduction of SYRAN or DEAN.

The finite-state transition diagnostic is documented separately in `reports/state-transition-diagnostic-report.md` with its protocol in `docs/research/state-transition-study-protocol.md` and the retained v1/v2 outputs in `results-state-transition-v1/` and `results-state-transition-v2/`. The v2 reference produced state support counts of 61, 1 and 1, and only 0–1 of 10 selected placements per scenario triggered a candidate alert at onset. This is preserved as a negative exploratory result, not a successful detector or a reproduction of STAD.

AI-assisted coding and review tools were used during project implementation. The author directed the research questions and protocol iterations, ran and checked the experiments, examined the generated evidence, and verified the software test suite. The repository avoids representing the project as entirely hand-coded or as a published peer-reviewed study.

The final scope, checksum/reproducibility controls and verified release evidence are recorded in the [research release closeout record](../docs/research/release-closeout-record.md).

## References

1. Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5P605](https://doi.org/10.24432/C5P605). Dataset license: CC BY 4.0.
2. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops (GC Wkshps)*. [https://doi.org/10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).
3. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. [https://doi.org/10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).
4. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. [https://doi.org/10.1145/2523813](https://doi.org/10.1145/2523813).
5. Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent Neural Networks for Multivariate Time Series with Missing Values. *Scientific Reports, 8*, 6085. [https://doi.org/10.1038/s41598-018-24271-9](https://doi.org/10.1038/s41598-018-24271-9).
6. Wenig, P., Schmidl, S., & Papenbrock, T. (2022). TimeEval: A Benchmarking Toolkit for Time Series Anomaly Detection Algorithms. *Proceedings of the VLDB Endowment, 15*(12), 3678–3681. [https://doi.org/10.14778/3554821.3554873](https://doi.org/10.14778/3554821.3554873).
7. Fariha, A., Tiwari, A., Radhakrishna, A., Gulwani, S., & Meliou, A. (2021). Conformance Constraint Discovery: Measuring Trust in Data-Driven Systems. *Proceedings of the 2021 ACM SIGMOD International Conference on Management of Data*, 499–512. [https://doi.org/10.1145/3448016.3452795](https://doi.org/10.1145/3448016.3452795).
8. Le, T. L. T., Tan, H. C., Ng, Z. W., Kalbarczyk, Z., Yau, D. K. Y., Mashima, D., & Lou, X. (2026). Drift-Aware Online Anomaly Detection in Smart Buildings via Temporal Variational Autoencoder Gradient Profile. *Proceedings of the 17th ACM International Conference on Future and Sustainable Energy Systems (e-Energy ’26)*, 272–283. [https://doi.org/10.1145/3744255.3811742](https://doi.org/10.1145/3744255.3811742).

---

**Project status:** Complete exploratory study and reproducible research prototype. Further independent datasets and validated field labels are needed before operational claims.
