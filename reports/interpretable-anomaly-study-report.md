# Interpretable, Label-Blind Anomaly Scoring for Occupancy Sensor Streams

**A supplementary single-room study of cross-sensor invariants, unsupervised baselines, alert burden and explanation quality**

**Researcher:** Daksh P. Maheshwari · Undergraduate, Computer Science and Design · Singapore University of Technology and Design  
**Dataset:** UCI Room Occupancy Estimation (DOI: 10.24432/C5P605)  
**Status:** Exploratory research prototype. Not a physical sensor-fault detector, not field-validated, not a reproduction of SYRAN or DEAN, and not a production monitoring system.

---

## Abstract

This study asks whether a small library of human-readable relationships between building sensor channels can provide useful label-blind anomaly evidence in a chronological sensor stream. It adds a pairwise affine-invariant monitor to an existing occupancy-sensor research project and compares that monitor with robust z-scores, Isolation Forest and PCA reconstruction error. Five methods are fitted on the same reference period and calibrated on the same later chronological prefix. Seven controlled synthetic interventions are evaluated across ten deterministic onset/seed placements each.

The global pairwise monitor is sensitive to the selected light, temperature and CO₂ interventions. For the synthetic light step, its median average precision is 0.847 and its row-level F1 is 0.874 at the primary Q99 threshold. Its performance comes with a substantial alert burden: it flags 28.2% of the unmodified block-5 suffix and 10.4% of natural block 6. Those streams are not verified healthy, so these are observed alert burdens, not false-positive rates. A three-regime version reduces those burdens to 6.0% and 4.0%, respectively, but has much lower recall on several injected changes and unusually high thresholds in two learned regimes.

An important evaluation correction keeps missingness alerts separate from continuous anomaly scores. Rows with missing sensor inputs are evaluated through a shared binary missingness rule; their continuous scores are not inflated, and ranking metrics exclude missing or non-finite score rows. The study also distinguishes an **episode overlap rate**—any alert touching the injected interval—from sustained or operational detection. No persistence rule or online alerting path is evaluated.

The findings support the value of inspectable cross-sensor relationships as an exploratory research direction, while exposing sensitivity–alert-burden and interpretability limitations. They do not establish physical sensor-fault diagnosis, a field false-alarm rate, cross-building generalisation or superiority over modern anomaly-detection systems.

## 1. Research motivation and relationship to the literature

Building telemetry is multivariate and temporally dependent. A reading can be unusual because a device is faulty, but also because the room, occupancy, environment, acquisition system or calibration has changed. An unsupervised monitor therefore needs to do more than assign a high score: its evidence should be inspectable, its calibration should be auditable, and its alerts should be interpreted in the context of changing operating conditions.

The Chair of Data Science and Data Engineering at TU Dortmund publicly lists time series and data-stream analysis, unsupervised learning, explainable and trustworthy anomaly detection, and verifiable knowledge discovery among its research areas. Recent publications make the connection to this project more concrete:

- **SYRAN (PAKDD 2026)** learns symbolic invariants as human-readable equations through symbolic regression. Deviations from learned relationships contribute anomaly evidence. This project uses a much simpler pairwise affine model; it does **not** reproduce SYRAN, its symbolic-regression search, or its software.
- **DEAN (ECML PKDD 2025)** studies unsupervised surrogate anomaly detection and reports evaluation across 121 benchmark datasets and 19 methods. This project does not implement DEAN. The paper reinforces that comparisons should be made against explicit baselines rather than relying on a single proposed method.
- **State-transition-aware anomaly detection under concept drift (2023/2024)** studies temporal anomalies when the normal data-generating state evolves. It motivates treating a change in sensor relationships as a possible state change rather than automatically equating every shift with a device fault. This project does not implement a state-transition model.
- **Benchmarking anomaly detectors and hyperparameter sensitivity (DSAA 2025)** highlights that hyperparameter choices can materially affect algorithm comparisons. This study includes only a limited Q90/Q95/Q99 threshold sensitivity analysis; it is not a comprehensive hyperparameter benchmark.
- **Fariha et al. (SIGMOD 2021), _Conformance Constraint Discovery: Measuring Trust in Data-Driven Systems_,** studies bounded arithmetic projections of numerical attributes and measures how strongly tuples violate the learned constraints. The pairwise affine residuals here can be viewed as a narrow two-variable relative to this broader family of conformance constraints. This is a conceptual connection, not a claim of novelty or reproduction.
- **Le et al. (e-Energy 2026), _Drift-Aware Online Anomaly Detection in Smart Buildings via Temporal Variational Autoencoder Gradient Profile_,** use a temporal convolutional VAE and gradient-profile clustering to distinguish normal operation, normal drift and attacks, with selective online updating. Their manually labelled BMS datasets come from a 16-storey facility (one office and two meeting rooms) and include AHU/damper, valve/setpoint and chilled-water pump signals. This operating-HVAC setting differs from the present single-room, non-HVAC occupancy dataset. Table 2 reports similar selective/full-update contamination rates; selective-update F2 is slightly lower in one room (0.701 vs 0.709), so the main contrast is with no updating rather than uniform superiority over full updating.

This is an independent fit analysis against public research. It is not evidence that Prof. Emmanuel Müller requested, endorsed or supervised the work. The project makes no claim to reproduce, extend or outperform the cited systems.

## 2. Research question

**Can a small, human-readable library of cross-sensor relationships provide useful label-blind anomaly evidence in a chronological building-sensor stream, and how do its sensitivity, alert burden and explanation quality compare with standard unsupervised baselines under controlled perturbations?**

The question is intentionally narrower than physical sensor-fault diagnosis. The available dataset has no verified hardware-fault labels, so the study evaluates distributional and synthetic intervention signals rather than diagnosing real device failures.

## 3. Dataset and chronological protocol

The study uses the UCI Room Occupancy Estimation dataset: 10,129 observations from one 6 m × 4.6 m room, 15 measured sensor channels (temperature, light, sound, CO₂ and passive-infrared motion), and four occupancy-count labels. The source testbed had seven sensor nodes and an edge/receiving node, sampled at approximately 30-second intervals; no HVAC system was operating during collection. The raw CSV is not redistributed in this repository. It is downloaded using the checksum-guarded helper; the analysed file SHA-256 is:

`c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`

Date and Time are used only for ordering and interval reporting. Occupancy labels are not passed to any detector, regime model, threshold-fitting routine or scoring function. The derived CO₂-slope feature is excluded because its temporal alignment could not be independently verified.

A new analytical block starts when the gap between consecutive timestamps is **strictly greater than 120 seconds**. These are heuristic blocks, not known independent recording sessions or separate buildings.

| Role | Blocks / segment | Rows | Use |
|---|---:|---:|---|
| Reference | 1–3 | 955 | Fit detector baselines and learn pairwise invariant libraries |
| Calibration | First 70% of block 5 | 1,702 | Set empirical score thresholds |
| Unmodified control candidate | Remaining 30% of block 5 | 730 | Synthetic interventions and descriptive alert-burden check |
| Natural chronological stream | Block 6 | 1,915 | Descriptive monitoring stream; fault status unknown |

Block 4 is a very short segment and is not used. Block 7 is a separate all-class-0 diagnostic stream from the earlier supervised study and is not part of this detector evaluation. Block 8 was already inspected during earlier exploratory work and is excluded; it is not presented as a pristine holdout.

The block-5 suffix is unmodified, but it is **not verified fault-free**. Block 6 has unknown physical fault status. Neither stream provides a valid denominator for estimating a field false-positive rate.

## 4. Methods

All methods receive the same 15 sensor channels and share the same reference and calibration chronology.

1. **Robust z-score.** A robust univariate deviation baseline using reference-period feature location and scale.
2. **Isolation Forest.** An unsupervised tree-ensemble baseline with 300 estimators and a fixed random seed.
3. **PCA reconstruction.** A reconstruction-error baseline retaining 90% of reference-period variance.
4. **Pairwise invariant — global.** The monitor selects correlated feature pairs using a minimum absolute Spearman correlation of 0.35, then fits robust affine relationships. The global library is capped at 32 invariants and four pairs per feature.
5. **Pairwise invariant — three regimes.** The same pairwise idea is applied to three unsupervised K-means clusters learned from the reference features. A regime-specific library falls back to the global library if the local reference is too small or no usable invariant can be learned.

For an invariant of the form (y approx a + bx), the monitor scores the standardized residual from the learned relationship. This makes the calculation inspectable: a report can name the feature pair, learned equation, observed values, expected value and residual. A relationship is a statistical regularity in this dataset—not a causal or physical law.

The primary threshold is the empirical **Q99** score quantile from the shared calibration period. A matched synthetic light-step experiment also examines Q90, Q95 and Q99 for every method. This is a small threshold sensitivity check, not the broad hyperparameter optimization used in large-scale benchmark studies.

## 5. Synthetic intervention design

Seven interventions are injected into copies of the unmodified block-5 suffix. Each scenario uses ten deterministic seed/onset placements. Onset fractions span 15% to 65% of the suffix; the seed sequence is recorded in the run manifest. Intervention masks are generated by the intervention code and are used only for post-hoc evaluation.

| Scenario | Intervention |
|---|---|
| Light step | Add 2 reference standard deviations to S2_Light after onset |
| Light ramp | Ramp S1_Light upward to 2.5 reference standard deviations |
| Temperature step | Add 2 reference standard deviations to S2_Temp after onset |
| CO₂ ramp | Ramp S5_CO2 upward to 2 reference standard deviations |
| Burst dropout | Remove a contiguous segment of S5_CO2 readings |
| Stuck light | Hold S3_Light at the reference-period median for a segment |
| Impulse spikes | Add 5 reference standard deviations to a sparse set of S1_Sound rows |

These are controlled software perturbations, not calibrated representations of field fault prevalence or measured physical hardware failures.

## 6. Evaluation policy and metric definitions

The evaluation deliberately separates three things.

**Native continuous scores.** Each detector's continuous anomaly score is preserved. It is not inflated or overwritten to make missing rows appear anomalous. ROC-AUC and average precision are calculated only on rows with complete sensor inputs and finite native scores. The report includes the scoreable-row count and score coverage.

**Binary alerts.** All five methods share a detector-agnostic missingness rule: any row with at least one missing sensor cell is flagged. The final binary alert is the method's thresholded score alert OR this shared missingness alert. Precision, recall and F1 use that combined binary alert. Consequently, the burst-dropout scenario evaluates the common missingness rule; it is not a discriminating comparison of the five continuous scorers. Where exclusion of missing rows leaves only one class in the scoreable subset, ROC-AUC and average precision are undefined and are reported as such.

**Episode overlap and delay.** An episode overlap means at least one alert row intersects the synthetic intervention mask. The aggregate **episode overlap rate** is the fraction of placements with any such overlap. It is not a sustained-detection rate, recall or proof of operational recognition. The first overlap delay is the row offset from the first positive row converted using the dataset's median observation interval (approximately 31 seconds). It is not end-to-end wall-clock response time. This experiment has no persistence rule, event state machine or online notification path.

Ten placements on the same stream are useful for testing sensitivity to selected seeds and onset positions. They are not ten independent datasets, rooms or buildings; their interquartile ranges are descriptive, not population confidence intervals.

## 7. Results

### 7.1 Global versus regime-specific invariant monitor

The primary Q99 results for six continuous-score intervention scenarios are summarised below. Values are medians across ten placements. Burst dropout is omitted from this table because its binary alert is supplied by the shared missingness rule and its continuous ranking scores are not defined on the missing intervention rows.

| Scenario | Method | Average precision | Precision | Recall | F1 | First overlap delay |
|---|---|---:|---:|---:|---:|---:|
| Light step | Pairwise global | 0.847 | 0.873 | 0.842 | 0.874 | 0 s |
| Light step | Pairwise 3-regime | 0.412 | 1.000 | 0.080 | 0.147 | 388 s |
| Light ramp | Pairwise global | 0.683 | 0.731 | 0.331 | 0.467 | 47 s |
| Light ramp | Pairwise 3-regime | 0.410 | 1.000 | 0.066 | 0.123 | 1,752 s |
| Temperature step | Pairwise global | 0.804 | 0.840 | 0.653 | 0.724 | 16 s |
| Temperature step | Pairwise 3-regime | 0.414 | 1.000 | 0.074 | 0.137 | 1,752 s |
| CO₂ ramp | Pairwise global | 0.779 | 0.731 | 0.331 | 0.467 | 47 s |
| CO₂ ramp | Pairwise 3-regime | 0.405 | 1.000 | 0.080 | 0.145 | 1,752 s |
| Stuck light | Pairwise global | 0.250 | 0.272 | 0.427 | 0.332 | 47 s |
| Stuck light | Pairwise 3-regime | 0.208 | 0.165 | 0.057 | 0.085 | 496 s |
| Impulse spikes | Pairwise global | 0.064 | 0.093 | 0.931 | 0.169 | 0 s |
| Impulse spikes | Pairwise 3-regime | 0.046 | 0.254 | 0.705 | 0.376 | 3,767 s |

The global monitor has an episode overlap rate of 1.0 (10/10 placements) for each of these six scenarios. The three-regime monitor also overlaps 10/10 placements for five of the six scenarios, but only 7/10 for stuck light. Overlap alone is not the same as high recall. The global monitor's row-level recall is strong on the selected light step and temperature step, moderate on ramps, and paired with very low precision on sparse impulse spikes.

The three-regime monitor is more conservative. It has perfect median precision on several scenarios but misses most affected rows and can take a long time to overlap an intervention. The per-regime calibration diagnostics also reveal instability. Regime 0 has 209 calibration observations and a threshold of about 9.58. Regime 1 has no calibration observations and therefore falls back to the global threshold (about 188.70). Regime 2 has 1,493 calibration observations and also receives a threshold of about 188.70. This sharp threshold contrast and the empty calibration regime are material weaknesses, not evidence of a superior state-aware detector.

![Median average precision by method and intervention](../results-interpretable-anomaly-v1/average_precision_heatmap.png)

### 7.2 Comparison with conventional unsupervised baselines

The matched light-step experiment illustrates why ranking metrics and thresholded decisions must be reported together.

| Method | Average precision | Precision | Recall | F1 | Episode overlap rate |
|---|---:|---:|---:|---:|---:|
| Robust z-score | 0.512 | 0.818 | 0.017 | 0.034 | 0.8 |
| Isolation Forest | 0.499 | 0.583 | 0.006 | 0.013 | 0.6 |
| PCA reconstruction | 0.909 | 1.000 | 0.002 | 0.003 | 0.6 |
| Pairwise global | 0.847 | 0.873 | 0.842 | 0.874 | 1.0 |
| Pairwise 3-regime | 0.412 | 1.000 | 0.080 | 0.147 | 1.0 |

PCA has the highest median average precision in this comparison but almost no thresholded recall at Q99. Average precision assesses ranking over thresholds; F1 and recall assess the chosen alert threshold. A high ranking score should not be presented as operational detection performance.

The global pairwise method looks strongest on this selected light-step scenario, but this single intervention is not sufficient to claim general superiority. The broader scenario table shows clear weaknesses and the natural-stream alert burden below is substantial.

### 7.3 Threshold sensitivity

For the matched light-step scenario, the global pairwise method maintains high row-level recall across Q90/Q95/Q99 (approximately 0.85/0.84/0.84), but its pre-onset alert fraction remains around 18.8–19.0%. The three-regime model has no pre-onset alerts in these placements, but row-level recall falls from about 0.14 at Q90 to about 0.08 at Q95/Q99. Raising the threshold therefore changes the sensitivity–alert trade-off; it does not remove the trade-off.

This limited three-quantile analysis is not a comprehensive hyperparameter search. In particular, it does not optimize the pair-selection threshold, number of invariants, clustering design or detector-specific hyperparameters across independent datasets.

### 7.4 Alert burden on unmodified and natural streams

The Q99 alert rates on the two non-synthetic streams are:

| Method | Block-5 suffix alert rate (730 rows) | Block-6 alert rate (1,915 rows) |
|---|---:|---:|
| Robust z-score | 1.51% | 0.26% |
| Isolation Forest | 0.69% | 0.21% |
| PCA reconstruction | 0.00% | 0.00% |
| Pairwise global | 28.22% | 10.44% |
| Pairwise 3-regime | 6.03% | 4.02% |

These are **observed alert burdens**, not false-positive rates. The block-5 suffix is not verified healthy; block 6 has unknown fault ground truth. The global pairwise method's synthetic sensitivity comes with a notably higher rate of alerts in these streams. The three-regime method reduces that burden but sacrifices sensitivity to several interventions.

### 7.5 What the explanations mean

For one synthetic S2_Light step, the explanation example records a top-ranked relation of approximately:

`S6_PIR ≈ 0.004285 × S2_Light − 0.0837`

Its reference-period Spearman correlation is only about 0.414. A stronger light-to-light association (S1_Light versus S2_Light, approximately 0.982) is learned but ranks lower for that selected row.

This is an important interpretability caveat. The system can expose the equation and residual that contributed most to a score, but the highest-ranked equation is not necessarily physically meaningful. PIR/light associations may reflect context or coincident behaviour; they are not causal evidence. Domain validation, repeated observations and sensor metadata would be required before describing an invariant as a meaningful physical relationship.

![Anomaly score trace for the selected synthetic light-step placement](../results-interpretable-anomaly-v1/light_step_score_trace.png)

## 8. Discussion

The study gives a mixed answer to the research question.

- **Inspectable relations are useful as evidence.** Pairwise affine residuals provide a human-readable account of which sensor relationships depart from the reference data.
- **Global sensitivity is not enough.** The global model catches many selected injections but also flags a large share of observations in the control candidate and natural stream.
- **Clustering does not automatically solve drift.** The three-regime version reduces alert burden but has high regime-specific thresholds, lower recall and long overlap delays. The clusters are feature-space partitions, not known physical operating states.
- **Baseline ranking scores can mislead when detached from thresholded outcomes.** PCA's average precision on the light step is high, but its Q99 recall and F1 are very low.
- **Missingness requires its own evaluation path.** It is useful to have a shared binary availability rule, but it should not be hidden inside a continuous anomaly score or used to imply that a particular continuous detector is good at dropout detection.

The most defensible contribution is therefore an evidence-bounded comparison and a set of failure analyses, not a claim that the proposed invariant monitor is ready to deploy or outperforms established methods.

## 9. Limitations

1. **One room and one dataset.** There is no independent room, building or deployment validation.
2. **No physical fault ground truth.** Synthetic interventions give known software masks, not labelled sensor malfunctions.
3. **Unknown status of the unmodified streams.** No alert rate here is a measured false-positive rate.
4. **Previously examined chronology.** Earlier work inspected block 8; this supplementary study excludes it.
5. **No causal interpretation.** Pairwise affine fits are predictive statistical relationships; they do not establish sensor physics or causal dependencies.
6. **Small method and hyperparameter set.** The comparison includes three conventional baselines and two invariant variants, with a limited threshold sensitivity check. It is not a standardized multi-dataset benchmark or an exhaustive optimization study.
7. **No persistent online detector.** Alerts are pointwise threshold decisions. There is no sequential persistence criterion, event grouping, state-transition model, alarm acknowledgement, or streaming production service.
8. **Calibration under temporal dependence.** Empirical score quantiles on one chronology do not guarantee false-alarm control under changing data.
9. **Explanation validity is unmeasured.** A readable equation is traceable, but no building engineer or physical system record has verified that a learned relationship is meaningful.

## 10. Research relationship and next experiments

The Chair's work on SYRAN, DEAN, state-transition-aware anomaly detection and standardized benchmarking suggests several stronger follow-up experiments:

- Validate on multiple independent rooms or buildings, retaining site-level holdouts and verified healthy reference periods.
- Record real sensor calibration, acquisition and maintenance events; compare those records with alert explanations.
- Evaluate persistent temporal scoring and state-transition logic instead of relying only on pointwise residuals.
- Compare with the actual SYRAN and DEAN implementations under a shared benchmark protocol, if the implementations and compatible datasets are available. This project does not claim to reproduce either system.
- Study whether pairwise relationships remain stable across occupancy and environmental states, and use external knowledge to assess whether explanations are physically meaningful.
- Calibrate thresholds with verified healthy streams and operational alert budgets, accounting for temporal dependence and repeated windows.
- Expand hyperparameter benchmarking across independent datasets rather than selecting settings from a single room.

## 11. Reproducibility and artifacts

Download the analysed dataset using the checksum guard, install the project, then run:

```bash
python scripts/download_dataset.py --output data/raw/Occupancy_Estimation.csv
python run_interpretable_anomaly_study.py \
  --data data/raw/Occupancy_Estimation.csv \
  --output-dir results-interpretable-anomaly-v1 \
  --replicates 10
```

The run manifest records the dataset digest, chronological split sizes, sensor feature list, method settings, seeds, interventions, missingness policy, limitations and runtime environment. The regenerated full-data run used Python **3.12.16**, NumPy **2.5.5**, pandas **3.1.2**, scikit-learn **1.10.0**, SciPy **1.18.1** and Matplotlib **3.11.2**. These are the versions captured for this benchmark execution, not a lockfile for every historical study in the repository. The output directory includes:

- `synthetic_episode_metrics.csv` and `synthetic_method_summary.csv`
- `threshold_sensitivity.csv` and `threshold_sensitivity_summary.csv`
- `natural_stream_alert_summary.csv` and `calibration_diagnostics.csv`
- `learned_invariant_library.csv` and `incident_explanation_example.csv`
- `average_precision_heatmap.png` and `light_step_score_trace.png`
- `run_manifest.json`

## References

1. Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605. Dataset licence: CC BY 4.0.
2. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops*. https://doi.org/10.1109/GLOCOMW.2018.8644432.
3. Hossain, M. M., Katzke, T., Klüttermann, S., & Müller, E. (2026). *Unsupervised Symbolic Anomaly Detection* (SYRAN). arXiv:2603.17575. https://doi.org/10.48550/arXiv.2603.17575.
4. Klüttermann, S., Katzke, T., & Müller, E. (2025). *Unsupervised Surrogate Anomaly Detection* (DEAN). arXiv:2504.20733. https://arxiv.org/abs/2504.20733.
5. Li, B., Gupta, S., & Müller, E. (2024). State-transition-aware anomaly detection under concept drifts. *Data & Knowledge Engineering, 154*, 102365. https://doi.org/10.1016/j.datak.2024.102365.
6. Klüttermann, S., Gupta, S., & Müller, E. (2025). Evaluating Anomaly Detection Algorithms: The Role of Hyperparameters and Standardized Benchmarks. *2025 IEEE International Conference on Data Science and Advanced Analytics*. https://doi.org/10.1109/DSAA65442.2025.11247988.
7. Fariha, A., Tiwari, A., Radhakrishna, A., Gulwani, S., & Meliou, A. (2021). Conformance Constraint Discovery: Measuring Trust in Data-Driven Systems. *Proceedings of the 2021 ACM SIGMOD International Conference on Management of Data*, 499–512. https://doi.org/10.1145/3448016.3452795.
8. Le, T. L. T., Tan, H. C., Ng, Z. W., Kalbarczyk, Z., Yau, D. K. Y., Mashima, D., & Lou, X. (2026). Drift-Aware Online Anomaly Detection in Smart Buildings via Temporal Variational Autoencoder Gradient Profile. *Proceedings of the 17th ACM International Conference on Future and Sustainable Energy Systems (e-Energy ’26)*, 272–283. https://doi.org/10.1145/3744255.3811742.

---

**Project status:** Supplementary exploratory anomaly-detection study complete in code and protocol; independent site validation, verified sensor-fault labels and operational calibration remain future work.
