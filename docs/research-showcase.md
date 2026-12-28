# Research Showcase: Trustworthy Occupancy Sensor Streams

**A reproducible undergraduate study of model robustness, temporal distribution shift, adaptive-reference contamination, and interpretable unsupervised anomaly scoring.**

**Researcher:** Daksh P. Maheshwari · Undergraduate, Computer Science and Design · Singapore University of Technology and Design  
**Status:** Exploratory, single-room research programme with a supplementary unsupervised anomaly comparison. Not peer-reviewed, not a validated fault detector, and not a production monitoring system.

[Repository homepage](../README.md) · [Technical report](../reports/technical-research-report.md) · [Project status](PROJECT_STATUS.md) · [Reproducibility guide](reproducibility.md)

---

## 1. The research problem

Building-automation analytics rely on sensor streams that remain informative over time. Readings can change because of genuine environmental variation, sensor degradation, calibration changes, acquisition differences, missing observations or outages. A predictive model may then perform poorly on later data.

Monitoring systems face a related problem. A fixed reference may become poorly matched to legitimate environmental change. An adaptive reference can address that mismatch, but if it updates too freely it may gradually absorb a persistent change and make the changed stream appear normal.

This study examines two connected questions:

1. **Model robustness:** how do occupancy-estimation models behave under temporal distribution changes and controlled sensor perturbations?
2. **Monitoring integrity:** can a sensor-only monitor identify selected distribution changes without contaminating its reference with those same changes?

The distinction between a *change in sensor distribution* and a *physical sensor fault* is central. The available dataset has no verified fault labels, so this work studies distribution changes and synthetic interventions rather than claiming to diagnose real hardware faults.

## 2. Study at a glance

| Element | Design |
|---|---|
| Dataset | UCI Room Occupancy Estimation |
| Dataset size | 10,129 observations from one 6 m × 4.6 m room |
| Measured inputs | 15 sensor channels: temperature, light, sound, CO₂ and passive-infrared motion |
| Acquisition setting | Seven sensor nodes plus one edge/receiving node; approximately 30-second sampling; no HVAC operating during collection |
| Target | Occupancy count, represented by four classes |
| Chronology | Blocks begin when adjacent timestamps differ by strictly more than 120 seconds |
| Supervised baselines | Logistic Regression and Random Forest, with majority and missingness-augmented comparisons |
| Monitoring method | Rolling sensor-only scores using one-dimensional Wasserstein distance |
| Adaptive comparison | Fixed, guarded-adaptive and unguarded-adaptive references |
| Reproducibility | Code, tests, protocols, run manifests, CSV outputs and figures |

Dataset source: [Singh and Chaudhari, Room Occupancy Estimation, UCI Machine Learning Repository](https://doi.org/10.24432/C5P605). The dataset is separately licensed under CC BY 4.0; the repository's MIT software licence does not replace its attribution requirements. This is a single-room, controlled non-HVAC dataset; it is not a test of sensor monitoring on an operating HVAC installation.

## 3. Evaluation design and data boundaries

The study audited the released CSV, used the 15 measured sensor columns as inputs, and used timestamp fields only for chronological ordering. The derived CO₂-slope column was excluded because its temporal alignment could not be independently verified from the available documentation.

A new analytical block begins when the gap between consecutive timestamps is strictly greater than 120 seconds. This is a project segmentation heuristic, not a ground-truth recording-session label.

| Partition | Blocks | Rows | Role |
|---|---:|---:|---|
| Training | 1–5 | 3,390 | Model fitting and reference estimation |
| Validation | 6 | 1,915 | Model assessment and natural-stream monitoring |
| Empty-room diagnostic | 7 | 2,779 | Separate all-class-0 diagnostic |
| Later exploratory block | 8 | 2,045 | Temporal-shift analysis; already inspected |

Block 8 was examined during exploratory analysis and later sensitivity work. It is therefore **not an untouched final test set**. Class 1 is absent from validation and block 8, so later-block performance for that class cannot be estimated.

The released CSV has no missing sensor cells. The source methodology reports that incomplete sensor vectors were removed during preprocessing. Accordingly, missingness and outage experiments here are simulated stress tests, not observations of natural packet loss.

![Occupancy class distribution](../results-baseline-v2/figures/class_distribution.png)

## 4. Investigation A — model robustness under later conditions

The first investigation compared supervised baselines using chronological partitions rather than a random row split. It evaluated simulated independent cell missingness, contiguous outages and measurement ramps, while tracking class-sensitive metrics rather than relying on accuracy alone.

### Later-block performance

| Model | Accuracy | Macro-F1 | Class-3 recall |
|---|---:|---:|---:|
| Majority baseline | 85.62% | 0.308 | 0.00% |
| Logistic Regression | 87.53% | 0.492 | 3.48% |
| Random Forest | 86.55% | 0.412 | 1.00% |
| Missingness-augmented Logistic Regression | 88.02% | 0.530 | 3.98% |

The majority baseline's 85.62% accuracy alongside zero class-3 recall illustrates why overall accuracy is insufficient for this imbalanced task. Both trained model families also had very low class-3 recall in the later exploratory block.

The later block showed substantial class-conditional shifts in light and CO₂ readings. That is evidence of distribution shift, not proof of sensor damage. Genuine environmental changes, calibration differences, acquisition changes and label timing remain possible explanations.

![Later-block confusion matrices](../results-baseline-v2/figures/clean_test_confusion_matrices.png)

![Class-3 light-channel time series in the later block](../results-block8-forensics/figures/block8_class3_light_time_series.png)

## 5. Investigation B — targeted lighting sensitivity

A separate validation experiment applied synthetic downward ramps to S1_Light, S2_Light and S3_Light, individually and jointly. Under the combined 2-training-standard-deviation condition, class-3 recall changed as follows:

| Model | Clean validation | Combined 2-SD shift |
|---|---:|---:|
| Logistic Regression | 100.00% (130/130) | 78.46% ± 1.66 pp |
| Random Forest | 85.38% (111/130) | 20.77% ± 3.26 pp |
| Missingness-augmented Logistic Regression | 99.23% (129/130) | 76.41% ± 4.46 pp |

The refreshed baseline and lighting runs both report 85.38% (111/130) clean RF class-3 recall on the same validation support. The historical 85.38% versus 79.23% discrepancy is not reproduced, but its cause remains **unexplained**. The refreshed RF shifted correct counts are 24/130, 33/130 and 24/130 across the three onset placements, giving 20.77% ± 3.26 pp and a 64.62 pp clean-to-shift decline.

![Class-3 recall under lighting interventions](../results-lighting-sensitivity-v2/figures/class3_recall_by_lighting_intervention.png)

**Interpretation boundary:** this perturbation was deliberately aligned to the validation class-3 interval using occupancy labels. It is an outcome-conditioned sensitivity diagnostic, not a prospective label-blind fault-detection experiment. It does not establish that lighting drift caused the poor class-3 recall in block 8.

## 6. Investigation C — label-blind distribution monitoring

The monitoring work implemented a sensor-only rolling distribution monitor. For each measured channel, it calculates a one-dimensional Wasserstein distance from a reference distribution and scales the distance by the reference-period standard deviation.

The main scoring configuration uses 60 observations per rolling window, a 15-observation stride, a global statistic equal to the maximum score across the 15 measured channels, and a sustained alert requiring two successive threshold exceedances.

Occupancy labels and classifier outputs are not supplied to the monitor when it scores the stream. Labels are retained for separate retrospective audits. The choice to investigate a three-light-channel subset was motivated by earlier supervised analysis; that design-time dependency is documented in the technical report.

### What the monitor did and did not detect

The all-channel global monitor was conservative and did not detect the tested light-only synthetic shifts. A supplementary targeted light-group monitor was more sensitive to some large upward changes, but its sensitivity depended on channel and direction.

In the v1.1 matched-control experiment, for 2-SD upward shifts, the targeted light-group monitor detected:

| Intervention | Detections across three onset placements |
|---|---:|
| S1_Light, upward | 3/3 |
| S2_Light, upward | 1/3 |
| S3_Light, upward | 0/3 |
| All three light channels, upward | 3/3 |

It detected none of the corresponding tested downward 2-SD scenarios. The global all-15-channel monitor produced 0/72 post-onset detections across the 72 synthetic scenarios in that supplementary experiment. For the combined 2-SD upward light shift, targeted-monitor delays across the three onset placements were approximately 76, 160 and 89 minutes (median about 89 minutes).

These findings expose a sensitivity trade-off rather than demonstrate a finished detector. A global maximum statistic can miss changes concentrated in a small sensor group. A targeted detector can be more sensitive in selected directions and channels, but can still miss other changes or respond too slowly. Lowering thresholds without studying false alarms and detection delay would not automatically solve this problem.

See the [label-blind monitoring report](../reports/label-blind-drift-report.md), [protocol v1](research/label-blind-drift-protocol.md), and [protocol v1.1](research/label-blind-drift-protocol-v1.1.md).

## 7. Investigation D — fixed versus adaptive references

The adaptive-reference study compared a frozen reference, three guarded update policies and an unguarded negative-control policy. It used blocks 1–3 for reference estimation, the first 70% of block 5 for threshold calibration, the remaining 30% of block 5 as an unmodified control candidate, and block 6 as a natural monitoring stream. The block-5 suffix is not verified fault-free; block 6 has unknown fault status.

At Q95, the global threshold was 3.7250. Four sensor-only synthetic changes were evaluated: a slow S4-light ramp, an abrupt S4-light step, a slow S1-temperature ramp and an abrupt S1-temperature step.

| Policy | Selected synthetic shifts detected |
|---|---:|
| Fixed reference | 4/4 |
| Conservative guarded (α=0.01, gate=0.25) | 4/4 |
| Intermediate guarded (α=0.02, gate=0.50) | 4/4 |
| Permissive guarded (α=0.05, gate=0.75) | 3/4 |
| Unguarded adaptive (α=0.05) | 0/4 |

The conservative guarded policy matched the fixed monitor's detections and delays in these four scenarios; it did **not** outperform the fixed reference. The permissive policy missed the abrupt S4-light step and delayed another alert. The unguarded negative control missed all four selected shifts.

For the fixed and conservative policies, approximate detection delays were 157 minutes for the slow S4-light ramp, 42 minutes for the abrupt S4-light step, 196 minutes for the slow S1-temperature ramp and 35 minutes for the abrupt S1-temperature step. These delays are specific to the selected window, stride, threshold, persistence rule, onset and synthetic scenarios. They are not general detector-latency estimates.

![Q95 alert episodes by reference policy](../results-adaptive-reference-v3/figures/q95_control_policy_alert_rates.png)

**Corrected adaptive movement:** v3 separates per-window incremental movement from cumulative displacement from the initial reference. The incremental metric is exactly zero whenever no feature is updated. All 2,117 score rows were checked: 860 had no feature updates and none reported nonzero incremental movement. Across the four Q95 synthetic scenarios, maximum cumulative displacement was 0.000 SD for fixed, 0.134 SD for guarded α=.01/gate=.25, 0.483 SD for guarded α=.02/gate=.50, 1.100 SD for guarded α=.05/gate=.75, and 3.410 SD for unguarded adaptation. The movement figure plots cumulative displacement, which is expected to persist between updates. The invalid v2 movement values remain withdrawn; use [the corrected v3 outputs](../results-adaptive-reference-v3/) and [v2 preservation notice](../results-adaptive-reference-v2/RESULTS_NOTICE.md).

No sustained alert episodes occurred on the unmodified block-5 suffix or natural block 6 at the tested thresholds. That means zero observed episodes in two limited streams, **not** a measured false-positive rate. The control suffix is not verified healthy, block 6 has unknown fault truth, and overlapping windows are dependent.

The v3 summary shows a descriptive association in these selected synthetic cases: larger cumulative displacement coincided with fewer detections for the more permissive policies. This does not establish causality, a universal policy ranking or deployment safety. A fixed parallel reference, update audit trail, pause conditions and rollback remain important safeguards.

See the [adaptive-reference report](../reports/adaptive-reference-report.md) and [adaptive-reference protocol](research/adaptive-reference-protocol.md).

## 8. What the evidence supports

The experiments support several bounded observations:

1. Chronological evaluation revealed a severe class-3 recall decline in a later block that was already inspected during exploratory work.
2. A deliberately label-aligned synthetic lighting perturbation reduced class-3 recall in validation, demonstrating model sensitivity under that intervention.
3. A sensor-only distribution monitor can be implemented with an explicit information boundary and reproducible calibration, but the tested global statistic missed the tested light-only shifts.
4. Targeted monitoring improved sensitivity for selected upward light changes, with channel-dependent misses and long detection delays.
5. In four selected synthetic scenarios, a conservative guarded reference matched the fixed monitor, while the unguarded negative control missed all four. This is consistent with a risk of reference contamination under unguarded adaptation.

The evidence does **not** establish a verified sensor-fault detector, natural fault prevalence, an operational false-alarm rate, cross-room or cross-building generalisation, or production readiness.

## 9. Limitations and open research questions

The study is limited by one room, a single dataset, class imbalance, temporal dependence, short monitoring streams, the absence of physical fault ground truth, and a small set of synthetic interventions. The dataset's published preprocessing means simulated missingness should not be confused with observed packet loss. The later block has already been inspected and is not a pristine benchmark. Empirical quantiles calibrated on overlapping windows do not provide a formal independent-window false-alarm guarantee.

These limitations motivate the next research questions:

- **Calibration under dependence:** how should alert thresholds be calibrated when adjacent windows overlap and observations are temporally dependent?
- **Environmental change versus degradation:** what evidence can distinguish legitimate occupancy, lighting or environmental change from sensor malfunction when fault labels are scarce?
- **Multivariate evidence:** can grouped or dependence-aware monitoring detect changes that a per-channel maximum statistic misses?
- **Safe adaptation:** should an adaptive reference run alongside a frozen guardrail, with update logging, shadow comparison, pause conditions and rollback?
- **Evaluation quality:** how do detection delay and false-alarm behaviour change across multiple independent rooms, buildings or controlled physical interventions?

A valuable next study would use multiple independent streams, verified healthy control periods, controlled physical sensor-drift experiments, and a pre-registered evaluation protocol. It should report missed detections, false alarms, detection delay, uncertainty and reference movement together.

## 10. Reproducibility and project materials

The repository includes experiment scripts, automated tests, protocols, saved outputs, run manifests and technical reports. The raw UCI CSV is not redistributed; download it locally using the helper script and retain the dataset's CC BY 4.0 attribution.

- [Full technical research report](../reports/technical-research-report.md)
- [Refreshed baseline results and figures](../results-baseline-v2/)
- [Refreshed lighting sensitivity outputs](../results-lighting-sensitivity-v2/)
- [Corrected adaptive-reference outputs](../results-adaptive-reference-v3/)
- [Final rerun audit](../results-adaptive-reference-v3/rerun_audit.json)
- [Historical baseline results and figures](../results-baseline/)
- [Later-block forensic analysis](../results-block8-forensics/BLOCK8_FORENSIC_ANALYSIS.md)
- [Lighting sensitivity report](../reports/lighting-drift-sensitivity-report.md)
- [Label-blind monitoring report](../reports/label-blind-drift-report.md)
- [Adaptive-reference report](../reports/adaptive-reference-report.md)
- [Final study protocol](research/final-study-protocol.md)
- [Dataset card](research/dataset-card.md)
- [Research log](research/research-log.md)
- [Reproducibility guide](reproducibility.md)
- [Research release closeout record](research/release-closeout-record.md)
- [Project abstract](application/project-abstract.md)

The final checksum-pinned rerun workflow, [run #52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695), completed all three studies in one recorded Python 3.12.16 environment, independently recomputed the headline values from the saved CSVs, verified the zero-update movement invariant, committed the new outputs, and then tested the exact generated-results commit `16f6830aed161c426a990c092feba5139e5d8f51` on Python 3.10, 3.11 and 3.12. All three exact-commit matrix jobs passed tests, Ruff, compilation and whitespace checks. PR #5 records the review and verification history for this work.

## 11. Investigation E — interpretable, label-blind anomaly scoring

A supplementary study asks whether human-readable relationships between sensor channels can provide useful anomaly evidence without occupancy labels. It compares five methods fitted to the same chronology: robust z-score, Isolation Forest, PCA reconstruction error, a global pairwise affine-invariant monitor, and a three-regime pairwise variant.

The study uses blocks 1–3 (955 rows) for reference fitting, the first 70% of block 5 (1,702 rows) for empirical threshold calibration, the remaining block-5 suffix (730 rows) as an unverified control candidate, and block 6 (1,915 rows) as a natural stream with unknown fault status. It uses 10 seeded onset placements across seven synthetic interventions. Occupancy labels are not passed to the detectors, clustering or calibration.

The global pairwise monitor performs strongly on the selected synthetic light-step scenario at Q99 (median AP 0.847, precision 0.873, recall 0.842 and F1 0.874), but its alert burden is high: 28.2% of the block-5 suffix and 10.4% of block 6 are flagged. The three-regime variant reduces those observed alert burdens to 6.0% and 4.0%, respectively, but its light-step recall is only 0.080 and it often overlaps other injected intervals late. One of its regimes had no calibration observations and used the global threshold fallback, exposing a calibration weakness.

The evaluation keeps the shared binary missingness policy separate from native continuous detector scores. ROC-AUC and average precision exclude rows with missing inputs or non-finite scores. The reported *episode overlap rate* means only that an alert touches the injected interval; it is not a sustained-detection rate or operational response guarantee.

**Interpretation:** pairwise relationships can provide traceable residual evidence, but the global model's alert burden and the regime model's calibration/recall failures are substantial. The study is an independently implemented lightweight baseline, not a reproduction of SYRAN, DEAN or STAD and not evidence of physical sensor-fault diagnosis.

Read the [full interpretable anomaly study report](../reports/interpretable-anomaly-study-report.md), [predeclared protocol](research/interpretable-anomaly-protocol.md), [research-alignment note](research/rc-trust-research-alignment.md) and [regenerated results](../results-interpretable-anomaly-v1/).

## 12. Investigation F — finite-state transition diagnostic pilot

To test the group’s state-transition-aware anomaly-detection theme more directly, I added a small label-blind finite-state baseline. It summarises 15-observation sensor windows using per-channel medians and IQRs, clusters reference windows into up to three states, counts transitions within each chronological reference block, and scores later windows against a frozen reference. Previously unseen state edges are surfaced for review rather than treated as faults automatically.

The experiment produced a useful negative result. The 15-row v2 reference contained 63 windows, but cluster support was 61, 1 and 1; only 0–1 of 10 synthetic placements per intervention family triggered a candidate alert at onset. A preceding 60-row pilot had only 15 reference windows. This single-room data and representation are insufficient for a meaningful three-state model. The pilot does not reproduce STAD and does not establish online drift detection or physical-fault diagnosis. See the [pilot report](../reports/state-transition-diagnostic-report.md), [protocol](research/state-transition-study-protocol.md), and the saved [v1](../results-state-transition-v1/) and [v2](../results-state-transition-v2/) outputs.

## 13. Research contribution and tooling disclosure

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected the dataset and saved outputs, assessed whether conclusions were supported by the evidence, and maintained the reproducibility documentation and test suite. AI-assisted coding and review tools were used during implementation. The project does not claim that every line of code was manually authored by the researcher.

This is an independently developed undergraduate research project. It is not presented as a peer-reviewed paper, a novel-detector claim, or a field-validated building-monitoring product.

## Dataset citation

Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.

Associated paper: Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops*. https://doi.org/10.1109/GLOCOMW.2018.8644432.
