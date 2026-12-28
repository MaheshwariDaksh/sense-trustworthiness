# Trustworthy Occupancy Sensor Streams

**A reproducible study of model robustness, temporal distribution shift, label-blind sensor monitoring, and adaptive-reference contamination.**

[![Quality checks](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/workflows/quality.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: UCI](https://img.shields.io/badge/dataset-UCI%20CC%20BY%204.0-orange)](https://doi.org/10.24432/C5P605)

**Researcher:** Daksh P. Maheshwari · Undergraduate, Computer Science and Design · Singapore University of Technology and Design  
**Status:** Exploratory, single-room research prototype. Not peer-reviewed, not a validated fault detector, and not a production monitoring system.

---

## At a glance

Building-monitoring models can fail when sensor streams change. A monitoring system has a related risk: an adaptive baseline may learn a persistent fault as normal behaviour. This project investigates both problems using a public room-occupancy dataset and controlled, explicitly labelled synthetic stress tests.

| Question | Main observation |
|---|---|
| Do models generalise to later sensor conditions? | Class-3 recall fell to **3.48%** for Logistic Regression, **1.00%** for Random Forest and **3.98%** for missingness-augmented Logistic Regression in a later, previously inspected block. |
| Can simultaneous sensor shifts affect predictions? | In the refreshed validation sensitivity run, a joint 2-SD downward shift reduced class-3 recall to **78.46% ± 1.66 pp** (LR), **20.77% ± 3.26 pp** (RF) and **76.41% ± 4.46 pp** (augmented LR). The two refreshed clean RF runs agree at **85.38% (111/130)**. |
| Can a simple label-blind monitor detect changes? | The global 15-channel monitor was conservative and missed tested light-only shifts; a targeted light-group monitor detected some large upward shifts, with channel- and direction-dependent sensitivity. |
| Can adaptation hide a change? | At Q95, fixed and conservative guarded monitoring detected **4/4** selected synthetic shifts. An unguarded adaptive reference detected **0/4**, consistent with reference contamination in these scenarios. |
| Can interpretable unsupervised scores help? | A pairwise-invariant global monitor reached **0.874 F1** on the selected synthetic light step, but flagged **28.2%** of the unverified control candidate and **10.4%** of the natural stream. A three-regime version reduced those observed alert burdens to **6.0%** and **4.0%**, while missing much of several interventions. |
| Does a finite-state transition pilot add useful state context? | Not yet: the 15-row-window reference clustered into states with support **61, 1 and 1**; only **0–1 of 10** synthetic placements per scenario triggered a candidate alert at onset. |

These results come from one room and a limited set of controlled experiments. The finite-state pilot’s 15-row window choice was made after reviewing its lower-resolution v1 run, so that component is explicitly exploratory. The project does not establish a real-world sensor-fault rate, cross-building generalisation, or operational false-alarm performance.

## Research workflow

The project separates supervised model evaluation from label-blind stream monitoring. Occupancy labels are used for the supervised tasks and retrospective interpretation, but are not provided to the drift monitor when it scores a stream.

```mermaid
flowchart TD
    A["UCI room sensor dataset"] --> B["Data audit and timestamp ordering"]
    B --> C["Gap-defined chronological blocks"]
    C --> D["Supervised baselines and synthetic perturbation stress tests"]
    C --> E["Sensor-only rolling distribution monitor"]
    D --> F["Retrospective class-specific analysis"]
    F --> G["Targeted sensitivity experiments"]
    E --> H["Fixed vs guarded / unguarded adaptive references"]
    G --> I["Documented results, protocols and limitations"]
    H --> I
    C --> J["Unsupervised baselines and pairwise sensor invariants"]
    J --> I
```

The three-light-channel monitor subset was motivated by earlier supervised analysis. That design-time dependency is disclosed in the report; at runtime, the monitor itself receives sensor values and timestamps only.

## Dataset and evaluation design

The study uses the UCI Machine Learning Repository's [Room Occupancy Estimation dataset](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) ([DOI 10.24432/C5P605](https://doi.org/10.24432/C5P605)). The released CSV has **10,129 rows**, **15 measured sensor channels**, timestamp columns, one derived CO₂-slope column, and an occupancy-count target. Measurements include temperature, light, sound, CO₂ and passive-infrared motion. The documented testbed is one **6 m × 4.6 m room** with seven sensor nodes plus an edge/receiving node, sampled at approximately 30-second intervals; **no HVAC system was operating during data collection**. The results therefore describe room-environment sensing in this controlled non-HVAC setting, not validation on an operating HVAC plant. The associated 2018 occupancy paper reported strong performance in its own cross-validation setup, including an advantage from light-sensor features; those values are historical context only and are not directly comparable with this project's chronological evaluation.

The measured sensor features are used as model inputs. `Date` and `Time` are used only for chronological ordering. The derived `S5_CO2_Slope` is excluded because its temporal alignment cannot be independently verified from the available documentation.

A new analytical block begins when the gap between adjacent timestamps is strictly greater than 120 seconds. This is a project segmentation heuristic, not a ground-truth recording-session label.

| Partition | Blocks | Rows | Role |
|---|---:|---:|---|
| Train | 1–5 | 3,390 | Model fitting and reference estimation |
| Validation | 6 | 1,915 | Model assessment and natural-stream monitoring |
| Empty-room diagnostic | 7 | 2,779 | Separate all-class-0 diagnostic |
| Later block | 8 | 2,045 | Exploratory temporal-shift analysis; already inspected |

Class 1 is absent from validation and the later block, so its future-block performance cannot be estimated. Block 8 is **not** presented as an untouched final test set: it was examined during exploratory analysis and subsequent sensitivity work.

The class distribution is imbalanced: class 0 accounts for 8,228 rows (81.23%), while classes 1, 2 and 3 account for 459, 748 and 694 rows. The released CSV has no missing sensor cells. The source methodology reports that incomplete sensor vectors were removed during preprocessing, so missingness/outage experiments in this project are simulated stress tests—not observations of natural packet loss.

![Occupancy class distribution](results-baseline-v2/figures/class_distribution.png)

## Main findings

### 1. Later-block generalisation is weak for the highest occupancy class

The majority-class baseline achieved **85.62% accuracy** on the later block, even though its class-3 recall was 0%. This illustrates why accuracy alone is misleading for an imbalanced occupancy dataset.

| Model | Later-block accuracy | Later-block macro-F1 | Class-3 recall |
|---|---:|---:|---:|
| Majority baseline | 85.62% | 0.308 | 0.00% |
| Logistic Regression | 87.53% | 0.492 | 3.48% |
| Random Forest | 86.55% | 0.412 | 1.00% |
| Missingness-augmented Logistic Regression | 88.02% | 0.530 | 3.98% |

![Later-block confusion matrices](results-baseline-v2/figures/clean_test_confusion_matrices.png)

The class-3 sensor distributions in the later block differ substantially from training, especially for light readings and CO₂. That is evidence of distribution shift—not proof of physical sensor failure. Genuine environmental changes, calibration differences, acquisition changes and label timing remain possible explanations.

![Class-3 light-channel time series in the later block](results-block8-forensics/figures/block8_class3_light_time_series.png)

### 2. Joint light-channel perturbations expose class-specific sensitivity

A targeted validation experiment applied synthetic downward ramps to `S1_Light`, `S2_Light` and `S3_Light`. Under the combined 2-training-standard-deviation condition, class-3 recall changed as follows:

| Model | Clean validation | Combined 2-SD shift, mean ± population SD | Drop |
|---|---:|---:|---:|
| Logistic Regression | 100.00% (130/130) | 78.46% ± 1.66 pp | 21.54 pp |
| Random Forest | **85.38% (111/130)** | **20.77% ± 3.26 pp** | **64.62 pp** |
| Missingness-augmented Logistic Regression | 99.23% (129/130) | 76.41% ± 4.46 pp | 22.82 pp |

**Random Forest reconciliation:** the refreshed baseline and focused lighting runs now both report **111/130 correct (85.38%)** on the same 130-row validation class. The historical 85.38% versus 79.23% discrepancy is **unexplained**: the new agreement resolves the current output conflict, but the available evidence does not isolate the cause of the old difference. The refreshed RF lighting runs correctly classified **24, 33 and 24** class-3 rows out of 130, giving **20.77% ± 3.26 pp** (population SD across onset placements) and a clean-to-shift decline of **64.62 percentage points**.

Each shifted value is the mean across onset-placement seeds 17, 31 and 47, with population SD (`ddof=0`); each placement contains 130 class-3 validation rows. The fitted models are held fixed (random state 42), so this spread describes onset-placement sensitivity, not retraining variability or a confidence interval. The refreshed run-level correct counts are LR **101/130, 105/130 and 100/130**; RF **24/130, 33/130 and 24/130**; augmented LR **98/130, 107/130 and 93/130**. Singh et al. (2018) reported 97.3% accuracy and 0.929 macro-F1 for their light-only feature set, compared with 93.4% and 0.793 for their best feature set without light. Their 98.4% accuracy / 0.953 macro-F1 result used an RBF SVM with 16 features and unshuffled 10-fold cross-validation; this evaluation does not enforce chronological train/test separation and is not a benchmark against our chronological results. The same paper warns that reliance on light can be vulnerable when lighting habits change.

![Class-3 recall under lighting interventions](results-lighting-sensitivity-v2/figures/class3_recall_by_lighting_intervention.png)

**Interpretation boundary:** This intervention was deliberately aligned to the validation class-3 interval using labels. It is an outcome-conditioned sensitivity diagnostic, not a prospective label-blind fault-detection test. It does not prove that lighting drift caused the later-block failure.

### 3. Label-blind monitoring has a sensitivity trade-off

The monitor uses rolling 60-observation windows with a 15-observation stride. For each sensor, it calculates a one-dimensional Wasserstein distance from a reference distribution and scales it by the reference standard deviation. The global score is the maximum across 15 channels; a sustained alert requires two consecutive threshold exceedances.

The all-sensor global monitor was conservative and did not detect the tested light-only changes. A secondary monitor restricted to three light channels detected some large upward shifts, but results varied by channel and direction. It did not reliably detect the tested downward light shifts.

This is a useful negative result: choosing a global maximum statistic and threshold can miss a meaningful change in a small sensor group. Simply lowering a threshold is not automatically a solution; false alarms and detection delays also matter.

See the [label-blind monitoring report](reports/label-blind-drift-report.md) and [protocol v1.1](docs/research/label-blind-drift-protocol-v1.1.md).

### 4. Unguarded adaptation missed selected injected changes

The adaptive-reference experiment compared a frozen reference, guarded updates and an unguarded negative-control policy. Its 1,702-row calibration prefix yields 111 windows: 110 regular 15-row-stride starts plus one end-aligned final window. That final start is 1,642 rather than 1,635, so it overlaps the preceding window by 53 of 60 observations (88.3%); the regular stride overlap is 45/60 (75%). The additional window is intentional in `_window_starts`, not a count error. At Q95:

| Policy | Selected synthetic shifts detected |
|---|---:|
| Fixed reference | 4/4 |
| Conservative guarded (α=0.01, gate=0.25) | 4/4 |
| Intermediate guarded (α=0.02, gate=0.50) | 4/4 |
| Permissive guarded (α=0.05, gate=0.75) | 3/4 |
| Unguarded adaptive (α=0.05) | 0/4 |

The conservative guarded policy matched the fixed monitor's detections and delays in this small test set; it did not outperform the fixed reference. The unguarded negative control missed all four shifts, consistent with a baseline that moves toward the changed stream.

![Q95 alert episodes by reference policy](results-adaptive-reference-v3/figures/q95_control_policy_alert_rates.png)

**Corrected adaptive-reference movement (v3):** the new run separates (1) per-window incremental movement, measured as normalized empirical Wasserstein distance between the immediately pre-update and post-update references, and (2) cumulative displacement from the initial reference. Incremental movement is exactly **0** whenever no feature was updated. I independently checked all **2,117** saved score rows: **860** had no feature updates and **0** of those rows had nonzero movement. Across the four Q95 synthetic scenarios, the maximum cumulative displacement was **0.000 SD** for the fixed reference, **0.134 SD** for guarded α=0.01/gate=0.25, **0.483 SD** for guarded α=0.02/gate=0.50, **1.100 SD** for guarded α=0.05/gate=0.75, and **3.410 SD** for unguarded α=0.05. These are results on the selected synthetic streams, not a universal policy ranking or field-safety guarantee. The invalid v2 movement values remain withdrawn; v2 alert/detection counts are unaffected. See the [v3 result directory](results-adaptive-reference-v3/), [movement figure](results-adaptive-reference-v3/figures/reference_movement_q95.png), and [v2 preservation notice](results-adaptive-reference-v2/RESULTS_NOTICE.md).

The adaptive updater consumes a non-overlapping chunk after each score window. If a feature fails its update gate for that chunk, those observations are discarded for adaptation; they are not queued and cannot be absorbed by a later passing update. `score()` and `score_adaptive()` validate timestamp order but form windows by row position and do not split at timestamp gaps. The supplied research scripts pass contiguous recording blocks separately; callers should do the same.

No sustained alert episodes occurred on the one block-5 control candidate or on natural block 6 at the tested thresholds. These are **zero observed episodes in two limited streams**, not an estimated false-positive rate: the control candidate is not verified fault-free, the natural stream's fault status is unknown, and overlapping windows are dependent.

### Alert-burden definitions

In this repository, alert burden is reported on scored windows, not as elapsed-time percentages. The **raw alert-window rate** is `raw alert windows / scored windows`; the **sustained alert-window rate** is `sustained alert windows / scored windows`; the **sustained alert episode count** is the number of contiguous runs of sustained-alert windows; and **episodes per 100 scored windows** is `100 × episode count / scored windows`. An elapsed-time percentage would require an explicit duration calculation from timestamps and is not implied by these window rates. None of these quantities is a verified false-positive rate without known healthy-stream ground truth; in particular, zero observed episodes means only zero episodes in the tested streams.

See the [adaptive-reference report](reports/adaptive-reference-report.md) and [protocol](docs/research/adaptive-reference-protocol.md).

## Reproducibility

The repository contains the scripts, tests, protocols, run manifests, result CSVs and figures used in the reports. The raw UCI CSV is not redistributed here; download it with the helper script and retain the dataset's CC BY 4.0 attribution.

### Environment

Python 3.10+ is supported. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python scripts\download_dataset.py
```

The downloader checks the downloaded CSV against the SHA-256 of the dataset used in this study and rejects a mismatch before writing the CSV or checksum sidecar. `--force` only permits replacing an existing destination; it does not bypass checksum verification. If the upstream UCI file has changed, review the new dataset before opting in with `--allow-dataset-version-change`. When both a changed version and an existing destination are involved, both flags are required:

```powershell
python scripts\download_dataset.py --allow-dataset-version-change
python scripts\download_dataset.py --force --allow-dataset-version-change
```

Accepting a changed dataset does not make the existing experiment results applicable to that version; rerun and review the analyses separately.

The read-only GitHub reproducibility audit reruns the checksum-pinned studies in the recorded environment and compares saved CSVs cell by cell. For the baseline comparison only, it permits an absolute tolerance of `3e-4` for five named probability-summary columns: `mean_probability_total_variation`, `class_3_mean_probability_total_variation`, `mean_probability_for_class`, `mean_probability_for_class_on_true_rows`, and `mean_max_probability`. All other CSV cells retain `1e-12` absolute tolerance; schemas, row counts, file sets, the baseline data audit and recorded environment are also checked. The workflow reports tolerated drift by column. This is bounded numerical reproducibility, not bit-for-bit identity.

### Re-run the principal studies

```powershell
# Dataset audit and baseline/fault stress tests
python -m sensor_trust audit --data data\raw\Occupancy_Estimation.csv
python -m sensor_trust run --data data\raw\Occupancy_Estimation.csv --output-dir results-baseline-v2

# Outcome-conditioned lighting sensitivity
python scripts\run_validation_lighting_sensitivity.py --data data\raw\Occupancy_Estimation.csv --output-dir results-lighting-sensitivity-v2

# Label-blind monitoring
python scripts\run_label_blind_drift.py --data data\raw\Occupancy_Estimation.csv --output-dir results-label-blind-drift-v1
python scripts\run_label_blind_drift_v11.py --data data\raw\Occupancy_Estimation.csv --output-dir results-label-blind-drift-v1.1

# Fixed vs adaptive reference study
python scripts\run_adaptive_reference_study.py --data data\raw\Occupancy_Estimation.csv --output-dir results-adaptive-reference-v3

# Interpretable, label-blind anomaly comparison
python run_interpretable_anomaly_study.py --data data\raw\Occupancy_Estimation.csv --output-dir results-interpretable-anomaly-v1 --replicates 10

# Finite-state transition diagnostic pilot (negative exploratory result)
python run_state_transition_study.py --data data\raw\Occupancy_Estimation.csv --output-dir results-state-transition-v2 --replicates 10
```

### Verification

The final checksum-pinned rerun workflow, [run #52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695), completed all three studies in one recorded Python 3.12.16 environment, regenerated the outputs, independently audited the CSVs, and then tested the exact generated-results commit `16f6830aed161c426a990c092feba5139e5d8f51` on Python **3.10, 3.11 and 3.12**. All three matrix jobs passed tests, Ruff, compilation and whitespace checks. The standalone quality workflow for the generated commit is subject to a GitHub Actions approval gate; the final-rerun workflow's three exact-commit verification jobs are green. PR #5 records the review and verification history for this work.

## Researcher's contribution and tooling

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected the dataset and saved outputs, assessed whether conclusions were supported by the evidence, and maintained the reproducibility documentation and test suite. AI-assisted coding and review tools were used during implementation; this repository does not claim that every line of code was manually authored by the researcher.

The work is an independently developed undergraduate research project. It is not a peer-reviewed paper, a novel-detector claim, or a field-validated building-monitoring product.

## Limitations and next steps

- **One room:** no cross-room or cross-building generalisation is established.
- **No natural missingness in the released CSV:** outage and missingness scenarios are simulated.
- **Unknown shift cause:** the later-block distribution change cannot be attributed to sensor damage from these data.
- **Limited interventions:** only selected channels, directions, magnitudes and onset patterns were tested.
- **No field false-alarm rate:** the available control/natural streams are short and not independently labelled healthy.
- **Previously inspected later block:** it must not be reused as a pristine benchmark for further tuning.
- **No physical fault ground truth:** synthetic changes are not verified hardware faults.
- **No sustained event detection:** the supplementary anomaly study evaluates pointwise alerts and episode overlap, not a persistent online detector or operational response latency.
- **Alert burden is not a false-positive rate:** the unmodified block-5 suffix is not verified healthy and block 6 has unknown fault status.
- **Limited unsupervised comparison:** robust z-score, Isolation Forest, PCA reconstruction and two pairwise-invariant variants are compared on one room, not a multi-dataset benchmark.
- **Unsuccessful finite-state pilot:** the reference-only K-means representation produced support counts of 61, 1 and 1; most selected synthetic shifts were not flagged at onset. This is retained as a negative exploratory result, not a validated monitor.

The finite-state pilot further shows that this dataset does not provide enough supported reference states for a credible three-state model under the tested median/IQR representation. The most valuable next work is not to tune this pilot harder on the same room, but to obtain independent rooms/buildings and verified healthy/fault-labelled periods, then test richer state representations and explicit drift tests with predeclared false-alarm and delay criteria.

## Project navigation

- [Research showcase](docs/research-showcase.md) — detailed walkthrough of the data, experiments, findings and limitations.
- [Supervisor-facing research brief](docs/application/supervisor-brief.md) — concise summary of the project and a possible internship direction.
- [Full technical research report](reports/technical-research-report.md)
- [Interpretable anomaly study report](reports/interpretable-anomaly-study-report.md)
- [Finite-state transition diagnostic pilot report](reports/state-transition-diagnostic-report.md)
- [Finite-state transition study protocol](docs/research/state-transition-study-protocol.md)
- [Finite-state transition outputs — v1 pilot](results-state-transition-v1/)
- [Finite-state transition outputs — v2 revised pilot](results-state-transition-v2/)
- [Interpretable anomaly protocol](docs/research/interpretable-anomaly-protocol.md)
- [RC Trust research alignment](docs/research/rc-trust-research-alignment.md)
- [Interpretable anomaly result files](results-interpretable-anomaly-v1/)
- [Refreshed baseline and fault experiment outputs](results-baseline-v2/)
- [Refreshed lighting sensitivity outputs](results-lighting-sensitivity-v2/)
- [Corrected adaptive-reference outputs and audit](results-adaptive-reference-v3/)
- [Final rerun audit JSON](results-adaptive-reference-v3/rerun_audit.json)
- [Historical baseline and fault experiment outputs](results-baseline/)
- [Later-block forensic analysis](results-block8-forensics/BLOCK8_FORENSIC_ANALYSIS.md)
- [Lighting sensitivity report](reports/lighting-drift-sensitivity-report.md)
- [Label-blind drift report](reports/label-blind-drift-report.md)
- [Adaptive-reference report](reports/adaptive-reference-report.md)
- [Final study protocol](docs/research/final-study-protocol.md)
- [Dataset card](docs/research/dataset-card.md)
- [Reproducibility guide](docs/reproducibility.md)
- [Research release closeout record](docs/research/release-closeout-record.md)
- [Research log](docs/research/research-log.md)
- [RC Trust research statement draft](docs/application/rc-trust-research-statement.md)
- [Short project abstract](docs/application/project-abstract.md)

## Data and software citation

The software is licensed under the MIT License. The underlying dataset is separately licensed under CC BY 4.0; the software licence does not replace its attribution requirements.

**Dataset:** Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5P605](https://doi.org/10.24432/C5P605).

**Associated paper:** Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops*. [https://doi.org/10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).

For software citation metadata, see [CITATION.cff](CITATION.cff).
