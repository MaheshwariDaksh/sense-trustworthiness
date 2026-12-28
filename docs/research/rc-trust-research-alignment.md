# Research alignment: interpretable and trustworthy anomaly detection

**Purpose.** This note maps the public research agenda of the two RC Trust groups most relevant to this project to concrete, verifiable design choices. It is an independent fit analysis, not evidence that either professor requested, endorsed, or supervised this project.

## What the groups publicly work on

### Emmanuel Müller — Data Science and Data Engineering

The Chair of Data Science and Data Engineering describes work in data mining and machine learning for high-dimensional data, complex graphs, time series and data streams. Its publicly stated topics include explainable and trustworthy anomaly detection, verifiable predictive analytics, unsupervised learning and the extraction of interpretable structure from complex data.

Relevant publications give this project a more precise direction than generic “concept drift detection”:

- **SYRAN (2026), _Unsupervised Symbolic Anomaly Detection_.** The work studies interpretable symbolic relationships and uses deviations from learned relationships as anomaly evidence. This project does not reproduce SYRAN or reuse its source code; it tests a deliberately simpler pairwise affine-invariant baseline.
- **DEAN (2025), _Unsupervised Surrogate Anomaly Detection_.** The work makes evaluation quality, robustness and method design important research questions. This project responds by comparing against established unsupervised baselines under a shared data split and by reporting threshold sensitivity rather than only a best-looking result.
- **Verifiable knowledge discovery.** A useful anomaly score should be inspectable by a person: which relation was violated, what the learned relation expected, what was observed, and how large the residual became.
- **Benchmark quality and hyperparameter sensitivity.** Klüttermann, Gupta and Müller (DSAA 2025) show why anomaly-detection comparisons can be materially affected by hyperparameter choices and advocate standardized benchmark design. This project responds with matched data partitions and a small Q90/Q95/Q99 threshold sensitivity analysis, but it does not attempt the paper's broad multi-dataset or extensive hyperparameter search.
- **State-aware stream analysis.** The Chair's STAD work motivates examining whether observations should be interpreted in the context of known states and transitions. This repository now includes a small reference-only finite-state pilot using window median/IQR summaries, K-means and within-block transition counts. On the real one-room data, the v2 reference produced support counts of 61, 1 and 1; most synthetic shifts were not flagged at onset. This is reported as a negative exploratory result, not as a successful detector or a reproduction of STAD.

Official sources:
- [Chair of Data Science and Data Engineering](https://ls9-www.cs.tu-dortmund.de/)
- [RC Trust profile: Emmanuel Müller](https://rc-trust.ai/about/scientists/emmanuel-mueller)
- [SYRAN preprint](https://arxiv.org/abs/2603.17575)
- [DEAN preprint](https://arxiv.org/abs/2504.20733)
- [Benchmarking anomaly detectors and hyperparameter sensitivity (DSAA 2025)](https://doi.org/10.1109/DSAA65442.2025.11247988)
- Li, Gupta & Müller (2024), [State-transition-aware anomaly detection under concept drifts](https://doi.org/10.1016/j.datak.2024.102365)


### Related literature relevant to the technical problem

These publications are included as methodological context; they should not be read as work by, or endorsement from, the RC Trust chairs.

- **Fariha et al. (SIGMOD 2021), _Conformance Constraint Discovery: Measuring Trust in Data-Driven Systems_.** Conformance constraints bound arithmetic projections of numerical attributes and quantify tuple-level non-conformance, including in trusted machine learning and data-drift settings. The robust pairwise affine residuals in this repository are a restricted two-variable relative to this broader constraint-discovery idea. They are not a new formulation of conformance constraints, and the project does not claim novelty for the general idea of checking arithmetic relationships. [DOI 10.1145/3448016.3452795](https://doi.org/10.1145/3448016.3452795).
- **Le et al. (e-Energy 2026), _Drift-Aware Online Anomaly Detection in Smart Buildings via Temporal Variational Autoencoder Gradient Profile_.** This work combines a temporal convolutional VAE with clustering over gradient profiles to distinguish normal operation, normal drift and attacks, with selective online updates. Its evaluation uses manually labelled BMS telemetry from three datasets in a 16-storey facility: one office and two meeting rooms, with airflow/damper, room-temperature/setpoint, valve-feedback and chilled-water pump variables. Labels distinguish normal operation, normal drift and attacks using AHU/pump operating conditions and setpoints, a very different setting from this single-room, no-HVAC occupancy dataset. Table 2 reports similar contamination rates for selective and full updating (0.54% vs 0.55%, 2.81% vs 3.10%, and 0.29% vs 0.35%); selective-update F2 is marginally higher in L4 (0.950 vs 0.949), the same in L14-MR1 (0.788), and lower in L14-MR2 (0.701 vs 0.709). The clearer improvement is over not updating, not a consistent advantage over unrestricted updating. [DOI 10.1145/3744255.3811742](https://doi.org/10.1145/3744255.3811742).
- **Singh et al. (2018), _Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes_.** The associated UCI occupancy paper reports strong results in its own cross-validation evaluation and a large contribution from light features. Its experimental protocol and feature configurations differ from the chronological evaluation here; it is historical motivation, not a numerical benchmark for this repository. [DOI 10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).


### Markus Pauly — Mathematical Statistics and Applications in Industry

The Chair of Mathematical Statistics and Applications in Industry lists resampling, semi- and non-parametric methods, statistical learning, multivariate and repeated-measures analysis, and time-series analysis among its research interests.

The statistical connection here is methodological: chronological separation of reference, calibration and evaluation periods; repeated intervention placements; matched method comparisons; threshold sensitivity; and distribution summaries across repetitions. The repeated synthetic placements are not independent buildings or independent field samples, so their interquartile ranges are descriptive robustness summaries, not population confidence intervals.

Official sources:
- [Chair profile and research interests: Markus Pauly](https://msind.statistik.tu-dortmund.de/en/chair/team/markus-pauly/)
- [Chair of Mathematical Statistics and Applications in Industry](https://msind.statistik.tu-dortmund.de/)

## How this project turns those themes into evidence

| Research theme | Project decision | Evidence produced |
|---|---|---|
| Explainable anomaly detection | Learn a bounded library of robust pairwise affine sensor relationships | learned_invariant_library.csv; equation, observed value, expected value and standardized residual in incident_explanation_example.csv |
| Label-blind discovery | No occupancy labels are passed to any detector, regime model or threshold-fitting routine | Detector APIs accept sensor feature frames only; label policy recorded in the run manifest |
| Multivariate streams | Compare global pairwise invariants with unsupervised three-regime invariant libraries | Per-regime libraries, cluster assignments and calibration diagnostics |
| Verifiable benchmarking | Compare invariant methods with robust z-score, Isolation Forest and PCA reconstruction error | Matched reference/calibration protocol and per-episode metrics |
| Statistical robustness | Repeat seeded placements and report medians and interquartile ranges | Ten placements per scenario; q25/median/q75 summaries |
| Hyperparameter sensitivity | Evaluate Q90, Q95 and Q99 thresholds for every method on matched light-step episodes | threshold_sensitivity.csv and threshold_sensitivity_summary.csv |
| Time-series integrity | Hold out later chronological streams and avoid reusing the previously inspected block 8 | Explicit reference/calibration/control/natural-block manifests |
| State-aware stream analysis | Test a reference-only finite-state graph with conservative treatment of unseen transitions | `results-state-transition-v1/` and `results-state-transition-v2/`; v2 state support 61/1/1 and weak onset sensitivity, documented as a negative result |

## Deliberate scientific boundaries

1. The learned affine relationships are **predictive regularities in this dataset**, not causal or physical laws. A relation can break because of occupancy, environment, device behaviour, calibration, acquisition or other legitimate changes.
2. The three “regimes” are unsupervised clusters of the reference features. They are not known occupancy states, and they must not be described as recovered physical operating modes.
3. Synthetic faults supply known intervention masks for controlled sensitivity analysis. They are not physical fault labels and do not estimate natural fault prevalence.
4. The block-5 suffix is an unmodified control candidate, not a verified healthy period. Block 6 has unknown fault status. Their alert rates are descriptive, not false-positive rates.
5. The dataset is one room and one released CSV. The later block 8 was already examined in previous exploratory work and is excluded from this new study. No cross-building generalisation is established.
6. Empirical quantiles on temporally dependent observations do not constitute formal false-alarm guarantees.
7. This project is an independently implemented baseline and evaluation exercise. It is not a reproduction of SYRAN, DEAN, the conformance-constraint method or the smart-building VAE method; it makes no state-of-the-art or novelty claim.

## Appropriate research question

**Can a small, human-readable library of cross-sensor relationships provide useful label-blind anomaly evidence in a chronological building-sensor stream, and how does its sensitivity, alert burden and explanation quality compare with standard unsupervised baselines under controlled perturbations?**

This is a question the available data can investigate. It is narrower—and more defensible—than claiming to solve physical sensor-fault diagnosis.
