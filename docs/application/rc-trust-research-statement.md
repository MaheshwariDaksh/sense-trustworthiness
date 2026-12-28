# Research Statement — RC Trust Internship 2027

**Applicant:** Daksh P. Maheshwari  
**Current study:** Undergraduate, BEng Computer Science and Design, Singapore University of Technology and Design  
**Primary research fit:** Data Science and Data Engineering, Prof. Emmanuel Müller  
**Secondary research fit:** Mathematical Statistics and Applications in Industry, Prof. Markus Pauly

## Research interest

I am interested in a practical problem at the intersection of trustworthy machine learning, time-series analysis and data engineering: **how can a monitoring system recognise persistent changes in a multivariate sensor stream, distinguish them from legitimate environmental variation, and avoid adapting until a potentially harmful change appears normal?** This problem is particularly relevant when labels are delayed or unavailable and the system must reason from the sensor stream itself.

My interest grew from part-time engineering work involving building-automation telemetry. Using Python and SQL in a BACnet edge-to-central workflow exposed me to the practical importance of reliable upstream measurements. A changed reading may represent a genuine change in a building, a sensor issue, or a problem in the acquisition and data pipeline. These possibilities should not be treated as interchangeable.

## Independent research

I developed an exploratory, reproducible study using the UCI Room Occupancy Estimation dataset, which contains 10,129 observations from a single room and 15 measured sensor channels covering temperature, light, sound, CO₂ and passive-infrared motion. I audited the data and used timestamp-gap-defined chronological blocks rather than a random row split. I compared Logistic Regression and Random Forest baselines, evaluated simulated cell missingness, burst outages and measurement ramps, investigated a later-block performance decline, implemented a label-blind rolling distribution monitor, and compared fixed, guarded-adaptive and unguarded-adaptive references.

The later exploratory block showed a severe decline in class-3 recall: 3.48% for Logistic Regression and 1.00% for Random Forest (3.98% for a missingness-augmented Logistic Regression model). Light and CO₂ distributions also shifted substantially. These observations establish a predictive performance gap and feature-distribution change, but they do not identify the physical cause. Environmental changes, calibration, acquisition differences and label timing remain possible explanations.

A refreshed validation sensitivity experiment applied a simultaneous downward perturbation to three light channels. Under the combined 2-training-standard-deviation condition, class-3 recall fell to 78.46% ± 1.66 pp for Logistic Regression, 20.77% ± 3.26 pp for Random Forest, and 76.41% ± 4.46 pp for missingness-augmented Logistic Regression. The refreshed baseline and lighting runs both report 85.38% clean RF recall (111/130); the earlier 85.38% versus 79.23% discrepancy is not reproduced, but its historical cause remains unexplained. The intervention was deliberately aligned to the validation class-3 interval using occupancy labels. It is an outcome-conditioned sensitivity diagnostic, not a prospective label-blind fault-detection test.

The label-blind monitor used rolling sensor-only distribution scores. The tested global 15-channel statistic was conservative and missed the tested light-only shifts; a targeted light-group monitor detected some large upward changes, but sensitivity varied by channel and direction and could involve long delays. In the refreshed adaptive-reference experiment, fixed and conservative guarded monitoring detected all four selected synthetic shifts, the permissive guarded setting detected three, and the unguarded negative control detected none. The corrected per-window incremental movement metric is exactly zero when no feature is updated; a separate cumulative displacement metric showed up to 3.41 training-standard-deviation units of displacement under the unguarded policy across the tested synthetic scenarios. These are single-dataset synthetic findings, not proof of a generally safe adaptive detector. The conservative guarded policy matched the fixed monitor in this small experiment; it did not outperform it.

To make the research direction more closely address interpretable unsupervised anomaly detection, I added a supplementary comparison of robust z-scores, Isolation Forest, PCA reconstruction and two pairwise affine-invariant monitors. The methods were fitted without occupancy labels on 955 chronological reference rows and calibrated on a later 1,702-row prefix. Across seven synthetic intervention types with ten seeded placements each, the global pairwise monitor reached median F1 0.874 on a selected light-step scenario, but it also flagged 28.2% of an unverified control candidate and 10.4% of a natural stream with unknown fault status. A three-regime variant reduced those observed alert burdens to 6.0% and 4.0%, but its light-step recall was 0.080 and it had a regime with no calibration observations. This trade-off is more informative than claiming a winning detector.

The supplementary evaluation keeps missingness alerts separate from native continuous scores and calls any alert overlap an *episode overlap*, not sustained detection. It offers traceable equations and residuals, but a readable association is not necessarily physically meaningful. The work is a lightweight independent baseline, not a reproduction of SYRAN, DEAN or state-transition-aware anomaly detection. It remains a single-room exploratory study with no physical fault labels or independent building validation.

## Research fit and proposed direction

The Data Science and Data Engineering group led by Prof. Emmanuel Müller is my primary preference because its work on unsupervised machine learning, time series, data streams and anomaly detection under concept drift closely connects to the questions raised by my study. I am particularly interested in the group's recent work on symbolic invariants (SYRAN), unsupervised surrogate anomaly detection (DEAN), benchmark sensitivity and state-transition-aware anomaly detection. My pairwise affine baseline is substantially simpler and is not a reproduction or extension of those systems; these publications motivate the questions and evaluation standards I want to learn from. I would also value the statistical perspective of Prof. Markus Pauly's group, especially uncertainty quantification and reliable inference.

During an internship, I would like to investigate a focused question such as: **how should label-blind multivariate monitoring be calibrated on temporally dependent streams so that it detects persistent changes, quantifies uncertainty and avoids unsafe reference adaptation?** Depending on the host group's priorities and available data, this could involve comparing fixed, grouped or multivariate thresholds with guarded adaptation on independent chronological streams. I would aim to report missed detections, false alarms, detection delays and reference movement together, rather than treating alert counts alone as evidence of reliability.

I can contribute Python experimentation, data auditing, baseline modelling, evaluation scripts, automated tests and careful documentation while developing stronger statistical and research methods under supervision. My preferred placement period is September–November 2027, with May 2027 as an alternative subject to academic scheduling and agreement with the host group.

## Research integrity and tooling

This study is limited to one room, short monitoring streams and selected synthetic interventions. The released dataset contains no natural missing sensor cells; missingness and outages were simulated. The later block has been inspected and is not an untouched test set. There is no physical sensor-fault ground truth, cross-building validation or field false-alarm estimate. I therefore do not present the work as a validated sensor-fault detector, a peer-reviewed publication or evidence of cross-building generalisation.

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected the dataset and saved outputs, assessed whether conclusions were supported by evidence, and maintained the reproducibility documentation and test suite. AI-assisted coding and review tools were used during implementation; I do not claim that every line of code was manually authored by me. I consider transparent tooling disclosure, reproducibility and willingness to revise an interpretation essential parts of trustworthy research.

**Research materials:** [Public repository](https://github.com/MaheshwariDaksh/sense-trustworthiness) · [Detailed showcase](../research-showcase.md) · [Supervisor brief](supervisor-brief.md) · [Technical report](../../reports/technical-research-report.md)

## References

- Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.
- Hossain, M. M., Katzke, T., Klüttermann, S., & Müller, E. (2026). *Unsupervised Symbolic Anomaly Detection (SYRAN)*. arXiv:2603.17575. https://arxiv.org/abs/2603.17575.
- Klüttermann, S., Katzke, T., & Müller, E. (2025). *Unsupervised Surrogate Anomaly Detection (DEAN)*. arXiv:2504.20733. https://arxiv.org/abs/2504.20733.
- Klüttermann, S., Gupta, S., & Müller, E. (2025). *Evaluating Anomaly Detection Algorithms: The Role of Hyperparameters and Standardized Benchmarks*. IEEE DSAA 2025. https://doi.org/10.1109/DSAA65442.2025.11247988.
- Li, B., Gupta, S., & Müller, E. (2024). *State-transition-aware anomaly detection under concept drifts*. Data & Knowledge Engineering, 154, 102365. https://doi.org/10.1016/j.datak.2024.102365.
