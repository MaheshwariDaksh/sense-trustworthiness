# Research Brief — RC Trust Internship

**Daksh P. Maheshwari** · Undergraduate, BEng Computer Science and Design · Singapore University of Technology and Design  
**Interests:** Trustworthy machine learning · Time series · Sensor-stream monitoring · Concept drift  
**Project:** [Trustworthy Occupancy Sensor Streams](https://github.com/MaheshwariDaksh/sense-trustworthiness)

## Research question

How can monitoring systems recognise persistent changes in multivariate sensor streams without confusing legitimate environmental variation with sensor degradation—or adapting until a potentially harmful change appears normal?

This interest grew from my part-time work with building-automation telemetry, using Python and SQL in a BACnet edge-to-central data workflow. A changed reading may reflect a real environmental change, a sensor issue, or a problem in the data path.

## Independent research and evidence

I developed an exploratory, reproducible study using the UCI Room Occupancy Estimation dataset: 10,129 observations from one room and 15 measured sensor channels. I audited the data, formed chronological blocks, compared Logistic Regression and Random Forest baselines, tested simulated missingness and perturbations, implemented a label-blind rolling distribution monitor, and compared fixed, guarded-adaptive and unguarded-adaptive references. A supplementary study now compares robust z-score, Isolation Forest, PCA reconstruction and global/three-regime pairwise-invariant monitors using a shared chronological reference/calibration protocol.

Selected results:

- **Temporal robustness:** In a previously inspected later block, class-3 recall was 3.48% for Logistic Regression and 1.00% for Random Forest. The associated light and CO₂ shifts are observed distribution changes; their physical cause is unknown.
- **Lighting sensitivity:** A refreshed validation-only, outcome-conditioned joint 2-SD downward shift across three light channels reduced class-3 recall to **78.46% ± 1.66 pp** (Logistic Regression), **20.77% ± 3.26 pp** (Random Forest) and **76.41% ± 4.46 pp** (missingness-augmented Logistic Regression). The two refreshed clean RF runs agree at 85.38% (111/130); the historical mismatch remains unexplained. This is a label-aligned sensitivity test, not prospective fault detection.
- **Label-blind monitoring:** The tested global 15-channel monitor missed the tested light-only shifts. A targeted light-group monitor detected some large upward shifts, but sensitivity varied by channel and direction, with long delays.
- **Adaptive references:** At Q95, fixed and conservative guarded monitoring detected all four selected synthetic shifts, the more permissive guarded policy detected three, and unguarded adaptation detected none. In the refreshed v3 data, incremental movement is exactly zero on every window with no accepted feature update (860 such rows checked); cumulative displacement reached 3.41 training-SD units under unguarded adaptation across the four synthetic scenarios. These results show a scenario-specific adaptation/alert trade-off, not a field-safety guarantee.
- **Interpretable anomaly comparison:** the global pairwise monitor reached median F1 0.874 on a selected synthetic light step, but flagged 28.2% of the unverified control candidate and 10.4% of the natural block-6 stream. The three-regime variant reduced those observed alert burdens to 6.0% and 4.0%, but had light-step recall 0.080 and one regime with no calibration observations. This is a sensitivity/alert-burden trade-off, not a validated detector result.

**State-transition pilot (negative result):** I also tested a small reference-only finite-state baseline motivated by the group’s work on state-aware anomaly detection. With 15-observation windows, the three requested K-means states had support counts of 61, 1 and 1; only 0–1 of 10 selected synthetic placements per scenario triggered a candidate alert at onset. A first 60-observation pilot was even more data-limited. I retain both runs and report the result as evidence that this single-room reference history does not support a meaningful multi-state model under the tested median/IQR representation—not as a successful detector.

## Limitations and proposed research

This is a single-room exploratory study with short monitoring streams and selected synthetic interventions. The released dataset contains no natural missing sensor cells; missingness and outages were simulated. The later block has been inspected and is not an untouched test set. There is no physical sensor-fault ground truth, cross-building validation or field false-alarm estimate. I do not present the work as a validated detector or peer-reviewed publication. Protocols, code, tests and saved outputs are documented in the repository.

My first preference is **Data Science and Data Engineering**, led by [Prof. Emmanuel Müller](https://rc-trust.ai/about/scientists/emmanuel-mueller), given its relevance to time series, data streams, concept drift and uncertainty. I would also value [Prof. Markus Pauly's group](https://rc-trust.ai/groups/mathematical-statistics-and-applications-in-industry) for its statistical perspective.

A focused internship question could be: *How can interpretable, label-blind anomaly evidence be combined with statistically grounded state-transition and drift modelling so that legitimate new regimes are distinguished from persistent anomalies, while alert burden and uncertainty remain measurable?* The pilot suggests that the next step needs richer state representations and independent room/building streams, verified healthy periods and known interventions. I would be interested in measuring missed detections, false alarms, detection delay, transition uncertainty and the stability of reference updates.

I can contribute Python experimentation, data auditing, baseline modelling, evaluation scripts, automated tests and careful documentation while strengthening my statistical methods under supervision.

## Contribution and tooling

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected outputs, assessed whether conclusions were supported, and maintained the documentation and tests. AI-assisted coding and review tools were used; I do not claim every line of code was manually authored by me.

**Further reading:** [Research showcase](../research-showcase.md) · [Main technical report](../../reports/technical-research-report.md) · [Interpretable anomaly report](../../reports/interpretable-anomaly-study-report.md) · [RC Trust research alignment](../research/rc-trust-research-alignment.md) · [Project abstract](project-abstract.md) · [Research statement draft](rc-trust-research-statement.md)
