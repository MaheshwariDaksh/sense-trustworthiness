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

A separate validation sensitivity experiment applied a simultaneous downward perturbation to three light channels. Under the combined 2-training-standard-deviation condition, class-3 recall fell to 78.5%, 24.4% and 76.4% for Logistic Regression, Random Forest and missingness-augmented Logistic Regression, respectively. This intervention was deliberately aligned to the validation class-3 interval using occupancy labels. It is an outcome-conditioned sensitivity diagnostic, not a prospective label-blind fault-detection test.

The label-blind monitor used rolling sensor-only distribution scores. The tested global 15-channel statistic was conservative and missed the tested light-only shifts; a targeted light-group monitor detected some large upward changes, but sensitivity varied by channel and direction and could involve long delays. In a separate adaptive-reference experiment, fixed and conservative guarded monitoring detected all four selected synthetic shifts, while the unguarded negative control detected none. The conservative guarded policy matched the fixed monitor in this small experiment; it did not outperform it. This illustrates a possible reference-contamination risk, not proof of a generally effective adaptive detector.

## Research fit and proposed direction

The Data Science and Data Engineering group led by Prof. Emmanuel Müller is my primary preference because its work on unsupervised machine learning, time series, data streams and anomaly detection under concept drift closely connects to the questions raised by my study. I am particularly interested in the group's work on state-transition-aware anomaly detection under concept drift, as well as its broader interest in explainable and trustworthy analysis of complex data streams. I would also value the statistical perspective of Prof. Markus Pauly's group, especially uncertainty quantification and reliable inference.

During an internship, I would like to investigate a focused question such as: **how should label-blind multivariate monitoring be calibrated on temporally dependent streams so that it detects persistent changes, quantifies uncertainty and avoids unsafe reference adaptation?** Depending on the host group's priorities and available data, this could involve comparing fixed, grouped or multivariate thresholds with guarded adaptation on independent chronological streams. I would aim to report missed detections, false alarms, detection delays and reference movement together, rather than treating alert counts alone as evidence of reliability.

I can contribute Python experimentation, data auditing, baseline modelling, evaluation scripts, automated tests and careful documentation while developing stronger statistical and research methods under supervision. My preferred placement period is September–November 2027, with May 2027 as an alternative subject to academic scheduling and agreement with the host group.

## Research integrity and tooling

This study is limited to one room, short monitoring streams and selected synthetic interventions. The released dataset contains no natural missing sensor cells; missingness and outages were simulated. The later block has been inspected and is not an untouched test set. There is no physical sensor-fault ground truth, cross-building validation or field false-alarm estimate. I therefore do not present the work as a validated sensor-fault detector, a peer-reviewed publication or evidence of cross-building generalisation.

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected the dataset and saved outputs, assessed whether conclusions were supported by evidence, and maintained the reproducibility documentation and test suite. AI-assisted coding and review tools were used during implementation; I do not claim that every line of code was manually authored by me. I consider transparent tooling disclosure, reproducibility and willingness to revise an interpretation essential parts of trustworthy research.

**Research materials:** [Public repository](https://github.com/MaheshwariDaksh/sense-trustworthiness) · [Detailed showcase](../research-showcase.md) · [Supervisor brief](supervisor-brief.md) · [Technical report](../../reports/technical-research-report.md)

## References

- Singh, A., & Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.
- Li, B., & Müller, E. (2024). *State-transition-aware anomaly detection under concept drifts*. Data & Knowledge Engineering, 154. (See the [RC Trust researcher profile](https://rc-trust.ai/about/scientists/emmanuel-mueller) for the group's selected publications.)
