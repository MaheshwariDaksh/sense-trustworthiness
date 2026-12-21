# Research Brief — RC Trust Internship

**Daksh P. Maheshwari** · Undergraduate, BEng Computer Science and Design · Singapore University of Technology and Design  
**Research interests:** Trustworthy machine learning · Time series · Sensor-stream monitoring · Concept drift  
**Project:** [Trustworthy Occupancy Sensor Streams](https://github.com/MaheshwariDaksh/sense-trustworthiness)

## Research question

How can a monitoring system recognise persistent changes in multivariate sensor streams without confusing legitimate environmental variation with sensor degradation—or adapting until a potentially harmful change appears normal?

My interest grew from working part-time with building-automation telemetry, using Python and SQL in a BACnet edge-to-central data workflow. That experience made the reliability of upstream measurements concrete: a changed reading may reflect a real environmental change, a sensor issue, or a problem in the data path.

## Independent research

I developed an exploratory, reproducible study using the UCI Room Occupancy Estimation dataset: 10,129 observations from one room and 15 measured sensor channels covering temperature, light, sound, CO₂ and passive-infrared motion.

I audited the dataset, formed chronological blocks using timestamp gaps, compared Logistic Regression and Random Forest baselines, evaluated simulated missingness and sensor perturbations, investigated later-block performance, implemented a label-blind rolling distribution monitor, and compared fixed, guarded-adaptive and unguarded-adaptive references.

## Selected evidence

- **Temporal robustness:** In a previously inspected later block, class-3 recall was 3.48% for Logistic Regression and 1.00% for Random Forest. The associated light and CO₂ distribution shifts are real features of the dataset, but their physical cause is unknown.
- **Lighting sensitivity:** A validation-only, outcome-conditioned joint 2-SD downward shift across three light channels reduced class-3 recall to 78.5%, 24.4% and 76.4% for Logistic Regression, Random Forest and missingness-augmented Logistic Regression, respectively. This is a label-aligned sensitivity test, not prospective fault detection.
- **Label-blind monitoring:** The tested global 15-channel monitor missed the tested light-only shifts. A targeted light-group monitor detected some large upward shifts, but sensitivity varied by channel and direction and detection could be slow.
- **Adaptive references:** At Q95, fixed and conservative guarded monitoring detected all four selected synthetic shifts; the unguarded negative control detected none. The guarded policy matched, but did not outperform, the fixed monitor in this small experiment.

## Integrity and limitations

This is an exploratory, single-room study using short monitoring streams and selected synthetic interventions. The published dataset contains no natural missing sensor cells; missingness and outages were simulated. The later block has already been inspected and is not an untouched test set. There is no physical sensor-fault ground truth, no established cross-building generalisation and no field false-alarm estimate. I therefore do not present the work as a validated fault detector or peer-reviewed publication. The repository contains the protocols, code, tests, run manifests, saved results and detailed limitations.

## Potential internship direction

My first preference is **Data Science and Data Engineering**, led by [Prof. Emmanuel Müller](https://rc-trust.ai/about/scientists/emmanuel-mueller), given its relevance to time series, data streams, anomaly detection under concept drift and uncertainty. I would also value the statistical perspective of [Prof. Markus Pauly's group](https://rc-trust.ai/groups/mathematical-statistics-and-applications-in-industry).

A focused question for an internship could be: *How should label-blind multivariate monitoring be calibrated on temporally dependent streams so that it detects persistent changes, quantifies uncertainty and avoids unsafe reference adaptation?* A possible project would compare pre-specified fixed, grouped or multivariate thresholds and guarded updates on independent streams, reporting missed detections, false alarms, detection delays and reference movement.

I can contribute Python experimentation, data auditing, baseline modelling, evaluation scripts, automated tests and careful documentation while developing stronger statistical methods under supervision.

## Contribution and tooling disclosure

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected outputs, assessed whether conclusions were supported, and maintained the reproducibility documentation and tests. AI-assisted coding and review tools were used; I do not claim every line of code was manually authored by me.

**Further reading:** [Detailed research showcase](../research-showcase.md) · [Full technical report](../../reports/technical-research-report.md) · [Project abstract](project-abstract.md) · [Research statement draft](rc-trust-research-statement.md)
