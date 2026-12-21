# Research Brief for a Prospective RC Trust Internship

**Applicant:** Daksh P. Maheshwari  
**Current study:** Undergraduate, BEng Computer Science and Design, Singapore University of Technology and Design  
**Research area:** Trustworthy machine learning · Time series · Sensor-stream monitoring · Concept drift  
**Project:** [Trustworthy Occupancy Sensor Streams](https://github.com/MaheshwariDaksh/sense-trustworthiness)

## Research interest

I am interested in how data-driven monitoring systems can recognise meaningful changes in multivariate sensor streams without confusing legitimate environmental variation with sensor degradation. In particular, I want to understand how monitoring thresholds should be calibrated on temporally dependent data, and how adaptive references can remain responsive without gradually learning persistent degradation as normal behaviour.

This question grew from practical exposure to building-automation telemetry. In a part-time engineering role, I have worked with Python and SQL in a BACnet edge-to-central data workflow. It made the reliability of upstream measurements tangible: a changed reading may reflect a real change in the building, a sensor issue, or a problem in the data path.

## Independent research project

I developed an exploratory, reproducible study using the UCI Room Occupancy Estimation dataset: 10,129 observations from one room and 15 measured sensor channels covering temperature, light, sound, CO₂ and passive-infrared motion.

The study uses timestamp-gap-defined chronological blocks rather than a random row split. I compared Logistic Regression and Random Forest baselines, evaluated simulated missingness, burst outages and measurement ramps, investigated a later-block performance decline, implemented a label-blind rolling distribution monitor, and compared fixed, guarded-adaptive and unguarded-adaptive references.

## Selected experimental evidence

| Investigation | Selected result | Interpretation |
|---|---|---|
| Later-block model robustness | Class-3 recall was 3.48% for Logistic Regression and 1.00% for Random Forest in a previously inspected later block. | Strong temporal generalisation difficulty for this class; not evidence of a particular physical fault. |
| Targeted lighting sensitivity | A validation-only, outcome-conditioned joint 2-SD downward shift across three light channels reduced class-3 recall to 78.5% (Logistic Regression), 24.4% (Random Forest) and 76.4% (missingness-augmented Logistic Regression). | Demonstrates model sensitivity under a deliberately label-aligned synthetic intervention; not prospective fault detection. |
| Label-blind monitoring | The tested global 15-channel monitor missed the tested light-only shifts. A targeted light-group monitor detected some large upward shifts, with channel-dependent misses and long delays. | A simple global statistic can be insensitive to changes concentrated in a subset of channels. |
| Adaptive-reference comparison | At Q95, fixed and conservative guarded monitoring detected all four selected synthetic shifts; the unguarded negative control detected none. | Consistent with a reference-contamination risk under unguarded adaptation. The guarded policy matched, but did not outperform, the fixed monitor in this test. |

## Research integrity and limitations

The project is exploratory and limited to one room, one dataset, short monitoring streams and selected synthetic interventions. The cause of the later-block distribution shift is unknown. The published dataset contains no natural missing sensor cells; missingness and outages were simulated. The later block was inspected during exploratory analysis and is not an untouched test set. The available control and natural streams do not establish a field false-alarm rate, and no physical sensor-fault ground truth is available.

I therefore do not present this work as a validated sensor-fault detector, a peer-reviewed publication, or evidence of cross-building generalisation. The full protocols, run manifests, saved outputs, test suite and limitations are documented in the repository.

## Potential internship direction

My first research preference is **Data Science and Data Engineering**, led by [Prof. Emmanuel Müller](https://rc-trust.ai/about/scientists/emmanuel-mueller), because of its connection to unsupervised learning, time series, data streams, anomaly detection under concept drift, explainability and uncertainty. I would also value the statistical perspective of [Prof. Markus Pauly's group](https://rc-trust.ai/groups), particularly reliable inference and uncertainty quantification.

A focused internship question could be:

> How can label-blind multivariate monitoring be calibrated on temporally dependent sensor streams so that it detects persistent distribution changes, quantifies uncertainty and avoids absorbing potentially harmful changes into an adaptive reference?

Subject to the host group's priorities and data access, a possible 90-day direction would be to:

1. Review relevant time-series, drift-detection and sequential-calibration methods, then agree on a narrow, testable question with the supervisor.
2. Compare pre-specified fixed, grouped or multivariate thresholds and guarded-adaptation strategies on independent chronological streams, recording missed detections, false alarms, detection delays and reference movement.
3. Validate findings on additional rooms or controlled interventions where possible, and deliver reproducible code, protocols and a concise research report.

I can contribute Python experimentation, data auditing, baseline modelling, evaluation scripts, automated tests and careful documentation, while developing stronger statistical methods under supervision.

## Researcher contribution and AI-tooling disclosure

I formulated the research questions, directed the chronological evaluation design and experimental iterations, inspected the dataset and saved outputs, assessed whether conclusions were supported by the evidence, and maintained the reproducibility documentation and test suite. AI-assisted coding and review tools were used during implementation; I do not claim that every line of code was manually authored by me.

**Repository:** https://github.com/MaheshwariDaksh/sense-trustworthiness  
**Detailed research showcase:** [docs/research-showcase.md](../research-showcase.md)  
**Full technical report:** [reports/technical-research-report.md](../../reports/technical-research-report.md)  
**Project abstract:** [project-abstract.md](project-abstract.md)  
**Research statement draft:** [rc-trust-research-statement.md](rc-trust-research-statement.md)
