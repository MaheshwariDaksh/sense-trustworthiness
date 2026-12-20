# Research Notes and Source Register

## Dataset and original study

**Singh, A., & Chaudhari, S. (2018).** *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5P605](https://doi.org/10.24432/C5P605). License: CC BY 4.0. Official source: https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation

**Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018).** Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes. *2018 IEEE Globecom Workshops (GC Wkshps)*, 1–6. DOI: [10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).

Key notes:
- Seven sensor nodes and one edge/receiving node in a wireless star configuration.
- Temperature, light, sound, CO2 and PIR sensors.
- Measurements transmitted about every 30 seconds; source methodology details differ by sensor type.
- Occupancy controlled between zero and three; ground truth manually recorded.
- Incomplete vectors were removed in the source preprocessing.
- The supplied CO2 slope is derived from a 25-observation window; temporal alignment is not fully specified for this project, so it is excluded.

## Temporal validation

**Roberts, D. R., et al. (2017).** Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. DOI: [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881).

Use as grounding for avoiding random row splits when observations are dependent. Blocking choices must match the intended generalisation target; no split guarantees independent observations.

## Concept drift

**Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014).** A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), Article 44. DOI: [10.1145/2523813](https://doi.org/10.1145/2523813).

Distinguish covariate/sensor measurement changes from changes in the relationship between sensor readings and occupancy. Injected bias is a measurement-corruption stress test, not proof that real concept drift occurred.

## Missing multivariate time series

**Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018).** Recurrent Neural Networks for Multivariate Time Series with Missing Values. *Scientific Reports, 8*, 6085. DOI: [10.1038/s41598-018-24271-9](https://doi.org/10.1038/s41598-018-24271-9).

Observation masks and elapsed time since last observation can matter. This study does not require that we use recurrent neural networks; simple imputation is an appropriate first baseline.

## Missingness simulation

**Schouten, R. M., Lugtig, P., & Vink, G. (2018).** Generating missing values for simulation purposes: a multivariate amputation procedure. *Journal of Statistical Computation and Simulation, 88*(15), 2909–2930. DOI: [10.1080/00949655.2018.1491577](https://doi.org/10.1080/00949655.2018.1491577).

Independent cell masking is only one missingness mechanism. It should not be conflated with temporal burst outages or inferred natural packet loss.

## Anomaly detection benchmarking

**Wenig, P., Schmidl, S., & Papenbrock, T. (2022).** TimeEval: A Benchmarking Toolkit for Time Series Anomaly Detection Algorithms. *Proceedings of the VLDB Endowment, 15*(12), 3678–3681. DOI: [10.14778/3554821.3554873](https://doi.org/10.14778/3554821.3554873).

**Wenig, P., Schmidl, S., & Papenbrock, T. (2024).** Anomaly Detectors for Multivariate Time Series: The Proof of the Pudding is in the Eating. *2024 IEEE 40th International Conference on Data Engineering Workshops*, 96–101. DOI: [10.1109/ICDEW61823.2024.00018](https://doi.org/10.1109/ICDEW61823.2024.00018).

These works reinforce that benchmark design and anomaly definitions affect conclusions. Our current study evaluates occupancy-model robustness under defined synthetic interventions; it does not claim validated fault detection.

## Limitations we must explicitly state

1. One room and one deployment; no independent building-level generalisation.
2. Controlled occupancy only from zero to three people.
3. Manual ground-truth logging may contain timing errors.
4. Released CSV contains no missing cells because incomplete vectors were removed before publication.
5. The paper's stated four-day collection and seven distinct CSV dates with recording gaps need to be described carefully; use actual timestamps, not the summary phrase alone.
6. Severe class imbalance means accuracy alone is inadequate.
7. Adjacent 30-second observations are not independent.
8. Simulated fault scenarios are assumed interventions, not observed natural fault behaviour.
