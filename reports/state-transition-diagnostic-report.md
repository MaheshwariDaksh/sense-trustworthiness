# Pilot of a Reference-Only Finite-State Transition Diagnostic for Occupancy Sensor Streams

**Status:** exploratory negative-result pilot; not a validated anomaly detector and not a reproduction of STAD.

## Research motivation

Prof. Emmanuel Müller’s group investigates unsupervised anomaly detection in time series and data streams, including concept drift and changing operating states. Li, Gupta & Müller (2024), *State-transition-aware anomaly detection under concept drifts* ([DOI 10.1016/j.datak.2024.102365](https://doi.org/10.1016/j.datak.2024.102365)), motivates asking whether an observation should be interpreted in the context of a known state and observed transitions.

This project implements a deliberately small baseline to explore that question with the available occupancy-sensor data. It is not a reproduction of STAD: it does not use autoencoder latent representations, KS/Anderson–Darling drift tests, density estimation, state-model reuse, or online adaptation.

## Research question

Can a small, label-blind finite-state summary of multivariate sensor windows add useful context beyond independent window outlier scores, while distinguishing previously observed transitions from short or persistent excursions outside reference-state support?

## Dataset and leakage policy

- Dataset: UCI Room Occupancy Estimation, DOI [10.24432/C5P605](https://doi.org/10.24432/C5P605), CC BY 4.0.
- 10,129 observations from one room and 15 measured sensor channels.
- Analysed dataset SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- `Date` and `Time` define chronology only. The occupancy target is not used to fit summaries, cluster states, count transitions, calibrate thresholds, select interventions, or score streams.
- Derived `S5_CO2_Slope` is excluded because its temporal alignment cannot be independently verified.
- Analytical blocks begin when the adjacent observation gap is strictly greater than 120 seconds. This is a segmentation heuristic, not a known deployment-session boundary.
- Blocks 1–3 are separate reference sequences; transitions are not counted across gaps between blocks. The first 70% of block 5 is calibration; the remaining 30% is an unverified control candidate. Block 6 is a natural stream whose fault status is unknown. Blocks 4, 7 and 8 are excluded; block 8 was already inspected in earlier experiments.

## Method

Each stream is divided into non-overlapping, complete windows. For each of the 15 sensor channels, the window median and interquartile range (IQR) are calculated. Summary dimensions are robustly scaled using reference-only medians and IQR-derived scales. K-means is fitted on reference summaries with up to three clusters and a fixed seed. State IDs are arbitrary cluster labels, not identified occupancy states or physical operating modes.

Adjacent state transitions are counted only within each reference block. Add-one smoothing is used to display transition probabilities, but raw counts determine whether an edge was observed. A later window is scored by distance to its assigned state centroid. The novelty cutoff is the Q99 empirical distance quantile from the separate calibration prefix. Centroids, transition counts and threshold remain frozen during scoring.

The triage policy is conservative: a known edge is labelled as a known transition; an edge absent from the reference is surfaced for review but is not, by itself, an anomaly alert. A short out-of-support run is called a transient excursion only retrospectively, after the stream returns to its preceding state. An out-of-support run of at least three windows is labelled a persistent-state candidate. These are diagnostic categories, not physical fault labels.

## Pilot resolution and model support

The first pilot used 60-observation windows. It produced only 15 reference windows and cluster support counts of 13, 1 and 1. This was too little support to interpret the fitted clusters as recurring operating states. The window length was therefore reduced to 15 observations for a second exploratory run; this adjustment is recorded as a post-pilot design change, not a pre-registered confirmatory analysis.

The 15-observation run produced 63 reference windows from blocks 1–3 and 113 calibration windows. Although K-means returned three clusters, their reference support counts were **61, 1 and 1**. The transition-count matrix was:

| From state | To state 0 | To state 1 | To state 2 |
|---|---:|---:|---:|
| 0 | 56 | 1 | 1 |
| 1 | 1 | 0 | 0 |
| 2 | 1 | 0 | 0 |

Each singleton cluster has exactly one observed outgoing transition, back to state 0; neither singleton has an observed transition to itself or to the other singleton. The model therefore does not provide a credible three-state representation of recurring sensor behaviour. Reducing the window length increased the number of windows but did not solve the underlying problem: the reference chronology is dominated by one clustered pattern under this summary representation.

## Controlled synthetic interventions

Ten deterministic placements were evaluated for each of four deliberately large interventions on copies of the unmodified block-5 control candidate. Single-channel interventions shifted `S2_Light` by +8 reference standard deviations; light-group interventions shifted `S1_Light`–`S4_Light` by +4 reference standard deviations each. Transient changes lasted one 15-row window; persistent changes continued from onset to the end of the evaluated stream. Intervention masks were used only to record the experiments and were not supplied to the monitor.

| Scenario | Onset candidate alerts | Median post-onset candidate-window rate |
|---|---:|---:|
| Transient single-sensor excursion | 0/10 | 4.71% |
| Persistent single-sensor shift | 0/10 | 7.06% |
| Transient light-group change | 1/10 | 4.71% |
| Persistent light-group shift | 1/10 | 14.12% |

No scenario produced an unseen-transition review at onset in these placements. The low onset alert rate is not evidence of robust detection; most injected changes were not flagged when they began. Post-onset rates are descriptive and do not establish a sustained-detection probability or acceptable response delay.

## Natural-stream observations

| Stream | Scored windows | Candidate windows | Observed candidate share |
|---|---:|---:|---:|
| Block-5 control candidate | 48 | 2 | 4.17% |
| Block 6 natural stream | 127 | 1 | 0.79% |

These are observed candidate-alert shares only. The block-5 suffix is not independently verified healthy, and block 6 has unknown fault ground truth. They are not false-positive rates, true-positive rates, or operational alert-burden estimates.

## Interpretation

The result is a useful negative finding. With this one-room dataset and median/IQR window representation, the reference history collapses into one dominant cluster and two singleton clusters. The state graph is sparse, and the model misses most large synthetic shifts at onset. It should not be described as a successful state-transition detector, a fault diagnostic, or a validated distinction between legitimate regime changes and sensor faults.

The finding does not disprove state-transition-aware anomaly detection as a research direction. It shows that this particular data source and representation are insufficient to support a meaningful multi-state experiment. A stronger study would need independently captured rooms/buildings, more diverse reference periods, verified healthy periods and known fault interventions. It should also investigate more principled state representations and drift tests rather than treating K-means centroids as verified operating states.

## Limitations

- One public dataset and one room; no independent building or room replication.
- No physical sensor-fault labels and no confirmed healthy control interval.
- The 15-row window length was chosen after the first pilot exposed inadequate reference support; v2 results are exploratory and must not be treated as confirmatory.
- Cluster IDs are statistical groupings, not known occupancy states or engineering modes.
- A centroid distance is not a formal concept-drift test; no temporal-dependence model, autoencoder embedding or state reuse is implemented.
- Non-overlapping median/IQR windows discard within-window order and may dilute brief events.
- The Q99 calibration threshold is based on one short chronological stream and does not provide a formal false-alarm guarantee.
- The transient/persistent distinction is retrospective; no online latency or alerting pipeline is measured.
- Synthetic shifts are selected perturbations, not observed hardware failures.
- No causal diagnosis, cross-building generalisation, field false-alarm rate or production readiness is established.

## Reproduction

Install the project, obtain the checksum-verified UCI dataset, then run:

```bash
python run_state_transition_study.py \
  --data data/raw/Occupancy_Estimation.csv \
  --output-dir results-state-transition-v2 \
  --replicates 10
```

The first 60-row pilot is retained in `results-state-transition-v1/`; the revised 15-row pilot and its manifest are retained in `results-state-transition-v2/`. Both output sets record the dataset checksum and study configuration. The full-data run and generated results are linked from the repository’s project status and CI workflow.