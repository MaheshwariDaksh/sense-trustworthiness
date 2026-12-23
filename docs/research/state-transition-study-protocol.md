# Finite-State Transition Diagnostic for Sensor Streams

## Research question

How much additional context is provided by a small reference-only model of recurring sensor-window states and their observed transitions, compared with treating each window independently as an outlier?

This is a deliberately lightweight diagnostic motivated by research on state-transition-aware anomaly detection under concept drift. It is not an implementation or reproduction of STAD, SYRAN, DEAN, or another published detector.

## Research motivation and scope

Prof. Emmanuel Müller and co-authors' STAD paper describes streaming anomaly detection under concept drift using windowed time-series data, autoencoder latent representations, statistical drift tests, and a state-transition model that can reuse an existing state model or train a new one. The present project tests a much narrower idea: whether simple robust summaries of room-sensor windows and a finite-state transition graph can provide useful descriptive context without labels or online reference adaptation.

Relevant paper: Li, B., Gupta, S., & Müller, E. (2024). *State-transition-aware anomaly detection under concept drifts*. Data & Knowledge Engineering, 154, 102365. https://doi.org/10.1016/j.datak.2024.102365.

## Dataset and leakage policy

- Dataset: UCI Room Occupancy Estimation, DOI 10.24432/C5P605, CC BY 4.0.
- One room; 10,129 rows; 15 measured sensor features.
- `Date` and `Time` are used only to establish chronological blocks. Occupancy labels are not passed to the state model, transition counts, calibration, intervention placement, or scoring.
- Derived `S5_CO2_Slope` is excluded because its temporal alignment is not independently verified.
- Analytical blocks are separated when an adjacent timestamp gap is strictly greater than 120 seconds. This is a project heuristic, not a ground-truth deployment/session boundary.
- Blocks 1–3 are separate reference sequences. The last window of one block is never connected to the first window of another block.
- The first 70% of block 5 is a later calibration stream. The remaining 30% is an unmodified control candidate, not a verified healthy stream. Block 6 is a natural stream with unknown fault status. Blocks 4, 7 and 8 are excluded; block 8 was already examined in earlier work.

## Window and state representation

1. Split each chronological sequence into non-overlapping, complete windows of 15 observations; discard a trailing partial window.
2. Summarise each sensor channel in each window using its median and interquartile range (IQR). No occupancy target, wall-clock timestamp, or derived occupancy feature is used.
3. Robustly centre and scale each summary dimension using the combined reference windows only. The scale uses IQR/1.349, falling back to standard deviation and then 1 when necessary.
4. Fit K-means with at most three clusters (and no more than the number of distinct reference windows), with fixed random seed 42 and 20 initialisations. Cluster IDs are arbitrary statistical labels, not identified physical operating states.
5. Count adjacent state transitions within each reference block. Add-one smoothing is used only to report transition probabilities; raw observed counts determine whether an edge was seen in the reference data.

## Novelty calibration and triage policy

- Score a window by Euclidean distance from its assigned reference-state centroid in robustly scaled summary space.
- Calibrate the novelty threshold at the 99th percentile of distances in the separate block-5 calibration period. This is empirical calibration on one temporally dependent stream, not a formal false-alarm guarantee.
- A transition that occurred in a reference block is labelled `known_state_transition` when the destination window is not novel.
- A state-to-state edge absent from the reference sequences is labelled `unseen_state_transition_candidate` and surfaced for review. It is not an anomaly alert by itself: a previously unseen transition may be a legitimate new operating sequence.
- A consecutive out-of-support run of at least three windows is labelled `unmatched_persistent_state_candidate`. This is a candidate for investigation, not proof of a sensor fault or proof of a legitimate new state.
- A shorter out-of-support run is labelled `transient_excursion_candidate` only when the stream subsequently returns to the same state it occupied before that run. This classification is retrospective: it requires observing the return.
- Other short out-of-support runs are labelled `short_unmatched_state_candidate`.
- The model is frozen after calibration. It does not update state centroids, thresholds, or transition counts while scoring.

## Controlled interventions

Four controlled sensor interventions are applied to the block-5 control candidate. Onset positions are selected from windows whose neighbouring baseline windows share a supported state where possible. Ten deterministic placements are used for each scenario:

| Scenario | Channels | Magnitude | Duration |
|---|---|---:|---|
| Transient single-sensor excursion | `S2_Light` | +8 reference SD | 1 window |
| Persistent single-sensor shift | `S2_Light` | +8 reference SD | From onset to stream end |
| Transient light-group change | `S1_Light`–`S4_Light` | +4 reference SD per channel | 1 window |
| Persistent light-group shift | `S1_Light`–`S4_Light` | +4 reference SD per channel | From onset to stream end |

Intervention labels are retained only for audit and post-hoc summaries. They are not supplied to the monitor. These selected shifts are intentionally strong synthetic stress tests; results do not estimate natural fault prevalence or the sensitivity of a physical diagnostic.

## Outputs and interpretation

The run writes the dataset hash and full protocol manifest, reference transition counts, scaled state centres, window-level triage for the control candidate and block 6, and per-placement synthetic decision summaries. Report the decision at onset, novelty at onset, transition review at onset, and pre-/post-onset candidate alert rates. Do not collapse these outputs into a single detector-accuracy claim.

An episode's outcome can depend on whether a sensor perturbation maps into an already learned state, creates an unseen transition, or remains outside all reference-state support. These outcomes should be reported distinctly. The unseen-edge signal is contextual information, not a positive fault label.

## Limitations

- One room and one public dataset; no cross-room or cross-building validation.
- No physical sensor-fault labels or independent ground truth for natural streams.
- K-means clusters are not verified occupancy states or known engineering operating modes.
- A centroid-distance threshold does not constitute a statistical concept-drift test. The experiment does not implement STAD's autoencoder latent representations, KS/Anderson–Darling tests, density estimation, model reuse, or online adaptation.
- The finite-state graph is learned from only three reference sequences, and the 15-row window size remains a design choice that should be subjected to a separate window-length sensitivity analysis.
- Non-overlapping windowing loses within-window order and short-lived events may be diluted in median/IQR summaries.
- The novelty threshold is calibrated on a single chronological prefix with dependent observations; it is not a field false-alarm guarantee.
- The transient/persistent distinction is retrospective, not an online detection-latency claim.
- Synthetic perturbations are not observed hardware failures. No causal diagnosis, operational false-alarm rate, production readiness, or peer-reviewed contribution is claimed.

## Reproducibility

Run the study after installing the project and downloading the checksum-verified UCI dataset:

```bash
python run_state_transition_study.py \
  --data data/raw/Occupancy_Estimation.csv \
  --output-dir results-state-transition-v2 \
  --replicates 10
```

The run manifest records the exact data checksum, state and window settings, chronological partition counts, intervention definitions, random seed, software versions, and interpretation limits.