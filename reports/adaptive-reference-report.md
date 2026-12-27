# Adaptive Reference Monitoring: Results and Interpretation

**Study date:** 21 December 2026  
**Dataset:** UCI Room Occupancy Estimation, DOI 10.24432/C5P605  
**Dataset SHA-256:** `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`

## Executive summary

This phase compared a frozen sensor-distribution reference with three guarded adaptive policies and an unguarded negative control. The detector used sensor values and timestamps only; occupancy labels and classifier outputs were not provided to it.

At Q95, the fixed monitor detected all four controlled synthetic shifts. The conservative guarded policy (α=0.01, gate=0.25) also detected all four, with the same alert delays as the fixed monitor and no pre-onset alerts. A more permissive guarded policy (α=0.05, gate=0.75) missed the abrupt S4-light step and delayed detection for other scenarios. The unguarded negative control missed all four shifts, consistent with the risk that it can absorb a sustained change into its reference.

No sustained alert episodes occurred on the unmodified block-5 suffix or natural block 6 at the tested thresholds/policies. This is not a measured deployment false-alarm rate: the suffix is not verified fault-free, block 6 has unknown fault status, and each is a single chronological stream. The reference-movement metric and its figure from the v2 saved run are withdrawn: the implementation could report nonzero movement when no update occurred. No replacement movement values are claimed until the corrected study is rerun.

## Related work and comparison boundary

Le et al. (e-Energy 2026) describe a smart-building anomaly-detection approach that uses a temporal convolutional variational autoencoder and clustering of gradient profiles to separate normal operation, normal drift and attacks, with selective online updating. Their evaluation uses manually labelled BMS telemetry from three datasets in a 16-storey facility: one office and two meeting rooms, with airflow/damper, room-temperature/setpoint, valve-feedback and chilled-water pump variables. Labels distinguish normal operation, normal drift and attacks using AHU/pump operating conditions and setpoints, unlike this single-room dataset with no HVAC operating and no verified physical fault labels. Table 2 reports similar contamination rates for selective and full updating (0.54% vs 0.55%, 2.81% vs 3.10%, and 0.29% vs 0.35%); selective-update F2 is marginally higher in L4 (0.950 vs 0.949), the same in L14-MR1 (0.788), and lower in L14-MR2 (0.701 vs 0.709). The clearer gain is over not updating. Accordingly, that paper should not be cited as evidence that update gating greatly outperforms unrestricted updating or makes contamination-free adaptation possible. [Le et al. (2026)](https://doi.org/10.1145/3744255.3811742).

## Data and protocol

The SHA-256 matches the previously audited UCI CSV. Recording blocks are timestamp-derived using a strict gap greater than 120 seconds; they are analytical blocks, not ground-truth session labels.

The monitor used blocks 1–3 as its reference, the first 70% of block 5 for threshold calibration (1,702 rows; 111 overlapping windows), the remaining 30% of block 5 as an unmodified control candidate (730 rows; 46 windows), and block 6 as a natural monitoring stream (1,915 rows; 125 windows). The 111 calibration windows comprise 110 regular stride-aligned starts (0 through 1,635, step 15) plus an end-aligned final start at 1,642. This final start is only 7 rows after the previous start, so the last two windows overlap by 53 of 60 observations (88.3%); ordinary adjacent windows overlap by 45/60 (75%). The end-aligned window is deliberately appended by `_window_starts()` so the final observations are included.

Each score window contains 60 observations and advances by 15. Per-feature one-dimensional Wasserstein distance is divided by the feature's reference-period standard deviation. The global statistic is the maximum across the 15 sensor channels. A sustained alert requires two consecutive global threshold exceedances. Thresholds were calibrated at Q90, Q95 and Q99; the global thresholds were 3.6843, 3.7250 and 3.9812 respectively.

Adaptive policies blend equal-grid empirical quantiles using an EWMA rate. Guarded policies update a feature only if its pre-update score is below a configured fraction of that feature's calibrated threshold. Later updates use only newly arrived observations, not rows repeated in overlapping windows. A feature/chunk rejected by the gate is discarded for adaptation, not held in a queue for a later passing window. The update chunk cursor advances regardless of whether the gate accepts a feature; the audit output now records each chunk's start and end row positions. See `docs/research/adaptive-reference-protocol.md` for the complete protocol.

## 1. Observed activity on unmodified streams

| Stream | Windows | Q90 episodes | Q95 episodes | Q99 episodes |
|---|---:|---:|---:|---:|
| Block-5 unmodified suffix | 46 | 0 | 0 | 0 |
| Natural block 6 | 125 | 0 | 0 | 0 |

At Q95, all five policies (fixed, three guarded settings, unguarded) also produced zero sustained episodes on both streams.

This should be described as **zero observed episodes in these two streams**, not as a zero false-positive probability. The calibration windows overlap and are dependent, the control suffix is not verified fault-free, and block 6's fault status is unknown.

## 2. Controlled synthetic shifts at Q95

Perturbation directions were selected using sensor-only reference and control medians so each intervention moved away from the reference median. The realized maximum shifts matched the requested magnitudes: 4 SD for both ramps, 3 SD for the abrupt S4-light step and 4 SD for the abrupt S1-temperature step.

| Scenario | Fixed | Guarded α=.01 / gate=.25 | Guarded α=.02 / gate=.50 | Guarded α=.05 / gate=.75 | Unguarded α=.05 |
|---|---:|---:|---:|---:|---:|
| Slow S4-light ramp | 1 episode; 303 rows | 1; 303 | 1; 303 | 1; 378 | 0; not detected |
| Abrupt S4-light step | 1; 82 | 1; 82 | 1; 82 | 0; not detected | 0; not detected |
| Slow S1-temperature ramp | 1; 378 | 1; 378 | 1; 378 | 1; 378 | 0; not detected |
| Abrupt S1-temperature step | 1; 67 | 1; 67 | 2; 67 | 1; 277 | 0; not detected |

The row delays are measured from the injected onset to the end of the first sustained-alert window. At the 31-second median data cadence, the fixed/conservative detections correspond approximately to:

- Slow S4-light ramp: 9,436 seconds (about 157 minutes).
- Abrupt S4-light step: 2,543 seconds (about 42 minutes).
- Slow S1-temperature ramp: 11,764 seconds (about 196 minutes).
- Abrupt S1-temperature step: 2,084 seconds (about 35 minutes).

No pre-onset sustained alerts occurred in these synthetic runs. These delays are specific to the chosen window, stride, threshold, persistence rule, onset and scenario. The ramp-delay measurement is not a general detector latency estimate.

The conservative guarded policy matched the fixed detector on all four shifts, while still permitting only gated updates. The intermediate policy also detected all four, but the abrupt S1-temperature shift produced two sustained alert episodes. The permissive policy missed the abrupt S4-light step and delayed the abrupt S1-temperature alert to 277 rows. The unguarded negative control missed all four shifts.

## 3. Adaptation and contamination risk

The v2 field `max_reference_movement_training_sd` was computed incorrectly. Before the first accepted update, the original reference is stored in sample order; the reporting calculation compared it element-by-element with sorted quantiles of that same empirical distribution. A permutation is not a distribution change, so the calculation could report nonzero movement even when no feature was updated. The reported 1.79 / 2.25 / 3.00 SD figures, the claim that the conservative policy moved less, and all v2 movement columns/plots are therefore **withdrawn**.

The corrected implementation measures the one-dimensional empirical Wasserstein distance between the initial reference samples and the current adaptive reference representation, divided by the original feature scale. This quantity is invariant to sample ordering and is zero when the reference distribution is unchanged.

This reporting defect does not feed the detector's per-window scores, thresholds, alert decisions, or update gates. The saved v2 alert and detection counts are therefore unaffected by this specific defect. The rejected-chunk update logic also advances its row cursor regardless of gate acceptance; a strengthened regression test now checks the movement implied by only the later accepted chunk rather than relying only on chunk counters.

The existing v2 outputs are retained for audit history, but their movement metrics must not be interpreted. The corrected study must be rerun into a new versioned output directory before any new movement values or policy ranking are reported. See `results-adaptive-reference-v2/RESULTS_NOTICE.md`.

## 4. Figures and machine-readable outputs

- `results-adaptive-reference-v2/figures/fixed_threshold_control_alert_rates.png`
- `results-adaptive-reference-v2/figures/q95_control_policy_alert_rates.png`
- `results-adaptive-reference-v2/figures/synthetic_alert_episodes_q95.png`
- The v2 reference-movement figure is withdrawn; see `results-adaptive-reference-v2/RESULTS_NOTICE.md`.

CSV files: `window_scores.csv`, `scenario_summary.csv`, `thresholds.csv`, and `control_alert_rates.csv`. `run_manifest.json` records the dataset hash, partition counts, detector information boundary, policies and injected scenarios.

## 5. Conclusions

1. A fixed reference and a conservative guarded reference both detected the four selected synthetic shifts at Q95.
2. More permissive and unguarded adaptation can reduce alerting by allowing the reference to follow a changed stream; fewer alerts are not necessarily safer.
3. The current clean/control evidence is too small and too dependent to claim a field false-alarm rate.
4. The v2 reference-movement metric is invalid and withdrawn. The absence of alerts on block 6 remains an observation on a natural stream with unknown fault ground truth; no conclusion about the amount or relative ranking of reference movement is currently supported.

## Limitations and next research steps

- Only one room and one UCI dataset are available; cross-building generalization is untested.
- The four synthetic scenarios are deliberately limited and do not cover all sensors, drift directions, amplitudes or onset patterns.
- Synthetic directions are based on unlabeled sensor medians from the control suffix. The scenarios are not verified physical faults or benign environmental changes.
- The block-5 suffix is one unmodified control candidate, not a known healthy period. Block 6 ground truth is unknown.
- Overlapping windows create dependence; empirical quantiles do not provide formal statistical control of false-alarm rates.
- Adaptive reference movement should be logged and constrained in deployment; the system should retain a frozen reference, record updates, and provide rollback or shadow comparison.

The adaptive scoring API validates timestamp ordering but creates windows by row position; it does not break windows at large timestamp gaps. The existing research runner scores the recorded blocks separately, so no published result combines recording blocks in one call. Callers should pass one contiguous recording block per invocation.

Further work should test multiple independent clean streams, multiple known injected fault directions and magnitudes, and a controlled environmental-change benchmark. A stronger alarm design could compare a fixed guardrail alongside an adaptive reference, and pause adaptation after a global alert until an operator or independent check approves rebaselining.
