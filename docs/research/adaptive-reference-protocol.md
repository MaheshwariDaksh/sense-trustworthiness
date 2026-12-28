# Adaptive-reference monitoring protocol v2.0

## Research question

How does reference adaptation change the trade-off between alerting on sensor-distribution shifts and absorbing persistent changes into the baseline?

## Information boundary

The detector receives sensor-feature values and timestamps only. Occupancy labels, classifier predictions, and model probabilities are not passed to detector fitting or scoring. Post-hoc labels, if later joined for analysis, must remain separate from detector inputs and alert decisions.

## Chronological partitions

Recording blocks are derived from timestamps only: a new block begins when the inter-observation gap is strictly greater than 120 seconds. These are heuristic blocks, not confirmed physical recording sessions.

- Reference distribution: blocks 1–3.
- Threshold calibration: first 70% of block 5 (1,702 observations; 111 rolling windows: 110 regular stride-aligned starts plus one end-aligned final start).
- Unmodified control candidate: final 30% of block 5 (730 observations; 46 rolling windows).
- Natural monitoring stream: block 6 (1,915 observations; 125 rolling windows).

The unmodified suffix is not verified fault-free. The natural block has unknown fault ground truth. Neither should be treated as a definitive false-positive denominator.

## Detector and alerting

- Window size: 60 observations.
- Window stride: 15 observations.
- Feature score: one-dimensional Wasserstein distance between the current window and the feature reference, divided by the feature standard deviation estimated from the reference period.
- Global score: maximum finite normalized feature score across all 15 sensor channels.
- Thresholds: empirical Q90, Q95 and Q99 quantiles of the 111 overlapping calibration-window global scores; use the higher empirical quantile.
- Sustained alert: two consecutive global threshold exceedances.

The standard 15-row stride gives 45/60 observations (75%) of overlap between adjacent windows. For the 1,702-row calibration prefix, `_window_starts()` appends an end-aligned last window: regular starts end at 1,635, then the final start is 1,642, only 7 rows later. The last two windows therefore overlap by 53/60 observations (88.3%). This is why the standard formula gives 110 regular windows but the implementation and manifest correctly report 111. Because calibration windows overlap, these calibration scores are dependent; the empirical quantiles are exploratory threshold settings, not formal false-alarm guarantees.

## Reference policies

The fixed policy never changes the reference.

Guarded policies score each window against the current reference, then update a feature only when its pre-update feature score is at or below a fraction of that feature's calibrated threshold. The reference is an EWMA blend of equally spaced empirical quantiles. The three policies compared at Q95 are:

- Conservative: adaptation rate α=0.01; update gate=0.25 × feature threshold.
- Intermediate: α=0.02; gate=0.50 × feature threshold.
- Permissive: α=0.05; gate=0.75 × feature threshold.

An unguarded α=0.05 policy updates all sufficiently observed features and is included as a negative control to demonstrate how persistent changes can be assimilated. It is not recommended as a default.

The first update may use the first complete monitoring window. Later updates consume only observations that arrived after the preceding window end. This prevents repeated incorporation of observations that appear in overlapping score windows. If a feature fails its gate for a newly arrived chunk, that chunk is discarded for that feature; it is not queued for a later passing window. The row-position cursor advances regardless of gate acceptance, and the score output records the exact chunk start/end positions. Scoring occurs before each update. The fitted reference and calibrated thresholds are not mutated; adaptation is local to each scored stream.

The configurable API also permits `step_size=1`: after the initial complete window, each subsequent window may update from one newly arrived observation if the finite-observation and feature-gate rules are satisfied. This is an explicit online-granularity option, not a claim that a one-observation reference update is statistically stable. The published adaptive-reference study uses `step_size=15` as recorded in its run manifest; the single-observation mode is separately covered by a regression test and should be treated as an API sensitivity mode, not as the study's evaluated default.

## Synthetic sensitivity scenarios

Four scenarios are applied to copies of the unmodified block-5 suffix. Onset positions are fixed at 20% for slow ramps and 40% for abrupt steps. Perturbation direction is selected from sensor-only medians so that the shift moves away from the reference median; no labels are used.

- S4_Light: 4 training-SD slow ramp over 360 rows.
- S4_Light: 3 training-SD abrupt step.
- S1_Temp: 4 training-SD slow ramp over 360 rows.
- S1_Temp: 4 training-SD abrupt step.

The realized maximum shift is recorded in training-standard-deviation units. Adaptive-policy sensitivity is compared at Q95. Q90 and Q99 are included for fixed-policy control sensitivity only.

## Outcomes

Report sustained alert episodes, pre-onset alert episodes, detection delay from injected onset to the end of the first sustained-alert window, per-window incremental reference movement and cumulative displacement from the initial reference. For feature \\(f\\), the per-window incremental movement is \\(W_1(R_{f,t^-}, R_{f,t^+}) / s_f\\), where \\(R_{f,t^-}\\) and \\(R_{f,t^+}\\) are that feature's reference immediately before and after the current window's accepted update, and \\(s_f\\) is the initial reference standard deviation. Its reported maximum across features must be exactly zero in any window where no feature was accepted for update. The separate cumulative displacement is \\(W_1(R_{f,0}, R_{f,t}) / s_f\\), from the initial reference to the current reference; it may remain nonzero in a window with no new update. Both Wasserstein distances are invariant to sample order. Keep these quantities in separate columns and label figures explicitly: `max_reference_movement_training_sd` for incremental movement and `max_reference_displacement_from_initial_training_sd` for cumulative displacement. Lower alert counts are not automatically better: a monitor can appear quiet because an adaptive reference has absorbed the shift. The v2 movement calculation and its values were withdrawn after an implementation defect; the corrected v3 study is saved under `results-adaptive-reference-v3/`.

## Timestamp gaps and call boundaries

The scoring methods form windows by row position and validate that supplied timestamps are ordered; they do not automatically split a call at a large timestamp gap. Each invocation must therefore contain one contiguous recording block. The research scripts pass the analytical blocks separately. Concatenating multiple blocks and scoring them in one call could create windows that cross recording gaps and is outside this protocol.

## Limitations

- Only one room and one dataset are studied.
- Four synthetic scenarios do not span the full space of sensor faults or benign environmental changes.
- Synthetic shift directions are chosen using unlabelled sensor statistics from the control suffix; this is a controlled sensitivity benchmark, not a naturally occurring fault study.
- A zero alert count in one control stream does not establish a field false-alarm rate.
- Block 6 ground truth is unknown; its alert and reference-movement results are descriptive only.
- Adaptive reference motion is not proof that a sensor is healthy or faulty.
- The monitoring windows overlap, so window-level observations are not independent.
