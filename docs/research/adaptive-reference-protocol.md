# Adaptive-reference monitoring protocol v2.0

## Research question

How does reference adaptation change the trade-off between alerting on sensor-distribution shifts and absorbing persistent changes into the baseline?

## Information boundary

The detector receives sensor-feature values and timestamps only. Occupancy labels, classifier predictions, and model probabilities are not passed to detector fitting or scoring. Post-hoc labels, if later joined for analysis, must remain separate from detector inputs and alert decisions.

## Chronological partitions

Recording blocks are derived from timestamps only: a new block begins when the inter-observation gap is strictly greater than 120 seconds. These are heuristic blocks, not confirmed physical recording sessions.

- Reference distribution: blocks 1–3.
- Threshold calibration: first 70% of block 5 (1,702 observations; 111 rolling windows).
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

Because calibration windows overlap, these calibration scores are dependent. The empirical quantiles are exploratory threshold settings, not formal false-alarm guarantees.

## Reference policies

The fixed policy never changes the reference.

Guarded policies score each window against the current reference, then update a feature only when its pre-update feature score is at or below a fraction of that feature's calibrated threshold. The reference is an EWMA blend of equally spaced empirical quantiles. The three policies compared at Q95 are:

- Conservative: adaptation rate α=0.01; update gate=0.25 × feature threshold.
- Intermediate: α=0.02; gate=0.50 × feature threshold.
- Permissive: α=0.05; gate=0.75 × feature threshold.

An unguarded α=0.05 policy updates all sufficiently observed features and is included as a negative control to demonstrate how persistent changes can be assimilated. It is not recommended as a default.

The first update may use the first complete monitoring window. Later updates consume only observations that arrived after the preceding window end. This prevents repeated incorporation of observations that appear in overlapping score windows. Scoring occurs before each update. The fitted reference and calibrated thresholds are not mutated; adaptation is local to each scored stream.

## Synthetic sensitivity scenarios

Four scenarios are applied to copies of the unmodified block-5 suffix. Onset positions are fixed at 20% for slow ramps and 40% for abrupt steps. Perturbation direction is selected from sensor-only medians so that the shift moves away from the reference median; no labels are used.

- S4_Light: 4 training-SD slow ramp over 360 rows.
- S4_Light: 3 training-SD abrupt step.
- S1_Temp: 4 training-SD slow ramp over 360 rows.
- S1_Temp: 4 training-SD abrupt step.

The realized maximum shift is recorded in training-standard-deviation units. Adaptive-policy sensitivity is compared at Q95. Q90 and Q99 are included for fixed-policy control sensitivity only.

## Outcomes

Report sustained alert episodes, pre-onset alert episodes, detection delay from the injected onset to the end of the first sustained-alert window, and maximum/final reference movement in training-SD units. Lower alert counts are not automatically better: a monitor can appear quiet because an adaptive reference has absorbed the shift.

## Limitations

- Only one room and one dataset are studied.
- Four synthetic scenarios do not span the full space of sensor faults or benign environmental changes.
- Synthetic shift directions are chosen using unlabelled sensor statistics from the control suffix; this is a controlled sensitivity benchmark, not a naturally occurring fault study.
- A zero alert count in one control stream does not establish a field false-alarm rate.
- Block 6 ground truth is unknown; its alert and reference-movement results are descriptive only.
- Adaptive reference motion is not proof that a sensor is healthy or faulty.
- The monitoring windows overlap, so window-level observations are not independent.
