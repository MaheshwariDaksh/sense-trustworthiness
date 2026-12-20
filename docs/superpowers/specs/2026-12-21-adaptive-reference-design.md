# Adaptive Reference and False-Alarm Control — Design

## Intent
Compare a frozen label-blind sensor-distribution reference with guarded and unguarded adaptive reference updates, quantifying the trade-off between detecting persistent shifts and absorbing them into the baseline.

## Goals
- Keep occupancy labels and model predictions outside detector fitting, calibration, and scoring.
- Preserve the fixed monitor and all earlier protocol outputs.
- Compare identical starting references and calibrated thresholds.
- Use chronological calibration and separate unmodified/natural monitoring streams.
- Quantify alert episodes, pre-onset alerts, detection delay, reference movement and update counts.
- Prevent repeated consumption of overlapping observations during adaptation.

## Non-goals
- Do not claim that synthetic ramps are benign environmental changes or abrupt steps are real faults.
- Do not tune on occupancy labels or the previously explored January block.
- Do not modify supervised classifiers or earlier experiments.
- Do not claim formal deployment false-alarm guarantees from one short control stream.

## Approaches considered
1. **Frozen reference only:** conservative baseline that cannot track legitimate gradual changes.
2. **Unguarded EWMA reference:** updates all sufficiently observed features; retained only as a negative control because it may absorb persistent faults.
3. **Guarded per-feature EWMA reference (selected):** update a feature only when its pre-update score remains below a fraction of the calibrated feature threshold. Compare multiple gate/rate settings rather than treating one hand-picked setting as optimal.

## Selected design
- Use 60-observation windows, 15-observation stride and two consecutive global threshold crossings for a sustained alert.
- Fit reference distributions from blocks 1–3; calibrate thresholds on the first 70% of block 5 (1,702 rows; 111 windows); use the remaining block-5 suffix (730 rows; 46 windows) as an unmodified control candidate; and monitor natural block 6 (1,915 rows; 125 windows) separately.
- Compare fixed Q90/Q95/Q99 thresholds. Compare all adaptive policies and synthetic interventions at Q95 to limit redundant computation.
- Compare guarded policies α=.01/gate=.25, α=.02/gate=.50 and α=.05/gate=.75. Include unguarded α=.05 as a negative control.
- Update equal-grid empirical reference quantiles by EWMA after each score. The first update may use the first complete window; later updates consume only newly arrived observations, never replaying rows solely because windows overlap.
- Apply four fixed-position synthetic scenarios to the unmodified control suffix: S4_Light slow 4-SD ramp (360 rows), S4_Light abrupt 3-SD step, S1_Temp slow 4-SD ramp (360 rows), S1_Temp abrupt 4-SD step. Choose direction using sensor-only medians so the intervention moves away from the reference median; record realized shifts.
- Report observed sustained episodes, pre-onset episodes, detection delay and reference movement together. Lower alert counts alone are not a safety objective.

## Constraints and caveats
- Empirical quantiles from overlapping windows are dependent and are not formal false-alarm guarantees.
- The block-5 suffix is an unmodified control candidate, not verified fault-free.
- Block 6 has unknown fault ground truth; its alert/reference movement is descriptive.
- Synthetic scenarios are controlled sensitivities, not natural faults or a complete benchmark.
- Adaptive updates can absorb genuine faults; retain a fixed baseline/guardrail and auditable update history in future deployment work.
