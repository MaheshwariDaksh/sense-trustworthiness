# Supplementary Protocol v1.1: Label-Blind Drift Sensitivity on a Matched Control Stream

**Status:** Supplementary analysis added after Protocol v1 revealed that its 25%, 50%, and 75% downward-light injections were largely clipped at zero.  
**Important:** This is not a replacement for or a pre-registered part of Protocol v1. The v1 results are retained unchanged and reported alongside this supplementary analysis.

## Why this supplementary arm is needed

Protocol v1 calibrated on all of block 5 and monitored block 6. The natural block-6 stream had a maximum global score below threshold. More importantly, the downward light injections beginning at 25%, 50%, or 75% of block 6 often occurred after those channels had already reached zero. The lower physical bound clipped most of the requested perturbation. Such scenarios do not provide a valid sensitivity test at the requested magnitude.

## Fixed supplementary partition

- **Reference distributions:** blocks 1–3 (sensor features only).
- **Calibration:** first 70% of block 5, in timestamp order.
- **Matched control stream:** final 30% of block 5, immediately following the calibration prefix.
- **Natural monitoring stream:** all of block 6, scored independently with the same frozen monitor.
- Blocks 4, 7 and 8 are not used to fit or calibrate the monitor. Block 8 has already been inspected in prior work.

The 70/30 division is by row order within block 5. The detector receives only feature frames and timestamps. Occupancy labels are not used to split, fit, calibrate, choose scenario onset, or score the detector.

## Detector remains unchanged

Protocol v1.1 uses the same `LabelBlindDistributionMonitor` as v1:

- 60-observation rolling windows;
- 15-observation stride;
- per-sensor Wasserstein distance normalized by the reference sensor standard deviation;
- global score is the maximum over the 15 feature scores;
- global threshold is the 95th percentile of maximum scores in the calibration prefix;
- two consecutive exceedances are required for a sustained alert.

No threshold is tuned on block 6 or on synthetic scenarios.

## Supplementary synthetic scenarios

On copies of the matched control suffix, inject ramps on S1_Light, S2_Light, S3_Light individually and all three together. Test both directions (upward and downward), severities of 0.5, 1.0 and 2.0 standard deviations computed from blocks 1–5, and onset positions fixed at 25%, 50% and 75% of the control suffix. Each ramp reaches its requested offset over 120 observations and holds thereafter. Downward values are clipped at zero; upward values are not clipped.

This creates 72 supplementary scenarios plus an unmodified control suffix. Scenario timing is selected without occupancy labels. Requested and realized shifts, clipping, pre-onset alerts, post-onset sustained detections and detection delay are recorded.

## Outcomes and interpretation

- A post-onset alert is a sustained global alert whose window ends at or after the injected onset position.
- A pre-onset alert is a sustained alert whose window ends before injection begins. Such a scenario cannot be credited as a clean detection of the injected change.
- Detection delay is measured from injection onset to the end timestamp of the first post-onset sustained-alert window.
- The block-6 natural stream is reported separately; it has no known injection onset, so no detection latency or true-negative rate is assigned.
- Occupancy-label composition may be aligned to already-computed windows after scoring, for interpretation only. The resulting `POSTHOC` file is not detector input.

## Limitations

This is still a single-room observational dataset with one reference period and one calibration segment. The block-5 suffix is a matched chronological control but may contain natural sensor or occupancy changes; a pre-onset alert is evidence of that. The monitor detects marginal distribution change, not causal sensor failure. Overlapping windows are dependent, and an empirical quantile does not establish a formal deployment false-alarm probability. Simulated shifts do not establish natural fault rates or real-world deployment performance.
