# Pre-registered Protocol: Label-Blind Temporal Sensor-Distribution Monitoring

**Protocol version:** 1.0  
**Status:** Locked before inspecting validation detector scores  
**Dataset:** UCI Room Occupancy Estimation, DOI [10.24432/C5P605](https://doi.org/10.24432/C5P605)

## Research question

Can a monitor that receives sensor readings and timestamps only identify sustained changes in the multivariate sensor stream, and how sensitive is that monitor to pre-specified simulated downward shifts in the three light channels?

The detector reports **sensor-distribution change**, not a diagnosed sensor fault. Changes in occupancy, lighting, room conditions, collection setup, or sensor behaviour can all alter observed sensor distributions.

## Data partition and information boundary

Recording blocks are derived from sorted timestamps only, using a new-block threshold of more than 120 seconds. Occupancy labels are not used to derive these block IDs.

| Role | Blocks | Rows | Use |
|---|---:|---:|---|
| Reference | 1–3 | Derived from input | Estimate each sensor's reference distribution and scale |
| Too-short block | 4 | 3 | Excluded from detector calibration because it cannot supply a 60-row window |
| Threshold calibration | 5 | Derived from input | Set per-feature and global alert thresholds |
| Natural monitoring stream | 6 | Derived from input | Evaluate label-blind scores and sustained alerts |
| Excluded | 7–8 | Derived from input | Not used to fit or calibrate this detector; block 8 has already been inspected in prior work |

The detector API receives only feature frames and optional timestamps. No occupancy label, predicted class, model probability, or future outcome is passed into `fit` or `score`.

## Detector, fixed before validation scoring

1. For each sensor channel, retain finite readings from reference blocks 1–3 and calculate the reference standard deviation. If it is zero, use IQR / 1.349; if that is also zero, use 1.0 as a numerical fallback.
2. Form rolling windows of 60 observations with a 15-observation stride. On this dataset, 60 observations are approximately 31 minutes at the observed ~31-second cadence; the stride is approximately 7.75 minutes.
3. For every window and feature, calculate the one-dimensional Wasserstein distance between that window's finite readings and the reference distribution, divided by the reference feature scale.
4. The window's global score is the maximum feature score across the 15 channels. This max statistic accounts for searching across channels by calibrating one global threshold rather than applying an uncorrected per-channel threshold as the sole alarm rule.
5. Set the global threshold to the empirical 95th percentile (higher quantile convention) of global scores from rolling windows in block 5. Set separate per-channel diagnostic thresholds using the corresponding 95th percentiles in block 5.
6. A sustained global alert requires two consecutive monitoring windows above the global threshold. Channel thresholds identify which sensors contribute to a global shift; a channel exceedance alone does not create the global alert.
7. Windows are overlapping. Consequently, window scores and consecutive alerts are dependent; the empirical calibration quantile is a practical calibration rule, not a formal independent-window false-alarm guarantee.

## Pre-specified synthetic sensitivity scenarios

The natural block-6 stream is scored unchanged. Separate copies of block 6 receive simulated downward ramps on:

- S1_Light only;
- S2_Light only;
- S3_Light only;
- all three light channels together.

For each intervention, requested magnitudes are 0.5, 1.0, and 2.0 training-standard-deviation units. The standard deviation is calculated from blocks 1–5 sensor readings only. Ramp onset is fixed at 25%, 50%, or 75% of block 6's row count, independent of occupancy labels. Each ramp reaches its requested offset over 120 observations, then holds. Light readings are clipped at zero; requested and realized shifts and the number of clipped cells are recorded.

This creates 36 injected scenarios plus one clean block-6 stream. Scenario onset positions are design choices, not estimates of actual fault onset times.

## Outcomes

- Clean block-6 global score trace, threshold crossings, and sustained-alert windows.
- For synthetic scenarios: whether a sustained alert occurs after the known injection position, whether any sustained alert preceded injection, first alert time, and detection delay from injection onset to the end of the first post-onset alerting window.
- Which channels exceed their calibrated per-feature thresholds.
- Requested versus realized shift size and zero-clipping counts.
- A separate post-hoc table aligns clean detector windows with occupancy-label composition. This table is for interpretation only; it is never an input to the detector or threshold selection.

## Interpretation limits

- This is an empirical, one-room case study with one reference period, one calibration block, and one natural monitoring block.
- Block 5 is the calibration period; its score distribution may already include natural changes. Block 6 is one natural monitoring period, not a population-level deployment test.
- Distribution alarms are not causal diagnoses. Occupancy changes and other legitimate environmental changes may trigger alerts.
- The synthetic experiments test known shifts, not naturally occurring faults. They do not establish real-world fault prevalence or an operational alarm rate.
- The univariate maximum Wasserstein monitor can miss changes in cross-sensor dependence when each marginal distribution remains similar.
- The post-hoc occupancy alignment uses labels only after the detector output is fixed and must not be described as label-blind evidence.
- Block 8 is excluded because it has already been examined; no claim of an untouched final test is made.
