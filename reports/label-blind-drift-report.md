# Label-Blind Temporal Sensor-Distribution Monitoring

**Dataset:** UCI Room Occupancy Estimation, DOI 10.24432/C5P605  
**Dataset SHA-256:** `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`  
**Analysis date:** 21 December 2026

## Executive summary

A first label-blind monitor was implemented using rolling, per-sensor Wasserstein distances, normalized by reference standard deviations. It receives sensor readings and timestamps only; occupancy labels are not inputs to detector fitting or scoring.

The all-15-sensor global monitor did not raise an alert on the natural validation block or on any of the 36 initial simulated downward-light scenarios. Those first simulations were weak tests: most began after the light readings had already reached zero, so clipping at the physical lower bound prevented the requested perturbations from being realized.

A supplementary matched-control benchmark then calibrated the same detector on the first 70% of recording block 5 and tested the contiguous final 30% of that block, while retaining block 6 as a separate natural monitoring stream. The all-sensor global monitor still produced no alerts, even under the strongest simulated changes. A secondary monitor restricted to S1_Light, S2_Light and S3_Light did detect strong upward shifts: it alerted in all three onset placements for a 2-SD S1_Light shift and for the combined three-channel shift. It detected one of three onset placements for S2_Light alone and none for S3_Light alone. No light-group alert preceded the injected onset in these scenarios.

The result is mixed. The basic global monitor is conservative and insensitive to these light-only shifts at its calibrated threshold. A targeted light-group monitor is more sensitive to large upward shifts but does not detect the tested downward shifts. This is not evidence of robust real-world sensor-fault detection. It is a preliminary, single-dataset sensitivity benchmark that identifies a clear need for better channel-level calibration and additional independent datasets.

## 1. Detector definition and information boundary

The detector measures the one-dimensional Wasserstein distance between each sensor's current rolling-window distribution and its reference distribution. Each distance is divided by the reference standard deviation for that feature. The all-sensor global score is the maximum of the 15 normalized feature scores.

The detector uses 60-observation windows, advances 15 observations per step, calibrates the all-sensor threshold at the empirical 95th percentile of calibration-window global scores, and requires two consecutive exceedances for a sustained alert. A second, explicitly targeted score is the maximum over S1_Light, S2_Light and S3_Light, with its own 95th-percentile threshold calibrated from the same calibration windows.

The light-channel subset was selected based on the earlier exploratory, label-aware class-3 analysis. That is a design-time dependency that must be disclosed. At run time, both monitors receive only sensor feature frames and timestamps; they do not receive occupancy labels, model predictions or model probabilities. Occupancy labels are joined only after scores are frozen, in files marked `POSTHOC`.

## 2. Protocol v1 — natural block 6 and initial downward simulations

### Data roles

| Role | Recording blocks | Rows | Use |
|---|---:|---:|---|
| Reference | 1–3 | 955 | Estimate sensor distributions and scales |
| Calibration | 5 | 2,432 | Calibrate 95th-percentile global threshold |
| Natural monitoring | 6 | 1,915 | Label-blind natural-stream score |

Block 4 has only three rows and is too short for the 60-row windows. Blocks 7 and 8 were excluded; block 8 had already been inspected in earlier work.

The all-sensor global threshold was **3.7148**. The maximum natural block-6 score was **3.3340**. There were no raw global exceedances and no sustained global alerts across 125 monitoring windows.

The 36 initial synthetic scenarios applied downward ramps to each light channel independently and all three together, at 0.5, 1.0 and 2.0 training-standard-deviation magnitudes, with onset at 25%, 50% or 75% of block 6. None produced a global alert. This is not a meaningful negative sensitivity result at the requested magnitudes: by those onset positions, the three light channels were already at or near zero. The lower-bound clipping reduced maximum realized shift to approximately 0.106 training SD for S1_Light, 0.075 SD for S2_Light, and no more than 0.526 SD for S3_Light / the combined scenario, despite requests up to 2 SD. This experiment is retained as evidence of an intervention-design limitation.

## 3. Supplementary protocol v1.1 — matched control suffix

### Data roles

| Role | Rows | Use |
|---|---:|---|
| Reference blocks 1–3 | 955 | Reference distributions |
| First 70% of block 5 | 1,702 | Threshold calibration (111 rolling windows) |
| Final 30% of block 5 | 730 | Contiguous control suffix and synthetic benchmark (46 windows) |
| Natural block 6 | 1,915 | Separate natural monitoring stream (125 windows) |

The all-sensor threshold was **3.7250**. The secondary three-light-channel threshold was **2.6500**. The unmodified block-5 suffix had a maximum global score of 2.5594 and no alerts. The natural block-6 stream had a maximum global score of 3.3340 and no global or targeted light-group alerts; its maximum light-group score equalled the threshold but did not exceed it.

### Synthetic benchmark results

The supplementary study applied 72 scenarios to the block-5 suffix: upward and downward shifts; S1_Light, S2_Light, S3_Light individually and all three together; 0.5, 1.0 and 2.0 training-SD magnitudes; and onset at 25%, 50% and 75% of the suffix. Onsets were selected from row position only, without using occupancy labels. Each ramp lasted 120 rows; downward values were clipped at zero.

| Intervention, 2 SD | Upward light-group detections | Downward light-group detections |
|---|---:|---:|
| S1_Light | 3/3 onset placements | 0/3 |
| S2_Light | 1/3 | 0/3 |
| S3_Light | 0/3 | 0/3 |
| All three channels | 3/3 | 0/3 |

No pre-onset light-group sustained alerts occurred in any of the 72 scenarios. For the combined 2-SD upward shift, the light-group monitor's detection delays were 4,565, 9,620 and 5,330 seconds across the three onset placements (median **5,330 seconds**, about **89 minutes**). The global all-15-sensor detector produced **0/72 post-onset detections**, including for these 2-SD shifts, because its maximum-score threshold was higher than the observed global scores.

The downward scenarios were not all fully realized: clipping reduced the maximum realized three-channel shift to approximately 1.80–2.00 training SD at the tested onset positions. Despite this, the targeted light-group score did not exceed its calibrated threshold. The tested downward changes could move readings toward the reference distribution rather than away from it; in addition, zero-valued light readings cannot move further downward.

## 4. What the results support

1. A label-blind rolling distribution monitor can be implemented with an explicit information boundary and reproducible calibration.
2. The all-sensor max-score threshold is conservative on this dataset: it produced no alerts on the natural block-6 stream and missed every synthetic scenario in both protocol versions.
3. A targeted three-light-channel monitor is more sensitive to large upward S1_Light shifts in this control stream, but sensitivity is channel- and direction-dependent.
4. Downward light changes are difficult to detect when channels are already at the physical floor or when the changed distribution becomes closer to the chosen reference distribution.
5. The absence of an alarm is not evidence that no sensor or environment drift occurred. It only means the selected statistic did not exceed the selected threshold for two consecutive windows.

## 5. What the results do not establish

- The monitor does not distinguish sensor faults from legitimate occupancy, lighting, room or data-collection changes.
- These simulations do not establish natural fault prevalence, operational false-alarm rates, or deployment performance.
- The calibration sample is one chronological segment from one room. Overlapping windows are dependent; the empirical quantile is not a formal independent-window guarantee.
- The univariate monitor can miss cross-sensor dependence changes when marginal distributions remain similar.
- Block 6 is one natural monitoring segment, not an independent building-level test. Block 8 is excluded because it was previously inspected.
- The targeted light subset was motivated by prior supervised class-3 analysis, even though detector execution itself is label-blind.

## 6. Recommended next experiment

Do not lower the threshold merely to create more detections. Instead, compare several pre-specified calibration strategies on multiple disjoint chronological blocks or additional rooms: per-channel thresholds with family-wise correction, grouped sensor thresholds, and multivariate dependence monitoring. Record both missed detections and false alarms on clean control periods. A sensor-fault-labelled dataset or controlled physical calibration experiment is needed before describing alarms as sensor faults rather than sensor-distribution changes.

## Reproducibility

- Protocol v1: `docs/research/label-blind-drift-protocol.md`
- Supplementary protocol v1.1: `docs/research/label-blind-drift-protocol-v1.1.md`
- Detector: `src/sensor_trust/drift.py`
- Runners: `scripts/run_label_blind_drift.py` and `scripts/run_label_blind_drift_v11.py`
- Protocol v1 outputs: `results-label-blind-drift-v1/`
- Protocol v1.1 outputs: `results-label-blind-drift-v1.1/`
- Data SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`
- The raw UCI CSV is excluded from the project bundle; the user must retain the original downloaded dataset to rerun the scripts.
