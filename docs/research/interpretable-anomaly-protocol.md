# Interpretable anomaly study protocol

## Research question

Can human-readable pairwise relationships between building sensor channels provide useful label-blind anomaly evidence, and how do their detection scores compare with standard unsupervised baselines under chronological evaluation and controlled sensor interventions?

## Dataset and feature policy

Use the UCI Room Occupancy Estimation CSV (DOI 10.24432/C5P605; dataset licence CC BY 4.0). The downloader enforces the SHA-256 of the analysed version by default. Use the 15 measured sensor columns only. Date and Time establish order and elapsed-time reporting; they are not detector inputs. The occupancy target is excluded from every detector, regime fit and threshold calibration.

The dataset has 10,129 observations from one room. At a strict gap greater than 120 seconds, the analysis identifies chronological blocks. Blocks 1–3 are the new study’s reference; the first 70% of block 5 is the calibration stream; the remaining 30% of block 5 is an unmodified control candidate; block 6 is a natural stream whose fault status is unknown. Blocks 4, 7 and 8 are excluded from the new detector study. Block 8 has already been inspected in the earlier project and is not reused as a fresh test set.

The control suffix is not verified healthy. It must not be used as a field false-alarm denominator.

## Methods

All methods receive identical reference, calibration and evaluation streams:

1. **Robust z-score:** maximum absolute feature deviation from reference medians, scaled by robust reference dispersion.
2. **Isolation Forest:** fitted on the reference stream; its score threshold is calibrated on the separate calibration stream.
3. **PCA reconstruction error:** reference-only standardization and PCA; reconstruction error threshold calibrated on the separate calibration stream.
4. **Pairwise invariant, global:** select correlated sensor pairs on the reference stream, fit robust affine relationships using Huber regression, and score a row by the maximum standardized residual.
5. **Pairwise invariant, three regimes:** cluster standardized reference observations with K-means; learn a separate relationship library for each regime where sample size permits, with an explicit global-library fallback. Regimes are descriptive clusters, not labelled operating states.

For an invariant y ≈ a x + b, the residual is r = y - (a x + b). The score is the absolute residual after robust centring, divided by a robust residual scale. The score is the maximum across available learned relationships. A separate missingness flag is retained; missing sensor cells are not silently treated as normal.

The pairwise approach is an independent lightweight baseline, not a SYRAN or DEAN reproduction. Equations are statistical dependencies, not causal or physical laws.

### Shared missingness policy

For matched scoring, all five methods receive the same detector-agnostic rule: a row with any missing sensor cell is flagged. The shared rule is applied after each method's score calculation and reflected in the common score field. Consequently, the burst-dropout scenario primarily evaluates this common missingness policy; it must not be presented as evidence that the pairwise invariant method outperforms the other anomaly scorers on missingness.

## Calibration and threshold sensitivity

The primary threshold is the Q99 empirical quantile of scores from the held-out calibration chronology. Threshold sensitivity is reported at Q90, Q95 and Q99 for all five methods, using matched light-step interventions and identical intervention seeds/onset placements. The threshold sensitivity analysis is not used to select and re-report a best-performing model.

Empirical quantiles from a temporally ordered stream are not formal false-alarm guarantees, especially where observations are dependent.

## Synthetic interventions

Seven intervention families are applied to copies of the block-5 suffix:

- S2-light positive step.
- S1-light positive ramp.
- S2-temperature positive step.
- S5-CO2 positive ramp.
- S5-CO2 burst dropout.
- S3-light stuck-value episode.
- Sparse S1-sound impulse spikes.

Each scenario uses ten deterministic seeds and onset placements distributed over the control suffix. The intervention code produces the synthetic truth mask. That mask is retained only for post-hoc metrics; it is not supplied to the detector or used to fit relationships, regimes or thresholds.

The positive interval means the rows directly modified by the synthetic intervention. For sparse impulse spikes, only the affected spike rows are positive; rows between onset and the first spike remain negative.

## Metrics and uncertainty summaries

For each method, scenario and replicate report ROC-AUC, average precision, row-level precision, recall and F1, alert rate, pre-onset alert rate, whether an alert intersects the intervention interval, and detection delay from the first positive row. For each method/scenario report median, 25th percentile and 75th percentile across intervention placements.

These repeated placements quantify sensitivity to the selected placements and seeds on one fixed stream. They are not independent datasets, buildings, or a basis for population-level confidence intervals.

For the unmodified block-5 suffix and natural block 6, report the number/rate of alert rows, missingness, score distribution and ground-truth status. Do not label these rates as false positives.

## Explanation artefacts

For each pairwise invariant method, publish the learned equation library with feature names, slope, intercept, robust residual centre/scale, rank correlation and regime. Also publish a traceable example containing the flagged row, score and threshold plus ranked equations, observed values, expected value, residual and standardized residual.

An explanation is an account of which learned statistical relation contributed most to a score. It is not causal attribution or proof of the physical source of a fault.

## Reproducibility

The run manifest records dataset hash, row count, sensor schema, chronological partitions, detector settings, threshold levels, seeds, intervention scenarios, replicate count and interpretation limits. Generated CSV tables and figures are retained with the report. The raw CSV is not committed.

## Limitations

- One room, one released public dataset and no physical sensor-fault labels.
- Released CSV has no natural missing sensor cells because incomplete vectors were removed upstream; missingness is evaluated as a synthetic intervention.
- The block-5 control candidate is not verified fault-free; block 6 has unknown fault status.
- The earlier block 8 is already inspected and is excluded from this new study.
- Synthetic interventions are simplified and do not represent natural fault rates.
- Threshold quantiles are empirical and observations are temporally dependent.
- Pairwise affine relations may not capture nonlinear or higher-order dependencies.
- K-means regimes are unsupervised clusters and can be sensitive to scaling, initialization and drift.
- No operational false-alarm rate, field diagnostic validity, cross-room generalisation or production readiness is established.
