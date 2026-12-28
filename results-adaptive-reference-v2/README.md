# Adaptive reference results — Protocol v2.0

This folder contains the completed output of `scripts/run_adaptive_reference_study.py` for the checksum-verified UCI Room Occupancy Estimation CSV.

## Files
- `run_manifest.json`: dataset checksum, time-block partitions, detector information boundary, thresholds, adaptive policies and synthetic intervention parameters.
- `thresholds.csv`: per-feature and global calibration thresholds.
- `window_scores.csv`: per-window scores, alert decisions and reference-update diagnostics.
- `scenario_summary.csv`: one row per stream/policy/threshold combination.
- `control_alert_rates.csv`: filtered summaries for the unmodified control suffix and natural block 6.
- `figures/`: four figures for fixed threshold activity, Q95 policy comparison, synthetic alert episodes and reference movement.

Read `docs/research/adaptive-reference-protocol.md` and `reports/adaptive-reference-report.md` before interpreting these files. In particular, zero alerts in one control stream are not a formal false-alarm guarantee, and block 6 has unknown fault ground truth.


## Historical status

This is the preserved v2 adaptive-reference output set. Its reference-movement metric and figure are invalid and withdrawn; do not use them for movement comparisons. See `RESULTS_NOTICE.md`. The corrected, checksum-pinned rerun is in `../results-adaptive-reference-v3/`, where incremental movement and cumulative displacement are reported separately.
