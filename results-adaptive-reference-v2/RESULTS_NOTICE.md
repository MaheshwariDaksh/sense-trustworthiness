# Results notice — adaptive-reference v2

**Status: reference-movement results withdrawn on 27 December 2026.**

The v2 implementation calculated reference movement by pairing the original reference sample array in storage order with sorted quantiles of that distribution. The resulting value depended on array ordering and could be positive when no adaptive update had occurred. This is not a valid measure of distribution movement.

Do not cite or interpret the following v2 outputs:

- `max_reference_movement_training_sd` and `final_reference_movement_training_sd` in `window_scores.csv`, `scenario_summary.csv`, or any derived table;
- `figures/reference_movement_q95.png`;
- the previously reported approximate movement values of 1.79, 2.25 and 3.00 training-SD units;
- any ranking or conclusion that one update policy moved its reference less than another based on those values.

The defect affects the movement diagnostic only. The movement values are recorded after scoring and updating and are not inputs to per-window detector scores, calibrated thresholds, update-gate decisions, alert decisions or detection-delay calculations. The saved v2 alert/detection counts and delays are not invalidated by this specific metric defect.

The corrected implementation uses the one-dimensional empirical Wasserstein distance between the initial reference samples and the current adaptive reference representation, normalized by the initial feature scale. It is invariant to sample ordering and returns zero for an unchanged reference. Regression tests now cover (1) zero movement when there are no accepted updates and (2) the expected movement after a rejected chunk followed by an accepted chunk, using only the accepted chunk's rows.

**Preservation:** the original v2 result files are intentionally retained unchanged for traceability. They are not silently overwritten or relabelled as corrected outputs.

**Replacement available:** the corrected study has been rerun into `results-adaptive-reference-v3/`. Use its `window_scores.csv`, `scenario_summary.csv`, `run_manifest.json`, `rerun_audit.json` and `figures/reference_movement_q95.png` for refreshed movement evidence. V3 distinguishes per-window incremental movement (`max_reference_movement_training_sd`, exactly zero if no feature was updated in that scoring window) from cumulative displacement (`max_reference_displacement_from_initial_training_sd`), which may persist between updates. In the saved v3 CSV, 860 of 2,117 rows had no feature updates and all 860 had exactly zero incremental movement. The figure plots cumulative displacement, not incremental movement. The withdrawn v2 figures and values remain invalid and must not be reused.