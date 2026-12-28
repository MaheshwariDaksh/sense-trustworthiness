# Research Log

## 20 December 2026 — Project kickoff

### Decisions
- Selected the UCI Room Occupancy Estimation dataset (DOI 10.24432/C5P605).
- Defined the study as occupancy-model robustness under simulated sensor faults.
- Excluded Date and Time from predictors and excluded `S5_CO2_Slope` pending alignment verification.
- Replaced a random row split with whole-calendar-day train/validation/test holdouts.
- Selected majority, class-weighted Logistic Regression, class-weighted Random Forest and a missingness-augmented Logistic Regression baseline.
- Defined independent cell missingness, contiguous channel/node outages and ramp-drift interventions.

### Implementation completed
- Python package and command-line interface.
- Dataset loader, schema checks and dataset-quality audit.
- Whole-day temporal splitter.
- Deterministic fault-injection functions.
- Model pipelines and imbalance-aware metrics.
- Reproducible experiment runner and figure generation.
- Unit and integration tests.
- Notebook walkthrough, README, dataset card, source register, design specification, report outline, architecture, license, citation metadata and CI workflow.

### Verification
- Latest local test suite: 12 passed.
- Editable package install succeeded using locally installed build backend with `--no-build-isolation`.
- CLI help and audit command on the mini test fixture succeeded.
- Python compilation succeeded.
- Notebook structure validated.
- Python code-review plugin reported no issues for the data loading and whole-day split snippets; fault-injection review also reported no issues.

### Blockers and open checks
- The official UCI CSV could not be downloaded into this workspace because outbound DNS resolution is unavailable. No actual-data model results have been produced.
- Need obtain the official CSV, run the true audit, inspect per-day class coverage and confirm the day split is viable.
- If the latest day lacks meaningful label support, revisit the evaluation design and clearly document the revised protocol before reading model results.

> The kickoff blockers above are a historical snapshot; the official dataset was subsequently audited and analysed in the entries below.


## 20 December 2026 — First real-data experiment reviewed

- The user ran the initial block-aware experiment on the official 10,129-row UCI CSV. The pipeline completed and produced 144 model/scenario metric rows across 33 stress scenarios.
- In the later chronological holdout, class-3 recall was 0.0348 for Logistic Regression, 0.0100 for Random Forest and 0.0398 for missingness-augmented Logistic Regression, compared with 1.000, 0.8538 and 0.9923 respectively on validation. This is a substantial observed generalisation gap.
- All ramp-drift strengths/channels/seeds had exactly unchanged headline metrics. The original output recorded no realized drift magnitude or model-output perturbation diagnostics, so the mechanism remains unresolved.
- Updated the analysis plan to record realized sensor shifts, hard-prediction changes and probability total-variation changes, and to compare class-conditional sensor distributions from train to validation/holdout.
- Explicitly reclassified block 8 as an already-inspected exploratory chronological holdout; it must not be called untouched in future model selection.

## 20 December 2026 — Diagnostic code revision

- Added class-conditional feature summaries at partition and gap-defined block level.
- Added train-to-validation/holdout Wasserstein distances with training-class standard-deviation normalization. These are descriptive comparisons only; no independence-based p-values are reported.
- Added per-model/per-class true and predicted support, precision, recall, and probability summaries.
- Added per-stress-run actual perturbation evidence, prediction-flip rate and mean probability total-variation shift versus the clean holdout.
- Test suite: 21 passed in the assistant workspace. The updated diagnostic pipeline has not yet been run on the user's raw CSV; that local rerun is the next evidence gate.


## 20 December 2026 — Pandas 3 compatibility correction

- The user's Python 3.15 run (using a current Pandas 3 release) exposed a regression test failure: ramp scenarios had positive perturbed-row counts but `max_abs_feature_shift_native` was NaN.
- Root cause: the perturbation summary used `DataFrame.stack()` and then `np.mean`/`np.max`. In Pandas 3, `stack()` defaults to the new `future_stack=True` implementation; missing combinations are retained, so unchanged feature cells contribute NaNs to the NumPy reductions. Official Pandas documentation records the new default and specifies that `dropna` has no effect with the new implementation.
- Replaced the stack/reduction with NumPy boolean indexing over the changed-cell mask. This calculates summary statistics only from cells whose values actually changed and is stable across Pandas 2 and 3.
- Added a regression test that simulates the NA-preserving stack behavior. It failed before the fix (mean shift returned NaN) and passed after the fix.
- Verification after correction in the assistant workspace: 23 tests passed; source/test/script compilation passed. The user should rerun tests on Windows before rerunning the full real-data experiment.

## 20 December 2026 — Class-3-targeted lighting-shift sensitivity study

### Diagnostic correction
- The first downward-light validation perturbation design selected its ramp onset randomly between 20% and 50% of the validation block.
- Inspecting the label sequence showed that validation class-3 observations occupy rows 105–234 of 1,915 (about 5.5%–12.2% of the block). The previous onset therefore occurred after all class-3 observations and could not answer whether light drift harms class-3 recognition. The earlier unchanged class-3 metrics are superseded for this question.
- The revised diagnostic starts the downward ramp randomly within the 3% of validation rows before the first class-3 observation, reaches the requested offset at the last class-3 observation, and holds that offset afterward. This is explicitly an outcome-conditioned sensitivity diagnostic, not a prospective label-blind test.
- Light values are clipped at zero, preserving the non-negative observed domain. Requested magnitudes are 0.5, 1.0 and 2.0 times each channel's training-only standard deviation. Interventions are S1_Light, S2_Light, S3_Light individually and all three together.

### Results
- The focused runner used the existing gap-defined split, fit on blocks 1–5 only, and perturbed validation block 6 only. It produced 36 scenarios (4 channel variants × 3 magnitudes × 3 onset placements) and 108 model/scenario rows for Logistic Regression, Random Forest and missingness-augmented Logistic Regression.
- Clean validation class-3 recall: Logistic Regression 1.000; Random Forest 0.7923; missingness-augmented Logistic Regression 0.9923.
- At 2 SD with all three light channels shifted downward together, class-3 recall fell to 0.7846, 0.2436 and 0.7641 respectively. Mean class-3 prediction-flip rates across the three onset placements were 21.5%, 54.9% and 22.8%; mean class-3 probability total-variation changes were 0.323, 0.555 and 0.316. At 2 SD, macro-F1 was 0.8078, 0.6215 and 0.8003; LR macro-F1 increased despite a decline in class-3 recall, demonstrating why aggregate metrics alone are insufficient.
- Single-channel effects were smaller and model-dependent. At 2 SD, class-3 recall was 1.000/0.7462/1.000 for S1_Light; 0.9744/0.7846/0.8436 for S2_Light; and 1.000/0.7769/0.9744 for S3_Light, in the same model order.
- All 130 class-3 validation rows were perturbed by each scenario. The maximum realized change reached the requested 0.5/1.0/2.0 training-SD level; clipping prevents negative light values.

### Interpretation and limits
- The combined intervention shows that simultaneous downward changes across the three light channels can materially alter class-3 predictions, especially for Random Forest. This supports a sensitivity finding in this validation sequence; it does not prove that light-sensor drift caused the later January failure.
- The scenarios are deliberately aligned to the observed class-3 interval using validation labels. They are not label-blind, not naturally observed sensor faults, and not suitable for estimating real-world fault frequencies. The three seeds change ramp onset; they do not retrain models or provide independent model-training replicates.
- The fixed-seed training models and validation-only perturbations were used to avoid tuning on the already-inspected January block. Class 1 remains absent from validation and cannot be assessed.
- Dataset SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.

### Reproducibility and verification
- Added `scripts/run_validation_lighting_sensitivity.py` to fit the three classifiers on blocks 1–5, verify probability-argmax predictions against `predict()`, run the 36 validation scenarios, and export per-run metrics, aggregate summaries, a manifest and a class-3 recall figure.
- Random Forest uses the same 300 estimators and seed but a single worker in the focused runner to avoid parallel oversubscription; this does not change its model specification.
- Latest suite in the assistant workspace: 27 passed; `python -m compileall -q src tests` passed. The focused actual-data runner completed and wrote the 108-row metric file and 36-row summary.

## 21 December 2026 — Label-blind temporal distribution monitoring

### Detector and protocol
- Added `LabelBlindDistributionMonitor` in `src/sensor_trust/drift.py`. It accepts numeric sensor feature frames only; no occupancy labels, model predictions or model probabilities are accepted by fit/score. It uses 60-observation rolling windows, a 15-observation stride, 1-D Wasserstein distances normalized by reference feature standard deviation, a max-across-15-sensors global statistic, a 95th-percentile calibration threshold and two consecutive threshold crossings for a sustained alert.
- Recording-block IDs are derived from timestamps only. Protocol v1 uses blocks 1–3 as reference, all of block 5 for threshold calibration, and block 6 as the natural monitoring stream. A post-hoc label audit is generated only after detector scores are frozen.
- Protocol v1 was written before inspecting validation scores. It then exposed a design limitation: the 25/50/75% downward-light injection start positions were in parts of block 6 where S1/S2 light were already zero and S3 light was near zero. The physical lower bound clipped most requested shifts; the monitor reported no alerts, but those scenarios did not realize the requested perturbations.

### Supplementary calibration and sensitivity benchmark
- Added Protocol v1.1 as a clearly labelled supplement, not a replacement for v1. It fits the same reference distributions on blocks 1–3, calibrates thresholds on the first 70% of block 5 (1,702 rows, 111 windows), uses the final 30% of block 5 as a chronological control suffix (730 rows, 46 windows), and scores natural block 6 separately (1,915 rows, 125 windows).
- The all-15-sensor global threshold is 3.7250; maximum scores are 2.5594 on the clean control suffix and 3.3340 on natural block 6. Neither stream produces a global alert.
- A secondary monitor using the max score over S1_Light, S2_Light and S3_Light has threshold 2.6500. This sensor subset was motivated by earlier supervised class-3 analysis; it is label-free at execution time, but the prior feature-selection context is disclosed.
- Across 72 synthetic scenarios (upward/downward × four intervention variants × three strengths × three onsets), the global all-sensor detector has 0 detections. The targeted light-group monitor detects all 3 placements for 2-SD upward S1_Light and all 3 placements for combined 2-SD upward shift; it detects 1/3 for 2-SD upward S2_Light and 0/3 for S3_Light. No pre-onset sustained alerts occur. No downward scenario is detected.
- For combined 2-SD upward shift, targeted detection delays are 4,565s, 9,620s and 5,330s across the 25/50/75% onsets (median 5,330s, ~89 minutes).

### Interpretation
- The all-sensor max statistic plus a family-wise threshold is too conservative for these light-only shifts. Channel-group monitoring is more sensitive but only for sufficiently large shifts and some channels.
- Downward scenarios are difficult because some streams are at the physical zero floor and a shift can move observed values closer to the reference distribution.
- No alarm means only that this statistic and threshold were not crossed; it does not prove the sensor stream is healthy. The monitor detects marginal distribution changes, not root causes.
- Results are limited to one room, one reference period and one calibration/control period. Overlapping windows are dependent; empirical calibration does not establish a formal field false-alarm rate.

### Reproducibility
- Added `scripts/run_label_blind_drift.py` and `scripts/run_label_blind_drift_v11.py`, plus protocol docs, CSV outputs, manifests, plots and `reports/label-blind-drift-report.md`.
- Dataset checksum was independently verified as `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.


## 21 December 2026 — Adaptive reference monitoring

### Protocol and implementation
- Added adaptive reference comparison to `LabelBlindDistributionMonitor`. The detector accepts sensor features and timestamps only; labels and model predictions are excluded from fit and score. Each window is scored against the current reference before any update. The fitted reference and thresholds remain immutable; updates are local to one stream.
- Later updates consume only newly arrived rows, not the overlapping observations already present in prior windows. Guarded policies update a feature only below a configured fraction of its calibrated feature threshold; an unguarded policy serves as a contamination-risk negative control.
- Protocol v2.0 uses blocks 1–3 as reference; first 70% of block 5 as calibration (1,702 rows, 111 windows); block-5 suffix as unmodified control candidate (730 rows, 46 windows); and natural block 6 as a separate unknown-ground-truth stream (1,915 rows, 125 windows).
- Monitor windows are 60 rows with 15-row stride; global score is max per-feature one-dimensional Wasserstein distance normalized by reference SD; sustained alert requires two successive threshold crossings. Fixed thresholds are calibrated at Q90/Q95/Q99; adaptive comparisons and four synthetic scenarios are run at Q95 to limit redundant computation.
- Q95 adaptive policies: guarded α=.01/gate=.25; α=.02/gate=.50; α=.05/gate=.75; unguarded α=.05. Synthetic scenarios are S4-light slow 4-SD ramp, S4-light abrupt 3-SD step, S1-temperature slow 4-SD ramp and S1-temperature abrupt 4-SD step. Direction is selected from sensor-only reference/control medians; realized shifts were verified.

### Results
- Fixed global thresholds: Q90 3.6843, Q95 3.7250, Q99 3.9812. Zero sustained alert episodes on the 46-window unmodified suffix and 125-window natural block-6 stream at each fixed threshold. All Q95 adaptive policies also produced zero episodes on both streams. This is zero observed episodes in individual streams, not a statistical false-alarm guarantee; block 6 has unknown fault ground truth.
- Fixed policy detected all four synthetic shifts at Q95: delays 303 rows (9,436s) for slow S4 light, 82 rows (2,543s) for abrupt S4 light, 378 rows (11,764s) for slow S1 temperature, 67 rows (2,084s) for abrupt S1 temperature. No pre-onset sustained alerts occurred.
- Conservative guarded α=.01/gate=.25 also detected all four at the same delays, with no pre-onset alerts. Intermediate α=.02/gate=.50 detected all four; the abrupt S1 temperature scenario produced two alert episodes. Permissive α=.05/gate=.75 missed the abrupt S4-light step and delayed abrupt S1-temperature detection to 277 rows (8,640s).
- Unguarded α=.05 produced zero detections on all four scenarios. It moved its reference substantially; this illustrates that adaptive reference assimilation can suppress alerts without proving the stream is healthy.
- On natural block 6, final max reference movement was ~1.79 SD (conservative), ~2.25 SD (intermediate), and ~3.00 SD (permissive and unguarded), despite zero sustained alerts. On the unmodified suffix, final movement was ~1.79, ~0.73, ~1.10 and ~1.20 SD respectively.

### Interpretation and limits
- The conservative guard is the best-performing setting among the small tested grid, but it is not established as universally optimal. A fixed parallel guardrail and auditable rollback remain important.
- The unmodified suffix is one candidate control, not a verified healthy period. Block 6 status is unknown. Zero alerts do not estimate deployment false alarm probability.
- Calibration windows overlap and are dependent; empirical quantiles do not provide formal statistical false-alarm control.
- Only one room/dataset and four synthetic perturbations are studied. The synthetic stream is not a labelled field fault benchmark.
- Final artifacts: `results-adaptive-reference-v2/`, protocol `adaptive-reference-protocol.md`, report `reports/adaptive-reference-report.md`; dataset SHA-256 matches `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- Historical verification snapshot for this 21 December 2026 log entry: 45 tests passed and source/test/script compilation passed. Ruff was not installed in the local research environment at that checkpoint; the later pre-closeout CI baseline separately completed Ruff on Python 3.10, 3.11 and 3.12. This is not the test count or verification status for the closeout revision.

## 24 December 2026 — Interpretable label-blind anomaly comparison

### Research fit and scope
- Added a supplementary, independently implemented study motivated by public research from the TU Dortmund Chair of Data Science and Data Engineering: explainable unsupervised anomaly detection, pairwise/symbolic invariants, data-stream benchmarking, hyperparameter sensitivity and state changes under drift.
- Explicitly positioned the method as a lightweight pairwise affine-invariant baseline. It is not a reproduction of SYRAN, DEAN or STAD, and no professor endorsement or supervision is implied.
- Kept occupancy labels out of detector fitting, regime clustering, threshold calibration and synthetic-intervention generation.

### Protocol
- Used the checksum-pinned 10,129-row UCI dataset (SHA-256 `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`).
- Reference blocks 1–3 (955 rows); first 70% of block 5 for calibration (1,702 rows); block-5 suffix as an unverified control candidate (730 rows); block 6 as a natural stream with unknown fault truth (1,915 rows).
- Compared robust z-score, Isolation Forest, PCA reconstruction error, global pairwise affine invariants and a three-regime pairwise variant across seven synthetic intervention types and ten seeded placements each.
- Corrected the evaluation so native continuous scores are not modified by missingness. Ranking metrics exclude missing/non-finite score rows; a shared binary missingness rule is reported separately. Renamed the any-alert interval statistic to episode overlap rate; it is not sustained detection.

### Results and interpretation
- Global pairwise Q99 light-step median AP 0.847, precision 0.873, recall 0.842 and F1 0.874, but it flagged 28.2% of the unverified block-5 suffix and 10.4% of block 6.
- The three-regime variant reduced these observed alert burdens to 6.0% and 4.0%, but light-step recall was 0.080; regime 1 had zero calibration observations and used the global threshold fallback.
- Pairwise explanations expose equations and residuals, but a high-ranked statistical association is not a causal or validated physical relationship.
- These results are descriptive synthetic sensitivity/alert-burden trade-offs on one room, not field false-positive estimates or verified sensor-fault diagnosis.

### Reproducibility and verification
- Generated and published `results-interpretable-anomaly-v1/` with manifest, calibration diagnostics, synthetic episode/summary CSVs, threshold sensitivity, natural-stream alert summary, learned invariant library, incident explanation and plots.
- Full-data benchmark run [#15](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51403707157) completed successfully, including tests, Ruff, checksum-verified download, 10-replicate study and result publication.
- Latest quality matrix at the closeout report commit completed 72 tests on each of Python 3.10, 3.11 and 3.12 with Ruff clean. The generated benchmark environment was Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1 and Matplotlib 3.11.2.
- Remaining limits: one room; no physical fault labels or independent buildings; unverified control and unknown natural-stream status; no persistent online detector or formal false-alarm calibration.

## 24 December 2026 — Finite-state transition diagnostic pilot

- Added a deliberately lightweight, label-blind reference-only state-transition diagnostic motivated by the Chair's public work on state-aware stream analysis. It is not a reproduction of STAD.
- Preserved both pilot versions. The 60-row v1 reference had 15 windows and state support 13/1/1. The post-pilot exploratory 15-row v2 configuration had 63 windows but support 61/1/1; its observed transition graph remained sparse.
- Across four synthetic intervention families with ten placements each, candidate alerts at onset occurred in 0/10 single-sensor placements and 1/10 placements for each light-group scenario. The result is retained as a negative exploratory finding, not detector success.
- In the unverified block-5 control candidate, 2 of 48 windows were candidate alerts; in block 6, 1 of 127. Neither stream has verified fault ground truth, so these are not field false-alarm rates.
- The full-data workflow [#19](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51410424029) completed its tests, Ruff, checksum-verified UCI download, both supplementary studies, output upload and result publication. The resulting outputs were merged to `main`.

## 26 December 2026 — Bounded research release closeout

- Rechecked the approved scope: close the existing single-room exploratory study; do not add another dataset, new detector, synthetic scenarios or threshold tuning.
- Verified the downloader pins the analysed UCI CSV hash `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`, rejects a mismatch before writing, and keeps `--force` separate from `--allow-dataset-version-change`. Seven focused downloader tests cover the checksum and permission cases.
- Reconciled the README, project status, research showcase, reproducibility guide and active technical report. The old report outline is explicitly archived; its remaining template prompt is no longer presented as an instruction.
- The latest successful main-branch quality matrix before this correction branch, [run #116](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51941111488), passed 80 tests on each of Python 3.10, 3.11 and 3.12; Ruff passed in all jobs on base commit `5ab4044f45f961ccaeeeece10472f7158ca6e4cc`.
- The historical 21 December Windows run (45 tests; Ruff unavailable locally at that checkpoint) is retained as historical evidence and not conflated with the later CI matrix.
- No new scientific claims are introduced. The project remains limited to one room, synthetic sensor perturbations, unknown natural-stream fault status, no physical fault labels and no independent building validation. These are scientific limitations, not incomplete tasks within the defined release.


## 27 December 2026 — Adaptive-reference metric correction and RF baseline reconciliation

### Statistical/research review
- A review found that the v2 movement calculation paired the original reference in sample order with sorted quantiles of that distribution. It could therefore report positive movement when no update had occurred. The old 1.79 / 2.25 / 3.00 SD values, relative policy ranking, movement columns and movement figure are withdrawn.
- The metric now uses the empirical one-dimensional Wasserstein distance between the initial samples and current reference representation, normalized by the initial feature scale. A no-update invariant and a rejected-chunk expected-movement regression test were added.
- The correction does not alter monitor scores, calibrated thresholds, alert decisions or update gates. Existing v2 alert/detection counts remain unaffected by this reporting-only defect. Existing v2 files are preserved and annotated; corrected movement results require a fresh run in `results-adaptive-reference-v3/`.

### Software/test review
- The rejected-chunk test now checks the reported movement against the expected reference formed from only the later accepted ten-row chunk. This is intended to detect a retry of previously rejected observations, not just verify chunk-position counters.
- Baseline and lighting-sensitivity studies had conflicting clean Random Forest class-3 recalls on the same 130-row validation support: 85.38% (baseline artifact) versus 79.23% (lighting artifact). Cause is not established. Both runners now share the same model-fitting helper and one-worker Random Forest configuration, and the lighting manifest records Python, NumPy, pandas, scikit-learn, SciPy and Matplotlib versions. Historical values remain unreconciled until both studies are rerun from the checksum-pinned dataset in one environment into new output directories.
- This entry records code/documentation corrections only. It does not claim that the dataset-dependent reruns or fresh adaptive movement analysis were completed.


## 28 December 2026 — Final data-dependent reruns and evidence closeout

### Recorded reruns
- Ran the three requested studies in one Python 3.12.16 environment: baseline (`results-baseline-v2/`), outcome-conditioned lighting sensitivity (`results-lighting-sensitivity-v2/`) and corrected adaptive-reference study (`results-adaptive-reference-v3/`).
- UCI CSV SHA-256 verified as `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`. Recorded packages: NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1, Matplotlib 3.11.2.
- The runner outputs were independently read and headline values recomputed from their saved CSVs. The raw CSV was downloaded in CI and remained Git-ignored; no raw dataset or local secrets were committed. Historical result folders remain preserved.

### Refreshed Random Forest and lighting results
- Both refreshed clean validation runs report **111/130 correct (85.38%)** RF class-3 recall on the same 130-row validation support. The older 85.38% versus 79.23% discrepancy is not reproduced; its historical cause remains **unexplained**.
- Combined 2-SD downward lighting sensitivity recalls: LR **78.46% ± 1.66 pp** (101, 105, 100 correct); RF **20.77% ± 3.26 pp** (24, 33, 24); missingness-augmented LR **76.41% ± 4.46 pp** (98, 107, 93). These standard deviations describe three onset placements, not independent model fits.
- The refreshed RF clean-to-shift decline is **64.62 percentage points**. The intervention remains outcome-conditioned by validation class-3 labels and does not establish a real fault cause.

### Corrected adaptive movement
- V3 distinguishes per-window incremental movement (pre-update vs post-update reference) from cumulative displacement from the initial reference. The first is exactly zero for any score window with no accepted feature update; the second can persist between updates.
- Independently audited **2,117** saved score rows: **860** had no accepted feature updates and **0** of those rows reported nonzero incremental movement. Maximum incremental movement across the saved rows was 0.2066 training-SD units.
- Across the four Q95 synthetic scenarios, maximum cumulative displacement by policy was 0.000 SD (fixed), 0.134 (guarded α=.01/gate=.25), 0.483 (α=.02/gate=.50), 1.100 (α=.05/gate=.75) and 3.410 (unguarded α=.05). The unguarded policy detected none of the four synthetic shifts; these are scenario-specific results, not a field safety conclusion.
- Natural block 6 produced zero alert episodes, but its fault ground truth is unknown and this must not be called a false-alarm rate.

### Literature and source correction
- The RC Trust application note now cites the complete 2024 STAD paper authorship: Bin Li, Shubham Gupta and Emmanuel Müller.
- Singh et al. (2018) numerical claims (97.3% accuracy / 0.929 macro-F1 light-only; 93.4% / 0.793 best no-light; 98.4% / 0.953 full 16-feature RBF SVM) were checked against the full text. Its evaluation is unshuffled 10-fold cross-validation, not chronological holdout separation.
- Le et al. (2026) Table 2 and testbed details were checked against the author-hosted full text and official ARCS/SUTD publication metadata. Selective-update F2 is 0.950 vs 0.949 for L4; 0.788 vs 0.788 for L14-MR1; and 0.701 vs 0.709 for L14-MR2 (selective vs full update). Selective updating has lower reported contamination in those three datasets, but F2 is comparable rather than uniformly superior to full updating.

### Verification
- The final checksum-pinned workflow [#52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695) completed the three studies, audit, result publication and final exact-commit matrix.
- Exact generated-results commit: `16f6830aed161c426a990c092feba5139e5d8f51`. On Python 3.10, 3.11 and 3.12, each final-commit job reported **85 pytest tests passed**, Ruff clean, `compileall` clean and `git diff --check` clean.
- PR #5 remains open and unmerged. No raw sensor data, credentials or unrelated employer material were committed.
