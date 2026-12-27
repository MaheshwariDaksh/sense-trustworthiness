# Project Status — Final Exploratory Research Release

**Snapshot date:** 28 December 2026  
**Status:** The bounded exploratory research release and final data-dependent rerun are complete. Independent site validation and verified sensor-fault labels remain outside the available evidence.

## Research question

How robust are occupancy-estimation models and sensor-stream monitors to missingness, burst outages, measurement drift and temporal distribution changes, and how can label-blind monitors detect changes without absorbing faults into adaptive references?

## Completed investigations

1. **Baseline and fault stress tests:** chronological model evaluation; independent missing cells; contiguous outages; ramps on S1 temperature and S5 CO₂; missingness-augmented logistic baseline.
2. **Block-8 forensic analysis:** class-conditional feature shifts and per-class prediction diagnostics explain the observed predictive generalisation gap, without assigning a physical cause.
3. **Targeted light sensitivity:** outcome-conditioned downward ramps on three light channels in validation; joint 2-SD perturbation sharply reduces class-3 recall.
4. **Label-blind monitoring:** fixed sensor-only rolling Wasserstein monitor; v1 and v1.1 protocol comparisons; global vs targeted channel monitor.
5. **Adaptive-reference comparison:** fixed, guarded-adaptive and unguarded policies; Q90/Q95/Q99 calibration and four synthetic shifts at Q95.
6. **Interpretable label-blind anomaly comparison:** robust z-score, Isolation Forest, PCA reconstruction and global/three-regime pairwise-invariant monitors; 10 seeded placements across seven synthetic intervention types; separate continuous-score and shared missingness evaluation.
7. **Finite-state transition diagnostic pilot (negative result):** reference-only K-means over sensor-window median/IQR summaries, within-block transition counts, separate Q99 novelty calibration, natural-stream triage and four synthetic intervention families (10 placements each). The v1 60-row and v2 15-row pilots are retained; v2 reference support counts were 61, 1 and 1, and only 0–1/10 placements per scenario triggered an onset candidate alert.

## Core results

- Dataset: 10,129 rows, 15 measured sensor features used, four occupancy labels; one room.
- Gap-defined 120-second blocks: train 1–5 (3,390 rows), validation 6 (1,915), class-0 diagnostic 7 (2,779), later exploratory block 8 (2,045).
- Class 1 is absent from validation and block 8; it is unevaluated for later-block generalisation.
- Block-8 class-3 recall: LR 3.48%, RF 1.00%, missingness-augmented LR 3.98%; the block was examined and is not pristine.
- In the refreshed label-aligned validation light-shift run, the joint 2-SD downward shift produced class-3 recall of **78.46% ± 1.66 pp** LR, **20.77% ± 3.26 pp** RF and **76.41% ± 4.46 pp** missingness-augmented LR. The refreshed baseline and lighting runs both report clean RF recall **85.38% (111/130)**. The historical 85.38% versus 79.23% discrepancy is not reproduced; its old cause remains unexplained.
- Label-blind global monitoring was conservative; targeted monitoring detected some large upward shifts but not all channels/directions.
- At Q95, fixed and most conservative guarded adaptive reference each detected all four tested synthetic shifts with no pre-onset alert; unguarded adaptive missed all four. The adaptive policy did not outperform fixed monitoring in this limited test.
- Corrected v3 adaptive movement: per-window incremental movement was exactly zero on all 860 score rows with no accepted update (2,117 rows audited; zero violations). Separate cumulative displacement reached at most 0.134, 0.483, 1.100 and 3.410 training-SD units across the four synthetic scenarios for conservative, intermediate, permissive and unguarded adaptation, respectively. Cumulative displacement can persist when no update occurs; it is not the per-window movement metric.
- Supplementary unsupervised study: 955 reference rows (blocks 1–3), 1,702 calibration rows (first 70% of block 5), 730 unverified block-5 control-candidate rows and 1,915 block-6 natural-stream rows.
- Pairwise global Q99 monitor: for the synthetic light step, median AP 0.847, precision 0.873, recall 0.842 and F1 0.874; its observed alert burden was 28.2% on the control candidate and 10.4% on block 6.
- Three-regime pairwise monitor: observed alert burdens fell to 6.0% and 4.0%, but median light-step recall was 0.080 and other injected changes were often missed or overlapped only after long delays. One learned regime had no calibration observations and used the global threshold fallback.
- The supplementary study's episode overlap rate means any alert intersects an injected interval; it is not sustained detection. Its missingness rule is kept separate from native continuous scores; ranking metrics exclude missing/non-finite rows.

- **Finite-state pilot:** the v1 60-row configuration produced only 15 reference windows (state counts 13, 1, 1). The exploratory v2 15-row configuration increased the reference to 63 windows but still produced support counts 61, 1, 1. Its raw transition matrix had 56 observed 0→0 transitions, one each for 0→1, 0→2, 1→0 and 2→0; states 1 and 2 each had one observed outgoing transition, back to state 0.
- **Synthetic transition pilot:** onset candidate-alert counts were 0/10 for transient single-sensor and persistent single-sensor changes, and 1/10 for each light-group scenario. Median post-onset candidate-window rates were 4.71%, 7.06%, 4.71% and 14.12%, respectively. These are exploratory summaries, not validated detection rates.
- **Natural transition pilot:** the unverified block-5 control candidate had 2 candidate windows among 48 (4.17%); block 6 had 1 among 127 (0.79%). Neither stream has verified fault status, so these are not false-alarm rates.

## Verification

- All three requested dataset-dependent studies were rerun in one recorded environment on the checksum-pinned UCI CSV: Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1 and Matplotlib 3.11.2.
- Dataset SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- The refreshed baseline and lighting studies agree on clean RF class-3 recall: 111/130 (85.38%). The previous mismatch is not reproduced; the original cause remains unexplained.
- The adaptive v3 CSV contains 2,117 score rows; 860 rows had no accepted updates and all 860 had zero incremental movement.
- Final checksum-pinned workflow [#52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695) completed the three studies, independently recomputed result headlines from their CSVs, verified movement semantics, committed the outputs, and passed the final exact-commit matrix on Python 3.10, 3.11 and 3.12. Tests, Ruff, compileall and git diff checks passed on all three versions.
- Final generated-results commit: `16f6830aed161c426a990c092feba5139e5d8f51`. PR #5 remains open and unmerged.

## Limitations

Single room, controlled occupancy range 0–3, class imbalance, temporal dependence, no natural missingness in released CSV, manual labels, unknown cause of later block distribution shift, simulated interventions, short monitoring/control windows, and no formal field false-alarm estimate. No cross-building generalisation or production readiness is established.

## Files

- Main report: `reports/technical-research-report.md`
- Supplementary anomaly report: `reports/interpretable-anomaly-study-report.md`
- Research fit: `docs/research/rc-trust-research-alignment.md`
- Supplementary protocol: `docs/research/interpretable-anomaly-protocol.md`

- Finite-state diagnostic report: `reports/state-transition-diagnostic-report.md`
- Finite-state diagnostic protocol: `docs/research/state-transition-study-protocol.md`
- Finite-state pilot outputs: `results-state-transition-v1/` and `results-state-transition-v2/`
- Supplementary outputs: `results-interpretable-anomaly-v1/`
- Application statement: `docs/application/rc-trust-research-statement.md`
- Final protocol: `docs/research/final-study-protocol.md`
- Reproduction: `docs/reproducibility.md`
- Final release closeout record: `docs/research/release-closeout-record.md`
- GitHub publishing: `GITHUB_SETUP.md`
- Refreshed outputs: `results-baseline-v2/`, `results-lighting-sensitivity-v2/`, and `results-adaptive-reference-v3/` (including `rerun_audit.json`).
- Preserved historical outputs: `results-baseline/`, `results-block8-forensics/`, `results-lighting-sensitivity/`, `results-label-blind-drift-v1/`, `results-label-blind-drift-v1.1/`, and `results-adaptive-reference-v2/`.
