# Project Status — Final Exploratory Research Release

**Snapshot date:** 23 December 2026  
**Status:** Five connected exploratory investigations completed; further independent data and field validation required.

## Research question

How robust are occupancy-estimation models and sensor-stream monitors to missingness, burst outages, measurement drift and temporal distribution changes, and how can label-blind monitors detect changes without absorbing faults into adaptive references?

## Completed investigations

1. **Baseline and fault stress tests:** chronological model evaluation; independent missing cells; contiguous outages; ramps on S1 temperature and S5 CO₂; missingness-augmented logistic baseline.
2. **Block-8 forensic analysis:** class-conditional feature shifts and per-class prediction diagnostics explain the observed predictive generalisation gap, without assigning a physical cause.
3. **Targeted light sensitivity:** outcome-conditioned downward ramps on three light channels in validation; joint 2-SD perturbation sharply reduces class-3 recall.
4. **Label-blind monitoring:** fixed sensor-only rolling Wasserstein monitor; v1 and v1.1 protocol comparisons; global vs targeted channel monitor.
5. **Adaptive-reference comparison:** fixed, guarded-adaptive and unguarded policies; Q90/Q95/Q99 calibration and four synthetic shifts at Q95.

## Core results

- Dataset: 10,129 rows, 15 measured sensor features used, four occupancy labels; one room.
- Gap-defined 120-second blocks: train 1–5 (3,390 rows), validation 6 (1,915), class-0 diagnostic 7 (2,779), later exploratory block 8 (2,045).
- Class 1 is absent from validation and block 8; it is unevaluated for later-block generalisation.
- Block-8 class-3 recall: LR 3.48%, RF 1.00%, missingness-augmented LR 3.98%; the block was examined and is not pristine.
- In a label-aligned validation light-shift sensitivity diagnostic, the joint 2-SD downward shift reduced class-3 recall to 78.5% LR, 24.4% RF, 76.4% missingness-augmented LR.
- Label-blind global monitoring was conservative; targeted monitoring detected some large upward shifts but not all channels/directions.
- At Q95, fixed and most conservative guarded adaptive reference each detected all four tested synthetic shifts with no pre-onset alert; unguarded adaptive missed all four. The adaptive policy did not outperform fixed monitoring in this limited test.

## Verification

- Historical local verification: 45 tests passed in the Windows research workspace on 21 December 2026 (exit code 0). This count predates the closeout regression tests and is not the current suite count.
- Pre-closeout GitHub Actions checkpoint: run [#9](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/50795954275), for commit `b263b54a30a1444f53e2650d28b593575fdc8063`, completed successfully on Python 3.10, 3.11 and 3.12; each job completed its pytest and Ruff steps. No per-matrix test count is asserted here.
- Python source, tests and scripts compiled in the original research workspace.
- Dataset SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- Ruff was not installed in the earlier local Windows environment; the pre-closeout CI run provides the lint evidence for that baseline. The closeout changes require their own CI verification.

## Limitations

Single room, controlled occupancy range 0–3, class imbalance, temporal dependence, no natural missingness in released CSV, manual labels, unknown cause of later block distribution shift, simulated interventions, short monitoring/control windows, and no formal field false-alarm estimate. No cross-building generalisation or production readiness is established.

## Files

- Main report: `reports/technical-research-report.md`
- Application statement: `docs/application/rc-trust-research-statement.md`
- Final protocol: `docs/research/final-study-protocol.md`
- Reproduction: `docs/reproducibility.md`
- GitHub publishing: `GITHUB_SETUP.md`
- Saved outputs: `results-baseline/`, `results-block8-forensics/`, `results-lighting-sensitivity/`, `results-label-blind-drift-v1/`, `results-label-blind-drift-v1.1/`, and `results-adaptive-reference-v2/`.
