# Archived Implementation Plan (20–26 December 2026)

> **Historical plan — superseded.** This document records the original schedule and early blockers. Its unchecked boxes are historical status, not outstanding project tasks. The completed scope and acceptance evidence are recorded in [the research release closeout record](research/release-closeout-record.md) and [project status](PROJECT_STATUS.md).


## 20 December — Foundations
- [x] Confirm dataset source and citation.
- [x] Audit schema and major validity threats from primary sources.
- [x] Establish tests for data loading, whole-day temporal splitting, interventions, metrics and experiment outputs.
- [x] Implement the initial research package and CLI.
- [x] Add project README, dataset card, design specification, literature notes, report outline, license, citation metadata and GitHub Actions quality workflow.
- [x] Review fault-injection functions with the Python code-review plugin.
- [ ] Obtain actual UCI CSV in the working environment and run the full data audit (blocked by network/DNS in this environment).
- [x] Add seeded repetitions for burst and drift tests, realised missingness rates, confusion matrices, and environment metadata.
- [x] Review data loading and whole-day splitting with the Python code-review plugin; no issues reported.
- [ ] Run full data audit and experiment after official data becomes available.

## 21 December — Actual data audit and baseline
- Inspect actual unique dates, timestamp gaps, duplicates, target counts and per-day class counts.
- Decide final chronological split based on observed session structure.
- Run majority, Logistic Regression and Random Forest baselines.
- Check class support in all partitions.

## 22 December — Missingness experiments
- Independent cell missingness: 5%, 10%, 20%; at least 3 seeds.
- Contiguous outage for one channel and one multi-channel node.
- Validate realised masks and compare imputation strategies.

## 23 December — Drift experiments
- Ramp and/or step drift on a small number of continuous channels.
- Derive drift magnitude from training-only scale.
- Verify that interventions leave pre-onset values untouched.

## 24 December — Robustness mitigation and validation
- Compare clean-trained vs missingness-augmented training.
- Add fault scenario plots and sensitivity summaries.
- Audit for leakage, class imbalance and over-interpretation.

## 25 December — Results and report
- Generate final tables/figures.
- Write report: question, dataset, methods, results, limitations, conclusion.
- Review reproducibility and references.

## 26 December — Final QA and release
- Run the full test suite and lint.
- Re-run the complete workflow from a clean environment.
- Make sure dataset instructions work on Windows.
- Prepare the final research portfolio package.
