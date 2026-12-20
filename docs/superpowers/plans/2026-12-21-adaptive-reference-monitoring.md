# Adaptive Reference Monitoring Implementation Plan

> **For agentic workers:** Native execution in the current session. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare fixed, guarded-adaptive and unguarded label-blind sensor-distribution monitors while measuring alert behaviour and reference contamination.

**Architecture:** Extend the existing monitor with prequential adaptive scoring that updates only after each score and consumes only new observations. Add a standalone runner using timestamp-derived blocks, chronological calibration/control partitions, a natural monitoring stream and fixed-position synthetic interventions.

**Tech Stack:** Python 3.10+, pandas, NumPy, SciPy Wasserstein distance, pytest, matplotlib.

**Spec:** `docs/superpowers/specs/2026-12-21-adaptive-reference-design.md`

## Global Constraints
- Detector fit and scoring receive sensor features and timestamps only; occupancy labels and model predictions never enter those methods.
- Preserve prior experiment outputs.
- Use 60-row windows, 15-row stride and two consecutive crossings.
- Fit reference blocks 1–3; calibrate on the first 70% of block 5; monitor the block-5 suffix and block 6 separately.
- Compare fixed Q90/Q95/Q99 thresholds; adaptive and synthetic comparisons run at Q95.
- Guarded settings are α=.01/gate=.25, α=.02/gate=.50 and α=.05/gate=.75; unguarded α=.05 is a negative control.
- Never repeatedly adapt with the same rows from overlapping windows; first update uses one full window, then only newly arrived rows.

## Review Focus
- A feature with too few finite values in a new chunk must not update its reference.
- A feature above its guarded update gate must freeze while other safe features may update.
- An abrupt or slow persistent shift must not be silently learned by the most conservative guarded policy without a recorded alert.
- An unguarded policy may absorb a shift; report that as a negative-control failure, not improved performance.
- Threshold quantiles and alert episode counts must be computed consistently despite overlapping windows.

---

### Task 1: Prequential adaptive scoring

**Files:**
- Modify: `src/sensor_trust/drift.py`
- Test: `tests/test_adaptive_reference.py`

**Interface:**
- `LabelBlindDistributionMonitor.score_adaptive(stream_X, *, timestamps=None, adaptation_rate=0.05, update_gate_fraction=0.75, update_policy="guarded") -> pd.DataFrame`.
- `update_policy` supports `guarded` and `unguarded`.
- Return existing score fields plus update-feature list/count, new-observation count and maximum reference movement in training-SD units.

- [x] Write tests for guarded freezing, unguarded updates, parameter validation, immutable fitted reference and non-overlapping update chunks.
- [x] Verify failing tests before implementation.
- [x] Implement local reference copies and quantile-space EWMA updates.
- [x] Run focused and full tests.

### Task 2: Adaptive-reference experiment runner

**Files:**
- Create: `scripts/run_adaptive_reference_study.py`
- Test: `tests/test_adaptive_reference_study.py`

**Interface:**
- CLI: `python scripts/run_adaptive_reference_study.py --data data/raw/Occupancy_Estimation.csv --output-dir results-adaptive-reference-v2`.
- Write manifest, thresholds, window scores, scenario summaries, control summaries and four figures.
- Fixed monitor uses Q90/Q95/Q99 on unmodified streams. Q95 compares fixed, three guarded policies and unguarded policy on all six streams (two controls plus four synthetic interventions).

- [x] Write a synthetic fixture test for block selection, scenario shape and output schema.
- [x] Verify tests fail for missing/incorrect behavior.
- [x] Implement chronological partitioning, threshold calibration, sequential scoring, synthetic interventions and episode summaries.
- [x] Verify the detector fit/score information boundary excludes labels and predictions.
- [x] Run the actual UCI dataset experiment and inspect output tables/figures.

### Task 3: Research documentation and verification

**Files:**
- Create: `docs/research/adaptive-reference-protocol.md`
- Modify: `docs/PROJECT_STATUS.md`, `docs/research/research-log.md`, `README.md`
- Create: `reports/adaptive-reference-report.md`

- [x] Document protocol, results, caveats and interpretation.
- [x] Run full pytest suite and compileall.
- [x] Verify manifest checksum, CSV outputs and figures.
