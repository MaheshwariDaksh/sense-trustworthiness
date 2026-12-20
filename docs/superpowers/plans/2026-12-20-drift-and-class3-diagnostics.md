# Drift and Class-3 Diagnostics Implementation Plan

> **For agentic workers:** Required sub-skill: execute this plan task-by-task in the current session.

**Goal:** Instrument simulated sensor perturbations and explain class-3 performance changes across the chronological partitions without tuning on the final block.

**Architecture:** Add a focused diagnostics module for class-conditional feature distributions and confusion-derived class metrics. Extend stress scenarios with perturbation metadata and compare each stress prediction/probability output against its clean-test counterpart.

**Tech Stack:** Python, pandas, NumPy, SciPy, scikit-learn, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-drift-and-class3-diagnostics-design.md`

## Global Constraints

- Preserve the existing session-block split, model definitions and fault strengths.
- Keep preprocessing fitted on training data only.
- No tuning or refitting on validation/test data.
- `S5_CO2_Slope` remains excluded.
- Missing future-class support is reported as unevaluated, not zero support.

## Review Focus

- A drift that changes feature values but not labels must be visible in perturbation diagnostics.
- A drift that changes class probabilities but not hard predictions must be visible in probability-shift diagnostics.
- A requested drift onset near an endpoint must still affect at least one row and record its actual position.
- Class-conditional shift calculations must handle a class missing from a comparison partition.
- Precision must be undefined rather than zero when a class has no predicted examples.

---

### Task 1: Class-conditional and prediction diagnostics

**Files:**
- Create: `src/sensor_trust/diagnostics.py`
- Create: `tests/test_diagnostics.py`

**Interfaces:**
- `summarize_feature_distributions(partitions)` returns per-partition/per-class/per-feature distribution rows.
- `compare_class_conditional_features(partitions, reference_partition="train")` returns train-to-comparison feature-distance rows.
- `summarize_class_predictions(models, partitions, class_labels=(0, 1, 2, 3))` returns confusion-derived per-class counts, precision and recall.

- [x] Write tests for known feature shifts and absent-class handling.
- [x] Run focused tests and confirm they fail because the diagnostics module is missing.
- [x] Implement the three helpers using SciPy Wasserstein distance and explicit null precision for zero predicted support.
- [x] Run focused tests and confirm they pass.

### Task 2: Stress-intervention evidence

**Files:**
- Modify: `src/sensor_trust/experiment.py`
- Modify: `src/sensor_trust/visualization.py`
- Modify: `tests/test_experiment.py`
- Modify: `tests/test_faults.py`

**Interfaces:**
- Introduce a `StressScenario` record containing the scenario name, severity, seed, intervention, corrupted features and perturbation metadata.
- `_evaluate_all` accepts clean reference predictions/probabilities and records prediction flip counts/rates and mean total-variation probability shift.
- Every stress metric row records affected feature(s), affected rows/cells and actual perturbation magnitude where applicable.

- [x] Add failing tests for perturbation metadata and prediction/probability change metrics.
- [x] Run focused tests and verify expected failures.
- [x] Implement structured metadata and clean-reference comparisons without changing model fits or fault settings.
- [x] Add aggregated change metrics to `scenario_summary.csv` and label drift channels separately in the drift plot.
- [x] Run focused tests and confirm they pass.

### Task 3: Integrate outputs and verification

**Files:**
- Modify: `src/sensor_trust/experiment.py`
- Modify: `tests/test_experiment.py`
- Modify: `README.md`
- Modify: `docs/PROJECT_STATUS.md`

- [x] Write integration assertions for new CSV outputs and manifest fields.
- [x] Run the focused integration test and confirm it fails before implementation.
- [x] Write `feature_distribution_by_partition.csv`, `class_conditional_feature_shift.csv` and `prediction_diagnostics.csv` from the actual partitions.
- [x] Run the complete pytest suite.
- [x] Run Python compile checks.
- [x] Build a clean update ZIP and verify its contents and SHA-256.
- [x] Explain that the user's original UCI CSV is required to regenerate real-data diagnostic outputs.
