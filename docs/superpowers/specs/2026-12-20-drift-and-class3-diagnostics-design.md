# Drift and Class-3 Diagnostic Design

## Intent

Explain why the current ramp-drift scenarios leave headline metrics unchanged and why class-3 recall collapses from validation to the later test block. The purpose is diagnosis, not improving scores by tuning against the final block.

## Goals

- Quantify every sensor perturbation that reaches evaluation: affected rows/cells, actual shift magnitude, and drift onset.
- Compare perturbed predictions and probability distributions against the clean test predictions for the same fitted model.
- Compare sensor-feature distributions within each occupancy class across train, validation, and test partitions.
- Produce per-class true support, predicted support, precision and recall for validation, test and the all-empty diagnostic.
- Preserve the existing chronological split, fixed model definitions and simulation settings in this diagnostic pass.

## Non-goals

- No model selection or hyperparameter tuning on the final block.
- No resampling, class balancing changes, or data augmentation changes.
- No claim of causal explanation from univariate distribution differences.
- No claim that simulated faults represent natural fault frequency or real deployment.

## Approaches considered

1. Increase the drift magnitude until metrics change. Rejected: this risks tuning a stress test to produce a desired result and does not establish whether the old intervention was applied correctly.
2. Add end-to-end intervention and model-output diagnostics. **Chosen:** record realized feature changes, prediction flips and probability shifts before deciding whether the model is insensitive or the intervention is ineffective.
3. Replace the chronological split or retrain on the test block. Rejected: this would compromise temporal comparability and invalidate the exploratory holdout.

## Design

Keep `inject_ramp_drift` and the train/validation/diagnostic/test assignments unchanged. Add structured stress-scenario metadata and compare each stress prediction/probability vector with the corresponding clean-test output. Add a diagnostic module that emits per-partition class-conditional feature summaries, train-to-validation/test distribution distances, and per-class confusion-derived counts/precision/recall. Use Wasserstein distance in native feature units and normalise it by the training class-feature standard deviation; do not attach inferential p-values because the time series are autocorrelated and the partitions are short.

## Constraints

- Do not access or alter ONZZ proprietary data or code.
- Keep `S5_CO2_Slope` excluded.
- Keep preprocessing fitted only on training data.
- Keep class 1 marked unevaluated in future partitions where it is absent.
- Clearly label the final chronological block as an exploratory holdout after its results have been inspected.
