# Reproducibility Guide

## Environment

- Python 3.10 or newer (Python 3.11 recommended).
- Install the project and development dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If Python 3.11 is unavailable, use another supported Python 3.10+ interpreter.

### Environment recorded for the refreshed final studies

The three final data-dependent studies were rerun in one environment: Python **3.12.16**, NumPy **2.5.5**, pandas **3.1.2**, scikit-learn **1.10.0**, SciPy **1.18.1** and Matplotlib **3.11.2**. The versions and dataset checksum are stored in the manifests under `results-baseline-v2/`, `results-lighting-sensitivity-v2/` and `results-adaptive-reference-v3/`. This records the environment for these runs; it is not a complete dependency lock. `pyproject.toml` declares minimum dependency versions; the final CI matrix separately checks compatibility on Python 3.10, 3.11 and 3.12.

Earlier historical result folders remain unchanged and may have been generated in a different environment. Do not conflate those manifests with the refreshed final rerun environment.

## Dataset

```powershell
python scripts\download_dataset.py
```

Expected path: `data/raw/Occupancy_Estimation.csv`. The raw data and `.sha256` sidecar are excluded from Git. The default downloader verifies the analysed dataset SHA-256 (`c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`) and rejects a mismatch before writing either file. `--force` permits overwriting an existing CSV but never bypasses the checksum guard. Accept a reviewed upstream version change only with `--allow-dataset-version-change`; if the destination already exists, add `--force` as a separate permission. The observed digest is stored in the sidecar. Cite UCI and retain its CC BY 4.0 attribution if redistributing the dataset independently.

## Tests and audit

```powershell
python -m pytest -q
python -m compileall -q src tests scripts
python -m sensor_trust audit --data data/raw/Occupancy_Estimation.csv
```

The 45-test count recorded in the original local verification is a historical checkpoint, not a target for the closeout revision. Record the actual output when verifying the current checkout. Package dependency versions may change over time; this repository does not include a complete lock file for the original analysis environment.

The final checksum-pinned rerun workflow, [run #52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695), completed the three studies in a single recorded Python 3.12.16 environment, independently recomputed headlines from the new CSVs, verified the zero-update movement invariant and committed the new result directories. The exact generated-results commit `16f6830aed161c426a990c092feba5139e5d8f51` passed all final-commit checks on Python 3.10, 3.11 and 3.12: **85 pytest tests** and Ruff passed in each job; `compileall` and `git diff --check` also passed. The separate base-branch [run #116](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51941111488) and earlier correction [run #193](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52070947435) are historical checkpoints, not the final results evidence. The earlier full-data supplementary workflow is [run #19](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51410424029).

**Dataset-dependent reruns are complete.** The refreshed baseline and lighting outputs agree on clean RF class-3 recall (111/130, 85.38%); the historical 85.38% versus 79.23% discrepancy is not reproduced, and its cause remains unexplained. The adaptive v3 output has 2,117 rows, including 860 rows with no accepted updates; no such row has nonzero incremental movement. The machine-readable audit is `results-adaptive-reference-v3/rerun_audit.json`. The raw CSV remains excluded from Git. Preserve the old result directories and do not replace them with the new versioned outputs.

## Primary supervised robustness run

```powershell
python -m sensor_trust run --data data/raw/Occupancy_Estimation.csv --output-dir results-baseline-v2
```

Outputs include the audit, run manifest, metrics, scenario summaries and diagnostic CSVs/figures. The bundled `results-baseline/` folder contains the actual run used in the technical report.

## Required correction reruns

Run these three commands from one environment after the checksum-verified dataset has been downloaded. The separate output paths preserve the prior artifacts and allow the RF clean-validation result to be compared directly:

```powershell
python -m sensor_trust run --data data/raw/Occupancy_Estimation.csv --output-dir results-baseline-v2
python scripts\\run_validation_lighting_sensitivity.py --data data\\raw\\Occupancy_Estimation.csv --output-dir results-lighting-sensitivity-v2
python scripts\\run_adaptive_reference_study.py --data data\\raw\\Occupancy_Estimation.csv --output-dir results-adaptive-reference-v3
```

The refreshed baseline and lighting runs have already been compared: both report 85.38% (111/130) clean RF class-3 recall. The earlier 85.38% versus 79.23% discrepancy remains unexplained. The adaptive v3 outputs include incremental movement and a separate cumulative displacement field; see below and `results-adaptive-reference-v3/rerun_audit.json`.



### Corrected adaptive movement semantics

In `results-adaptive-reference-v3/window_scores.csv`, `max_reference_movement_training_sd` is the per-window incremental movement: the maximum, across features, of the normalized one-dimensional Wasserstein distance between a feature's reference immediately before and after an accepted update. It is exactly 0 when no feature is accepted for update in that window. `max_reference_displacement_from_initial_training_sd` is a different quantity: cumulative displacement from the initial fitted reference, which may remain nonzero on a later window with no new update. The figure `figures/reference_movement_q95.png` plots cumulative displacement. Do not conflate these two columns.

The final CSV audit found 860 windows without a feature update among 2,117 saved score rows, with **zero** nonzero incremental movement values in those 860 rows. The maximum incremental movement across all rows was 0.2066 training-SD units. See `results-adaptive-reference-v3/rerun_audit.json` for the independent audit and the Q95 policy summaries.

## Targeted lighting sensitivity

```powershell
python scripts\run_validation_lighting_sensitivity.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-lighting-sensitivity-v2
```

This is a validation-only, outcome-conditioned sensitivity diagnostic. Do not describe it as prospective or label-blind.

## Label-blind monitoring

```powershell
python scripts\run_label_blind_drift.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-label-blind-drift-v1

python scripts\run_label_blind_drift_v11.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-label-blind-drift-v1.1

python scripts\run_adaptive_reference_study.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-adaptive-reference-v3
```

The refreshed outputs in `results-adaptive-reference-v3/` are the corrected final adaptive study; the older v2 directory is retained only for historical traceability. The detector uses sensor data and timestamps only; post-hoc label audit files are not detector inputs. The adaptive protocol's 1,702-row calibration prefix produces 111 windows because the final window is end-aligned: after regular starts through row 1,635, a final start at row 1,642 is appended (53/60 overlap with the preceding window). The score APIs use row-position windows and do not split at timestamp gaps; run them on one contiguous recording block per call.

## Finite-state transition diagnostic pilot

```powershell
python run_state_transition_study.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-state-transition-v2 `
  --replicates 10
```

The first 60-observation pilot is retained in `results-state-transition-v1/`; the revised 15-observation pilot is in `results-state-transition-v2/`. The v2 output is exploratory: it still produced reference-state support counts 61, 1 and 1, so it should be interpreted as a negative finding about the available reference data and chosen representation rather than as a validated detector.

## Important reproducibility notes

- The 120-second gap segmentation rule is a project heuristic.
- The test split has already been examined. Re-running is for reproducibility, not for claiming a pristine holdout.
- Overlapping windows are dependent; empirical quantiles do not provide formal false-alarm guarantees. For adaptive-reference calibration (1,702 rows, 60-row windows, 15-row stride), 110 regular starts are followed by an end-aligned final start, giving 111 windows; the final overlap is 53/60 rows.
- `score()` and `score_adaptive()` validate timestamp order but do not split at timestamp gaps. Pass one contiguous analytical recording block per call. A feature chunk rejected by the adaptive update gate is discarded rather than deferred to a later passing window.
- Random seeds for the stress experiments are saved in run manifests.
- The scope, verification record and scientific acceptance boundaries are summarised in [the research release closeout record](research/release-closeout-record.md).
- Results may vary slightly across library versions and platform builds. Keep manifests and exact outputs together.
