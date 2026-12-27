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

### Environment recorded for the original analysis

The primary supervised run manifest records Python **3.15.3**, NumPy **2.5.5**, pandas **3.1.2**, scikit-learn **1.10.0**, and Matplotlib **3.11.2**. The manifest does not record an exact SciPy version and is not a complete dependency lock. `pyproject.toml` declares minimum dependency versions; the GitHub Actions matrix separately checks Python 3.10, 3.11 and 3.12. These compatibility checks do not recreate or guarantee bit-for-bit identity with the original analysis environment.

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

The corrected adaptive-reference source and the shared baseline/lighting model-fitting path passed [GitHub Actions run #193](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52070947435): 84 tests and Ruff clean on each of Python 3.10, 3.11 and 3.12. That run corresponds to source snapshot `40eab895bc1c948ad3a650d53c9bd0d42b242764`; the later changes to this guide and related result notices are documentation-only. The earlier main-branch [run #116](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51941111488) is historical evidence on base commit `5ab4044f45f961ccaeeeece10472f7158ca6e4cc`. The full-data supplementary research workflow is recorded in [run #19](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51410424029); it ran the checksum-verified dataset download and both supplementary studies before those outputs were merged to `main`.

The adaptive movement defect is fixed and regression-tested, but the corrected v3 movement figures have not yet been generated. The conflicting historical clean Random Forest recalls also remain unresolved. Do not overwrite the old result directories; use the versioned outputs below and compare the baseline and lighting results only after running them in the same environment.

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

Compare the Random Forest clean validation recall from the first two new runs before publishing any clean-to-shift RF drop. The third run regenerates all corrected adaptive movement columns and `reference_movement_q95.png`; do not copy the withdrawn v2 values into the new report.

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

The bundled result folders retain the outputs used in the final report. The detector uses sensor data and timestamps only; post-hoc label audit files are not detector inputs. The adaptive protocol's 1,702-row calibration prefix produces 111 windows because the final window is end-aligned: after regular starts through row 1,635, a final start at row 1,642 is appended (53/60 overlap with the preceding window). The score APIs use row-position windows and do not split at timestamp gaps; run them on one contiguous recording block per call.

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
