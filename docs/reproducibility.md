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

## Dataset

```powershell
python scripts\download_dataset.py
```

Expected path: `data/raw/Occupancy_Estimation.csv`. The raw data and `.sha256` sidecar are excluded from Git. The analysed file SHA-256 is recorded in `reports/technical-research-report.md` and each relevant run manifest. Cite UCI and retain its CC BY 4.0 attribution if redistributing the dataset independently.

## Tests and audit

```powershell
python -m pytest -q
python -m compileall -q src tests scripts
python -m sensor_trust audit --data data/raw/Occupancy_Estimation.csv
```

Expected test count for this release: 45 tests. Package dependency versions may change over time; a future archival release should pin a lock file and record the exact runtime environment.

## Primary supervised robustness run

```powershell
python -m sensor_trust run --data data/raw/Occupancy_Estimation.csv --output-dir results
```

Outputs include the audit, run manifest, metrics, scenario summaries and diagnostic CSVs/figures. The bundled `results-baseline/` folder contains the actual run used in the technical report.

## Targeted lighting sensitivity

```powershell
python scripts\run_validation_lighting_sensitivity.py `
  --data data\raw\Occupancy_Estimation.csv `
  --output-dir results-lighting-sensitivity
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
  --output-dir results-adaptive-reference-v2
```

The bundled result folders retain the outputs used in the final report. The detector uses sensor data and timestamps only; post-hoc label audit files are not detector inputs.

## Important reproducibility notes

- The 120-second gap segmentation rule is a project heuristic.
- The test split has already been examined. Re-running is for reproducibility, not for claiming a pristine holdout.
- Overlapping windows are dependent; empirical quantiles do not provide formal false-alarm guarantees.
- Random seeds for the stress experiments are saved in run manifests.
- Results may vary slightly across library versions and platform builds. Keep manifests and exact outputs together.
