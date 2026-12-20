# Trustworthy Occupancy Sensor Streams

A reproducible undergraduate research case study on sensor robustness, temporal distribution shift, label-blind drift monitoring and adaptive reference contamination.

**Research author:** Daksh P. Maheshwari · SUTD undergraduate, Computer Science and Design  
**Release:** 0.1.0 · 21 December 2026  
**Status:** Exploratory single-room research prototype, not a validated deployment system.

## Start here

- **[Technical research report](reports/technical-research-report.md)** — consolidated methods, results, limitations and future work.
- **[RC Trust research statement](docs/application/rc-trust-research-statement.md)** — tailored application draft.
- **[Project abstract](docs/application/project-abstract.md)** — concise summary for application forms.
- **[RC Trust application notes](docs/application/rc-trust-application-notes.md)** — current official programme information and submission checks.
- **[Final study protocol](docs/research/final-study-protocol.md)** — split definitions and experiment settings.
- **[Reproducibility guide](docs/reproducibility.md)** — environment, data, commands and outputs.
- **[GitHub setup](GITHUB_SETUP.md)** — safe publication steps.

## Research question

How robust are occupancy-estimation models and sensor-stream monitors to missingness, burst outages, measurement drift and temporal distribution changes, and how can label-blind monitors detect changes without absorbing faults into adaptive references?

## Main findings

- The UCI dataset contains 10,129 observations from one room. Fifteen measured sensor features are used; timestamp columns are only for ordering, and the derived `S5_CO2_Slope` is excluded pending alignment verification.
- A 120-second timestamp-gap heuristic creates eight analytic blocks. Training uses blocks 1–5, validation block 6, block 7 is a separate all-empty diagnostic, and block 8 is a later block that has already been inspected.
- Block 8 produces a severe class-3 generalisation gap: class-3 recall is 3.48% for Logistic Regression, 1.00% for Random Forest and 3.98% for a missingness-augmented Logistic Regression model. The class-conditional sensor distribution shifts markedly; the cause is unknown.
- An outcome-conditioned 2-SD simultaneous downward shift across three light channels on validation reduced class-3 recall to 78.5%, 24.4% and 76.4% respectively. This is a targeted sensitivity test, not prospective fault detection.
- The label-blind global monitor is conservative. Targeted monitoring detects some larger shifts but is direction- and channel-dependent.
- At Q95, fixed and conservative guarded adaptive monitoring detected all four tested synthetic shifts; unguarded adaptation absorbed them and detected none. These limited tests do not establish field false-alarm rates.

See the technical report for exact methods, numbers and caveats.

## Dataset

Singh & Chaudhari (2018), *Room Occupancy Estimation*, UCI Machine Learning Repository, [DOI 10.24432/C5P605](https://doi.org/10.24432/C5P605), license CC BY 4.0. The single-room testbed was approximately 6 m × 4.6 m; seven sensor nodes transmitted to an edge node at about 30-second intervals. The published CSV has no missing cells, while the source methodology notes that incomplete vectors were removed before final modelling. Simulated missingness in this study is not observed packet loss.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python scripts\download_dataset.py
python -m pytest -q
```

Python 3.10+ is supported. Python 3.11 is recommended. Raw CSV files and checksum sidecars are excluded from Git.

## Reproduce the experiments

```powershell
# Baseline supervised robustness / fault stress tests
python -m sensor_trust audit --data data\raw\Occupancy_Estimation.csv
python -m sensor_trust run --data data\raw\Occupancy_Estimation.csv --output-dir results

# Targeted class-3 lighting sensitivity (outcome-conditioned)
python scripts\run_validation_lighting_sensitivity.py --data data\raw\Occupancy_Estimation.csv --output-dir results-lighting-sensitivity

# Label-blind distribution monitoring
python scripts\run_label_blind_drift.py --data data\raw\Occupancy_Estimation.csv --output-dir results-label-blind-drift-v1
python scripts\run_label_blind_drift_v11.py --data data\raw\Occupancy_Estimation.csv --output-dir results-label-blind-drift-v1.1

# Fixed vs adaptive reference comparison
python scripts\run_adaptive_reference_study.py --data data\raw\Occupancy_Estimation.csv --output-dir results-adaptive-reference-v2
```

The repository includes the saved outputs used in the report under `results-*` directories. Re-running is for reproducibility, not for treating the already inspected later block as an untouched test set.

## Methodological safeguards

- Chronological gap-defined blocks; no random row split.
- No timestamp predictor shortcuts; no unverified derived CO₂ slope.
- Training-only preprocessing and training-scale normalisation.
- Class-present macro-F1 and explicit unevaluated classes.
- All-empty block reported separately.
- Realised perturbation magnitudes, probability changes and prediction flips are recorded.
- Label-blind monitors receive sensors/timestamps only; post-hoc label audits are separate.
- Adaptive references are scored before updates and consume new rows once, despite overlapping windows.
- One-room scope, synthetic interventions, unknown fault causes and short control periods are explicitly acknowledged.

## Verification

Latest recorded Windows test run: **45 passed**, exit code `0` (21 December 2026). Ruff was not available in that verification environment; lint has not been claimed as passing.

## Research integrity and tooling

AI-assisted coding and review tools were used during implementation. The researcher directed the research questions and protocol iterations, ran and checked experiments, reviewed outputs, and verified the test suite. The project is not presented as a peer-reviewed publication or a production monitoring system.

## License and citations

The software is MIT-licensed. The UCI dataset is separately licensed CC BY 4.0; the software license does not replace the dataset's attribution requirements. See `CITATION.cff` and the technical report's reference list.
