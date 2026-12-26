# Contributing and Reproducing

This is a research project. Contributions should preserve reproducibility and avoid unsupported claims.

## Before changing code

1. Read `docs/specs/2026-12-20-sensor-robustness-design.md`.
2. Read `docs/research/dataset-card.md` and `docs/research/literature-notes.md`.
3. Add or update a test before changing behavior.

## Local checks

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

## Full experiment

```bash
python scripts/download_dataset.py
python -m sensor_trust audit --data data/raw/Occupancy_Estimation.csv
python -m sensor_trust run --data data/raw/Occupancy_Estimation.csv --output-dir results
```

## Research integrity rules

- Do not commit the raw dataset unless its license and redistribution conditions are checked. The default `.gitignore` excludes it.
- Do not add `Date`, `Time`, target-derived information or future observations to model predictors.
- Fit all transformations on training data only.
- Block 8 is an already-inspected exploratory chronological holdout, not a pristine test set. Do not use it for further model selection; new generalisation claims require a separately reserved stream or independent site.
- Label synthetic corruption as simulated.
- Report negative results, uncertainty and limitations.
- Never invent or round results to improve the narrative.
