# Changelog

## Unreleased

- Corrected adaptive-reference movement to use normalized empirical Wasserstein distance; added zero-update and rejected-chunk regression coverage and withdrew invalid v2 movement values pending rerun.
- Unified baseline and lighting-sensitivity model fitting, fixed the Random Forest worker count at one, and expanded experiment environment metadata to include SciPy.

- Tightened source attribution and related-work comparisons, reconciled the dataset's four-day source description with the seven calendar dates in the released CSV, and removed stale whole-day/untouched-holdout guidance.
- Added regression coverage for the seven-row update chunk created by the adaptive monitor's end-aligned final window.

- Added an interpretable, label-blind anomaly comparison using robust z-score, Isolation Forest, PCA reconstruction and pairwise affine-invariant monitors.
- Added a predeclared chronological protocol, 10-replicate synthetic study, calibration diagnostics, explanation examples and regenerated result artifacts.
- Separated native continuous anomaly scores from the shared binary missingness alert; clarified that episode overlap is not sustained detection.
- Hardened the UCI downloader to enforce the analysed dataset checksum before writing files, with separate opt-ins for dataset-version changes and overwriting.
- Reconciled research, reproducibility and application documentation with the expanded exploratory scope and its limitations.


## 0.1.0 — 2026-12-21

- Consolidated the supervised robustness, temporal-shift, lighting-sensitivity, label-blind monitoring and adaptive-reference studies.
- Added a technical research report, final study protocol, reproducibility guide and RC Trust application materials.
- Included the original CSV outputs, run manifests and figures used in the report; excluded raw sensor dataset and local environments.
- Updated repository metadata and README for a GitHub-ready exploratory research release.
- Verified 45 tests passing and Python source/test/script compilation.
