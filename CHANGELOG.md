# Changelog

## Unreleased

- Completed checksum-pinned baseline, lighting-sensitivity and corrected adaptive-reference reruns in one recorded Python 3.12.16 environment; saved versioned outputs and an independent CSV audit.
- Reconciled refreshed clean Random Forest class-3 recall at 85.38% (111/130) in both runs; the historical 85.38% vs 79.23% discrepancy remains unexplained. Refreshed joint 2-SD lighting sensitivity is 78.46% ± 1.66 pp (LR), 20.77% ± 3.26 pp (RF) and 76.41% ± 4.46 pp (augmented LR).
- Split adaptive-reference reporting into per-window incremental movement (exactly zero when no feature is updated) and cumulative displacement from the initial reference; replaced the v2 movement evidence with v3 outputs while preserving v2 files.
- Verified the final generated-results commit on Python 3.10, 3.11 and 3.12: 85 tests, Ruff, compilation and whitespace checks passed in each matrix job.

- Corrected adaptive-reference movement to separate per-window incremental Wasserstein movement (zero when no feature updates) from cumulative displacement; added zero-update, rejected-chunk and end-window regression coverage. Invalid v2 movement values remain withdrawn; corrected v3 outputs are saved.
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
