# Research Release Closeout Record

**Project:** `sense-trustworthiness`\
**Closeout date:** 27 December 2026\
**Repository:** [MaheshwariDaksh/sense-trustworthiness](https://github.com/MaheshwariDaksh/sense-trustworthiness)\
**Status:** Bounded exploratory research release closed; further scientific validation remains future work.

## 1. Scope closed

This closeout completes the existing UCI Room Occupancy Estimation study as a reproducible, evidence-bounded, single-room research project. It does not turn the work into a field-validated sensor-fault detector, production monitoring service, novel anomaly-detection method or peer-reviewed publication.

The scope deliberately excludes a new dataset, additional synthetic scenarios, further threshold tuning, new detector development, ONZZ source or telemetry, a GitHub Release and a release tag. The public research alignment is a fit analysis based on published group work; it is not professor endorsement, supervision or an assignment brief.

## 2. Acceptance evidence

### Dataset identity and download safety

- Analysed source: UCI Room Occupancy Estimation, DOI [10.24432/C5P605](https://doi.org/10.24432/C5P605), licensed CC BY 4.0.
- Analysed file: 10,129 rows and 15 measured sensor features; timestamps are used for chronology, and the derived `S5_CO2_Slope` is excluded.
- Expected SHA-256: `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- `scripts/download_dataset.py` validates the CSV header and observed digest before writing the CSV or sidecar. A mismatch is rejected by default with expected and observed digests in the error.
- `--allow-dataset-version-change` explicitly permits a reviewed upstream version change; `--force` separately permits replacing an existing destination. Neither flag implies the other, and `--force` does not bypass checksum validation.
- `tests/test_download_dataset.py` contains seven deterministic, network-free tests for the analysed digest, write/sidecar behavior, mismatch rejection, preservation of existing files, opt-in behavior and CLI warning.

### Reproducible studies and evidence

The repository retains the original supervised robustness work and the documented supplementary label-blind comparisons, including the negative finite-state transition pilot. Source scripts, protocols, manifests, tabular results and figures are present. The raw UCI CSV is not redistributed.

The final finite-state pilot remains a negative exploratory result: the v2 reference state support counts are 61, 1 and 1, and only 0–1 of 10 selected synthetic placements per scenario triggered a candidate alert at onset. This result does not disprove state-transition-aware methods; it shows that this one-room reference history and the tested median/IQR representation do not support a credible three-state model.

### Documentation and reproducibility

- README, project status, research showcase, reproducibility guide and technical report describe the same dataset, split design, findings and limitations.
- `reports/report-outline.md` is preserved as an explicitly archived historical template; it is not the active report.
- The recorded original-analysis environment is Python 3.15.3, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and Matplotlib 3.11.2. The manifest is not a complete dependency lock and does not record an exact SciPy version.
- CI checks Python 3.10, 3.11 and 3.12 compatibility separately; that matrix does not recreate the original analysis environment bit-for-bit.

### Repository integrity

- The complete raw UCI CSV and checksum sidecar are excluded from Git. The `data/raw/` directory is now ignored as a whole so other raw file types are not accidentally added.
- Targeted repository searches found no `AHU9.parquet` or known raw AHU dataset file, no ONZZ source or workplace telemetry, and no matches for the checked common credential/key patterns. ONZZ references found by search are defensive scope notes, not source or data.
- This was a targeted repository-content review, not a claim that a separate third-party secret-scanning certification was run. The small test fixture and generated research outputs remain in the repository.

## 3. Verification record

### Full-data research workflow

[Workflow run #19](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51410424029) completed successfully on the state-transition research branch before merge. Its steps for the complete test suite, Ruff, checksum-verified dataset download, interpretable anomaly study, finite-state transition study, output artifact upload and result publication all completed successfully. The generated result directories are included on `main`.

### Main-branch quality matrix at the start of this correction cycle

[GitHub Actions run #116](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51941111488) completed successfully on base commit `5ab4044f45f961ccaeeeece10472f7158ca6e4cc`. It is historical baseline evidence; it does not verify the subsequent correction-branch changes:

| Python | Pytest | Ruff |
|---|---:|---|
| 3.10 | 80 passed | Passed |
| 3.11 | 80 passed | Passed |
| 3.12 | 80 passed | Passed |

### Final academic-correction branch verification

The final review branch head `1baee5d1740590207d551714c0d93b95c4fd78c1` completed [GitHub Actions PR run #171](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/51985995004) successfully:

| Python | Pytest | Ruff |
|---|---:|---|
| 3.10 | 83 passed | Passed |
| 3.11 | 83 passed | Passed |
| 3.12 | 83 passed | Passed |

This is the current verification for the academic-correction branch; it does not represent a merge to `main`. [PR #5](https://github.com/MaheshwariDaksh/sense-trustworthiness/pull/5) remains open and unmerged for human review.
### Historical local verification

The 21 December 2026 Windows research log records 45 tests passed and successful source/test/script compilation. Ruff was unavailable in that local environment at the time. This is retained as historical context and is not presented as the current CI result. A separate local full-suite run was not performed as part of this remote audit. The current academic-correction branch was verified by the GitHub Actions matrix above; no local checkout or local test execution is claimed.

## 4. Scientific limitations that remain

These limitations are not hidden or treated as completed validation:

- The dataset represents one room and one released CSV; no independent multi-room or multi-building validation exists.
- There are no verified physical sensor-fault labels. Synthetic perturbations are controlled sensitivity tests, not observed hardware faults.
- The block-5 suffix is not verified fault-free and block 6 has unknown fault status; their alert burden is not a field false-positive rate.
- Block 8 has already been inspected and is not a pristine final holdout.
- Class 1 is absent from validation and block 8; its future-block performance is unevaluated.
- The class-aligned lighting perturbation is outcome-conditioned, not prospective label-blind fault detection.
- The global monitor missed the tested light-only changes; targeted sensitivity was direction- and channel-dependent.
- The conservative adaptive policy did not outperform the fixed reference in the four tested scenarios; a quiet alert channel alone does not establish safe adaptation.

## 5. Final disposition

**The defined exploratory research release is closed.** Further progress that materially strengthens the scientific claims requires new evidence—especially independent room/building streams, verified healthy periods and known physical fault interventions. Adding more synthetic variants to the current one-room dataset would not resolve those limitations and was intentionally excluded from this closeout.

No CV, application form or supervisor outreach materials are included in this project closeout.


## Historical checkpoint — 27 December 2026 (superseded by the 28 December closeout)

A subsequent independent audit found that the adaptive-reference movement metric could be positive when the reference had not been updated. The metric compared the original sample order with a sorted-quantile representation. The implementation now uses normalized empirical one-dimensional Wasserstein distance; tests cover zero movement without updates and expected movement after a rejected chunk followed by an accepted chunk.

The corrected source passed 84 tests and Ruff on Python 3.10, 3.11 and 3.12 in [quality workflow run #193](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52070947435), on code snapshot `40eab895bc1c948ad3a650d53c9bd0d42b242764`. The run's three matrix jobs each passed all 84 tests and Ruff. Existing adaptive v2 movement values and the movement figure are withdrawn; the old output folder is preserved with a results notice. The detector alert/detection counts are unaffected by this reporting-only metric defect.

The same audit found inconsistent saved clean Random Forest class-3 recalls: 85.38% (111/130) in the baseline artifact and 79.23% (103/130) in the lighting artifact. The model factory and fit helper have since been unified and the runtime environment is now recorded by both runners, but the historical values are not reconciled. The baseline and lighting studies must be rerun from the checksum-pinned dataset in one environment. The corrected adaptive study must likewise be rerun to a new `results-adaptive-reference-v3/` directory.

At the 27 December checkpoint, these full-data reruns were not yet completed; that status was superseded by the 28 December closeout below. PR #5 remains an open review branch and must not be merged or presented as academically reviewed solely on the basis of this source-level correction and CI run.


## 28 December 2026 — Dataset-dependent correction closeout

The pending reruns recorded in the 27 December note were completed using the checksum-pinned UCI CSV. The three studies ran in one Python 3.12.16 environment (NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1, Matplotlib 3.11.2). The raw CSV SHA-256 was `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`; it remained git-ignored and was not committed.

- Baseline outputs: `results-baseline-v2/`.
- Lighting sensitivity outputs: `results-lighting-sensitivity-v2/`.
- Corrected adaptive-reference outputs: `results-adaptive-reference-v3/`, including `rerun_audit.json`.
- The two refreshed clean RF studies agree at 111/130 class-3 validation rows (85.38%). The historical 85.38% vs 79.23% discrepancy is not reproduced; its cause remains unexplained. Under the combined 2-SD light shift, refreshed RF recall is 20.77% ± 3.26 pp (24, 33 and 24 correct out of 130 across the three onset placements); clean-to-shift decline is 64.62 pp. LR and augmented LR recall are 78.46% ± 1.66 pp and 76.41% ± 4.46 pp.
- Adaptive v3 distinguishes per-window incremental movement from cumulative displacement from the initial reference. Independent audit of 2,117 window/policy rows found 860 rows with no accepted feature updates and zero movement-invariant violations. Maximum cumulative displacement across the four Q95 synthetic scenarios was 0.000 SD for fixed, 0.134 for guarded α=.01/gate=.25, 0.483 for α=.02/gate=.50, 1.100 for α=.05/gate=.75, and 3.410 for unguarded adaptation. These figures are descriptive of the selected synthetic scenarios, not field policy guarantees. The invalid v2 movement values remain withdrawn and v2 files preserved.
- Final checksum-pinned workflow [#52125905695](https://github.com/MaheshwariDaksh/sense-trustworthiness/actions/runs/52125905695) completed the reruns, CSV audit and publication. The generated-results commit `16f6830aed161c426a990c092feba5139e5d8f51` passed 85 tests, Ruff, compileall and whitespace checks on Python 3.10, 3.11 and 3.12.
- PR #5 remains open and unmerged. This closes the specified rerun and evidence tasks; it does not establish field validation, physical fault diagnosis, cross-building generalisation or peer-reviewed status.
