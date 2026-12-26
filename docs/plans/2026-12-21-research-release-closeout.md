# Research Release Closeout Implementation Plan

> **For agentic workers:** Use the host's available task-by-task implementation workflow. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Execution status: Completed on 26 December 2026.** The checklist below is preserved as the original implementation plan; it is not a list of remaining tasks. See [the final research release closeout record](../research/release-closeout-record.md) for the acceptance evidence, verification results and remaining scientific limitations.

**Goal:** Close the existing occupancy-sensor-stream project as a reproducible, evidence-bounded exploratory research release without adding new experiments or overstating validation.

**Architecture:** Keep the existing analysis outputs and scientific conclusions frozen. First harden the UCI downloader so the analysed dataset checksum is enforced before any write; then reconcile the research-facing documentation; finally run a repository-wide integrity review and verify the updated GitHub Actions matrix.

**Tech Stack:** Python 3.10+, argparse, hashlib, pathlib, pytest, Ruff, Markdown, GitHub Actions.

## Global Constraints

- Position the work as an exploratory single-room case study using the UCI Room Occupancy Estimation dataset and explicitly simulated sensor perturbations.
- Do not describe it as a field-validated sensor-fault detector, a production monitoring system, a novel detector, or a publication-ready general result.
- Preserve the existing experiment outputs and findings. Do not add synthetic scenarios, tune thresholds, or run new experiments merely to enlarge the project.
- The analysed dataset SHA-256 is `c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c`.
- A checksum mismatch must be rejected before writing or replacing either the CSV or its checksum sidecar. Preserve any existing destination and sidecar on mismatch.
- Accepting a different upstream dataset version must require a separate explicit opt-in; it must not imply permission to overwrite an existing file. `--force` must not bypass checksum verification.
- Keep original full dataset files, ONZZ source, proprietary telemetry, credentials, and identifiable workplace data out of the public repository.
- Do not create a GitHub Release or release tag in this scope.
- Report only environment versions present in the captured manifest. The original analysis environment manifest is not a complete dependency lock; the CI Python matrix is a separate compatibility check.
- The final evidence must retain the limitations: block 8 was already inspected; class 1 is absent from validation and block 8; the released CSV contains no natural missing sensor cells after upstream filtering; the lighting perturbation was label-aligned; monitor performance is direction- and channel-dependent; quiet adaptive monitoring is not a field false-positive rate; no physical fault ground truth or independent multi-building validation exists.

---

### Task 1: Enforce the analysed dataset checksum in the downloader

**Files:**
- Modify: `scripts/download_dataset.py`
- Create: `tests/test_download_dataset.py`

**Interfaces:**
- Existing function: `download(destination: Path, force: bool = False) -> str`.
- Recommended extension: `download(destination: Path, force: bool = False, allow_dataset_version_change: bool = False) -> str`.
- Add module constant: `EXPECTED_DATASET_SHA256 = "c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c"`.
- CLI opt-in: `--allow-dataset-version-change`. Keep `--force` as the independent overwrite permission.
- The return value remains the observed SHA-256 string. The CLI prints an explicit warning when an alternate version is accepted.

- [ ] **Step 1: Add focused failing tests**

Use pytest's `monkeypatch` to replace the module's `urlopen` boundary with a context-managed fake response. Construct small valid CSV-like byte strings and patch `EXPECTED_DATASET_SHA256` to the controlled matching digest for positive tests; do not use the network.

Cover all of these cases:

1. Matching digest: `download` returns the digest, writes the byte-for-byte CSV, and writes the expected `.sha256` sidecar format.
2. Mismatch without opt-in: raises `ValueError` containing both expected and observed hashes; neither destination nor sidecar is created.
3. Mismatch with `force=True`: still raises and leaves pre-existing destination and sidecar bytes unchanged.
4. Explicit alternate-version opt-in: writes the downloaded bytes and their observed digest to the sidecar.
5. Existing destination without `force`: raises `FileExistsError` even when alternate-version opt-in is true.
6. Existing destination with both `force=True` and alternate-version opt-in: replaces the destination and sidecar with the accepted alternate bytes and checksum.

Also assert the destination is not written before the checksum decision. Tests must not contact UCI.

- [ ] **Step 2: Verify the relevant failures**

Run: `python -m pytest tests/test_download_dataset.py -q`

Expected: the new tests fail against the current implementation because it does not compare the observed digest with an expected digest and does not expose the opt-in argument.

- [ ] **Step 3: Implement the minimum behavior**

Keep the existing `Request`, `urlopen`, CSV-header check, and sidecar convention. Preserve the existing early check that refuses an existing destination unless `force=True`. After receiving the bytes and validating the CSV header, calculate SHA-256 and compare it to `EXPECTED_DATASET_SHA256`. If it differs and the opt-in is false, raise a useful `ValueError` that names both hashes and explains the explicit flag; do not write either file. Only after acceptance write the CSV and sidecar.

Add `--allow-dataset-version-change` to argparse and pass it into `download`. If the returned digest differs from the expected digest, print a visible acceptance warning and the observed hash. A version-change opt-in does not imply `--force`; `--force` does not imply version-change opt-in. Preserve the existing return type and default behavior for callers that do not pass the new argument.

- [ ] **Step 4: Verify the focused pass**

Run: `python -m pytest tests/test_download_dataset.py -q`

Expected: all six behavioral cases pass, including preservation of existing files on mismatch and separation of the two CLI permissions.

- [ ] **Step 5: Run the affected integration checks**

Run: `python -m pytest -q` and `ruff check scripts/download_dataset.py tests/test_download_dataset.py`.

Expected: the full existing suite and focused lint pass with no regressions.

- [ ] **Step 6: Commit the passing deliverable**

```bash
git add scripts/download_dataset.py tests/test_download_dataset.py
git commit -m "fix: verify UCI dataset checksum before writing"
```

---

### Task 2: Reconcile research, CI, and reproducibility documentation

**Files:**
- Modify: `README.md`
- Modify: `docs/PROJECT_STATUS.md`
- Modify: `docs/research-showcase.md`
- Modify: `docs/reproducibility.md`
- Modify: `reports/technical-research-report.md`
- Modify: `reports/report-outline.md`

**Interfaces:**
- Downloader documentation must describe the default checksum guard and the separate `--allow-dataset-version-change` and `--force` options introduced in Task 1.
- All scientific metrics, split IDs, row counts, and limitations must remain consistent with the existing technical report and saved result files.
- The verified pre-closeout CI snapshot is main commit `b263b54a30a1444f53e2650d28b593575fdc8063`, workflow run `50795954275`. Do not claim a per-matrix test count unless the corresponding job logs explicitly establish it.

- [ ] **Step 1: Make the documentation edits**

In `docs/PROJECT_STATUS.md`, distinguish the 45-test local Windows result dated 21 December 2026 from the GitHub Actions result. Record that verified run `50795954275` completed successfully across Python 3.10, 3.11, and 3.12, including the pytest and Ruff steps. Do not transfer the local 45-test count to each CI matrix job. Replace the stale statement that Ruff was unavailable as the current verification status; identify it only as a limitation of the earlier local environment if retained.

In `README.md` and `docs/research-showcase.md`, remove stale fixed links to workflow runs `50668343624` and `50669039837`, and remove the unsupported claim that the CI matrix ran exactly 45 tests per Python version. Prefer a stable link to the quality workflow/history and clearly identify the verified pre-closeout run and commit as a dated checkpoint, not as a promise that a fixed run URL will always be the newest run.

In `reports/report-outline.md`, preserve the file but add a prominent archived/superseded notice at the top linking to `reports/technical-research-report.md`. Make clear that the template is retained for history and is not the active report.

In `docs/reproducibility.md` and section 12 of `reports/technical-research-report.md`, state the exact recorded original-analysis environment versions: Python 3.15.3, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, and Matplotlib 3.11.2. State that the manifest does not constitute a complete dependency lock and does not record an exact SciPy version. Explain that project metadata declares minimum dependency versions and that CI checks compatibility on Python 3.10–3.12 separately; neither fact establishes bit-for-bit recreation of the original analysis environment. Update download instructions to explain checksum rejection by default and the explicit alternate-version and overwrite flags.

- [ ] **Step 2: Inspect the documentation diff**

Run: `git diff --check` and inspect the six changed files.

Expected: no whitespace errors; no archived template presented as the active report; no claim that CI ran 45 tests in every matrix job; environment statements distinguish the manifest from CI compatibility checks.

- [ ] **Step 3: Run documentation and repository checks**

Run: `python -m pytest -q` and `ruff check .`.

Expected: tests and repository-wide Ruff checks pass; documentation edits introduce no source changes.

- [ ] **Step 4: Commit the documentation deliverable**

```bash
git add README.md docs/PROJECT_STATUS.md docs/research-showcase.md docs/reproducibility.md reports/technical-research-report.md reports/report-outline.md
git commit -m "docs: reconcile research evidence and reproducibility"
```

---

### Task 3: Perform the final research-integrity and release audit

**Files:**
- Review: all files changed in Tasks 1 and 2
- Review: `.gitignore`, repository file inventory, saved manifests and result summaries
- Verify: `.github/workflows/quality.yml`

**Interfaces:**
- Local verification commands: `python -m pytest -q`, `python -m compileall -q src tests scripts`, and `ruff check .`.
- CI workflow: `.github/workflows/quality.yml`, matrix Python 3.10, 3.11, and 3.12; each job installs `.[dev]`, runs `pytest -q`, then `ruff check .`.

- [ ] **Step 1: Cross-check the claims**

Compare README, showcase, project status, reproducibility guide, and technical report. Confirm the 10,129-row/15-sensor dataset description; 120-second gap definition; train blocks 1–5 (3,390 rows), validation block 6 (1,915), diagnostic block 7 (2,779), and exploratory block 8 (2,045); class-1 absence; class-3 metrics; lighting sensitivity values; targeted/global monitor limitations; and adaptive-reference outcomes. Keep the distinction between distribution shift and physical fault explicit.

- [ ] **Step 2: Audit repository contents**

Inspect the tracked-file inventory and ignore rules. Confirm that the full raw UCI CSV, its local checksum sidecar, ONZZ source, proprietary telemetry, credentials, and identifiable workplace data are not tracked. Confirm the intended small test fixture remains present. Do not remove existing public research outputs or result figures.

- [ ] **Step 3: Run final local verification**

Run, from the repository root:

```bash
python -m pytest -q
python -m compileall -q src tests scripts
ruff check .
git diff --check
```

Expected: each command exits successfully. Record the actual local test count and environment; do not infer a count from CI.

- [ ] **Step 4: Verify the pushed commit in GitHub Actions**

Push the reviewed changes. Fetch the workflow runs for the resulting commit, then inspect the jobs and their step conclusions. Expected: all three Python matrix jobs complete successfully, with both pytest and Ruff steps successful. A submitted commit or a queued workflow is not proof of passing CI.

- [ ] **Step 5: Record the closeout evidence**

In the completion summary, report the final commit SHA, verified CI run URL and matrix result, actual local test/lint outcomes, checksum behavior, and the remaining scientific and reproducibility limitations. Do not create a release tag or GitHub Release.

- [ ] **Step 6: Commit any final audit correction**

If the audit finds a documentation inconsistency, fix only that inconsistency, rerun the affected checks, and commit it separately. Do not broaden scope or add experiments.

---

## Unresolved external conditions

- UCI may replace or revise the upstream dataset. A changed checksum must remain rejected by default; accepting a new version requires deliberate review and an explicit invocation of the alternate-version flag.
- No physical sensor-fault labels or independent multi-building dataset are available in this study, so the current evidence cannot support field-validation or cross-building claims.
