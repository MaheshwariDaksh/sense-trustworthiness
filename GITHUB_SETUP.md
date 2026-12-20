# Publishing this project to GitHub

This bundle is prepared as a GitHub-ready repository. A remote repository has **not** been created or pushed by this package operation. The connected GitHub tool in this workflow does not expose a repository-creation action, so create an empty repository in your GitHub account first.

## Before publishing

1. Review `README.md`, `reports/technical-research-report.md`, and `docs/application/rc-trust-research-statement.md`.
2. Confirm author details and the statement's preferred internship windows.
3. Keep `data/raw/Occupancy_Estimation.csv` out of Git. It is excluded by `.gitignore`; download it locally using the script.
4. Do not add ONZZ proprietary source code, internal datasets, credentials, or employer-specific confidential details.
5. The code is MIT-licensed. The UCI dataset is separately licensed CC BY 4.0; cite it and do not imply that the code license changes the dataset license.

## Create and push

Create an empty repository named `sensor-trustworthiness-research` at https://github.com/new. Choose public visibility only after reviewing every file and confirming there is no private or employer-owned material.

From the extracted project directory in PowerShell:

```powershell
git init
git add .
git status --short
# Inspect the staged file list. Confirm data/raw and .venv are absent.
git commit -m "Initial reproducible sensor trustworthiness study"
git branch -M main
git remote add origin https://github.com/maheshwaridaksh35/sensor-trustworthiness-research.git
git push -u origin main
```

If you choose a different repository name or owner, change the remote URL accordingly. Do not run `git add -f` on the raw CSV.

## Suggested release tag

After publication and final review:

```powershell
git tag -a v0.1.0 -m "Exploratory research release"
git push origin v0.1.0
```
