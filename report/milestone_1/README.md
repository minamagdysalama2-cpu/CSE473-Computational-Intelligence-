# Team T01 — Milestone 1 Report Folder

## Contents
- [`milestone_1_report.md`](milestone_1_report.md) — Complete Milestone 1 report (all 9 required sections: Executive Summary, Dataset & Table 1.1, Architecture & Methods, Protocol, Tables 1.2–1.4 & Figures, Discussion & Limitations, Git Contribution Report, AI-Tool Disclosure, References).
- [`generate_report_assets.py`](generate_report_assets.py) — Reproducible script that generates:
  - `results/figures/m1_architecture_diagram.png`
  - `results/figures/m1_git_contributions.png`
  - `report/milestone_1/contribution_summary.csv`
- [`contribution_summary.csv`](contribution_summary.csv) — Machine-generated Git contribution table from `git log --no-merges`.

## How to Refresh Contributions & Export Final PDF (After Member 4 Merges)
1. Re-run the Git contribution generator on `main`:
   ```bash
   python report/milestone_1/generate_report_assets.py
   ```
2. Update the Member 4 row in `milestone_1_report.md` and export `milestone_1_report.md` to PDF (via VS Code Markdown PDF / Pandoc / Typora).
3. Tag the final Milestone 1 submission commit on `main`:
   ```bash
   git tag -a m1-final -m "CSE473 Team T01 Milestone 1 final submission"
   git push origin m1-final
   ```
