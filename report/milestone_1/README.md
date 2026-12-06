# Team T01 — Milestone 1 Report Folder

## Contents
- [`milestone_1_report.md`](milestone_1_report.md) — Complete Milestone 1 report (all 9 required sections: Executive Summary, Dataset & Table 1.1, Architecture & Methods, Protocol, Tables 1.2–1.4 & Figures, Discussion & Limitations, Git Contribution Report, AI-Tool Disclosure, References).
- [`generate_report_assets.py`](generate_report_assets.py) — Reproducible script that generates from `git log --no-merges`:
  - `results/figures/m1_architecture_diagram.png`
  - `results/figures/m1_git_contributions.png` (contributor totals + ISO-weekly commits chart)
  - `report/milestone_1/contribution_summary.csv` (commits, active days, code vs. notebook vs. other line diffs, and main files)
- [`contribution_summary.csv`](contribution_summary.csv) — Machine-generated Git contribution table.

## How to Export PDF & Tag Final Release
1. Export [`milestone_1_report.md`](milestone_1_report.md) to PDF (e.g., VS Code Markdown PDF / Pandoc / Typora).
2. Re-run `python report/milestone_1/generate_report_assets.py` if any additional commits are added before final submission.
3. Tag the final Milestone 1 submission commit on `main`:
   ```bash
   git tag -a m1-final -m "CSE473 Team T01 Milestone 1 final submission"
   git push origin m1-final
   ```
