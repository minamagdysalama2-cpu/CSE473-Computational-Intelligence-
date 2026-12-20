# Team T01 — Milestone 2 Report Folder

## Contents
- [`milestone_2_report.md`](milestone_2_report.md) — Complete Milestone 2 report covering Executive Summary, Carried-Over Dataset & Milestone 1 VAE Prerequisite, Step 1–5 Architectures & Objectives, Agreed Hyperparameters & Shared Training Protocol, Results & Interpretation (Tables 1–9 and Figures 1–13), Discussion & Limitations, and References.
- [`generate_report_assets.py`](generate_report_assets.py) — Reproducible script that normalizes Colab/Kaggle run paths and generates:
  - Slide 39 summary tables in `results/milestone_2/tables/` (`table_2_1_classifiers.csv`, `table_2_2_optimizer_summary.csv`, `table_2_2b_manual_adamw_verification.csv`, `table_2_3_generation_comparison.csv`)
  - Slide 40–41 figures in `results/milestone_2/figures/` (`m2_architecture_diagram.png`, `m2_classifier_curves.png`, `m2_optimizer_val_acc_vs_lr.png`, `m2_best_optimizer_curves.png`, `m2_manual_adamw_verification.png`, `m2_vae_prior_vs_fitted_64.png`, `m2_vae_gan_training_curves.png`, `m2_accuracy_vs_synthetic_ratio.png`, `m2_git_contributions.png`)
  - `report/milestone_2/contribution_summary.csv` from `git log --no-merges`
- [`contribution_summary.csv`](contribution_summary.csv) — Machine-generated Git contribution summary across Milestones 1 and 2.

## Local Exported Submission Documents (Git-Ignored Binary Exports)
- `report/milestone_2/milestone_2_report.docx` — Editable Word report matching Milestone 1's cover page, front matter, borders, and typography.
- `report/milestone_2/milestone_2_report.pdf` — Direct 1-to-1 PDF export generated via Microsoft Word.
