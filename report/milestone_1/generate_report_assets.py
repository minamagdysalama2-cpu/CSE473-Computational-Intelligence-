"""Generate Milestone 1 report visual assets directly from repository code & Git history.

Produces:
1. `results/figures/m1_architecture_diagram.png` — ConvVAE + Milestone 1 classifier heads diagram.
2. `results/figures/m1_git_contributions.png` — Team T01 commit & weekly-activity chart from `git log`.
3. `report/milestone_1/contribution_summary.csv` — Machine-generated Git contribution table.

Usage:
    python report/milestone_1/generate_report_assets.py
"""

from __future__ import annotations

import csv
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "results" / "figures"
REPORT_DIR = REPO_ROOT / "report" / "milestone_1"

# Canonical mapping consolidating duplicate local/GitHub author strings for the same student.
AUTHOR_ALIASES = {
    "Mina-PLC": "Mina Magdy Salama (Member 1)",
    "Mina Magdy Salama 2200208": "Mina Magdy Salama (Member 1)",
    "Belal": "Belal Nasr (Member 2)",
    "Abanoub Medhat": "Abanoub Medhat (Member 3)",
    "Remon Hanna": "Remon Hanna (Member 4)",
}

CODE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTENSIONS = {".ipynb"}

COAUTHOR_PATTERN = re.compile(r"Co-authored-by:\s*([^<\n]+?)\s*<([^>\n]+)>", re.IGNORECASE)


def _canonical_author(raw_name: str) -> str:
    cleaned = raw_name.strip()
    return AUTHOR_ALIASES.get(cleaned, cleaned)


def draw_architecture_diagram(output_path: Path) -> Path:
    """Draw a publication-grade ConvVAE + Milestone 1 Classification architecture diagram."""
    fig, ax = plt.subplots(figsize=(16, 8.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EEF4FB", ec="#2B5B84", lw=1.6, fontsize=8.8, bold_first=True):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(rect)
        lines = text.split("\n")
        if bold_first and len(lines) > 1:
            ax.text(
                x + w / 2,
                y + h - 0.24,
                lines[0],
                ha="center",
                va="top",
                fontsize=fontsize + 0.4,
                fontweight="bold",
                color="#102A43",
            )
            ax.text(
                x + w / 2,
                y + h / 2 - 0.14,
                "\n".join(lines[1:]),
                ha="center",
                va="center",
                fontsize=fontsize - 0.2,
                color="#243B53",
                linespacing=1.28,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                text,
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="bold" if bold_first else "normal",
                color="#102A43",
                linespacing=1.25,
            )

    def arrow(x1, y1, x2, y2, color="#334E68", style="->", lw=1.6, rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle=style,
                color=color,
                lw=lw,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )

    # Title
    ax.text(
        8.0,
        8.48,
        "Team T01 — Milestone 1 Architecture: ConvVAE (D=128) & Downstream Classifiers",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#102A43",
    )

    # Section A container: ConvVAE
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.25, 4.45),
            15.5,
            3.65,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor="#F8FAFC",
            edgecolor="#BCCCDC",
            linewidth=1.3,
            linestyle="--",
        )
    )
    ax.text(
        0.5,
        7.85,
        "A. Selected Convolutional VAE (vae_latent_128: D=128, β=1.0, 10-epoch KL warm-up, ~20.1M total params)",
        fontsize=10.2,
        fontweight="bold",
        color="#2B5B84",
    )

    # Top flow boxes
    box(0.45, 5.45, 1.85, 1.55, "Input Image\n[B, 3, 64, 64]\nfloat32 in [0, 1]\n(Unlabelled TRAIN)", fc="#FFF7ED", ec="#C05621")
    box(2.65, 5.10, 3.15, 2.25, "ConvVAEEncoder (4 stages)\n64×32×32 → 128×16×16\n→ 256×8×8 → 512×4×4\nEach stage: Conv4×4(s=2)\n+ BN + SiLU + ResBlock\nFlatten → 8,192", fc="#EBF8FF", ec="#2B6CB0")
    box(6.15, 6.20, 1.75, 1.15, "fc_logvar\n8,192 → 128\nclamp [-12, 12]", fc="#E6FFFA", ec="#2C7A7B")
    box(6.15, 4.80, 1.75, 1.15, "fc_mu\n8,192 → 128\nμ ∈ R¹²⁸", fc="#E6FFFA", ec="#2C7A7B")
    box(8.25, 5.45, 2.10, 1.55, "Reparameterize\nz = μ + σ ⊙ ε (train)\nz = μ (eval / probes)\nz ∈ R¹²⁸", fc="#FAF5FF", ec="#6B46C1")
    box(10.70, 5.10, 2.95, 2.25, "ConvVAEDecoder (4 stages)\nfc_in: 128 → 8,192 (512×4×4)\nUpsample(×2, nearest)\n+ Conv3×3 + BN + SiLU\n+ ResBlock (4→8→16→32→64)\n+ Conv3×3 + Sigmoid", fc="#EBF8FF", ec="#2B6CB0")
    box(13.95, 5.45, 1.60, 1.55, "Reconstruction\n[B, 3, 64, 64]\nin [0, 1]\nMSE + β·KL\n(float32 loss)", fc="#FFF7ED", ec="#C05621")

    arrow(2.30, 6.22, 2.65, 6.22)
    arrow(5.80, 6.65, 6.15, 6.77)
    arrow(5.80, 5.65, 6.15, 5.38)
    arrow(7.90, 6.77, 8.25, 6.42)
    arrow(7.90, 5.38, 8.25, 6.02)
    arrow(10.35, 6.22, 10.70, 6.22)
    arrow(13.65, 6.22, 13.95, 6.22)

    # Section B container: Downstream Classifiers
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.25, 0.35),
            15.5,
            3.75,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor="#F8FAFC",
            edgecolor="#BCCCDC",
            linewidth=1.3,
            linestyle="--",
        )
    )
    ax.text(
        0.5,
        3.82,
        "B. Milestone 1 Classification Models (Shared 10-Class Output, Team T01 Label Order 0–9, VAL Macro-F1 Early Stopping)",
        fontsize=10.2,
        fontweight="bold",
        color="#2B5B84",
    )

    box(
        0.50,
        0.70,
        3.40,
        2.75,
        "1. Linear Probe (Frozen μ)\nInput: cached μ ∈ R¹²⁸\nLinear(128 → 10)\nTrainable params: 1,290\nVAL: 44.35% | TEST: 37.40%\n10% TEST: 32.53 ± 0.50%",
        fc="#F0FFF4",
        ec="#2F855A",
    )
    box(
        4.20,
        0.70,
        3.40,
        2.75,
        "2. MLP Probe (Frozen μ)\nInput: cached μ ∈ R¹²⁸\n128 → 256 → ReLU\n→ Dropout(0.2) → 10\nTrainable params: 35,594\nVAL: 50.12% | TEST: 45.80%",
        fc="#F0FFF4",
        ec="#2F855A",
    )
    box(
        7.90,
        0.70,
        3.75,
        2.75,
        "3 & 4. End-to-End Encoder Classifiers\nConvVAEEncoder (fc_logvar frozen)\n→ Dropout(0.2) → Linear(128 → 10)\nTrainable params: 10.08M\n• Finetuned VAE: TEST 82.20%\n• Scratch Baseline (Best M1): TEST 86.60%",
        fc="#EBF8FF",
        ec="#2B6CB0",
    )
    box(
        11.95,
        0.70,
        3.55,
        2.75,
        "5. Pretrained Reference\nImageNet-1k ResNet-18\nInput resized to 224×224\nTrainable params: 11.18M\nOptimistic upper reference\nTEST only: 96.80% (F1 0.9676)",
        fc="#FFF5F5",
        ec="#C53030",
    )

    # Connecting arrows cleanly exiting bottom of Section A (zero overlap with boxes!)
    arrow(7.02, 4.80, 2.20, 3.45, color="#2F855A", lw=1.6, rad=0.08)
    arrow(7.02, 4.80, 5.90, 3.45, color="#2F855A", lw=1.6, rad=0.0)
    arrow(4.22, 5.10, 9.75, 3.45, color="#2B6CB0", lw=1.6, rad=-0.06)
    ax.text(
        4.65,
        4.26,
        "Frozen posterior mean μ",
        fontsize=8.2,
        color="#2F855A",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
    )
    ax.text(
        8.65,
        4.26,
        "Encoder weights / architecture",
        fontsize=8.2,
        color="#2B6CB0",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _classify_path(path_str: str) -> str:
    ext = Path(path_str.strip()).suffix.lower()
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in NOTEBOOK_EXTENSIONS:
        return "notebook"
    return "other"


def generate_git_contribution_assets(
    figure_path: Path,
    csv_path: Path,
) -> dict[str, dict[str, int]]:
    """Parse `git log --no-merges` on HEAD and generate full contribution CSV + weekly chart."""
    raw = subprocess.check_output(
        [
            "git",
            "log",
            "--no-merges",
            "--date=short",
            "--format=<<<COMMIT>>>%n%H|%an|%ae|%ad%n%B",
            "HEAD",
        ],
        cwd=str(REPO_ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    commits_by_author: Counter[str] = Counter()
    coauthored_by: Counter[str] = Counter()
    dates_by_author: defaultdict[str, set[str]] = defaultdict(set)
    commits_by_week: defaultdict[str, Counter[str]] = defaultdict(Counter)
    first_date: dict[str, str] = {}
    last_date: dict[str, str] = {}

    for block in raw.split("<<<COMMIT>>>"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].split("|")
        if len(header) < 4:
            continue
        _sha, raw_name, _email, date_str = header[0], header[1], header[2], header[3]
        author = _canonical_author(raw_name)
        commits_by_author[author] += 1
        dates_by_author[author].add(date_str)
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        iso_year, iso_week, _ = dt.isocalendar()
        week_label = f"{iso_year}-W{iso_week:02d}"
        commits_by_week[week_label][author] += 1
        if author not in first_date or date_str < first_date[author]:
            first_date[author] = date_str
        if author not in last_date or date_str > last_date[author]:
            last_date[author] = date_str

        body = "\n".join(lines[1:])
        for match in COAUTHOR_PATTERN.finditer(body):
            raw_co_name = match.group(1).strip()
            raw_co_email = match.group(2).strip().lower()
            if "copilot" in raw_co_name.lower() or "[bot]" in raw_co_name.lower() or "copilot" in raw_co_email:
                continue
            co_name = _canonical_author(raw_co_name)
            if co_name != author:
                coauthored_by[co_name] += 1

    # Split numstat counts by course-brief category: code vs notebooks vs other files
    numstat_raw = subprocess.check_output(
        ["git", "log", "--no-merges", "--format=<<<A>>>%an", "--numstat", "HEAD"],
        cwd=str(REPO_ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stats_by_author: defaultdict[str, Counter[str]] = defaultdict(Counter)
    files_by_author: defaultdict[str, Counter[str]] = defaultdict(Counter)
    cur_author = ""
    for line in numstat_raw.splitlines():
        if line.startswith("<<<A>>>"):
            cur_author = _canonical_author(line[len("<<<A>>>") :])
            continue
        parts = line.split("\t")
        if len(parts) == 3 and cur_author:
            add_s, del_s, file_path = parts[0], parts[1], parts[2]
            cat = _classify_path(file_path)
            files_by_author[cur_author][file_path] += 1
            if add_s.isdigit() and del_s.isdigit():
                stats_by_author[cur_author][f"{cat}_added"] += int(add_s)
                stats_by_author[cur_author][f"{cat}_deleted"] += int(del_s)

    all_authors = sorted(
        set(commits_by_author.keys()) | set(coauthored_by.keys()),
        key=lambda a: (-commits_by_author[a], -coauthored_by[a], a),
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int]] = {}
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "contributor",
                "direct_commits",
                "coauthored_commits",
                "active_days",
                "code_lines_added",
                "code_lines_deleted",
                "notebook_lines_added",
                "notebook_lines_deleted",
                "other_lines_added",
                "other_lines_deleted",
                "main_files",
                "first_commit_date",
                "last_commit_date",
            ],
        )
        writer.writeheader()
        for a in all_authors:
            top_areas = []
            for p_str, _ in files_by_author[a].most_common():
                area = "/".join(Path(p_str).parts[:3]) if len(Path(p_str).parts) >= 3 else p_str
                if (
                    area not in top_areas
                    and "m3_github_results" not in area
                    and "milestone_2" not in area
                    and not area.startswith("src/milestone_1/")
                ) or (
                    area.startswith("src/milestone_1/") and area not in top_areas
                ):
                    if "m3_github_results" not in area and "milestone_2" not in area:
                        top_areas.append(area)
                if len(top_areas) >= 5:
                    break
            st = stats_by_author[a]
            row = {
                "contributor": a,
                "direct_commits": commits_by_author[a],
                "coauthored_commits": coauthored_by[a],
                "active_days": len(dates_by_author[a]),
                "code_lines_added": st["code_added"],
                "code_lines_deleted": st["code_deleted"],
                "notebook_lines_added": st["notebook_added"],
                "notebook_lines_deleted": st["notebook_deleted"],
                "other_lines_added": st["other_added"],
                "other_lines_deleted": st["other_deleted"],
                "main_files": "; ".join(top_areas),
                "first_commit_date": first_date.get(a, ""),
                "last_commit_date": last_date.get(a, ""),
            }
            writer.writerow(row)
            summary[a] = {
                "direct_commits": commits_by_author[a],
                "coauthored_commits": coauthored_by[a],
                "active_days": len(dates_by_author[a]),
                "code_added": st["code_added"],
                "code_deleted": st["code_deleted"],
            }

    # Plot 2-panel chart: commits by contributor + weekly commits per member
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    y_pos = np.arange(len(all_authors))
    direct_vals = [commits_by_author[a] for a in all_authors]
    co_vals = [coauthored_by[a] for a in all_authors]

    axes[0].barh(y_pos, direct_vals, color="#2B6CB0", label="Direct commits")
    axes[0].barh(y_pos, co_vals, left=direct_vals, color="#63B3ED", label="Co-authored commits")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(all_authors, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Non-Merge Commits")
    axes[0].set_title("Git Commits by Contributor (from git log)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x", alpha=0.3)
    max_total = max([d + c for d, c in zip(direct_vals, co_vals)], default=1)
    axes[0].set_xlim(0, max_total * 1.28)
    for idx, (d_v, c_v) in enumerate(zip(direct_vals, co_vals)):
        lbl = f"{d_v}" + (f" (+{c_v} co-auth)" if c_v > 0 else "")
        axes[0].text(d_v + c_v + 0.35, idx, lbl, va="center", fontsize=8.5, fontweight="bold")

    weeks_sorted = sorted(commits_by_week.keys())
    x_pos = np.arange(len(weeks_sorted))
    palette = ["#2B6CB0", "#805AD5", "#2F855A", "#DD6B20", "#D53F8C"]
    n_auth = max(1, len(all_authors))
    width = min(0.18, 0.72 / n_auth)
    max_week_val = 1
    for i, a in enumerate(all_authors):
        vals = [commits_by_week[w][a] for w in weeks_sorted]
        max_week_val = max(max_week_val, max(vals, default=0))
        offset = (i - (n_auth - 1) / 2.0) * width
        bars = axes[1].bar(
            x_pos + offset,
            vals,
            width=width * 0.92,
            color=palette[i % len(palette)],
            label=a,
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.25,
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(weeks_sorted, fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, max_week_val + 2.5)
    axes[1].set_ylabel("Non-Merge Commits")
    axes[1].set_title("Weekly Commits per Member (ISO Week)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Team T01 Git Contribution Audit (Generated {datetime.now().strftime('%Y-%m-%d')})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    arch = draw_architecture_diagram(FIGURES_DIR / "m1_architecture_diagram.png")
    summary = generate_git_contribution_assets(
        FIGURES_DIR / "m1_git_contributions.png",
        REPORT_DIR / "contribution_summary.csv",
    )
    print(f"Saved architecture diagram: {arch}")
    print(f"Saved Git contribution chart & CSV: {summary}")


if __name__ == "__main__":
    main()
