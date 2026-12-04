"""Generate publication-quality comparative and ablation charts from results_fullres/fullres_ablation_and_stress_table.csv."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "results_fullres/fullres_ablation_and_stress_table.csv")
out_dir = ROOT / "results_fullres/charts"
out_dir.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["clean", "low_illumination", "gaussian_noise", "defocus_blur", "low_resolution", "combined_hard"]
SCEN_LABELS = ["Clean\n(960x1440)", "Low\nIllum.", "Gaussian\nNoise", "Defocus\nBlur", "Low\nRes (4x)", "Combined\nHard"]

base = df[df["Variant"] == "baseline"].set_index("Scenario").loc[SCENARIOS]
rob = df[df["Variant"] == "baseline_robaug"].set_index("Scenario").loc[SCENARIOS]
imp = df[df["Variant"] == "improved_full"].set_index("Scenario").loc[SCENARIOS]

# 1. Baseline vs Baseline+RobAug vs WFDENet-Plus across all 6 scenarios (mDice, mIoU, mAUPR)
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
for ax, metric, title in zip(axes, ["mDice", "mIoU", "mAUPR"], ["Mean Dice (%)", "Mean IoU (%)", "Mean AUPR (%)"]):
    x = np.arange(len(SCENARIOS))
    w = 0.27
    b1 = ax.bar(x - w, base[metric], w, label="Baseline WFDENet", color="#4C72B0")
    b2 = ax.bar(x, rob[metric], w, label="Baseline + RobAug", color="#55A868")
    b3 = ax.bar(x + w, imp[metric], w, label="WFDENet-Plus (Full)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS, fontsize=8.5)
    ax.set_ylabel(title, fontweight="bold")
    ax.set_title(f"Full-Res (960x1440) — {metric}", fontweight="bold")
    ax.set_ylim(0, max(base[metric].max(), rob[metric].max(), imp[metric].max()) + 12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    ax.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig(out_dir / "fullres_baseline_vs_improved_scenarios.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 2. Controlled 4-variant ablation progression across all 6 scenarios
VAR_ORDER = ["baseline", "baseline_robaug", "ablation_clahe", "improved_full"]
VAR_LABELS = ["Baseline WFDENet", "Baseline + RobAug (Control)", "+ FOV-LAB-CLAHE", "WFDENet-Plus (Full)"]
colors = ["#4C72B0", "#55A868", "#8172B3", "#DD8452"]

fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(SCENARIOS))
w = 0.19
for i, (var, lbl, col) in enumerate(zip(VAR_ORDER, VAR_LABELS, colors)):
    sub = df[df["Variant"] == var].set_index("Scenario").loc[SCENARIOS]
    bars = ax.bar(x + (i - 1.5) * w, sub["mDice"], w, label=lbl, color=col)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(SCEN_LABELS, fontsize=10)
ax.set_ylabel("Mean Dice (%)", fontweight="bold")
ax.set_title("Controlled Ablation Study (960x1440): mDice (%) Across Clean & Stress-Test Scenarios", fontweight="bold")
ax.set_ylim(0, 76)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig(out_dir / "fullres_ablation_progression_mdice.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 3. Per-lesion (EX, HE, SE, MA) Dice comparison on Clean, Gaussian Noise & Combined Hard
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
lesions = ["EX", "HE", "SE", "MA"]
for ax, scen, stitle in zip(
    axes,
    ["clean", "gaussian_noise", "combined_hard"],
    ["Clean IDRiD (960x1440)", "Gaussian Noise (sigma=20)", "Combined Hard Degradation"],
):
    bv = [base.loc[scen, f"Dice_{c}"] for c in lesions]
    rv = [rob.loc[scen, f"Dice_{c}"] for c in lesions]
    iv = [imp.loc[scen, f"Dice_{c}"] for c in lesions]
    lx = np.arange(len(lesions))
    w = 0.26
    b1 = ax.bar(lx - w, bv, w, label="Baseline", color="#4C72B0")
    b2 = ax.bar(lx, rv, w, label="Base+RobAug", color="#55A868")
    b3 = ax.bar(lx + w, iv, w, label="WFDENet-Plus", color="#DD8452")
    ax.set_xticks(lx)
    ax.set_xticklabels(["EX", "HE", "SE", "MA"], fontsize=10)
    ax.set_ylabel("Per-Lesion Dice (%)", fontweight="bold")
    ax.set_title(stitle, fontweight="bold")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(out_dir / "fullres_per_lesion_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("Full-res charts saved to", out_dir)
