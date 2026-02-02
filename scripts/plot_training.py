from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Path to the CSV
csv_path = Path("runs/beam_trainer_20260109_213000 copy/training_metrics.csv")
output_path = csv_path.parent / "training_curve_nice.png"

# Load data
df = pd.read_csv(csv_path)

# Setup plot with a nice style
plt.style.use("seaborn-v0_8-darkgrid")
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

# Plot val_loss (all epochs including 0)
val_mask = df["val_loss"].notna()
ax.plot(
    df.loc[val_mask, "epoch"],
    df.loc[val_mask, "val_loss"],
    marker="o",
    linewidth=2,
    markersize=8,
    color="#2ecc71",
    label="Validation",
)

# Plot train_loss (starts from epoch 1)
train_mask = df["train_loss"].notna()
ax.plot(
    df.loc[train_mask, "epoch"],
    df.loc[train_mask, "train_loss"],
    marker="s",
    linewidth=2,
    markersize=8,
    color="#e74c3c",
    label="Train",
)

# Labels and title
ax.set_xlabel("Epoch", fontsize=12, fontweight="medium")
ax.set_ylabel("Loss (Success Rate %)", fontsize=12, fontweight="medium")
ax.set_title("Beam 2 Training Progress V2", fontsize=14, fontweight="bold", pad=15)

# Set x-axis to show only integer epochs
ax.set_xticks(df["epoch"].values)

# Set fixed y-axis scale
ax.set_ylim(30, 60)

# Legend
ax.legend(loc="best", fontsize=11, frameon=True, fancybox=True, shadow=True)

# Tight layout and save
plt.tight_layout()
plt.savefig(output_path, bbox_inches="tight", facecolor="white")
plt.close()

print(f"Plot saved to: {output_path}")
