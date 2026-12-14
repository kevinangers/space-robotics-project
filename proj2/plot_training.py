"""Training curves for the rb3 runs. Rerun any time: python proj2/plot_training.py"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [("rb3_full", "full", "#2a78d6"), ("rb3_no_heightmap", "no heightmap", "#eb6834"),
        ("rb3_no_history", "no history (stopped)", "#1baf7a"),
        ("rb3_residual", "residual on tuned baseline", "#4a3aa7")]
PANELS = [("return", "Mean episode return (higher is better)", 1),
          ("final_dist", "Final distance to goal, m (lower is better)", 1),
          ("success", "Success rate, % (higher is better)", 100),
          ("vf_loss", "Critic value loss (lower = better predictions)", 1)]
WINDOW = 9                                    # updates, trailing mean

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "axes.titlesize": 12})
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
for run, label, color in RUNS:
    rows = list(csv.DictReader(open(os.path.join(HERE, "out", "runs", run, "log.csv"))))
    hops = np.array([float(r["hops"]) for r in rows]) / 1000
    for ax, (key, title, scale) in zip(axes.flat, PANELS):
        y = np.array([float(r[key]) for r in rows]) * scale
        smooth = np.array([y[max(0, i - WINDOW + 1):i + 1].mean() for i in range(len(y))])
        ax.plot(hops, y, color=color, alpha=0.2, lw=1)
        ax.plot(hops, smooth, color=color, lw=2, label=label)
        ax.set_title(title, loc="left")
    early, late = slice(10, 25), slice(-15, None)
    for key, _, scale in PANELS:
        y = np.array([float(r[key]) for r in rows]) * scale
        if len(y) >= 25:
            print(f"{label:13s} {key:10s} updates 11-25: {y[early].mean():6.2f}   last 15: {y[late].mean():6.2f}")
# goals start 1-3 m away, so about 2 m is what standing still would score
axes[0, 1].axhline(2.0, color="#6b6a66", ls="--", lw=1)
axes[0, 1].text(0.99, 2.05, "about where the rover starts (2 m)", transform=axes[0, 1].get_yaxis_transform(),
                ha="right", va="bottom", color="#52514e", fontsize=9)
for ax in axes[1]:
    ax.set_xlabel("training hops (thousands)")
axes[0, 0].legend(frameon=False, loc="lower right")
fig.tight_layout()
out = os.path.join(HERE, "out", "plots", "training_curves.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200)
print("wrote", out)
