"""Draw Figure 1 from results/leak_free/final_results_v6.json.

Run from anywhere:  python figures/make_figure1.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results" / "leak_free" / "final_results_v6.json"))
MODELS = [("Qwen2.5-7B-Instruct", "Qwen2.5-7B"), ("granite-3.3-8b-instruct", "Granite-3.3-8B")]
KEYS = list(R[MODELS[0][0]]["theorem1"]["flat_risk"].keys())
A = np.array([float(k) for k in KEYS]) * 100
HC, FC = "#1f5fa8", "#8a8a8a"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
for r, (m, lab) in enumerate(MODELS):
    t, c = R[m]["theorem1"], R[m]["theorem1_ci95"]
    for j, (what, ylabel) in enumerate([("risk", "Realised risk (%)"), ("power", "Correct content released (%)")]):
        ax = axes[r, j]
        for meth, col, mk, name in (("flat", FC, "s", "Flat"), ("hier", HC, "o", "Hierarchical")):
            k = f"{meth}_{what}"
            y = np.array([t[k][q] for q in KEYS]) * 100
            lo = np.array([c[k][q][0] for q in KEYS]) * 100
            hi = np.array([c[k][q][1] for q in KEYS]) * 100
            ax.fill_between(A, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(A, y, color=col, marker=mk, ms=3.5, lw=1.6 if meth == "hier" else 1.1, label=name, zorder=3)
        if what == "risk":
            ax.plot(A, A, ls="--", color="black", lw=0.8, label="Risk = target")
            ax.set_ylim(0, 13)
        else:
            ax.set_ylim(-3, 103)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, 11))
        ax.margins(x=0.04)
        if r == 1:
            ax.set_xlabel("Target level α (%)")
    axes[r, 0].set_title(f"{lab}: mean risk stays below target", loc="left")
    axes[r, 1].set_title(f"{lab}: share released", loc="left")
axes[0, 0].legend(loc="upper left", frameon=False, handlelength=1.8)
for ax, letter in zip(axes.flat, "abcd"):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "figure1.png")
