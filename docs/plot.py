"""Render aggregate development scores from the archived H=10 experiment."""

from pathlib import Path
import matplotlib.pyplot as plt

labels = [
    "Macro · uniform",
    "Macro · blockwise",
    "State · blockwise",
    "State · uniform",
    "Gaussian · macro",
    "Persistence",
]
scores = [1.777723, 1.798299, 1.802839, 1.811378, 2.453910, 2.481386]
fig, ax = plt.subplots(figsize=(9, 3.8))
fig.subplots_adjust(left=0.24, right=0.89, top=0.75, bottom=0.07)
fig.text(
    0.032,
    0.88,
    "How much does conditioning improve the joint forecast?",
    fontsize=16,
    weight="bold",
    color="#162d44",
)
fig.text(
    0.033,
    0.79,
    "Energy score reduction vs. persistence   /   10 observations ahead   /   Development holdout",
    fontsize=11,
    color="#455f79",
)
for i, (label, score) in enumerate(zip(labels, scores)):
    skill = 100 * (1 - score / scores[-1])
    color = ["#007765", "#5c8ca4", "#5c8ca4", "#5c8ca4", "#778397", "#778397"][i]
    ax.barh(-i, skill, height=0.58, color=color)
    ax.text(
        skill + 0.45, -i, f"{skill:.2f}%", va="center", color="#162d44", weight="bold"
    )
ax.set_yticks([-i for i in range(6)], labels, color="#162d44", fontsize=11)
ax.set_xlim(0, 30)
ax.set_xticks([])
ax.tick_params(length=0, pad=10)
ax.spines[:].set_visible(False)
ax.axvline(0, color="#9dabb8")
fig.savefig(Path(__file__).with_name("skill.png"), dpi=160)
