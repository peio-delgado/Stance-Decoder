import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


models = ["Mistral fine-tuned", "RoBERTa (encoder)", "Mistral zero-shot"]

trump_vals = [0.85, 0.85, 0.70]
biden_vals = [0.79, 0.75, 0.83]
bernie_vals = [0.73, 0.67, 0.78]


colors = {
    "Trump": "#212A7A",  # Dark Blue
    "Biden": "#72B0C6",  # Soft Blue
    "Bernie": "#CCE8BE",  # Light Green
}

x = np.arange(len(models))  # Label locations
width = 0.25  # Width of each individual bar

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

rects1 = ax.bar(
    x - width, trump_vals, width, label="Trump (in-target)", color=colors["Trump"]
)
rects2 = ax.bar(
    x, biden_vals, width, label="Biden (cross-target)", color=colors["Biden"]
)
rects3 = ax.bar(
    x + width,
    bernie_vals,
    width,
    label="Bernie (cross-target)",
    color=colors["Bernie"],
)

ax.set_ylabel("Macro F1", fontsize=12, labelpad=10)
ax.set_title(
    "In-target vs Cross-target Performance\n(test on target shown; all trained on Trump)",
    fontsize=14,
    pad=15,
    weight="bold",
)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(0.45, 0.95)  # Set bounds nicely showing the data variance

ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#E0E0E0", zorder=0)
ax.set_axisbelow(True)

ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7)


def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(
            f"{height:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 4),  # 4 points vertical offset
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
        )


autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

ax.legend(loc="lower right", framealpha=0.9, fontsize=10)

plt.tight_layout()
plt.show()
