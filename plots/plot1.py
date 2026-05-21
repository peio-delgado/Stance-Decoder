import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

data = {
    "Trump": [0.85, 0.70, 0.72, 0.72, 0.67, 0.68, 0.85],
    "Biden": [0.75, 0.83, 0.81, 0.74, 0.80, 0.77, 0.79],
    "Bernie": [0.67, 0.78, 0.77, 0.76, 0.76, 0.74, 0.73],
}

models = [
    "RoBERTa (encoder)",
    "Mistral zero-shot",
    "Mistral few-shot k=1",
    "Mistral few-shot k=3",
    "Mistral few-shot k=6",
    "Mistral few-shot k=9",
    "Mistral fine-tuned",
]

df = pd.DataFrame(data, index=models)

colors = ["#CCE8BE", "#72B0C6", "#212A7A"]
custom_cmap = LinearSegmentedColormap.from_list("custom_gradient", colors, N=256)

plt.figure(figsize=(8, 6), dpi=150)
ax = sns.heatmap(
    df,
    annot=True,  # Displays the scores inside the cells
    fmt=".2f",  # Keeps decimal formatting clean
    cmap=custom_cmap,
    linewidths=0.5,
    cbar_kws={"label": "Macro F1 Score"},
    annot_kws={"size": 11, "weight": "bold"},
)

plt.title("Macro F1 by model and target", fontsize=14, pad=15, weight="bold")
plt.xlabel("Target", fontsize=12, labelpad=10)
plt.ylabel("Model", fontsize=12, labelpad=10)

# Clean up axis ticks alignment
plt.xticks(fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()
plt.show()
