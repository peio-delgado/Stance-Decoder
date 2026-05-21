import matplotlib.pyplot as plt
import numpy as np

tokens = [
    "The",
    "Ġpatriot",
    "Ġstands",
    "Ġwith",
    "ĠTrump",
    "Ġagainst",
    "Ġthe",
    "Ġradical",
    "Ġleft",
    ".",
]
values = [
    0.00018,
    0.00018,
    -0.00028,
    -0.00005,
    0.00042,
    0.00032,
    -0.00006,
    0.00064,
    0.00056,
    -0.00032,
]


colors = ["#212A7A" if v >= 0 else "#CCE8BE" for v in values]

fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
bars = ax.bar(tokens, values, color=colors, edgecolor="none", width=0.8)

ax.axhline(0, color="black", linewidth=0.8)  # Zero baseline
ax.set_title(
    "[FAVOR] The patriot stands with Trump against the radical left....  ($\delta$=0.0000)",
    fontsize=13,
    pad=10,
    loc="center",
)

plt.xticks(rotation=45, ha="right", fontsize=11)
plt.yticks(fontsize=11)

ax.set_ylim(-0.0004, 0.0007)

plt.tight_layout()
plt.show()
