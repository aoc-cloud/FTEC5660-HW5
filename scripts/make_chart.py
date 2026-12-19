#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt

history = list(csv.DictReader(open("history.csv", encoding="utf-8")))
rounds = [int(row["round"]) for row in history]
scores = [float(row["check_score"]) for row in history]

results = list(csv.DictReader(open("results.csv", encoding="utf-8")))
test_total = len(results)
test_correct = sum(1 for r in results if r["correct"] == "1")

SURFACE = "#fcfcfb"
SERIES = "#2a78d6"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["-apple-system", "Helvetica Neue", "Arial",
                        "DejaVu Sans"],
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "text.color": INK,
})

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

ax.plot(rounds, scores, color=SERIES, linewidth=2, solid_joinstyle="round",
        solid_capstyle="round", zorder=3)
ax.scatter(rounds, scores, s=64, color=SERIES, zorder=4,
           edgecolors=SURFACE, linewidths=2)

ax.grid(axis="y", color=GRID, linewidth=1)
ax.grid(axis="x", visible=False)

ax.set_xlabel("round", color=INK2, labelpad=8)
ax.set_ylabel("check score (%)", color=INK2, labelpad=8)
ax.set_xticks(rounds)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylim(0, 108)
ax.tick_params(colors=MUTED, length=4)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_color(INK2)

ax.annotate(f"{scores[0]:.0f}", (rounds[0], scores[0]),
            textcoords="offset points", xytext=(8, 10), color=INK)
ax.annotate(f"{scores[-1]:.0f}", (rounds[-1], scores[-1]),
            textcoords="offset points", xytext=(-8, 10), color=INK,
            ha="right")

ax.annotate(f"test.json: {test_correct}/{test_total}",
            xy=(1, 1), xycoords="axes fraction", xytext=(-10, -10),
            textcoords="offset points", ha="right", va="top", color=INK2)

fig.tight_layout()
out = Path("check_score_per_round.png")
fig.savefig(out, facecolor=SURFACE)
print(f"wrote {out}  (rounds {rounds}, check scores {scores}, "
      f"test {test_correct}/{test_total})")
