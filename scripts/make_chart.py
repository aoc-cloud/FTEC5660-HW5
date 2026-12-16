#!/usr/bin/env python3
"""Make the Task 2 chart: check score per round, from history.csv.

Reads the REAL files written by hw5.py (history.csv and results.csv), so the
chart always matches the numbers the TAs can check. Writes
check_score_per_round.png in the repo root.

Run from the repo root:
    .venv/bin/python scripts/make_chart.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

# ---- read the real data (no numbers typed by hand) ------------------------

# history.csv: one row per round, "round" and "check_score" columns.
# Row 0 is the starting instructions (before any learning).
history = list(csv.DictReader(open("history.csv", encoding="utf-8")))
rounds = [int(row["round"]) for row in history]
scores = [float(row["check_score"]) for row in history]

# results.csv: the final test.json run; count the correct answers.
results = list(csv.DictReader(open("results.csv", encoding="utf-8")))
test_total = len(results)
test_correct = sum(1 for r in results if r["correct"] == "1")

# ---- chart style (thin marks, quiet grid, one color) ----------------------

SURFACE = "#fcfcfb"   # chart background
SERIES = "#2a78d6"    # the single line / dots (blue, slot 1)
INK = "#0b0b0b"       # text on the chart
INK2 = "#52514e"      # axis labels
MUTED = "#898781"     # tick marks, annotation
GRID = "#e1e0d9"      # horizontal gridlines (hairlines)
AXIS = "#c3c2b7"      # left and bottom axis lines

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

# The line itself: 2px, round joins, one dot (>= 8px) per round, each dot
# with a 2px ring in the surface color so it stays legible.
ax.plot(rounds, scores, color=SERIES, linewidth=2, solid_joinstyle="round",
        solid_capstyle="round", zorder=3)
ax.scatter(rounds, scores, s=64, color=SERIES, zorder=4,
           edgecolors=SURFACE, linewidths=2)

# Quiet solid hairline grid: horizontal only, one shade off the surface.
ax.grid(axis="y", color=GRID, linewidth=1)
ax.grid(axis="x", visible=False)

# Axes and ticks.
ax.set_xlabel("round", color=INK2, labelpad=8)
ax.set_ylabel("check score (%)", color=INK2, labelpad=8)
ax.set_xticks(rounds)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylim(0, 108)             # headroom for the labels above the points
ax.tick_params(colors=MUTED, length=4)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_color(INK2)

# Selective direct labels: only the start and the end (never every point).
ax.annotate(f"{scores[0]:.0f}", (rounds[0], scores[0]),
            textcoords="offset points", xytext=(8, 10), color=INK)
ax.annotate(f"{scores[-1]:.0f}", (rounds[-1], scores[-1]),
            textcoords="offset points", xytext=(-8, 10), color=INK,
            ha="right")

# The final test.json score as a quiet note in the corner (a caption, not a
# data mark, so it stays in text ink).
ax.annotate(f"test.json: {test_correct}/{test_total}",
            xy=(1, 1), xycoords="axes fraction", xytext=(-10, -10),
            textcoords="offset points", ha="right", va="top", color=INK2)

fig.tight_layout()
out = Path("check_score_per_round.png")
fig.savefig(out, facecolor=SURFACE)
print(f"wrote {out}  (rounds {rounds}, check scores {scores}, "
      f"test {test_correct}/{test_total})")
