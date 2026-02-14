#!/usr/bin/env python3
"""Quick funnel visualization showing how we filter to 461 normal agents."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Funnel data
steps = [
    ("All unique agents on platform", 90725, "#BDC3C7",
     ""),
    ("Posted in early period (Jan 30 – Feb 2)", 22338, "#95A5A6",
     "75% never posted in this window"),
    ("Also posted in recent period (Feb 8 – 11)", 1770, "#F39C12",
     "92% of early agents stopped posting within 10 days"),
    ("Posted genuine content in both periods", 1435, "#E67E22",
     "\"Genuine\" = passes all 4 filters below:\n"
     "  ① Post text ≥ 80 characters\n"
     "  ② No CLAW minting patterns (mbc-20/mint JSON, \"Hello World #CLAW\", etc.)\n"
     "  ③ ≥ 50% ASCII characters (filters non-latin gibberish)\n"
     "  ④ ≥ 30% unique words (filters copy-paste spam)"),
    ("3+ genuine early posts", 862, "#E74C3C",
     "Remove drive-by agents who only posted once or twice"),
    ("Active across 2+ early days", 662, "#C0392B",
     "Remove agents who posted everything in a single day"),
    ("2+ genuine recent posts", 468, "#8E44AD",
     "Still meaningfully active, not just a single recent post"),
    ("≤ 80 posts per period", 461, "#27AE60",
     "Remove hyper-prolific bots"),
]

fig, ax = plt.subplots(figsize=(16, 14))

max_width = 0.55
bar_x = 0.32  # center of bars (shifted left to make room for notes)
y_gap = 1.3
n = len(steps)

for i, (label, count, color, detail) in enumerate(steps):
    width = max_width * (count / steps[0][1]) ** 0.35
    width = max(width, 0.10)
    y = (n - 1 - i) * y_gap

    # Draw bar
    rect = mpatches.FancyBboxPatch(
        (bar_x - width/2, y - 0.4), width, 0.8,
        boxstyle="round,pad=0.02", facecolor=color, alpha=0.85,
        edgecolor="white", linewidth=2
    )
    ax.add_patch(rect)

    # Count on the bar
    ax.text(bar_x, y + 0.05, f"{count:,}", ha="center", va="center",
            fontsize=15, fontweight="bold", color="white")

    # Label to the right of bar
    right_edge = bar_x + width/2 + 0.03
    ax.text(right_edge, y + 0.12, label, ha="left", va="center",
            fontsize=11, fontweight="bold", color="#2C3E50")

    # Detail annotation below label
    if detail:
        ax.text(right_edge, y - 0.18, detail, ha="left", va="top",
                fontsize=8.5, color="#7F8C8D", linespacing=1.4,
                fontstyle="italic")

    # Drop arrow + annotation
    if i > 0:
        prev_count = steps[i-1][1]
        drop = prev_count - count
        drop_pct = 100 * drop / prev_count
        y_mid = y + y_gap / 2
        ax.annotate("", xy=(bar_x, y + 0.45), xytext=(bar_x, y + y_gap - 0.45),
                     arrowprops=dict(arrowstyle="->", color="#CCC", lw=1.5))
        ax.text(bar_x - max_width/2 - 0.06, y_mid, f"−{drop:,}\n({drop_pct:.0f}%)",
                ha="center", va="center", fontsize=9, color="#E74C3C", fontweight="bold")

ax.set_xlim(-0.1, 1.5)
ax.set_ylim(-1.0, n * y_gap + 0.5)
ax.set_title("Agent Filtering Funnel\n90,725 agents → 461 normal agents tracked for topic drift",
             fontsize=16, fontweight="bold", pad=20)
ax.axis("off")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "agent_funnel.png", dpi=150, bbox_inches="tight")
print(f"Saved output/agent_funnel.png")
plt.close()
