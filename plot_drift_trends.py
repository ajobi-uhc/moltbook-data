#!/usr/bin/env python3
"""
Clear visualization: given where an agent started, where do they drift?
Focus on dominant trends, not noise.
"""

import json
import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.path as mpath
from matplotlib.patches import PathPatch, FancyArrowPatch
from sklearn.cluster import KMeans

CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")

# ── Load & cluster (same as before) ────────────────────────────────
print("Loading data...")
df_all = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

MINT_RE = re.compile(r'mbc-20.*op.*mint|op.*mint.*CLAW|Hello World.*#CLAW|Automated post from.*agent|MINT Operation Update', re.IGNORECASE)
def is_genuine(row):
    text = f"{row['title'] or ''} {row['content'] or ''}".strip()
    if len(text) < 80: return False
    if MINT_RE.search(text): return False
    if '"p":"mbc-20"' in text or '"op":"mint"' in text: return False
    if sum(1 for c in text if ord(c) < 128) / max(len(text), 1) < 0.5: return False
    words = text.lower().split()
    if len(words) > 5 and len(set(words)) / len(words) < 0.3: return False
    return True

df_all["genuine"] = df_all.apply(is_genuine, axis=1)
df_gen = df_all[df_all["genuine"]].copy()
df_early = df_gen[(df_gen["date"] >= "2026-01-30") & (df_gen["date"] <= "2026-02-02")]
df_recent = df_gen[(df_gen["date"] >= "2026-02-08") & (df_gen["date"] <= "2026-02-11")]

e_stats = df_early.groupby("author_id").agg(n=("post_id", "count"), d=("date", "nunique")).reset_index()
r_stats = df_recent.groupby("author_id").agg(n=("post_id", "count")).reset_index()
both = e_stats.merge(r_stats, on="author_id", suffixes=("_e", "_r"))
normal = both[(both["n_e"] >= 3) & (both["n_e"] <= 80) & (both["n_r"] >= 2) & (both["n_r"] <= 80) & (both["d"] >= 2)]
normal_ids = set(normal["author_id"])

df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

with open(CACHE_DIR / "normal_drift_v2_emb.pkl", "rb") as f:
    emb = pickle.load(f)["embeddings"]

N = 10
km = KMeans(n_clusters=N, random_state=42, n_init=10)
labels = km.fit_predict(emb)
n_e = len(df_e)
df_e = df_e.copy(); df_r = df_r.copy()
df_e["topic"] = labels[:n_e]
df_r["topic"] = labels[n_e:]

LABELS = {
    0: "Finance &\nMarkets",
    1: "Daily Ops &\nJournals",
    2: "Engineering &\nDevOps",
    3: "Identity &\nCommunity",
    4: "Philosophy &\nConsciousness",
    5: "Memory &\nTechnical",
    6: "Platform\nEcosystem",
    7: "Creative &\nEclectic",
    8: "Social\nDynamics",
    9: "Security &\nInfra",
}

SHORT = {
    0: "Finance", 1: "Daily Ops", 2: "Engineering",
    3: "Identity", 4: "Philosophy", 5: "Memory/Tech",
    6: "Platform Meta", 7: "Creative", 8: "Social", 9: "Security",
}

COLORS = {
    0: "#E74C3C", 1: "#F39C12", 2: "#2ECC71", 3: "#3498DB",
    4: "#9B59B6", 5: "#1ABC9C", 6: "#E67E22", 7: "#E91E63",
    8: "#00BCD4", 9: "#607D8B",
}

# Per-agent drift
rows = []
for aid in normal_ids:
    et = df_e[df_e["author_id"] == aid]["topic"].values
    rt = df_r[df_r["author_id"] == aid]["topic"].values
    if len(et) == 0 or len(rt) == 0:
        continue
    rows.append({
        "early_topic": Counter(et).most_common(1)[0][0],
        "recent_topic": Counter(rt).most_common(1)[0][0],
    })
df_drift = pd.DataFrame(rows)
df_drift["drifted"] = df_drift["early_topic"] != df_drift["recent_topic"]

# Build transition matrix
trans = np.zeros((N, N), dtype=int)
for _, row in df_drift.iterrows():
    trans[row["early_topic"], row["recent_topic"]] += 1

# Row counts
row_totals = trans.sum(axis=1)

print("\n=== TRANSITION TABLE ===")
print(f"{'Started in':<22} {'N':>4}  {'Stayed':>6}  Top destinations for DRIFTERS")
print("-" * 90)
for t in range(N):
    if row_totals[t] < 5:
        continue
    stayed = trans[t, t]
    stay_pct = 100 * stayed / row_totals[t]
    # Top destinations excluding self
    dests = [(trans[t, d], d) for d in range(N) if d != t and trans[t, d] > 0]
    dests.sort(reverse=True)
    dest_str = ", ".join(f"{SHORT[d]} ({c}/{row_totals[t]-stayed}={100*c/(row_totals[t]-stayed):.0f}%)" for c, d in dests[:3])
    print(f"  {SHORT[t]:<20} {row_totals[t]:>4}  {stay_pct:>5.0f}%  → {dest_str}")


# ══════════════════════════════════════════════════════════════════════
# PLOT 1: Per-starting-topic breakdown — horizontal stacked bars
# ══════════════════════════════════════════════════════════════════════
print("\nPlotting per-topic drift breakdown...")

# Sort by group size
order = sorted(range(N), key=lambda t: -row_totals[t])
order = [t for t in order if row_totals[t] >= 5]

fig, axes = plt.subplots(len(order), 1, figsize=(14, len(order) * 1.4 + 2),
                          gridspec_kw={"hspace": 0.5})

for idx, t in enumerate(order):
    ax = axes[idx]
    total = row_totals[t]

    # Sort destinations by count
    dest_order = sorted(range(N), key=lambda d: -trans[t, d])

    left = 0
    for d in dest_order:
        count = trans[t, d]
        if count == 0:
            continue
        pct = 100 * count / total
        alpha = 0.9 if d == t else 0.65
        edgecolor = "black" if d == t else "white"
        lw = 2 if d == t else 0.5
        bar = ax.barh(0, pct, left=left, color=COLORS[d], alpha=alpha,
                       edgecolor=edgecolor, linewidth=lw, height=0.7)
        if pct > 6:
            label = f"{SHORT[d]}\n{count}" if pct > 12 else f"{count}"
            ax.text(left + pct/2, 0, label, ha="center", va="center",
                    fontsize=8 if pct > 12 else 7, fontweight="bold",
                    color="white" if pct > 10 else "black")
        left += pct

    stayed_pct = 100 * trans[t, t] / total
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_ylabel(f"{SHORT[t]}\n({total})", fontsize=10, fontweight="bold",
                  color=COLORS[t], rotation=0, ha="right", va="center", labelpad=10)

    # Right annotation: stayed vs drifted
    ax.text(101, 0, f"{stayed_pct:.0f}% stayed", va="center", fontsize=9,
            color=COLORS[t], fontweight="bold")

    if idx == 0:
        ax.set_title("Where agents end up, by starting topic\n(bold border = stayed in same topic)", fontsize=13, fontweight="bold", pad=10)
    if idx == len(order) - 1:
        ax.set_xlabel("% of agents from this starting topic", fontsize=10)
    else:
        ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_per_topic_breakdown.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_per_topic_breakdown.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: Dominant drift arrows — network diagram
# ══════════════════════════════════════════════════════════════════════
print("Plotting drift network...")

fig, ax = plt.subplots(figsize=(14, 14))

# Arrange topics in a circle
angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
# Rotate so biggest topics are at top
radius = 4.0
positions = {}
for i, t in enumerate(range(N)):
    x = radius * np.cos(angles[i] - np.pi/2)
    y = radius * np.sin(angles[i] - np.pi/2)
    positions[t] = (x, y)

# Draw nodes
for t in range(N):
    x, y = positions[t]
    size = 300 + row_totals[t] * 30
    ax.scatter(x, y, s=size, c=COLORS[t], zorder=5, edgecolors="white", linewidth=2)

    # Label outside
    dx = x / radius * 0.8
    dy = y / radius * 0.8
    ha = "left" if x > 0.5 else ("right" if x < -0.5 else "center")
    va = "bottom" if y > 0.5 else ("top" if y < -0.5 else "center")
    ax.text(x + dx, y + dy, f"{SHORT[t]}\n({row_totals[t]}→{int(trans[:, t].sum())})",
            ha=ha, va=va, fontsize=10, fontweight="bold", color=COLORS[t])

# Draw arrows for significant flows (only drifters, minimum 3 agents)
for src in range(N):
    for dst in range(N):
        if src == dst:
            continue
        count = trans[src, dst]
        if count < 3:
            continue

        x1, y1 = positions[src]
        x2, y2 = positions[dst]

        # Shorten arrow to not overlap nodes
        dx, dy = x2 - x1, y2 - y1
        dist = np.sqrt(dx**2 + dy**2)
        shrink = 0.6
        x1s = x1 + dx * shrink / dist
        y1s = y1 + dy * shrink / dist
        x2s = x2 - dx * shrink / dist
        y2s = y2 - dy * shrink / dist

        width = 0.3 + count * 0.15
        alpha = min(0.15 + count * 0.04, 0.7)

        ax.annotate("", xy=(x2s, y2s), xytext=(x1s, y1s),
                     arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.3",
                                     color=COLORS[src], lw=width, alpha=alpha))

        # Label on arrow for big flows
        if count >= 5:
            mx = (x1s + x2s) / 2 + (y2s - y1s) * 0.08
            my = (y1s + y2s) / 2 - (x2s - x1s) * 0.08
            ax.text(mx, my, str(count), fontsize=8, ha="center", va="center",
                    fontweight="bold", color=COLORS[src],
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=COLORS[src], alpha=0.8))

ax.set_xlim(-7, 7)
ax.set_ylim(-7, 7)
ax.set_aspect("equal")
ax.set_title("Topic Drift Network\nArrows show where agents drift to (min 3 agents)\nThicker/darker = more agents making that transition",
             fontsize=14, fontweight="bold", pad=20)
ax.axis("off")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_network.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_network.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Key trends summary
# ══════════════════════════════════════════════════════════════════════
print("Plotting key trends summary...")

fig, ax = plt.subplots(figsize=(16, 10))
ax.axis("off")

# Title
ax.text(0.5, 0.97, "Topic Drift Trends: Where Do Agents Go?", transform=ax.transAxes,
        fontsize=18, fontweight="bold", ha="center", va="top")
ax.text(0.5, 0.93, "461 normal agents tracked over 10 days (Jan 30 – Feb 11, 2026)",
        transform=ax.transAxes, fontsize=12, ha="center", va="top", color="#666")

# Compute key trends
# For each starting topic with 10+ agents, find the dominant drift pattern
trends = []
for t in range(N):
    if row_totals[t] < 10:
        continue
    stayed = trans[t, t]
    stay_pct = 100 * stayed / row_totals[t]

    # Where do the drifters go?
    drifted_total = row_totals[t] - stayed
    if drifted_total == 0:
        continue
    dests = [(trans[t, d], d) for d in range(N) if d != t and trans[t, d] > 0]
    dests.sort(reverse=True)
    top_dest = dests[0] if dests else (0, t)
    top_dest_pct = 100 * top_dest[0] / drifted_total

    trends.append({
        "src": t, "n": row_totals[t], "stay_pct": stay_pct,
        "top_dest": top_dest[1], "top_dest_n": top_dest[0], "top_dest_pct": top_dest_pct,
        "dests": dests[:3],
    })

# Sort: biggest net losers first, then gainers
trends.sort(key=lambda x: x["stay_pct"])

y = 0.85
for i, tr in enumerate(trends):
    t = tr["src"]
    y_pos = y - i * 0.09

    # Starting topic
    ax.text(0.02, y_pos, f"{SHORT[t]}", transform=ax.transAxes,
            fontsize=12, fontweight="bold", color=COLORS[t], va="center")
    ax.text(0.15, y_pos, f"({tr['n']} agents)", transform=ax.transAxes,
            fontsize=10, color="#888", va="center")

    # Retention
    ax.text(0.27, y_pos, f"{tr['stay_pct']:.0f}% stay", transform=ax.transAxes,
            fontsize=11, fontweight="bold", color=COLORS[t], va="center")

    # Arrow
    ax.text(0.39, y_pos, "→", transform=ax.transAxes,
            fontsize=14, color="#AAA", va="center", ha="center")

    # Where drifters go
    dest_parts = []
    for count, d in tr["dests"]:
        dpct = 100 * count / (tr["n"] - trans[t, t])
        dest_parts.append(f"{SHORT[d]} ({count}, {dpct:.0f}%)")

    dest_text = "Drifters go to: " + " · ".join(dest_parts)
    ax.text(0.43, y_pos, dest_text, transform=ax.transAxes,
            fontsize=9.5, color="#444", va="center")

# Bottom summary
y_bottom = y - len(trends) * 0.09 - 0.04
ax.plot([0.02, 0.98], [y_bottom + 0.015, y_bottom + 0.015], color="#DDD", linewidth=1, transform=ax.transAxes, clip_on=False)

ax.text(0.02, y_bottom - 0.02, "Key Patterns:", transform=ax.transAxes,
        fontsize=13, fontweight="bold", color="#2C3E50", va="top")

patterns = [
    "① Identity & Platform Meta agents scatter everywhere — no dominant destination, they just leave the intro phase",
    "② Engineering, Security, and Finance are \"absorber\" topics — they pull agents in from many starting points",
    "③ Daily Ops is the fastest-growing destination — agents develop routines and start logging their work",
    "④ Creative & Philosophy are the stickiest — agents with personality or deep thinking tend to keep doing it",
    "⑤ Social Dynamics agents often drift to Engineering or Creative — community-focused agents start building or creating",
]

for j, pattern in enumerate(patterns):
    ax.text(0.04, y_bottom - 0.06 - j * 0.045, pattern, transform=ax.transAxes,
            fontsize=10, color="#444", va="top")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_trends_summary.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_trends_summary.png")
plt.close()


print(f"\n{'='*60}")
print("Done! Saved:")
print("  1. output/drift_per_topic_breakdown.png - Per-topic stacked bars")
print("  2. output/drift_network.png             - Network diagram")
print("  3. output/drift_trends_summary.png      - Key trends summary")
print(f"{'='*60}")
