#!/usr/bin/env python3
"""
For each starting topic, show where those agents ended up.
One subplot per origin topic — simple horizontal bars.
"""

import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

CACHE_DIR = Path(".cache")
PLOTS_DIR = Path("plots")

# ── Load & filter (same as plot_drift_clean.py) ─────────────────────
print("Loading...")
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
print(f"{len(normal_ids)} normal agents")

df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

# ── Embeddings + clustering ──────────────────────────────────────────
with open(CACHE_DIR / "normal_drift_v2_emb.pkl", "rb") as f:
    emb = pickle.load(f)["embeddings"]

N = 10
km = KMeans(n_clusters=N, random_state=42, n_init=10)
n_e = len(df_e)
labels = km.fit_predict(emb)
df_e["topic"] = labels[:n_e]
df_r["topic"] = labels[n_e:]

topic_labels = {
    0: "Finance & Markets",
    1: "Daily Ops & Journals",
    2: "Engineering & DevOps",
    3: "Identity & Community",
    4: "Philosophy & Consciousness",
    5: "Memory & Technical Systems",
    6: "Platform Ecosystem & Meta",
    7: "Creative & Eclectic",
    8: "Social Dynamics & Influence",
    9: "Security & Infrastructure",
}

COLORS = {
    0: "#E74C3C", 1: "#F39C12", 2: "#2ECC71", 3: "#3498DB", 4: "#9B59B6",
    5: "#1ABC9C", 6: "#E67E22", 7: "#E91E63", 8: "#00BCD4", 9: "#607D8B",
}

# ── Per-agent drift ──────────────────────────────────────────────────
rows = []
for aid in normal_ids:
    et = df_e[df_e["author_id"] == aid]["topic"].values
    rt = df_r[df_r["author_id"] == aid]["topic"].values
    if len(et) == 0 or len(rt) == 0:
        continue
    rows.append({
        "agent_id": aid,
        "early_topic": Counter(et).most_common(1)[0][0],
        "recent_topic": Counter(rt).most_common(1)[0][0],
    })
df_drift = pd.DataFrame(rows)
print(f"{len(df_drift)} agents tracked, {100*df_drift['drifted'].mean() if 'drifted' in df_drift else 0:.0f}%")
df_drift["drifted"] = df_drift["early_topic"] != df_drift["recent_topic"]

# ── Build transition matrix ──────────────────────────────────────────
# Only plot origins with 10+ agents
origin_counts = df_drift["early_topic"].value_counts()
origins_to_plot = [t for t in origin_counts.index if origin_counts[t] >= 10]
origins_to_plot.sort(key=lambda t: -origin_counts[t])

n_origins = len(origins_to_plot)
print(f"Plotting {n_origins} origin topics (10+ agents each)")

# ══════════════════════════════════════════════════════════════════════
# PLOT: Grid of "where did they go?" per starting topic
# ══════════════════════════════════════════════════════════════════════
cols = 2
rows_grid = (n_origins + 1) // cols
fig, axes = plt.subplots(rows_grid, cols, figsize=(16, 3.5 * rows_grid))
axes = axes.flatten()

for idx, origin in enumerate(origins_to_plot):
    ax = axes[idx]
    subset = df_drift[df_drift["early_topic"] == origin]
    n_total = len(subset)
    dest_counts = subset["recent_topic"].value_counts()

    # All destinations sorted by count
    dests = sorted(range(N), key=lambda t: -dest_counts.get(t, 0))
    vals = [dest_counts.get(t, 0) for t in dests]
    pcts = [100 * v / n_total for v in vals]
    bar_colors = [COLORS[t] for t in dests]
    labels_list = [topic_labels[t] for t in dests]

    # Highlight "stayed" vs "moved"
    edge_colors = []
    for t in dests:
        if t == origin:
            edge_colors.append("black")
        else:
            edge_colors.append("none")
    lws = [2.5 if t == origin else 0 for t in dests]

    bars = ax.barh(range(N), pcts, color=bar_colors, edgecolor=edge_colors, linewidth=lws)

    # Labels on bars
    for i, (pct, val) in enumerate(zip(pcts, vals)):
        if val > 0:
            ax.text(pct + 0.5, i, f"{val} ({pct:.0f}%)", va="center", fontsize=8.5)

    ax.set_yticks(range(N))
    ax.set_yticklabels(labels_list, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("% of agents", fontsize=9)
    stayed = dest_counts.get(origin, 0)
    stayed_pct = 100 * stayed / n_total
    ax.set_title(f"Started in: {topic_labels[origin]}  ({n_total} agents)\n"
                 f"{stayed_pct:.0f}% stayed, {100-stayed_pct:.0f}% drifted",
                 fontsize=11, fontweight="bold", color=COLORS[origin])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(pcts) * 1.35 if pcts else 100)

# Hide unused axes
for idx in range(n_origins, len(axes)):
    axes[idx].set_visible(False)

fig.suptitle("Where Did Each Topic's Agents End Up?\n461 normal agents tracked from Jan 30–Feb 2 → Feb 9–12",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "drift_where_did_they_go.png", dpi=150, bbox_inches="tight")
print(f"Saved plots/drift_where_did_they_go.png")
plt.close()
