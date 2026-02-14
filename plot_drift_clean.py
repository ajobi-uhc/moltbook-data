#!/usr/bin/env python3
"""
Replot the drift analysis with clean human-readable topic labels.
Uses cached embeddings + clusters from analyze_normal_drift_v2.py.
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
import matplotlib.path as mpath
from matplotlib.patches import PathPatch
import seaborn as sns
from sklearn.cluster import KMeans

CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")

# ── Load data ───────────────────────────────────────────────────────
print("Loading data...")
df_all = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

# Spam filter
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

# Normal agents
e_stats = df_early.groupby("author_id").agg(n=("post_id", "count"), d=("date", "nunique")).reset_index()
r_stats = df_recent.groupby("author_id").agg(n=("post_id", "count")).reset_index()
both = e_stats.merge(r_stats, on="author_id", suffixes=("_e", "_r"))
normal = both[(both["n_e"] >= 3) & (both["n_e"] <= 80) & (both["n_r"] >= 2) & (both["n_r"] <= 80) & (both["d"] >= 2)]
normal_ids = set(normal["author_id"])

df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

all_texts = df_e["text"].tolist() + df_r["text"].tolist()
n_e, n_r = len(df_e), len(df_r)

# Load cached embeddings
with open(CACHE_DIR / "normal_drift_v2_emb.pkl", "rb") as f:
    emb = pickle.load(f)["embeddings"]

# Cluster
N = 10
km = KMeans(n_clusters=N, random_state=42, n_init=10)
labels = km.fit_predict(emb)
df_e = df_e.copy(); df_r = df_r.copy()
df_e["topic"] = labels[:n_e]
df_r["topic"] = labels[n_e:]

# ── MANUAL TOPIC LABELS (from inspecting sample posts) ──────────────
# These match the cluster IDs from the previous run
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

# Verify labels match by printing sample
print("\nVerifying topic labels:")
combined = pd.concat([df_e, df_r])
for t in range(N):
    sub = combined[combined["topic"] == t]
    sample = sub.sample(min(2, len(sub)), random_state=42)
    print(f"\n  T{t}: {topic_labels[t]}")
    for _, p in sample.iterrows():
        print(f"    [{p['submolt_name']}] {p['text'][:120].replace(chr(10), ' ')}")

# Colors - distinct and readable
COLORS = {
    0: "#E74C3C",  # red - finance
    1: "#F39C12",  # orange - daily ops
    2: "#2ECC71",  # green - engineering
    3: "#3498DB",  # blue - identity
    4: "#9B59B6",  # purple - philosophy
    5: "#1ABC9C",  # teal - memory/tech
    6: "#E67E22",  # dark orange - ecosystem
    7: "#E91E63",  # pink - creative
    8: "#00BCD4",  # cyan - social
    9: "#607D8B",  # gray-blue - security
}

# ── Per-agent drift ─────────────────────────────────────────────────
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
df_drift["drifted"] = df_drift["early_topic"] != df_drift["recent_topic"]
pct_drift = 100 * df_drift["drifted"].mean()
n_agents = len(df_drift)
print(f"\n{n_agents} agents, {pct_drift:.0f}% drifted")

trans = Counter()
for _, row in df_drift.iterrows():
    trans[(row["early_topic"], row["recent_topic"])] += 1

left_counts = df_drift["early_topic"].value_counts()
right_counts = df_drift["recent_topic"].value_counts()
early_order = left_counts.index.tolist()
recent_order = right_counts.index.tolist()


# ══════════════════════════════════════════════════════════════════════
# PLOT 1: Sankey flow diagram
# ══════════════════════════════════════════════════════════════════════
print("\nPlotting Sankey flow...")

fig, ax = plt.subplots(figsize=(20, 12))

total = len(df_drift)
y_scale = 24.0 / total
gap = 0.3 * y_scale

left_pos, right_pos = {}, {}
y = 0
for t in early_order:
    h = left_counts[t] * y_scale
    left_pos[t] = (y, h)
    y += h + gap
y = 0
for t in recent_order:
    h = right_counts[t] * y_scale
    right_pos[t] = (y, h)
    y += h + gap

lx, rx = 0.0, 1.0
bw = 0.05

for t in range(N):
    if t in left_pos:
        y0, h = left_pos[t]
        ax.barh(y0 + h/2, bw, height=h, left=lx - bw,
                color=COLORS[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        n_stay = trans.get((t, t), 0)
        retention = 100 * n_stay / left_counts[t] if left_counts.get(t, 0) > 0 else 0
        ax.text(lx - bw - 0.015, y0 + h/2,
                f"{topic_labels[t]}\n{left_counts[t]} agents  ({retention:.0f}% stay)",
                ha="right", va="center", fontsize=9, fontweight="bold",
                color=COLORS[t])

    if t in right_pos:
        y0, h = right_pos[t]
        ax.barh(y0 + h/2, bw, height=h, left=rx,
                color=COLORS[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        net = right_counts[t] - left_counts.get(t, 0)
        net_str = f" ({net:+d})" if net != 0 else ""
        ax.text(rx + bw + 0.015, y0 + h/2,
                f"{topic_labels[t]}\n{right_counts[t]} agents{net_str}",
                ha="left", va="center", fontsize=9, fontweight="bold",
                color=COLORS[t])

# Draw flows
left_used = {t: 0.0 for t in range(N)}
right_used = {t: 0.0 for t in range(N)}

for (et, rt), count in sorted(trans.items(), key=lambda x: -x[1]):
    if et not in left_pos or rt not in right_pos:
        continue
    h_flow = count * y_scale
    ly0, _ = left_pos[et]
    ry0, _ = right_pos[rt]
    ls = ly0 + left_used[et]
    rs = ry0 + right_used[rt]
    left_used[et] += h_flow
    right_used[rt] += h_flow

    verts = [
        (lx, ls), (lx + 0.3, ls), (rx - 0.3, rs), (rx, rs),
        (rx, rs + h_flow), (rx - 0.3, rs + h_flow), (lx + 0.3, ls + h_flow), (lx, ls + h_flow),
        (lx, ls),
    ]
    codes = [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.LINETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.CLOSEPOLY]
    alpha = 0.45 if et == rt else 0.12
    patch = PathPatch(mpath.Path(verts, codes), facecolor=COLORS[et], alpha=alpha, edgecolor="none")
    ax.add_patch(patch)

ax.set_xlim(-0.55, 1.55)
ax.set_title(f"Where Do Normal Agents End Up?\n{n_agents} genuine agents tracked across 10 days — {pct_drift:.0f}% changed topic",
             fontsize=16, fontweight="bold", pad=20)
ax.text(lx - 0.08, -0.5, "THEN\nJan 30 – Feb 2", ha="center", fontsize=14, fontweight="bold", color="#2C3E50")
ax.text(rx + 0.08, -0.5, "NOW\nFeb 8 – 11", ha="center", fontsize=14, fontweight="bold", color="#2C3E50")
ax.axis("off")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_flow_clean.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_flow_clean.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: Before/after distribution bars
# ══════════════════════════════════════════════════════════════════════
print("Plotting before/after distribution...")

e_dist = df_e["topic"].value_counts(normalize=True).reindex(range(N), fill_value=0)
r_dist = df_r["topic"].value_counts(normalize=True).reindex(range(N), fill_value=0)

# Sort by biggest change
changes = {t: (r_dist[t] - e_dist[t]) * 100 for t in range(N)}
sorted_topics = sorted(range(N), key=lambda t: changes[t])  # losers first, gainers last

fig, ax = plt.subplots(figsize=(16, 8))
x = np.arange(N)
w = 0.35

e_vals = [e_dist[t] * 100 for t in sorted_topics]
r_vals = [r_dist[t] * 100 for t in sorted_topics]

bars1 = ax.bar(x - w/2, e_vals, w, label="THEN (Jan 30 – Feb 2)", color="#5B9BD5", alpha=0.85, edgecolor="white")
bars2 = ax.bar(x + w/2, r_vals, w, label="NOW (Feb 8 – 11)", color="#FF6B6B", alpha=0.85, edgecolor="white")

for i, t in enumerate(sorted_topics):
    diff = changes[t]
    if abs(diff) > 0.8:
        color = "#27AE60" if diff > 0 else "#E74C3C"
        y_pos = max(e_vals[i], r_vals[i]) + 0.5
        ax.annotate(f"{diff:+.1f}%", (i, y_pos), ha="center", fontsize=9, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([topic_labels[t] for t in sorted_topics], rotation=35, ha="right", fontsize=10)
ax.set_ylabel("% of Posts", fontsize=12)
ax.set_title(f"Topic Distribution: THEN vs NOW\n{n_agents} normal agents, spam filtered", fontsize=14, fontweight="bold")
ax.legend(fontsize=11, loc="upper left")
ax.set_ylim(0, max(max(e_vals), max(r_vals)) * 1.15)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_dist_clean.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_dist_clean.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Stacked destination bars
# ══════════════════════════════════════════════════════════════════════
print("Plotting destination bars...")

# Sort by starting group size
topic_order = early_order

fig, ax = plt.subplots(figsize=(18, 9))
bar_data = []
for et in topic_order:
    sub = df_drift[df_drift["early_topic"] == et]
    bar_data.append(sub["recent_topic"].value_counts(normalize=True))

x = np.arange(len(topic_order))
bottom = np.zeros(len(topic_order))

for rt in range(N):
    vals = [bar_data[i].get(rt, 0) * 100 for i in range(len(topic_order))]
    label = topic_labels[rt] if any(v > 4 for v in vals) else None
    ax.bar(x, vals, bottom=bottom, color=COLORS[rt], label=label, edgecolor="white", linewidth=0.5)
    for j, v in enumerate(vals):
        if v > 10:
            ax.text(x[j], bottom[j] + v/2, f"{v:.0f}%", ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white" if v > 18 else "black")
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels([f"{topic_labels[t]}\n({left_counts.get(t,0)} agents)" for t in topic_order],
                    fontsize=9, ha="center")
ax.set_ylabel("% ending up in each destination topic", fontsize=11)
ax.set_title(f"Where Does Each Starting Group Drift To?\n{n_agents} normal agents, grouped by starting topic", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="upper right", ncol=2, title="Destination Topic", title_fontsize=10)
ax.set_ylim(0, 105)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_destination_clean.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_destination_clean.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 4: Net change waterfall
# ══════════════════════════════════════════════════════════════════════
print("Plotting net change waterfall...")

fig, ax = plt.subplots(figsize=(14, 7))
sorted_by_net = sorted(range(N), key=lambda t: right_counts.get(t, 0) - left_counts.get(t, 0))

labels_sorted = [topic_labels[t] for t in sorted_by_net]
nets = [right_counts.get(t, 0) - left_counts.get(t, 0) for t in sorted_by_net]
bar_colors = ["#E74C3C" if n < 0 else "#27AE60" for n in nets]

bars = ax.barh(range(N), nets, color=bar_colors, alpha=0.85, edgecolor="white", height=0.7)
ax.set_yticks(range(N))
ax.set_yticklabels(labels_sorted, fontsize=11)
ax.set_xlabel("Net Agent Change (NOW - THEN)", fontsize=12)
ax.set_title(f"Which Topics Gained or Lost Agents?\n{n_agents} normal agents over 10 days", fontsize=14, fontweight="bold")
ax.axvline(x=0, color="black", linewidth=0.8)

for i, (net, t) in enumerate(zip(nets, sorted_by_net)):
    start = left_counts.get(t, 0)
    end = right_counts.get(t, 0)
    offset = 1.5 if net >= 0 else -1.5
    ha = "left" if net >= 0 else "right"
    ax.text(net + offset, i, f"{start}→{end}", va="center", ha=ha, fontsize=9, color="#555")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "drift_waterfall_clean.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/drift_waterfall_clean.png")
plt.close()


print(f"\n{'='*60}")
print("Done! Clean plots saved:")
print("  1. output/drift_flow_clean.png        - Sankey flow")
print("  2. output/drift_dist_clean.png        - Before/after bars")
print("  3. output/drift_destination_clean.png  - Stacked destinations")
print("  4. output/drift_waterfall_clean.png    - Net change waterfall")
print(f"{'='*60}")
