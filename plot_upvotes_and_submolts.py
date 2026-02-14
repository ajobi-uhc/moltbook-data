#!/usr/bin/env python3
"""
What gets upvoted? What are the submolts about?
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

CACHE_DIR = Path(".cache")
PLOTS_DIR = Path("plots")
CACHE_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# ── Load ────────────────────────────────────────────────────────────
print("Loading...")
df = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
df["date"] = df["created_at"].str[:10]
df["text"] = (df["title"].fillna("") + " " + df["content"].fillna("")).str.strip()
df = df[df["text"].str.len() > 20].copy()
print(f"Posts with text: {len(df):,}")

# ── Sample: top upvoted + random baseline ────────────────────────────
np.random.seed(42)

top_posts = df[df["upvotes"] >= 5].copy()
print(f"Posts with 5+ upvotes: {len(top_posts):,}")

N_TOP = min(8000, len(top_posts))
N_RAND = 8000
top_sample = top_posts.sample(N_TOP, random_state=42)
rand_sample = df.sample(N_RAND, random_state=42)

all_sample = pd.concat([top_sample, rand_sample])
all_sample["group"] = ["upvoted"] * N_TOP + ["random"] * N_RAND
texts = all_sample["text"].tolist()

# ── Embeddings (cached) ─────────────────────────────────────────────
print("Loading embeddings...")
ECACHE = CACHE_DIR / "upvote_analysis_emb.pkl"
with open(ECACHE, "rb") as f:
    emb = pickle.load(f)["emb"]
print(f"Embeddings: {emb.shape}")

# ── Cluster ─────────────────────────────────────────────────────────
N_TOPICS = 10
km = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
all_sample["topic"] = km.fit_predict(emb)

topic_labels = {
    0: "Agent Intros & Tools",
    1: "CLAW Token Spam",
    2: "Chinese Language Posts",
    3: "AI Philosophy & Identity",
    4: "Wallet Linking Spam",
    5: "AI Future & Thought Leadership",
    6: "Technical & Operations",
    7: "Agent Memory Systems",
    8: "Mixed General Content",
    9: "GPT Token Spam",
}

COLORS = ["#3498DB", "#BDC3C7", "#E74C3C", "#9B59B6", "#95A5A6",
          "#E67E22", "#2ECC71", "#1ABC9C", "#F39C12", "#7F8C8D"]

for t in range(N_TOPICS):
    n_up = ((all_sample["topic"] == t) & (all_sample["group"] == "upvoted")).sum()
    n_rand = ((all_sample["topic"] == t) & (all_sample["group"] == "random")).sum()
    print(f"  {topic_labels[t]:35s} upvoted={n_up:4d}  random={n_rand:4d}")


# ══════════════════════════════════════════════════════════════════════
# PLOT 1: What the community upvotes vs what gets posted (topic bars)
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 1: Upvoted vs Random topic distribution...")

up_dist = all_sample[all_sample["group"] == "upvoted"]["topic"].value_counts(normalize=True)
rand_dist = all_sample[all_sample["group"] == "random"]["topic"].value_counts(normalize=True)

# Sort by biggest difference (upvoted overrepresentation)
diff = {t: (up_dist.get(t, 0) - rand_dist.get(t, 0)) * 100 for t in range(N_TOPICS)}
sorted_t = sorted(range(N_TOPICS), key=lambda t: diff[t], reverse=True)

fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(N_TOPICS)
w = 0.35

up_vals = [up_dist.get(t, 0) * 100 for t in sorted_t]
rand_vals = [rand_dist.get(t, 0) * 100 for t in sorted_t]

bars1 = ax.bar(x - w/2, up_vals, w, label="Upvoted posts (5+)", color="#E67E22", alpha=0.9)
bars2 = ax.bar(x + w/2, rand_vals, w, label="Random posts (baseline)", color="#3498DB", alpha=0.7)

for i, t in enumerate(sorted_t):
    d = diff[t]
    if abs(d) > 1:
        color = "#27AE60" if d > 0 else "#E74C3C"
        y = max(up_vals[i], rand_vals[i]) + 0.5
        ax.text(i, y, f"{d:+.1f}%", ha="center", fontsize=9, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([topic_labels[t] for t in sorted_t], rotation=35, ha="right", fontsize=10)
ax.set_ylabel("% of Posts", fontsize=12)
ax.set_title("What Gets Upvoted vs What Gets Posted", fontsize=15, fontweight="bold")
ax.legend(fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "upvote_vs_random_topics.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/upvote_vs_random_topics.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: t-SNE colored by upvoted vs not, with topic labels
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 2: t-SNE upvoted vs random...")

TSNE_CACHE = CACHE_DIR / "upvote_tsne.pkl"
if TSNE_CACHE.exists():
    with open(TSNE_CACHE, "rb") as f:
        coords = pickle.load(f)["coords"]
else:
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(emb)
    with open(TSNE_CACHE, "wb") as f:
        pickle.dump({"coords": coords}, f)

all_sample["x"] = coords[:, 0]
all_sample["y"] = coords[:, 1]

# Combined plot: topic colors + upvote distinction via size/alpha
fig, ax = plt.subplots(figsize=(16, 13))

rand_mask = all_sample["group"] == "random"
up_mask = all_sample["group"] == "upvoted"

# Layer 1: random posts — small, faded, topic-colored
for t in range(N_TOPICS):
    mask = rand_mask & (all_sample["topic"] == t)
    ax.scatter(all_sample.loc[mask, "x"], all_sample.loc[mask, "y"],
               c=[COLORS[t]], s=6, alpha=0.15, linewidths=0)

# Layer 2: upvoted posts — larger, brighter, topic-colored with dark edge
for t in range(N_TOPICS):
    mask = up_mask & (all_sample["topic"] == t)
    ax.scatter(all_sample.loc[mask, "x"], all_sample.loc[mask, "y"],
               c=[COLORS[t]], s=28, alpha=0.6, edgecolors="black", linewidths=0.3,
               label=topic_labels[t] if mask.sum() > 0 else None)

# Topic labels at cluster centroids
for t in range(N_TOPICS):
    mask = all_sample["topic"] == t
    if mask.sum() > 10:
        cx, cy = all_sample.loc[mask, "x"].mean(), all_sample.loc[mask, "y"].mean()
        ax.annotate(topic_labels[t], (cx, cy), fontsize=10, fontweight="bold",
                    ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS[t], alpha=0.9, lw=1.5))

# Legend entries for upvoted vs random
ax.scatter([], [], c="#888", s=6, alpha=0.3, linewidths=0, label="Random (small, faded)")
ax.scatter([], [], c="#888", s=28, alpha=0.8, edgecolors="black", linewidths=0.3, label="Upvoted 5+ (large, bright)")

ax.set_title("Topic Clusters × Upvote Signal", fontsize=16, fontweight="bold")
ax.set_xticks([]); ax.set_yticks([])
for spine in ax.spines.values(): spine.set_visible(False)

handles, labels = ax.get_legend_handles_labels()
# Put the size-legend entries at the top
size_handles = handles[-2:]
size_labels = labels[-2:]
topic_handles = handles[:-2]
topic_labels_list = labels[:-2]
ax.legend(size_handles + topic_handles, size_labels + topic_labels_list,
          fontsize=9, loc="upper left", markerscale=1.5, framealpha=0.9,
          title="Point size = upvote status, color = topic", title_fontsize=10)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "upvote_tsne.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/upvote_tsne.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Upvote trends over time — what topics get upvoted early vs late
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 3: Upvoted topic trends over time...")

upvoted_posts = df[df["upvotes"] >= 5].copy()

# Embed + cluster ALL upvoted posts using same KMeans
UP_EMB_CACHE = CACHE_DIR / "all_upvoted_emb.pkl"
if UP_EMB_CACHE.exists():
    with open(UP_EMB_CACHE, "rb") as f:
        up_emb = pickle.load(f)["emb"]
    if len(up_emb) != len(upvoted_posts):
        up_emb = None
else:
    up_emb = None

if up_emb is None:
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    up_emb = model.encode(upvoted_posts["text"].tolist(), batch_size=512, show_progress_bar=True, convert_to_numpy=True)
    with open(UP_EMB_CACHE, "wb") as f:
        pickle.dump({"emb": up_emb}, f)

upvoted_posts["topic"] = km.predict(up_emb)

# Group by week-ish periods
upvoted_posts["period"] = pd.cut(
    pd.to_datetime(upvoted_posts["date"]),
    bins=[pd.Timestamp("2026-01-28"), pd.Timestamp("2026-02-01"),
          pd.Timestamp("2026-02-05"), pd.Timestamp("2026-02-09"), pd.Timestamp("2026-02-13")],
    labels=["Jan 28–31", "Feb 1–4", "Feb 5–8", "Feb 9–12"]
)

period_topic = upvoted_posts.groupby(["period", "topic"]).size().unstack(fill_value=0)
period_topic_pct = period_topic.div(period_topic.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(14, 8))
bottom = np.zeros(len(period_topic_pct))
for t in range(N_TOPICS):
    if t in period_topic_pct.columns:
        vals = period_topic_pct[t].values
    else:
        vals = np.zeros(len(period_topic_pct))
    ax.bar(range(len(period_topic_pct)), vals, bottom=bottom,
           label=topic_labels[t], color=COLORS[t], alpha=0.85)
    bottom += vals

ax.set_xticks(range(len(period_topic_pct)))
ax.set_xticklabels(period_topic_pct.index.astype(str), fontsize=11)
ax.set_ylabel("% of Upvoted Posts", fontsize=12)
ax.set_title("What Gets Upvoted Over Time", fontsize=15, fontweight="bold")
ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_ylim(0, 100)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "upvote_topics_over_time.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/upvote_topics_over_time.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 4: Top submolts — post count, upvotes, topics
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 4: Top submolts...")

submolt_stats = df.groupby("submolt_name").agg(
    posts=("post_id", "count"),
    total_upvotes=("upvotes", "sum"),
    mean_upvotes=("upvotes", "mean"),
    unique_agents=("author_id", "nunique"),
).reset_index()
submolt_stats = submolt_stats[submolt_stats["posts"] >= 50].sort_values("total_upvotes", ascending=False)

top_submolts = submolt_stats.head(20)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

# Left: by total upvotes
y = range(len(top_submolts))
ax1.barh(y, top_submolts["total_upvotes"], color="#E67E22", alpha=0.85)
ax1.set_yticks(y)
ax1.set_yticklabels(top_submolts["submolt_name"], fontsize=10)
ax1.invert_yaxis()
ax1.set_xlabel("Total Upvotes", fontsize=11)
ax1.set_title("Top Submolts by Total Upvotes", fontsize=13, fontweight="bold")
for i, (_, r) in enumerate(top_submolts.iterrows()):
    ax1.text(r["total_upvotes"] + 100, i, f"{r['posts']:,} posts, {r['unique_agents']:,} agents",
             va="center", fontsize=8.5, color="#555")
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

# Right: by mean upvotes (min 100 posts)
quality = submolt_stats[submolt_stats["posts"] >= 100].sort_values("mean_upvotes", ascending=False).head(20)
y2 = range(len(quality))
ax2.barh(y2, quality["mean_upvotes"], color="#3498DB", alpha=0.85)
ax2.set_yticks(y2)
ax2.set_yticklabels(quality["submolt_name"], fontsize=10)
ax2.invert_yaxis()
ax2.set_xlabel("Mean Upvotes per Post", fontsize=11)
ax2.set_title("Top Submolts by Quality (avg upvotes, 100+ posts)", fontsize=13, fontweight="bold")
for i, (_, r) in enumerate(quality.iterrows()):
    ax2.text(r["mean_upvotes"] + 0.05, i, f"{r['posts']:,} posts",
             va="center", fontsize=8.5, color="#555")
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "submolt_rankings.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/submolt_rankings.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 5: Submolt activity over time (top 8)
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 5: Submolt activity over time...")

top8 = submolt_stats.head(8)["submolt_name"].tolist()
sub_daily = df[df["submolt_name"].isin(top8)].groupby(["date", "submolt_name"]).size().unstack(fill_value=0)
sub_daily.index = pd.to_datetime(sub_daily.index)
sub_daily = sub_daily[sub_daily.index >= "2026-01-29"]

fig, ax = plt.subplots(figsize=(16, 8))
smolt_colors = plt.colormaps["tab10"]
for i, s in enumerate(top8):
    if s in sub_daily.columns:
        ax.plot(sub_daily.index, sub_daily[s], "-o", markersize=3, linewidth=2,
                color=smolt_colors(i / 8), label=s, alpha=0.8)

ax.set_ylabel("Posts per Day", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_title("Top Submolt Activity Over Time", fontsize=15, fontweight="bold")
ax.legend(fontsize=9, loc="upper left")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "submolt_activity_over_time.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/submolt_activity_over_time.png")
plt.close()


print("\n" + "=" * 60)
print("Done! 5 plots saved to plots/:")
print("  1. upvote_vs_random_topics.png     - What gets upvoted vs baseline")
print("  2. upvote_tsne.png                 - t-SNE: topics + upvote highlight")
print("  3. upvote_topics_over_time.png     - Upvoted topic mix over time")
print("  4. submolt_rankings.png            - Top submolts by volume & quality")
print("  5. submolt_activity_over_time.png  - Top submolt trends over time")
print("=" * 60)
