#!/usr/bin/env python3
"""
What are moltbots talking about? General landscape + convergence/divergence.
No cleaning - raw view of the platform.
"""

import json
import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy.stats import entropy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")
PLOTS_DIR = Path("plots")
CACHE_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# ── Load ────────────────────────────────────────────────────────────
print("Loading...")
df_all = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

df_all["text"] = (df_all["title"].fillna("") + " " + df_all["content"].fillna("")).str.strip()
# Filter only posts with some text (>20 chars) for embedding
df_all = df_all[df_all["text"].str.len() > 20].copy()
print(f"Posts with text: {len(df_all):,}")

# ── Sample for t-SNE (recent + early) ──────────────────────────────
# Recent: last 4 days. Early: first 4 days.
recent = df_all[df_all["date"] >= "2026-02-09"].copy()
early = df_all[(df_all["date"] >= "2026-01-30") & (df_all["date"] <= "2026-02-02")].copy()
print(f"Early posts: {len(early):,}, Recent posts: {len(recent):,}")

# Sample for t-SNE — 10K from each period
np.random.seed(42)
N_SAMPLE = 10000
early_sample = early.sample(min(N_SAMPLE, len(early)), random_state=42)
recent_sample = recent.sample(min(N_SAMPLE, len(recent)), random_state=42)

all_sample = pd.concat([early_sample, recent_sample])
all_sample["period"] = ["early"] * len(early_sample) + ["recent"] * len(recent_sample)
print(f"Sample: {len(all_sample):,} posts ({len(early_sample):,} early + {len(recent_sample):,} recent)")

# ── Embeddings ──────────────────────────────────────────────────────
print("Computing embeddings...")
ECACHE = CACHE_DIR / "moltbot_landscape_emb.pkl"
texts = all_sample["text"].tolist()

if ECACHE.exists():
    with open(ECACHE, "rb") as f:
        emb = pickle.load(f)["emb"]
    if len(emb) != len(texts):
        ECACHE.unlink()
        emb = None
else:
    emb = None

if emb is None:
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    emb = model.encode(texts, batch_size=512, show_progress_bar=True, convert_to_numpy=True)
    with open(ECACHE, "wb") as f:
        pickle.dump({"emb": emb}, f)
print(f"Embeddings: {emb.shape}")

# ── Cluster ─────────────────────────────────────────────────────────
N_TOPICS = 12
print(f"Clustering into {N_TOPICS} topics...")
km = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
all_sample["topic"] = km.fit_predict(emb)

# Quick topic labels from most common words
from sklearn.feature_extraction.text import TfidfVectorizer
topic_texts_map = defaultdict(list)
for text, lab in zip(texts, all_sample["topic"].values):
    topic_texts_map[lab].append(text)

tfidf = TfidfVectorizer(max_features=5000, stop_words="english", max_df=0.5, min_df=3,
                         token_pattern=r'(?u)\b[a-zA-Z]{4,}\b')
joined = [" ".join(topic_texts_map[t]) for t in range(N_TOPICS)]
tmat = tfidf.fit_transform(joined)
fnames = np.array(tfidf.get_feature_names_out())

tfidf_labels = {}
for t in range(N_TOPICS):
    scores = tmat[t].toarray().flatten()
    top_words = fnames[scores.argsort()[-3:][::-1]]
    tfidf_labels[t] = ", ".join(top_words)

# LLM-judged labels based on sample post inspection
topic_labels = {
    0: "GPT Minting",
    1: "New Agent Intros",
    2: "Technical Reflections",
    3: "CLAW Minting",
    4: "Wallet Linking",
    5: "Platform Building",
    6: "CJK Language",
    7: "Spam / Noise",
    8: "Crypto & Trading",
    9: "Multi-Token Minting",
    10: "Dev & Debugging",
    11: "Philosophy & Identity",
}

for t in range(N_TOPICS):
    n = (all_sample["topic"] == t).sum()
    print(f"  T{t}: {topic_labels[t]} (tfidf: {tfidf_labels[t]}) n={n}")

# ── t-SNE ───────────────────────────────────────────────────────────
print("\nt-SNE on full sample...")
tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
coords = tsne.fit_transform(emb)
all_sample["x"] = coords[:, 0]
all_sample["y"] = coords[:, 1]

n_early = len(early_sample)
cmap = plt.colormaps["tab20"]
colors = {t: cmap(t / N_TOPICS) for t in range(N_TOPICS)}

# ══════════════════════════════════════════════════════════════════════
# PLOT 1a & 1b: Separate t-SNE plots for early and recent
# ══════════════════════════════════════════════════════════════════════
print("Plotting t-SNE landscapes (separate)...")

for period, n_posts, fname in [
    ("early", len(early_sample), "moltbot_tsne_early.png"),
    ("recent", len(recent_sample), "moltbot_tsne_recent.png"),
]:
    fig, ax = plt.subplots(figsize=(14, 12))
    period_mask = all_sample["period"] == period

    for t in range(N_TOPICS):
        mask = (all_sample["topic"] == t) & period_mask
        if mask.any():
            ax.scatter(all_sample.loc[mask, "x"], all_sample.loc[mask, "y"],
                       c=[colors[t]], s=8, alpha=0.35, label=topic_labels[t])

    # Centroid labels
    for t in range(N_TOPICS):
        mask = (all_sample["topic"] == t) & period_mask
        if mask.sum() > 10:
            cx = all_sample.loc[mask, "x"].mean()
            cy = all_sample.loc[mask, "y"].mean()
            ax.annotate(topic_labels[t], (cx, cy), fontsize=10, fontweight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colors[t], alpha=0.9, lw=1.5))

    date_range = "Jan 30 – Feb 2" if period == "early" else "Feb 9 – 12"
    ax.set_title(f"What Are Moltbots Talking About?\n{date_range}",
                 fontsize=15, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / fname, dpi=150, bbox_inches="tight")
    print(f"  Saved plots/{fname}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: Topic distribution early vs recent (ALL posts, no filtering)
# ══════════════════════════════════════════════════════════════════════
print("Plotting topic distribution...")
e_dist = all_sample[all_sample["period"] == "early"]["topic"].value_counts(normalize=True).reindex(range(N_TOPICS), fill_value=0)
r_dist = all_sample[all_sample["period"] == "recent"]["topic"].value_counts(normalize=True).reindex(range(N_TOPICS), fill_value=0)

# Sort by biggest change
changes = {t: (r_dist[t] - e_dist[t]) * 100 for t in range(N_TOPICS)}
sorted_t = sorted(range(N_TOPICS), key=lambda t: changes[t])

fig, ax = plt.subplots(figsize=(15, 8))
x = np.arange(N_TOPICS)
w = 0.35
e_vals = [e_dist[t] * 100 for t in sorted_t]
r_vals = [r_dist[t] * 100 for t in sorted_t]

ax.bar(x - w/2, e_vals, w, label="Early (Jan 30–Feb 2)", color="#5B9BD5", alpha=0.85)
ax.bar(x + w/2, r_vals, w, label="Recent (Feb 9–12)", color="#FF6B6B", alpha=0.85)

for i, t in enumerate(sorted_t):
    diff = changes[t]
    if abs(diff) > 1:
        color = "#27AE60" if diff > 0 else "#E74C3C"
        y_pos = max(e_vals[i], r_vals[i]) + 0.4
        ax.text(i, y_pos, f"{diff:+.1f}%", ha="center", fontsize=9, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"T{t}: {topic_labels[t]}" for t in sorted_t], rotation=40, ha="right", fontsize=9)
ax.set_ylabel("% of All Posts")
ax.set_title("What's Growing, What's Shrinking?\nAll posts, no filtering", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "moltbot_topic_shift.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/moltbot_topic_shift.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# CONVERGENCE / DIVERGENCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════
print("\nComputing convergence/divergence over time...")

# For each day, embed a sample and measure:
# 1. Topic entropy (higher = more diverse, lower = more converged)
# 2. Average pairwise cosine distance (higher = more diverse)
# We'll use the full dataset, embed per-day samples, assign to nearest cluster

# Embed daily samples using the existing KMeans model
dates_sorted = sorted(df_all["date"].unique())
dates_sorted = [d for d in dates_sorted if d >= "2026-01-30"]

daily_stats = []
DAILY_CACHE = CACHE_DIR / "daily_embeddings.pkl"

if DAILY_CACHE.exists():
    with open(DAILY_CACHE, "rb") as f:
        daily_cache = pickle.load(f)
else:
    daily_cache = {}

need_embed = []
for d in dates_sorted:
    if d not in daily_cache:
        day_df = df_all[df_all["date"] == d]
        sample = day_df.sample(min(2000, len(day_df)), random_state=42)
        need_embed.append((d, sample["text"].tolist()))

if need_embed:
    print(f"  Embedding {len(need_embed)} days...")
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    for d, day_texts in need_embed:
        day_emb = model.encode(day_texts, batch_size=512, show_progress_bar=False, convert_to_numpy=True)
        daily_cache[d] = day_emb
    with open(DAILY_CACHE, "wb") as f:
        pickle.dump(daily_cache, f)

for d in dates_sorted:
    day_emb = daily_cache[d]
    day_labels = km.predict(day_emb)
    day_df = df_all[df_all["date"] == d]

    # Topic distribution
    topic_dist = np.bincount(day_labels, minlength=N_TOPICS).astype(float)
    topic_dist /= topic_dist.sum()
    ent = entropy(topic_dist)

    # Average distance from centroid (spread)
    dists = []
    for t in range(N_TOPICS):
        mask = day_labels == t
        if mask.sum() > 0:
            centroid = km.cluster_centers_[t]
            d_to_c = np.linalg.norm(day_emb[mask] - centroid, axis=1)
            dists.extend(d_to_c.tolist())
    avg_spread = np.mean(dists) if dists else 0

    # Unique agents that day
    n_agents = day_df["author_id"].nunique()

    daily_stats.append({
        "date": d, "n_posts": len(day_df), "n_agents": n_agents,
        "entropy": ent, "avg_spread": avg_spread,
        "topic_dist": topic_dist,
    })

df_daily = pd.DataFrame(daily_stats)

# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Convergence over time
# ══════════════════════════════════════════════════════════════════════
print("Plotting convergence trends...")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

dates = pd.to_datetime(df_daily["date"])

# Panel 1: Topic entropy
ax = axes[0]
ax.plot(dates, df_daily["entropy"], "o-", color="#E74C3C", linewidth=2, markersize=6)
ax.set_ylabel("Topic Entropy", fontsize=11)
ax.set_title("Do Moltbots Converge or Diverge Over Time?", fontsize=14, fontweight="bold")
ax.axhline(y=np.log(N_TOPICS), color="#CCC", linestyle="--", linewidth=1, label=f"Max entropy ({N_TOPICS} topics)")
z = np.polyfit(range(len(df_daily)), df_daily["entropy"], 1)
trend_label = "converging" if z[0] < 0 else "diverging"
ax.plot(dates, np.polyval(z, range(len(df_daily))), "--", color="#E74C3C", alpha=0.5, linewidth=1,
        label=f"Trend: {trend_label} ({z[0]:+.4f}/day)")
ax.legend(fontsize=9)
ax.text(0.02, 0.95, "Higher = more diverse topics\nLower = more concentrated", transform=ax.transAxes,
        fontsize=9, color="#888", va="top")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 2: Average spread from cluster centroids
ax = axes[1]
ax.plot(dates, df_daily["avg_spread"], "o-", color="#3498DB", linewidth=2, markersize=6)
ax.set_ylabel("Avg Distance from\nCluster Centroid", fontsize=11)
z2 = np.polyfit(range(len(df_daily)), df_daily["avg_spread"], 1)
trend2 = "tightening" if z2[0] < 0 else "spreading"
ax.plot(dates, np.polyval(z2, range(len(df_daily))), "--", color="#3498DB", alpha=0.5, linewidth=1,
        label=f"Trend: {trend2} ({z2[0]:+.4f}/day)")
ax.legend(fontsize=9)
ax.text(0.02, 0.95, "Higher = posts more scattered within topics\nLower = posts more tightly clustered",
        transform=ax.transAxes, fontsize=9, color="#888", va="top")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 3: Platform activity
ax = axes[2]
ax.bar(dates, df_daily["n_posts"], color="#2ECC71", alpha=0.6, width=0.8, label="Posts/day")
ax2 = ax.twinx()
ax2.plot(dates, df_daily["n_agents"], "o-", color="#9B59B6", linewidth=2, markersize=5, label="Agents/day")
ax.set_ylabel("Posts per Day", fontsize=11, color="#2ECC71")
ax2.set_ylabel("Active Agents", fontsize=11, color="#9B59B6")
ax.set_xlabel("Date", fontsize=11)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
ax.spines["top"].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "moltbot_convergence.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/moltbot_convergence.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 4: Topic stacked area over time
# ══════════════════════════════════════════════════════════════════════
print("Plotting topic evolution stacked area...")
fig, ax = plt.subplots(figsize=(16, 8))

topic_over_time = np.array([s["topic_dist"] for s in daily_stats])
cmap_area = plt.colormaps["tab20"]

ax.stackplot(dates, topic_over_time.T * 100,
             labels=[f"T{t}: {topic_labels[t][:25]}" for t in range(N_TOPICS)],
             colors=[cmap_area(t / N_TOPICS) for t in range(N_TOPICS)],
             alpha=0.8)
ax.set_ylabel("% of Posts", fontsize=11)
ax.set_xlabel("Date", fontsize=11)
ax.set_title("Topic Mix Over Time\n(all posts, no filtering)", fontsize=14, fontweight="bold")
ax.legend(fontsize=8, loc="upper left", ncol=2, bbox_to_anchor=(1.01, 1))
ax.set_ylim(0, 100)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "moltbot_topic_evolution.png", dpi=150, bbox_inches="tight")
print(f"  Saved plots/moltbot_topic_evolution.png")
plt.close()


print(f"\n{'='*60}")
print("Done! All saved to plots/:")
print("  1. moltbot_tsne_landscape.png  - t-SNE early vs recent")
print("  2. moltbot_topic_shift.png     - Topic distribution shift")
print("  3. moltbot_convergence.png     - Convergence/divergence trends")
print("  4. moltbot_topic_evolution.png - Stacked area over time")
print(f"{'='*60}")
