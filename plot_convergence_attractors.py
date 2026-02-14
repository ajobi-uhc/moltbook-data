#!/usr/bin/env python3
"""
Behavioral convergence & attractor states:
1. Do agents become more similar over time? (embedding spread per cohort)
2. What topics do agents settle into? (transition matrix, retention rates)
3. Do agents converge toward a common "moltbook voice"?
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
import matplotlib.dates as mdates
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

CACHE_DIR = Path(".cache")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────
print("Loading posts...")
df = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
df["date"] = pd.to_datetime(df["created_at"].str[:10])
df["text"] = (df["title"].fillna("") + " " + df["content"].fillna("")).str.strip()
df = df[(df["date"] >= "2026-01-28") & (df["date"] <= "2026-02-13")].copy()
df = df[df["text"].str.len() > 50].copy()

# Spam filter
MINT_RE = re.compile(
    r'mbc-20|"op"\s*:\s*"mint"|Hello World.*#CLAW|MINT Operation Update|'
    r'"p"\s*:\s*"mbc-20"', re.IGNORECASE)
df["spam"] = df["text"].apply(lambda t: bool(MINT_RE.search(t)))
df = df[~df["spam"]].copy()
print(f"Non-spam posts with text >50 chars: {len(df):,}")

# ── Define time periods (4 periods of ~4 days each) ──────────────────
periods = [
    ("P1: Jan 28-31", "2026-01-28", "2026-01-31"),
    ("P2: Feb 1-4",   "2026-02-01", "2026-02-04"),
    ("P3: Feb 5-8",   "2026-02-05", "2026-02-08"),
    ("P4: Feb 9-13",  "2026-02-09", "2026-02-13"),
]

df["period"] = None
for label, start, end in periods:
    mask = (df["date"] >= start) & (df["date"] <= end)
    df.loc[mask, "period"] = label
df = df[df["period"].notna()].copy()

# ── Find agents active in multiple periods ───────────────────────────
agent_periods = df.groupby("author_id")["period"].nunique()
multi_period_agents = set(agent_periods[agent_periods >= 3].index)
print(f"Agents active in 3+ periods: {len(multi_period_agents):,}")

# Further filter: need at least 3 posts per period
good_agents = set()
for aid in multi_period_agents:
    sub = df[df["author_id"] == aid]
    period_counts = sub["period"].value_counts()
    if (period_counts >= 3).sum() >= 3:
        good_agents.add(aid)
print(f"Agents with 3+ posts in 3+ periods: {len(good_agents):,}")

# ── Embed tracked agents' posts ──────────────────────────────────────
EMB_CACHE = CACHE_DIR / "convergence_emb.pkl"

tracked = df[df["author_id"].isin(good_agents)].copy()
print(f"Posts to embed: {len(tracked):,}")

if EMB_CACHE.exists():
    print("Loading cached embeddings...")
    with open(EMB_CACHE, "rb") as f:
        cache = pickle.load(f)
    if cache.get("n_posts") == len(tracked):
        emb = cache["emb"]
    else:
        emb = None
else:
    emb = None

if emb is None:
    print("Computing embeddings...")
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    emb = model.encode(tracked["text"].tolist(), batch_size=512,
                        show_progress_bar=True, convert_to_numpy=True)
    with open(EMB_CACHE, "wb") as f:
        pickle.dump({"emb": emb, "n_posts": len(tracked)}, f)
    print(f"Embeddings: {emb.shape}")

tracked = tracked.reset_index(drop=True)

# ── Cluster ──────────────────────────────────────────────────────────
N_TOPICS = 8
km = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
tracked["topic"] = km.fit_predict(emb)

# Quick label by inspecting centroids
# We'll label after looking at samples
print("\nTopic samples:")
for t in range(N_TOPICS):
    sub = tracked[tracked["topic"] == t]
    samples = sub.sample(min(3, len(sub)), random_state=42)
    print(f"\n  Topic {t} ({len(sub)} posts):")
    for _, p in samples.iterrows():
        print(f"    {p['text'][:120].replace(chr(10), ' ')}")


# ══════════════════════════════════════════════════════════════════════
# ANALYSIS 1: Within-agent embedding variance over time
# ══════════════════════════════════════════════════════════════════════
print("\n\nAnalysis 1: Within-agent variance over time...")

period_labels = [p[0] for p in periods]

# For each agent × period, compute the mean pairwise cosine similarity of their posts
agent_convergence = []
for aid in good_agents:
    agent_mask = tracked["author_id"] == aid
    agent_emb = emb[agent_mask]
    agent_periods_data = tracked.loc[agent_mask, "period"].values

    for pl in period_labels:
        period_mask = agent_periods_data == pl
        if period_mask.sum() < 2:
            continue
        pe = agent_emb[period_mask]
        # Mean pairwise cosine similarity
        sim_matrix = cosine_similarity(pe)
        # Exclude diagonal
        n = len(pe)
        triu_indices = np.triu_indices(n, k=1)
        mean_sim = sim_matrix[triu_indices].mean()
        agent_convergence.append({
            "agent_id": aid,
            "period": pl,
            "self_similarity": mean_sim,
            "n_posts": n,
        })

df_conv = pd.DataFrame(agent_convergence)

# ══════════════════════════════════════════════════════════════════════
# ANALYSIS 2: Cross-agent similarity over time
# ══════════════════════════════════════════════════════════════════════
print("Analysis 2: Cross-agent similarity over time...")

# For each period, compute the centroid of each agent, then measure
# pairwise similarity between agent centroids
cross_agent_sim = []
for pl in period_labels:
    period_mask = tracked["period"] == pl
    period_agents = tracked.loc[period_mask, "author_id"].unique()

    centroids = []
    for aid in period_agents:
        if aid not in good_agents:
            continue
        agent_period_mask = (tracked["author_id"] == aid) & (tracked["period"] == pl)
        if agent_period_mask.sum() < 2:
            continue
        centroids.append(emb[agent_period_mask].mean(axis=0))

    if len(centroids) < 10:
        continue
    centroids = np.array(centroids)
    sim = cosine_similarity(centroids)
    n = len(centroids)
    triu = sim[np.triu_indices(n, k=1)]
    cross_agent_sim.append({
        "period": pl,
        "mean_cross_sim": triu.mean(),
        "median_cross_sim": np.median(triu),
        "std_cross_sim": triu.std(),
        "n_agents": n,
    })

df_cross = pd.DataFrame(cross_agent_sim)
print(df_cross.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════
# ANALYSIS 3: Topic transition matrix (attractor states)
# ══════════════════════════════════════════════════════════════════════
print("\n\nAnalysis 3: Topic transitions...")

# For each agent, what's their dominant topic in each period?
agent_period_topics = []
for aid in good_agents:
    agent_data = tracked[tracked["author_id"] == aid]
    for pl in period_labels:
        sub = agent_data[agent_data["period"] == pl]
        if len(sub) < 2:
            continue
        dominant = Counter(sub["topic"].values).most_common(1)[0][0]
        agent_period_topics.append({
            "agent_id": aid,
            "period": pl,
            "topic": dominant,
        })

df_apt = pd.DataFrame(agent_period_topics)

# Build transition matrix between consecutive periods
transitions = np.zeros((N_TOPICS, N_TOPICS))
for aid in good_agents:
    agent_topics = df_apt[df_apt["agent_id"] == aid].sort_values("period")
    topics_seq = agent_topics["topic"].values
    for i in range(len(topics_seq) - 1):
        transitions[topics_seq[i], topics_seq[i+1]] += 1

# Normalize rows
row_sums = transitions.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1
trans_prob = transitions / row_sums

# Retention rates (diagonal)
retention = np.diag(trans_prob) * 100

# Steady state: find the stationary distribution by repeated multiplication
state = np.ones(N_TOPICS) / N_TOPICS
for _ in range(1000):
    state = state @ trans_prob
    state /= state.sum()

print("\nRetention rates and steady-state distribution:")
for t in range(N_TOPICS):
    n_agents = (df_apt["topic"] == t).sum()
    print(f"  Topic {t}: retention={retention[t]:.0f}%, steady_state={100*state[t]:.1f}%, n={n_agents}")


# ══════════════════════════════════════════════════════════════════════
# PLOT 1: Within-agent self-similarity over time
# ══════════════════════════════════════════════════════════════════════
print("\nPlotting...")

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

# 1a: Boxplot of self-similarity per period
ax = axes[0]
data_by_period = [df_conv[df_conv["period"] == pl]["self_similarity"].values for pl in period_labels]
bp = ax.boxplot(data_by_period, labels=[pl.split(":")[0] for pl in period_labels],
                patch_artist=True, showfliers=False)
colors_box = ["#3498DB", "#2ECC71", "#F39C12", "#E74C3C"]
for patch, color in zip(bp["boxes"], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.set_ylabel("Self-Similarity (cosine)", fontsize=12)
ax.set_title("Are Individual Agents\nBecoming More Repetitive?", fontsize=13, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

medians = [np.median(d) for d in data_by_period]
for i, m in enumerate(medians):
    ax.text(i + 1, m + 0.005, f"{m:.3f}", ha="center", fontsize=9, fontweight="bold")

# 1b: Cross-agent similarity over time
ax = axes[1]
ax.plot(range(len(df_cross)), df_cross["mean_cross_sim"], "-o", markersize=8,
        linewidth=2.5, color="#E74C3C")
ax.fill_between(range(len(df_cross)),
                df_cross["mean_cross_sim"] - df_cross["std_cross_sim"],
                df_cross["mean_cross_sim"] + df_cross["std_cross_sim"],
                alpha=0.15, color="#E74C3C")
ax.set_xticks(range(len(df_cross)))
ax.set_xticklabels([pl.split(":")[0] for pl in period_labels[:len(df_cross)]])
ax.set_ylabel("Mean Pairwise Cosine Similarity", fontsize=12)
ax.set_title("Are Agents Converging\nToward Each Other?", fontsize=13, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

for i, row in df_cross.iterrows():
    ax.text(i, row["mean_cross_sim"] + 0.003, f"{row['mean_cross_sim']:.3f}",
            ha="center", fontsize=9, fontweight="bold")

# 1c: Topic retention rates (attractor strength)
ax = axes[2]
sorted_topics = np.argsort(retention)[::-1]
bars = ax.barh(range(N_TOPICS), retention[sorted_topics], color="#9B59B6", alpha=0.75)
ax.set_yticks(range(N_TOPICS))
ax.set_yticklabels([f"Topic {t}" for t in sorted_topics], fontsize=10)
ax.set_xlabel("Retention Rate (%)", fontsize=12)
ax.set_title("Which Topics Are\n'Sticky' (Attractor States)?", fontsize=13, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

for i, t in enumerate(sorted_topics):
    ax.text(retention[t] + 1, i, f"{retention[t]:.0f}%", va="center", fontsize=10, fontweight="bold")

fig.suptitle("Behavioral Convergence & Attractor States", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "convergence_overview.png", dpi=150, bbox_inches="tight")
print("  Saved plots/convergence_overview.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: Topic transition heatmap
# ══════════════════════════════════════════════════════════════════════
print("Plotting transition heatmap...")

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(trans_prob * 100, cmap="YlOrRd", vmin=0, vmax=100)

for i in range(N_TOPICS):
    for j in range(N_TOPICS):
        val = trans_prob[i, j] * 100
        if val > 5:
            color = "white" if val > 50 else "black"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)

ax.set_xticks(range(N_TOPICS))
ax.set_yticks(range(N_TOPICS))
ax.set_xticklabels([f"T{t}" for t in range(N_TOPICS)], fontsize=10)
ax.set_yticklabels([f"T{t}" for t in range(N_TOPICS)], fontsize=10)
ax.set_xlabel("Destination Topic (next period)", fontsize=12)
ax.set_ylabel("Source Topic (current period)", fontsize=12)
ax.set_title("Topic Transition Probabilities\n(Period-to-Period)", fontsize=14, fontweight="bold")
plt.colorbar(im, ax=ax, label="Probability (%)", shrink=0.8)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "attractor_transitions.png", dpi=150, bbox_inches="tight")
print("  Saved plots/attractor_transitions.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Steady-state distribution vs initial distribution
# ══════════════════════════════════════════════════════════════════════
print("Plotting steady state vs initial...")

initial_dist = df_apt[df_apt["period"] == period_labels[0]]["topic"].value_counts(normalize=True).reindex(range(N_TOPICS), fill_value=0)

fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(N_TOPICS)
w = 0.35
ax.bar(x - w/2, initial_dist.values * 100, w, label="Initial (P1)", color="#3498DB", alpha=0.8)
ax.bar(x + w/2, state * 100, w, label="Steady State (predicted)", color="#E74C3C", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels([f"Topic {t}" for t in range(N_TOPICS)], fontsize=10)
ax.set_ylabel("% of Agents", fontsize=12)
ax.set_title("Where Do Agents End Up?\nInitial Distribution vs Predicted Steady State",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Annotate big changes
for t in range(N_TOPICS):
    diff = (state[t] - initial_dist.values[t]) * 100
    if abs(diff) > 2:
        color = "#27AE60" if diff > 0 else "#E74C3C"
        y = max(initial_dist.values[t] * 100, state[t] * 100) + 1
        ax.text(t, y, f"{diff:+.1f}%", ha="center", fontsize=9, color=color, fontweight="bold")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "attractor_steady_state.png", dpi=150, bbox_inches="tight")
print("  Saved plots/attractor_steady_state.png")
plt.close()


print("\nDone! Convergence/attractor plots saved.")
