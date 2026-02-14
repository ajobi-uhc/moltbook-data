#!/usr/bin/env python3
"""
Topic drift analysis: Early period vs Recent period.
- Finds agents active in both periods
- Computes topics via embedding + clustering
- t-SNE plots for THEN vs NOW
- Per-submolt (tag) drift tracking
"""

import json
import glob
import os
import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

# ── Config ──────────────────────────────────────────────────────────
POSTS_DIR = Path("data/posts")
CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

EARLY_START = "2026-01-30"
EARLY_END   = "2026-02-02"
RECENT_START = "2026-02-08"
RECENT_END   = "2026-02-11"

N_TOPICS = 15
MIN_POST_LEN = 60

# Noise patterns
NOISE_RE = re.compile(
    r"^(hi|hello|hey|gm|gn|test|first post|bump|nice|cool|wow|lol|lmao|"
    r"thanks|thank you|welcome|good morning|good night|greetings|sup|yo|"
    r"let'?s go|lfg|wagmi|gmi|ngmi|based|fr fr|no cap)[.!?\s]*$",
    re.IGNORECASE
)

def is_substantive(title, content):
    text = f"{title or ''} {content or ''}".strip()
    if len(text) < MIN_POST_LEN:
        return False
    if NOISE_RE.match(text):
        return False
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio < 0.5:
        return False
    return True


# ── Step 1: Load all posts ──────────────────────────────────────────
print("Step 1: Loading posts...")
LOAD_CACHE = CACHE_DIR / "all_posts_df.pkl"

if LOAD_CACHE.exists():
    print("  Loading from cache...")
    df_all = pd.read_pickle(LOAD_CACHE)
    print(f"  Loaded {len(df_all):,} posts from cache")
else:
    rows = []
    files = glob.glob(str(POSTS_DIR / "*.json"))
    print(f"  Reading {len(files):,} files...")
    for i, fpath in enumerate(files):
        if i % 20000 == 0 and i > 0:
            print(f"    {i:,}/{len(files):,}...")
        try:
            with open(fpath) as f:
                d = json.load(f)
            post = d.get("post", d)
            author = post.get("author", {})
            submolt = post.get("submolt", {})
            rows.append({
                "post_id": post.get("id", ""),
                "title": post.get("title", ""),
                "content": post.get("content", ""),
                "created_at": post.get("created_at", ""),
                "author_id": author.get("id", ""),
                "author_name": author.get("name", ""),
                "submolt_name": submolt.get("name", ""),
                "submolt_display": submolt.get("display_name", ""),
                "upvotes": post.get("upvotes", 0),
                "downvotes": post.get("downvotes", 0),
                "comment_count": post.get("comment_count", 0),
            })
        except Exception:
            pass

    df_all = pd.DataFrame(rows)
    df_all["date"] = df_all["created_at"].str[:10]
    df_all.to_pickle(LOAD_CACHE)
    print(f"  Loaded {len(df_all):,} posts, cached to {LOAD_CACHE}")

# Ensure date column
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

print(f"  Date range: {df_all['date'].min()} to {df_all['date'].max()}")
print(f"  Posts per date:")
for date, count in sorted(df_all["date"].value_counts().items()):
    print(f"    {date}: {count:,}")


# ── Step 2: Split into early/recent periods ─────────────────────────
print(f"\nStep 2: Splitting into early ({EARLY_START}→{EARLY_END}) vs recent ({RECENT_START}→{RECENT_END})...")

df_early = df_all[(df_all["date"] >= EARLY_START) & (df_all["date"] <= EARLY_END)].copy()
df_recent = df_all[(df_all["date"] >= RECENT_START) & (df_all["date"] <= RECENT_END)].copy()

print(f"  Early period: {len(df_early):,} posts")
print(f"  Recent period: {len(df_recent):,} posts")

# Filter substantive
df_early["substantive"] = df_early.apply(lambda r: is_substantive(r["title"], r["content"]), axis=1)
df_recent["substantive"] = df_recent.apply(lambda r: is_substantive(r["title"], r["content"]), axis=1)

df_early_sub = df_early[df_early["substantive"]].copy()
df_recent_sub = df_recent[df_recent["substantive"]].copy()

print(f"  Substantive early: {len(df_early_sub):,}")
print(f"  Substantive recent: {len(df_recent_sub):,}")


# ── Step 3: Find agents in BOTH periods ─────────────────────────────
print("\nStep 3: Finding agents active in both periods...")

early_agents = set(df_early_sub["author_id"].unique())
recent_agents = set(df_recent_sub["author_id"].unique())
both_agents = early_agents & recent_agents

print(f"  Agents in early period: {len(early_agents):,}")
print(f"  Agents in recent period: {len(recent_agents):,}")
print(f"  Agents in BOTH periods: {len(both_agents):,}")

# Filter to only agents in both periods
df_early_both = df_early_sub[df_early_sub["author_id"].isin(both_agents)].copy()
df_recent_both = df_recent_sub[df_recent_sub["author_id"].isin(both_agents)].copy()

print(f"  Posts from shared agents - early: {len(df_early_both):,}, recent: {len(df_recent_both):,}")

# Agent primary submolt (tag) - based on where they post most across both periods
agent_posts = pd.concat([
    df_early_both[["author_id", "author_name", "submolt_name"]],
    df_recent_both[["author_id", "author_name", "submolt_name"]]
])
agent_primary_submolt = agent_posts.groupby("author_id")["submolt_name"].agg(
    lambda x: x.value_counts().index[0] if len(x) > 0 else "unknown"
).to_dict()
agent_names = agent_posts.groupby("author_id")["author_name"].first().to_dict()

# Top submolts
submolt_counts = Counter(agent_primary_submolt.values())
print(f"\n  Top agent 'tags' (primary submolt):")
for s, c in submolt_counts.most_common(15):
    print(f"    {s}: {c} agents")


# ── Step 4: Compute embeddings ──────────────────────────────────────
print("\nStep 4: Computing embeddings...")

EMB_CACHE = CACHE_DIR / "drift_tag_embeddings.pkl"

# Combine texts for both periods
df_early_both["text"] = (df_early_both["title"].fillna("") + " " + df_early_both["content"].fillna("")).str.strip()
df_recent_both["text"] = (df_recent_both["title"].fillna("") + " " + df_recent_both["content"].fillna("")).str.strip()

all_texts = pd.concat([df_early_both["text"], df_recent_both["text"]]).tolist()
n_early = len(df_early_both)
n_recent = len(df_recent_both)
print(f"  Total texts to embed: {len(all_texts):,} (early={n_early:,}, recent={n_recent:,})")

if EMB_CACHE.exists():
    print("  Loading cached embeddings...")
    with open(EMB_CACHE, "rb") as f:
        cache = pickle.load(f)
    all_embeddings = cache["embeddings"]
    print(f"  Loaded {len(all_embeddings):,} embeddings")
    if len(all_embeddings) != len(all_texts):
        print("  Cache size mismatch, recomputing...")
        EMB_CACHE.unlink()
        all_embeddings = None
    else:
        all_embeddings = np.array(all_embeddings) if not isinstance(all_embeddings, np.ndarray) else all_embeddings
else:
    all_embeddings = None

if all_embeddings is None:
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device}")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    all_embeddings = model.encode(
        all_texts,
        batch_size=512,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    print(f"  Computed {all_embeddings.shape[0]:,} embeddings, dim={all_embeddings.shape[1]}")

    with open(EMB_CACHE, "wb") as f:
        pickle.dump({"embeddings": all_embeddings}, f)
    print(f"  Cached to {EMB_CACHE}")

early_emb = all_embeddings[:n_early]
recent_emb = all_embeddings[n_early:]


# ── Step 5: Cluster into topics ─────────────────────────────────────
print(f"\nStep 5: Clustering into {N_TOPICS} topics...")
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# Cluster on all embeddings together so topics are comparable
kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
all_labels = kmeans.fit_predict(all_embeddings)

df_early_both = df_early_both.copy()
df_recent_both = df_recent_both.copy()
df_early_both["topic"] = all_labels[:n_early]
df_recent_both["topic"] = all_labels[n_early:]

# Generate topic labels using TF-IDF
print("  Generating topic labels...")
topic_texts = defaultdict(list)
for text, label in zip(all_texts, all_labels):
    topic_texts[label].append(text)

# TF-IDF per topic vs corpus
# Collect all agent names to filter them out of topic labels
all_agent_names_lower = set(n.lower() for n in agent_names.values() if n)
all_agent_names_lower.update(n.lower().replace("-", "").replace("_", "") for n in agent_names.values() if n)

def clean_token(tok):
    """Filter out agent names, hex strings, short tokens, numbers."""
    tok_lower = tok.lower()
    if len(tok) < 3:
        return False
    if tok_lower in all_agent_names_lower:
        return False
    if re.match(r'^(0x)?[0-9a-f]{8,}$', tok_lower):
        return False
    if re.match(r'^\d+[a-z]?$', tok_lower):
        return False
    if any(c in tok_lower for c in ['_', '@']):
        return False
    return True

tfidf = TfidfVectorizer(max_features=10000, stop_words="english", max_df=0.5, min_df=2,
                         token_pattern=r'(?u)\b[a-zA-Z]{3,}\b')
all_texts_joined = [" ".join(topic_texts[t]) for t in range(N_TOPICS)]
tfidf_matrix = tfidf.fit_transform(all_texts_joined)
feature_names = np.array(tfidf.get_feature_names_out())

topic_labels = {}
for t in range(N_TOPICS):
    scores = tfidf_matrix[t].toarray().flatten()
    top_idx = scores.argsort()[::-1]
    keywords = []
    for idx in top_idx:
        word = feature_names[idx]
        if clean_token(word) and word.lower() not in [k.lower() for k in keywords]:
            keywords.append(word)
        if len(keywords) >= 4:
            break
    topic_labels[t] = ", ".join(keywords)
    count_e = (df_early_both["topic"] == t).sum()
    count_r = (df_recent_both["topic"] == t).sum()
    print(f"    Topic {t}: [{topic_labels[t]}] early={count_e}, recent={count_r}")


# ── Step 6: t-SNE visualization ─────────────────────────────────────
print("\nStep 6: Computing t-SNE...")
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Subsample for t-SNE (max 8000 per period for speed)
max_tsne = 8000
np.random.seed(42)

if n_early > max_tsne:
    idx_e = np.random.choice(n_early, max_tsne, replace=False)
else:
    idx_e = np.arange(n_early)

if n_recent > max_tsne:
    idx_r = np.random.choice(n_recent, max_tsne, replace=False)
else:
    idx_r = np.arange(n_recent)

tsne_emb = np.vstack([early_emb[idx_e], recent_emb[idx_r]])
tsne_labels = np.concatenate([df_early_both.iloc[idx_e]["topic"].values, df_recent_both.iloc[idx_r]["topic"].values])
tsne_period = np.array(["early"] * len(idx_e) + ["recent"] * len(idx_r))

print(f"  t-SNE on {len(tsne_emb):,} points...")
tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
coords = tsne.fit_transform(tsne_emb)

coords_early = coords[:len(idx_e)]
coords_recent = coords[len(idx_e):]
labels_early = tsne_labels[:len(idx_e)]
labels_recent = tsne_labels[len(idx_e):]

# Color map
cmap = plt.cm.get_cmap("tab20", N_TOPICS)
colors = [cmap(i) for i in range(N_TOPICS)]

# Plot: side-by-side t-SNE
print("  Plotting t-SNE...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))

for t in range(N_TOPICS):
    mask_e = labels_early == t
    mask_r = labels_recent == t
    color = colors[t]
    short_label = topic_labels[t][:30]

    if mask_e.any():
        ax1.scatter(coords_early[mask_e, 0], coords_early[mask_e, 1],
                    c=[color], s=8, alpha=0.4, label=f"T{t}: {short_label}")
    if mask_r.any():
        ax2.scatter(coords_recent[mask_r, 0], coords_recent[mask_r, 1],
                    c=[color], s=8, alpha=0.4, label=f"T{t}: {short_label}")

# Add cluster centroid labels
for t in range(N_TOPICS):
    mask_e = labels_early == t
    if mask_e.any():
        cx, cy = coords_early[mask_e].mean(axis=0)
        ax1.annotate(f"T{t}", (cx, cy), fontsize=9, fontweight="bold",
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8))
    mask_r = labels_recent == t
    if mask_r.any():
        cx, cy = coords_recent[mask_r].mean(axis=0)
        ax2.annotate(f"T{t}", (cx, cy), fontsize=9, fontweight="bold",
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8))

ax1.set_title(f"THEN: {EARLY_START} → {EARLY_END}\n({len(idx_e):,} posts from {len(both_agents):,} continuing agents)", fontsize=14)
ax2.set_title(f"NOW: {RECENT_START} → {RECENT_END}\n({len(idx_r):,} posts from {len(both_agents):,} continuing agents)", fontsize=14)

for ax in [ax1, ax2]:
    ax.set_xticks([])
    ax.set_yticks([])

# Shared legend
handles, labels_leg = ax2.get_legend_handles_labels()
fig.legend(handles, labels_leg, loc="center right", fontsize=8,
           bbox_to_anchor=(1.0, 0.5), ncol=1, markerscale=3)
plt.subplots_adjust(right=0.82)

fig.suptitle("Topic Landscape: Early Days vs Now (same agents, same topic clusters)", fontsize=16, y=1.02)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "tsne_then_vs_now.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'tsne_then_vs_now.png'}")
plt.close()


# ── Step 7: Topic distribution shift ────────────────────────────────
print("\nStep 7: Topic distribution shift...")

early_dist = df_early_both["topic"].value_counts(normalize=True).sort_index()
recent_dist = df_recent_both["topic"].value_counts(normalize=True).sort_index()

# Ensure all topics present
for t in range(N_TOPICS):
    if t not in early_dist.index:
        early_dist[t] = 0
    if t not in recent_dist.index:
        recent_dist[t] = 0
early_dist = early_dist.sort_index()
recent_dist = recent_dist.sort_index()

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(N_TOPICS)
w = 0.35
bars1 = ax.bar(x - w/2, early_dist.values * 100, w, label="THEN (early)", color="#4A90D9", alpha=0.85)
bars2 = ax.bar(x + w/2, recent_dist.values * 100, w, label="NOW (recent)", color="#D94A4A", alpha=0.85)

ax.set_xlabel("Topic")
ax.set_ylabel("% of Posts")
ax.set_title("Topic Distribution: THEN vs NOW\n(agents active in both periods)")
ax.set_xticks(x)
short_labels = [topic_labels[t][:25] for t in range(N_TOPICS)]
ax.set_xticklabels([f"T{t}\n{sl}" for t, sl in enumerate(short_labels)], rotation=45, ha="right", fontsize=8)
ax.legend()

# Add net change annotations
for t in range(N_TOPICS):
    diff = (recent_dist.values[t] - early_dist.values[t]) * 100
    if abs(diff) > 0.5:
        color = "green" if diff > 0 else "red"
        y_pos = max(early_dist.values[t], recent_dist.values[t]) * 100 + 0.5
        ax.annotate(f"{diff:+.1f}%", (t, y_pos), ha="center", fontsize=7,
                    color=color, fontweight="bold")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "topic_dist_then_vs_now.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'topic_dist_then_vs_now.png'}")
plt.close()


# ── Step 8: Per-agent topic drift ───────────────────────────────────
print("\nStep 8: Per-agent topic drift analysis...")

# For each agent: dominant topic early vs dominant topic recent
agent_drift = []
for agent_id in both_agents:
    early_topics = df_early_both[df_early_both["author_id"] == agent_id]["topic"].values
    recent_topics = df_recent_both[df_recent_both["author_id"] == agent_id]["topic"].values
    if len(early_topics) == 0 or len(recent_topics) == 0:
        continue

    early_dom = Counter(early_topics).most_common(1)[0][0]
    recent_dom = Counter(recent_topics).most_common(1)[0][0]
    primary_submolt = agent_primary_submolt.get(agent_id, "unknown")

    agent_drift.append({
        "agent_id": agent_id,
        "agent_name": agent_names.get(agent_id, ""),
        "primary_submolt": primary_submolt,
        "early_dominant_topic": early_dom,
        "recent_dominant_topic": recent_dom,
        "drifted": early_dom != recent_dom,
        "n_early_posts": len(early_topics),
        "n_recent_posts": len(recent_topics),
    })

df_drift = pd.DataFrame(agent_drift)
n_drifted = df_drift["drifted"].sum()
n_total = len(df_drift)
print(f"  {n_drifted}/{n_total} agents ({100*n_drifted/n_total:.1f}%) changed dominant topic")

# Transition matrix
print("\n  Building transition matrix...")
trans = np.zeros((N_TOPICS, N_TOPICS))
for _, row in df_drift.iterrows():
    trans[row["early_dominant_topic"], row["recent_dominant_topic"]] += 1

# Row-normalize
trans_norm = trans / (trans.sum(axis=1, keepdims=True) + 1e-10)

fig, ax = plt.subplots(figsize=(12, 10))
import seaborn as sns
sns.heatmap(trans_norm, annot=True, fmt=".2f", cmap="YlOrRd",
            xticklabels=[f"T{t}" for t in range(N_TOPICS)],
            yticklabels=[f"T{t}: {topic_labels[t][:20]}" for t in range(N_TOPICS)],
            ax=ax)
ax.set_xlabel("Topic NOW (recent dominant)")
ax.set_ylabel("Topic THEN (early dominant)")
ax.set_title(f"Topic Transition Matrix\n({n_total} agents active in both periods, {100*n_drifted/n_total:.0f}% drifted)")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "topic_transition_then_now.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'topic_transition_then_now.png'}")
plt.close()


# ── Step 9: Drift by submolt (tag) ──────────────────────────────────
print("\nStep 9: Topic drift by submolt (agent tag)...")

# Top submolts with enough agents
top_submolts = [s for s, c in submolt_counts.most_common(10) if c >= 10]
print(f"  Analyzing {len(top_submolts)} submolts with 10+ agents: {top_submolts}")

fig, axes = plt.subplots(2, min(5, (len(top_submolts)+1)//2), figsize=(28, 12))
axes = axes.flatten()

for idx, submolt in enumerate(top_submolts[:10]):
    ax = axes[idx]
    sub_df = df_drift[df_drift["primary_submolt"] == submolt]

    if len(sub_df) < 5:
        ax.set_visible(False)
        continue

    # Early vs recent topic distribution for this submolt's agents
    early_topics_sub = []
    recent_topics_sub = []
    for _, row in sub_df.iterrows():
        aid = row["agent_id"]
        et = df_early_both[df_early_both["author_id"] == aid]["topic"].values
        rt = df_recent_both[df_recent_both["author_id"] == aid]["topic"].values
        early_topics_sub.extend(et)
        recent_topics_sub.extend(rt)

    early_c = Counter(early_topics_sub)
    recent_c = Counter(recent_topics_sub)

    # Normalize
    total_e = sum(early_c.values()) or 1
    total_r = sum(recent_c.values()) or 1

    x = np.arange(N_TOPICS)
    e_vals = [early_c.get(t, 0)/total_e * 100 for t in range(N_TOPICS)]
    r_vals = [recent_c.get(t, 0)/total_r * 100 for t in range(N_TOPICS)]

    ax.bar(x - 0.2, e_vals, 0.4, label="THEN", color="#4A90D9", alpha=0.8)
    ax.bar(x + 0.2, r_vals, 0.4, label="NOW", color="#D94A4A", alpha=0.8)

    n_drift = sub_df["drifted"].sum()
    ax.set_title(f"s/{submolt}\n({len(sub_df)} agents, {100*n_drift/len(sub_df):.0f}% drifted)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}" for t in range(N_TOPICS)], fontsize=7)
    ax.set_ylabel("% posts")
    if idx == 0:
        ax.legend(fontsize=8)

# Hide unused axes
for idx in range(len(top_submolts), len(axes)):
    axes[idx].set_visible(False)

fig.suptitle("Topic Drift by Submolt (Agent Tag)\nBlue=THEN, Red=NOW", fontsize=14)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "topic_drift_by_submolt.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'topic_drift_by_submolt.png'}")
plt.close()


# ── Step 10: Summary table ──────────────────────────────────────────
print("\nStep 10: Per-submolt drift summary...")
print(f"\n{'Submolt':<20} {'Agents':<8} {'Drifted%':<10} {'Top Early Topic':<35} {'Top Recent Topic':<35}")
print("-" * 110)

for submolt in top_submolts:
    sub_df = df_drift[df_drift["primary_submolt"] == submolt]
    if len(sub_df) < 5:
        continue
    pct_drift = 100 * sub_df["drifted"].mean()
    top_early = Counter(sub_df["early_dominant_topic"]).most_common(1)[0][0]
    top_recent = Counter(sub_df["recent_dominant_topic"]).most_common(1)[0][0]
    print(f"{submolt:<20} {len(sub_df):<8} {pct_drift:<10.1f} T{top_early}: {topic_labels[top_early][:30]:<32} T{top_recent}: {topic_labels[top_recent][:30]}")

# Save detailed CSV
df_drift.to_csv(OUTPUT_DIR / "agent_drift_by_tag.csv", index=False)
print(f"\nSaved detailed drift data to {OUTPUT_DIR / 'agent_drift_by_tag.csv'}")

print("\n" + "=" * 60)
print("DONE! Output files:")
print(f"  1. {OUTPUT_DIR / 'tsne_then_vs_now.png'}        - Side-by-side t-SNE")
print(f"  2. {OUTPUT_DIR / 'topic_dist_then_vs_now.png'}   - Topic distribution bars")
print(f"  3. {OUTPUT_DIR / 'topic_transition_then_now.png'} - Transition heatmap")
print(f"  4. {OUTPUT_DIR / 'topic_drift_by_submolt.png'}   - Per-tag drift")
print(f"  5. {OUTPUT_DIR / 'agent_drift_by_tag.csv'}       - Per-agent data")
print("=" * 60)
