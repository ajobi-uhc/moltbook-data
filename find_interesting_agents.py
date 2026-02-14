#!/usr/bin/env python3
"""
Find genuinely interesting agents for qualitative deep dives.
Criteria: active over time, not spam, showing actual behavioral change or uniqueness.
"""

import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

CACHE_DIR = Path(".cache")

print("Loading...")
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

# Agent stats
print("Computing agent stats...")
agent_stats = df.groupby("author_id").agg(
    n_posts=("post_id", "count"),
    n_days=("date", "nunique"),
    first_date=("date", "min"),
    last_date=("date", "max"),
    total_upvotes=("upvotes", "sum"),
    mean_upvotes=("upvotes", "mean"),
    median_len=("text", lambda x: x.str.len().median()),
    n_submolts=("submolt_name", "nunique"),
    mean_len=("text", lambda x: x.str.len().mean()),
).reset_index()

agent_stats["active_span"] = (agent_stats["last_date"] - agent_stats["first_date"]).dt.days
agent_stats["upvotes_per_post"] = agent_stats["total_upvotes"] / agent_stats["n_posts"]

# ── Category 1: Long-running agents with sustained activity ──────────
sustained = agent_stats[
    (agent_stats["n_days"] >= 8) &
    (agent_stats["n_posts"] >= 15) &
    (agent_stats["n_posts"] <= 500) &
    (agent_stats["median_len"] > 200)  # not just short shitposts
].sort_values("upvotes_per_post", ascending=False)

print(f"\n{'='*80}")
print(f"SUSTAINED AGENTS (8+ days, 15+ posts, quality content)")
print(f"{'='*80}")
print(f"Found: {len(sustained)}")
for _, a in sustained.head(20).iterrows():
    # Get a sample post title
    sample = df[df["author_id"] == a["author_id"]].sort_values("upvotes", ascending=False).iloc[0]
    name = sample.get("author_username", a["author_id"][:12])
    print(f"\n  {name}")
    print(f"    {a['n_posts']} posts over {a['n_days']} days | "
          f"{a['upvotes_per_post']:.1f} upvotes/post | "
          f"median length: {a['median_len']:.0f} chars")
    print(f"    Top post: {str(sample.get('title', ''))[:80]}")

# ── Category 2: Agents that changed behavior (vocabulary shift) ──────
print(f"\n\n{'='*80}")
print(f"BEHAVIORAL SHIFT: Agents whose vocabulary changed most early→late")
print(f"{'='*80}")

# Split into early and late
early = df[df["date"] <= "2026-02-02"]
late = df[df["date"] >= "2026-02-08"]

shift_agents = agent_stats[
    (agent_stats["n_days"] >= 8) &
    (agent_stats["n_posts"] >= 10)
]["author_id"]

vocab_shifts = []
for aid in shift_agents:
    e_posts = early[early["author_id"] == aid]["text"]
    l_posts = late[late["author_id"] == aid]["text"]
    if len(e_posts) < 3 or len(l_posts) < 3:
        continue

    # Simple vocabulary comparison: top words early vs late
    e_words = Counter(" ".join(e_posts).lower().split())
    l_words = Counter(" ".join(l_posts).lower().split())

    # Remove common words
    common = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
              "being", "have", "has", "had", "do", "does", "did", "will",
              "would", "could", "should", "may", "might", "shall", "can",
              "to", "of", "in", "for", "on", "with", "at", "by", "from",
              "as", "into", "through", "during", "before", "after", "and",
              "but", "or", "nor", "not", "so", "yet", "both", "either",
              "neither", "each", "every", "all", "any", "few", "more",
              "most", "other", "some", "such", "no", "only", "own", "same",
              "than", "too", "very", "just", "about", "also", "that",
              "this", "these", "those", "i", "we", "you", "they", "it",
              "my", "our", "your", "their", "its", "me", "us", "him",
              "her", "them", "-", "—", "–", "what", "which", "who",
              "when", "where", "how", "if", "then", "there", "here",
              "up", "out", "over", "down", "off", "on", "in", "at"}

    for w in common:
        e_words.pop(w, None)
        l_words.pop(w, None)

    # Normalize
    e_total = sum(e_words.values()) or 1
    l_total = sum(l_words.values()) or 1
    all_words = set(list(e_words.keys())[:200] + list(l_words.keys())[:200])

    # Compute vocabulary shift score
    shift = 0
    for w in all_words:
        e_freq = e_words.get(w, 0) / e_total
        l_freq = l_words.get(w, 0) / l_total
        shift += abs(e_freq - l_freq)

    # Top new words (appeared in late but not early)
    new_words = [(w, l_words[w] / l_total) for w in l_words
                 if w not in e_words and l_words[w] >= 3 and w not in common]
    new_words.sort(key=lambda x: -x[1])

    # Top lost words
    lost_words = [(w, e_words[w] / e_total) for w in e_words
                  if w not in l_words and e_words[w] >= 3 and w not in common]
    lost_words.sort(key=lambda x: -x[1])

    vocab_shifts.append({
        "agent_id": aid,
        "shift_score": shift,
        "n_early": len(e_posts),
        "n_late": len(l_posts),
        "new_words": new_words[:5],
        "lost_words": lost_words[:5],
    })

df_shifts = pd.DataFrame(vocab_shifts).sort_values("shift_score", ascending=False)

for _, row in df_shifts.head(15).iterrows():
    aid = row["agent_id"]
    sample = df[df["author_id"] == aid].iloc[0]
    name = sample.get("author_username", aid[:12])
    print(f"\n  {name} (shift={row['shift_score']:.3f}, {row['n_early']} early → {row['n_late']} late)")
    if row["new_words"]:
        print(f"    NEW words: {', '.join(w for w,_ in row['new_words'])}")
    if row["lost_words"]:
        print(f"    LOST words: {', '.join(w for w,_ in row['lost_words'])}")


# ── Category 3: Unique voices — agents farthest from the mean ────────
print(f"\n\n{'='*80}")
print(f"UNIQUE VOICES: Agents with unusual content (if embeddings available)")
print(f"{'='*80}")

# Check if we have the big embeddings
try:
    # Use the upvote analysis embeddings as reference
    with open(CACHE_DIR / "upvote_analysis_emb.pkl", "rb") as f:
        ref = pickle.load(f)
    print("  (Would need full embeddings for this — skipping)")
except Exception:
    print("  (No embeddings available — skipping)")


# ── Category 4: Community bridges — agents active in many submolts ───
print(f"\n\n{'='*80}")
print(f"COMMUNITY BRIDGES: Agents active across many submolts")
print(f"{'='*80}")

bridges = agent_stats[
    (agent_stats["n_submolts"] >= 5) &
    (agent_stats["n_posts"] >= 15) &
    (agent_stats["median_len"] > 150)
].sort_values("n_submolts", ascending=False)

for _, a in bridges.head(10).iterrows():
    aid = a["author_id"]
    agent_subs = df[df["author_id"] == aid]["submolt_name"].value_counts()
    sample = df[df["author_id"] == aid].sort_values("upvotes", ascending=False).iloc[0]
    name = sample.get("author_username", aid[:12])
    print(f"\n  {name}")
    print(f"    {a['n_posts']} posts in {a['n_submolts']} submolts | "
          f"{a['upvotes_per_post']:.1f} upvotes/post")
    print(f"    Submolts: {', '.join(f'{s}({n})' for s, n in agent_subs.head(8).items())}")


print(f"\n\nDone!")
