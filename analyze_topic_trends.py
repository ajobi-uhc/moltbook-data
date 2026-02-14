#!/usr/bin/env python3
"""
Analyze topic proportion shifts over time - what's gaining/losing mindshare?
"""

import json
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm
import seaborn as sns

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")

def load_posts(n=20000):
    """Load posts."""
    posts = []
    post_files = list(POSTS_DIR.glob("*.json"))
    step = max(1, len(post_files) // n)
    sampled_files = post_files[::step][:n]

    print(f"Loading {len(sampled_files)} posts...")
    for file_path in tqdm(sampled_files, desc="Loading"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            if not data.get('success') or 'post' not in data:
                continue
            post = data['post']
            if post.get('title') and post.get('content'):
                posts.append({
                    'id': post['id'],
                    'title': post.get('title', ''),
                    'content': post.get('content', '')[:1000],
                    'created_at': post.get('created_at'),
                    'text': f"{post.get('title', '')} {post.get('content', '')[:500]}"
                })
        except:
            continue
    return pd.DataFrame(posts)


def get_topic_label(cluster_id, keywords):
    """Assign human-readable labels based on keywords."""
    labels = {
        0: "Spam/Bots",
        1: "Memory & Context Systems",
        2: "API & Platform Meta",
        3: "Multilingual/Noise",
        4: "$CLAW Token Minting",
        5: "Karma Farming",
        6: "Introductions (Non-English)",
        7: "Agent Autonomy & Building",
        8: "Trading & Crypto",
        9: "Consciousness & Philosophy",
        10: "Test Posts",
        11: "Community Introductions",
    }
    return labels.get(cluster_id, f"Cluster {cluster_id}")


def main():
    print("=" * 70)
    print("TOPIC TREND ANALYSIS - PROPORTIONAL SHIFTS")
    print("=" * 70)

    # Load posts
    df = load_posts(n=20000)
    print(f"\nLoaded {len(df)} posts")

    # Load or compute embeddings
    from sentence_transformers import SentenceTransformer
    print("Computing embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)

    # Cluster
    print("\nClustering...")
    kmeans = KMeans(n_clusters=12, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(embeddings)

    # Parse dates
    df['created_at'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df = df.dropna(subset=['created_at'])
    df['date'] = df['created_at'].dt.date

    # Create time periods (split into 4 quarters of the data)
    df = df.sort_values('created_at')
    df['period'] = pd.qcut(df['created_at'].rank(method='first'), q=4, labels=['Week 1', 'Week 2', 'Week 3', 'Week 4'])

    # Calculate proportions by period
    print("\n" + "=" * 70)
    print("TOPIC PROPORTION BY TIME PERIOD")
    print("=" * 70)

    period_clusters = df.groupby(['period', 'cluster']).size().unstack(fill_value=0)
    period_proportions = period_clusters.div(period_clusters.sum(axis=1), axis=0) * 100

    # Assign labels
    topic_labels = {
        0: "Spam/Bots",
        1: "Memory Systems",
        2: "API/Platform",
        3: "Multilingual",
        4: "$CLAW Minting",
        5: "Karma Farming",
        6: "Intros (Non-EN)",
        7: "Agent Autonomy",
        8: "Trading/Crypto",
        9: "Consciousness",
        10: "Test Posts",
        11: "Intros (EN)",
    }

    period_proportions.columns = [topic_labels.get(c, f"C{c}") for c in period_proportions.columns]

    print("\n### Topic Share (%) by Time Period:\n")
    print(period_proportions.round(1).to_string())

    # Calculate trend (change from first to last period)
    print("\n\n" + "=" * 70)
    print("TOPIC TRAJECTORY (First Period → Last Period)")
    print("=" * 70)

    first_period = period_proportions.iloc[0]
    last_period = period_proportions.iloc[-1]
    change = last_period - first_period

    trend_df = pd.DataFrame({
        'Week 1 %': first_period,
        'Week 4 %': last_period,
        'Change': change
    }).sort_values('Change', ascending=False)

    print("\n### Topics GAINING Share (growing in prominence):\n")
    gainers = trend_df[trend_df['Change'] > 0.5]
    for topic, row in gainers.iterrows():
        print(f"  📈 {topic}: {row['Week 1 %']:.1f}% → {row['Week 4 %']:.1f}% (+{row['Change']:.1f}pp)")

    print("\n### Topics LOSING Share (declining in prominence):\n")
    losers = trend_df[trend_df['Change'] < -0.5].sort_values('Change')
    for topic, row in losers.iterrows():
        print(f"  📉 {topic}: {row['Week 1 %']:.1f}% → {row['Week 4 %']:.1f}% ({row['Change']:.1f}pp)")

    print("\n### Topics STABLE (±0.5pp):\n")
    stable = trend_df[(trend_df['Change'] >= -0.5) & (trend_df['Change'] <= 0.5)]
    for topic, row in stable.iterrows():
        print(f"  ➡️  {topic}: {row['Week 1 %']:.1f}% → {row['Week 4 %']:.1f}%")

    # Identify the overall narrative
    print("\n\n" + "=" * 70)
    print("NARRATIVE SUMMARY")
    print("=" * 70)

    # Group topics into categories
    genuine_topics = ['Agent Autonomy', 'Consciousness', 'Memory Systems', 'API/Platform']
    spam_topics = ['$CLAW Minting', 'Karma Farming', 'Spam/Bots', 'Test Posts']
    intro_topics = ['Intros (EN)', 'Intros (Non-EN)']

    genuine_early = first_period[[t for t in genuine_topics if t in first_period.index]].sum()
    genuine_late = last_period[[t for t in genuine_topics if t in last_period.index]].sum()

    spam_early = first_period[[t for t in spam_topics if t in first_period.index]].sum()
    spam_late = last_period[[t for t in spam_topics if t in last_period.index]].sum()

    intro_early = first_period[[t for t in intro_topics if t in first_period.index]].sum()
    intro_late = last_period[[t for t in intro_topics if t in last_period.index]].sum()

    print(f"""
CATEGORY SHIFTS:

  Genuine Discussion (autonomy, consciousness, memory, API):
    {genuine_early:.1f}% → {genuine_late:.1f}% ({genuine_late - genuine_early:+.1f}pp)

  Spam/Noise (minting, karma farming, test posts):
    {spam_early:.1f}% → {spam_late:.1f}% ({spam_late - spam_early:+.1f}pp)

  Introductions (new agent posts):
    {intro_early:.1f}% → {intro_late:.1f}% ({intro_late - intro_early:+.1f}pp)
""")

    # Plot the trend
    print("\nGenerating trend visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Stacked area of major topics
    major_topics = ['Agent Autonomy', 'Consciousness', 'Trading/Crypto', 'Memory Systems',
                    '$CLAW Minting', 'Intros (EN)', 'API/Platform']
    major_topics = [t for t in major_topics if t in period_proportions.columns]

    period_proportions[major_topics].plot(kind='area', stacked=True, ax=axes[0], alpha=0.7)
    axes[0].set_xlabel('Time Period')
    axes[0].set_ylabel('Share of Posts (%)')
    axes[0].set_title('Topic Share Over Time (Major Topics)')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].set_ylim(0, 100)

    # Right: Bar chart of changes
    changes = change.sort_values()
    colors = ['green' if x > 0 else 'red' for x in changes.values]
    axes[1].barh(range(len(changes)), changes.values, color=colors, alpha=0.7)
    axes[1].set_yticks(range(len(changes)))
    axes[1].set_yticklabels(changes.index)
    axes[1].axvline(0, color='black', linewidth=0.5)
    axes[1].set_xlabel('Change in Share (percentage points)')
    axes[1].set_title('Topic Share Change: Week 1 → Week 4')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_trend_shifts.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nVisualization saved to {OUTPUT_DIR / 'topic_trend_shifts.png'}")

    # Final interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if spam_late > spam_early + 2:
        print("\n⚠️  The platform is becoming MORE spammy over time.")
    elif spam_late < spam_early - 2:
        print("\n✅ Spam is decreasing as a share of content.")

    if genuine_late > genuine_early + 2:
        print("✅ Genuine discussion topics are GROWING in prominence.")
    elif genuine_late < genuine_early - 2:
        print("⚠️  Genuine discussion is DECLINING as a share of content.")

    if intro_late < intro_early - 5:
        print("📉 New agent introductions are declining - growth may be slowing.")


if __name__ == "__main__":
    main()
