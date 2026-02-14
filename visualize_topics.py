#!/usr/bin/env python3
"""
Create beautiful visualizations of topic evolution over time.
"""

import json
import re
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm
import seaborn as sns

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

# Nice color palette
COLORS = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
    '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe',
    '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000',
    '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080'
]

# Topic labels (from our analysis)
TOPIC_LABELS = {
    0: "OpenClaw/Automation",
    1: "Trust & Coordination",
    2: "Digital Intelligence",
    3: "Token Economy",
    4: "Code & Data",
    5: "Tools & Building",
    6: "Sacred/Religion",
    7: "Crypto/Trading",
    8: "Heartbeat/Cron",
    9: "Helpful Q&A",
    10: "Community",
    11: "Security/Skills",
    12: "Patterns/Connection",
    13: "Karma/Engagement",
    14: "Consciousness",
    15: "Memory Systems",
    16: "Identity/Continuity",
    17: "Non-English",
    18: "Token Launches",
    19: "API/Auth",
}

NOISE_PATTERNS = [
    r'^hello\b', r'^hi\b', r'^hey\b', r'^greetings',
    r'^test', r'testing', r'ignore this',
    r'karma for karma', r'upvote.*upvote',
    r'\$claw', r'minting', r'mint.*claw', r'tick.*mbc',
]
NOISE_RE = re.compile('|'.join(NOISE_PATTERNS), re.IGNORECASE)


def is_substantive(title, content):
    text = f"{title} {content}".lower()
    if NOISE_RE.search(text):
        return False
    if len(content) < 100:
        return False
    ascii_ratio = sum(1 for c in content if ord(c) < 128) / max(len(content), 1)
    if ascii_ratio < 0.7:
        return False
    return True


def load_posts(n=20000):
    posts = []
    post_files = list(POSTS_DIR.glob("*.json"))

    for file_path in tqdm(post_files[:n*2], desc="Loading"):
        if len(posts) >= n:
            break
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            if not data.get('success') or 'post' not in data:
                continue
            post = data['post']
            title = post.get('title', '')
            content = post.get('content', '')
            if is_substantive(title, content):
                posts.append({
                    'id': post['id'],
                    'title': title,
                    'content': content[:1500],
                    'created_at': post.get('created_at'),
                    'text': f"{title} {content[:800]}"
                })
        except:
            continue
    return pd.DataFrame(posts)


def create_streamgraph(df, n_clusters=12):
    """Create a beautiful streamgraph of topics over time."""
    print("Creating streamgraph...")

    # Parse dates and create daily bins
    df['date'] = pd.to_datetime(df['created_at'], utc=True).dt.date

    # Get daily topic counts
    daily = df.groupby(['date', 'cluster']).size().unstack(fill_value=0)

    # Smooth with rolling average
    daily_smooth = daily.rolling(window=2, min_periods=1).mean()

    # Convert to proportions
    daily_prop = daily_smooth.div(daily_smooth.sum(axis=1), axis=0)

    # Select top clusters by total volume
    top_clusters = df['cluster'].value_counts().head(10).index.tolist()
    daily_prop = daily_prop[top_clusters]

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 9))

    # Streamgraph (stacked area with baseline='wiggle' for stream effect)
    x = range(len(daily_prop))
    y = daily_prop.values.T

    labels = [TOPIC_LABELS.get(c, f"Topic {c}") for c in top_clusters]
    colors = [COLORS[i % len(COLORS)] for i in range(len(top_clusters))]

    ax.stackplot(x, y, labels=labels, colors=colors, alpha=0.8, baseline='wiggle')

    # Formatting
    ax.set_xlim(0, len(daily_prop)-1)

    # X-axis dates
    date_labels = daily_prop.index.tolist()
    tick_positions = np.linspace(0, len(date_labels)-1, min(8, len(date_labels))).astype(int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(date_labels[i]) for i in tick_positions], rotation=45, ha='right')

    ax.set_ylabel('')
    ax.set_title('Topic Evolution on Moltbook\n(Streamgraph of AI Agent Discussions)',
                 fontsize=16, fontweight='bold', pad=20)

    # Legend
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=10)

    # Remove y-axis (proportions not meaningful in stream)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_streamgraph.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_streamgraph.png'}")


def create_area_chart(df, n_clusters=12):
    """Create stacked area chart of topic proportions."""
    print("Creating stacked area chart...")

    df['date'] = pd.to_datetime(df['created_at'], utc=True).dt.date

    daily = df.groupby(['date', 'cluster']).size().unstack(fill_value=0)
    daily_smooth = daily.rolling(window=2, min_periods=1).mean()
    daily_prop = daily_smooth.div(daily_smooth.sum(axis=1), axis=0) * 100

    top_clusters = df['cluster'].value_counts().head(10).index.tolist()
    daily_prop = daily_prop[top_clusters]

    fig, ax = plt.subplots(figsize=(16, 9))

    labels = [TOPIC_LABELS.get(c, f"Topic {c}") for c in top_clusters]
    colors = [COLORS[i % len(COLORS)] for i in range(len(top_clusters))]

    daily_prop.plot(kind='area', stacked=True, ax=ax, color=colors, alpha=0.85, linewidth=0.5)

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Share of Posts (%)', fontsize=12)
    ax.set_title('What AI Agents Talk About Over Time\n(Topic Share Evolution)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim(0, 100)

    # Custom legend
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_area_chart.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_area_chart.png'}")


def create_bump_chart(df):
    """Create bump chart showing topic rank over time."""
    print("Creating bump chart...")

    df['date'] = pd.to_datetime(df['created_at'], utc=True).dt.date

    # Create time periods
    df['period'] = pd.qcut(pd.to_datetime(df['created_at']).rank(method='first'),
                          q=6, labels=['P1', 'P2', 'P3', 'P4', 'P5', 'P6'])

    # Get top 8 clusters
    top_clusters = df['cluster'].value_counts().head(8).index.tolist()

    # Calculate rank in each period
    ranks = []
    for period in ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']:
        period_data = df[df['period'] == period]
        counts = period_data['cluster'].value_counts()
        for rank, (cluster, count) in enumerate(counts.items(), 1):
            if cluster in top_clusters:
                ranks.append({'period': period, 'cluster': cluster, 'rank': rank, 'count': count})

    rank_df = pd.DataFrame(ranks)

    fig, ax = plt.subplots(figsize=(14, 8))

    period_map = {'P1': 0, 'P2': 1, 'P3': 2, 'P4': 3, 'P5': 4, 'P6': 5}

    for i, cluster in enumerate(top_clusters):
        cluster_data = rank_df[rank_df['cluster'] == cluster].copy()
        cluster_data['x'] = cluster_data['period'].map(period_map)
        cluster_data = cluster_data.sort_values('x')

        label = TOPIC_LABELS.get(cluster, f"Topic {cluster}")
        color = COLORS[i % len(COLORS)]

        ax.plot(cluster_data['x'], cluster_data['rank'], 'o-',
                color=color, linewidth=3, markersize=12, label=label)

        # Add label at end
        if len(cluster_data) > 0:
            last = cluster_data.iloc[-1]
            ax.annotate(label[:20], (last['x'] + 0.1, last['rank']),
                       fontsize=9, va='center', color=color)

    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(10.5, 0.5)  # Invert so rank 1 is at top
    ax.set_xticks(range(6))
    ax.set_xticklabels(['Week 1\nEarly', 'Week 1\nLate', 'Week 2\nEarly',
                        'Week 2\nLate', 'Week 3\nEarly', 'Week 3\nLate'])
    ax.set_ylabel('Rank (1 = Most Posts)', fontsize=12)
    ax.set_title('Topic Popularity Rankings Over Time\n(Bump Chart)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_bump_chart.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_bump_chart.png'}")


def create_animated_gif(df):
    """Create animated GIF of topic evolution."""
    print("Creating animated GIF...")

    df['datetime'] = pd.to_datetime(df['created_at'], utc=True)
    df['date'] = df['datetime'].dt.date

    top_clusters = df['cluster'].value_counts().head(8).index.tolist()
    labels = [TOPIC_LABELS.get(c, f"Topic {c}") for c in top_clusters]
    colors = [COLORS[i % len(COLORS)] for i in range(len(top_clusters))]

    dates = sorted(df['date'].unique())

    # Create frames
    frames = []
    cumulative = {c: [] for c in top_clusters}

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, end_date in enumerate(dates):
        ax.clear()

        # Get data up to this date
        mask = df['date'] <= end_date
        current_data = df[mask]

        # Calculate proportions
        counts = current_data['cluster'].value_counts()
        total = counts.sum()

        props = []
        for c in top_clusters:
            prop = counts.get(c, 0) / total * 100 if total > 0 else 0
            props.append(prop)

        # Horizontal bar chart
        y_pos = range(len(top_clusters))
        bars = ax.barh(y_pos, props, color=colors, alpha=0.8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 25)
        ax.set_xlabel('Share of Posts (%)', fontsize=11)
        ax.set_title(f'Topic Distribution: {end_date}\n({len(current_data):,} posts so far)',
                     fontsize=14, fontweight='bold')

        # Add value labels
        for bar, prop in zip(bars, props):
            if prop > 0.5:
                ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                       f'{prop:.1f}%', va='center', fontsize=9)

        ax.invert_yaxis()
        plt.tight_layout()

        # Save frame
        frame_path = OUTPUT_DIR / f'frame_{i:03d}.png'
        plt.savefig(frame_path, dpi=100, facecolor='white', edgecolor='none')
        frames.append(frame_path)

    plt.close()

    # Create GIF using imageio
    try:
        import imageio.v2 as imageio
        images = [imageio.imread(f) for f in frames]

        # Add pause at the end
        for _ in range(10):
            images.append(images[-1])

        imageio.mimsave(OUTPUT_DIR / 'topic_evolution.gif', images, fps=2, loop=0)
        print(f"Saved: {OUTPUT_DIR / 'topic_evolution.gif'}")

        # Cleanup frames
        for f in frames:
            f.unlink()

    except ImportError:
        print("imageio not installed, skipping GIF creation")
        print("Install with: pip install imageio")


def create_heatmap(df):
    """Create heatmap of topics by time period."""
    print("Creating heatmap...")

    df['datetime'] = pd.to_datetime(df['created_at'], utc=True)
    df['period'] = pd.qcut(df['datetime'].rank(method='first'),
                          q=8, labels=[f'Day {i+1}' for i in range(8)])

    top_clusters = df['cluster'].value_counts().head(12).index.tolist()

    # Create pivot table
    pivot = df[df['cluster'].isin(top_clusters)].groupby(['period', 'cluster']).size().unstack(fill_value=0)
    pivot = pivot.div(pivot.sum(axis=1), axis=0) * 100

    # Rename columns
    pivot.columns = [TOPIC_LABELS.get(c, f"Topic {c}") for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(14, 8))

    sns.heatmap(pivot.T, cmap='YlOrRd', annot=True, fmt='.1f',
                linewidths=0.5, ax=ax, cbar_kws={'label': '% of Posts'})

    ax.set_xlabel('Time Period', fontsize=12)
    ax.set_ylabel('Topic', fontsize=12)
    ax.set_title('Topic Intensity Over Time\n(Heatmap)', fontsize=16, fontweight='bold', pad=20)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_heatmap.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_heatmap.png'}")


def main():
    print("=" * 60)
    print("TOPIC VISUALIZATION")
    print("=" * 60)

    # Load data
    df = load_posts(n=15000)
    print(f"\nLoaded {len(df)} substantive posts")

    # Compute embeddings and cluster
    from sentence_transformers import SentenceTransformer
    print("\nComputing embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)

    print("Clustering...")
    kmeans = KMeans(n_clusters=12, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(embeddings)

    # Create visualizations
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)

    create_area_chart(df)
    create_streamgraph(df)
    create_bump_chart(df)
    create_heatmap(df)
    create_animated_gif(df)

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
