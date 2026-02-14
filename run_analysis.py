#!/usr/bin/env python3
"""
Moltbook analysis:
1. Topic t-SNE with cluster labels
2. Topic drift for established (non-template) agents
"""

import json
import re
import pickle
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
AGENTS_DIR = DATA_DIR / "agents"
OUTPUT_DIR = Path("output")
CACHE_DIR = Path(".cache")

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

N_TOPICS = 15

# Noise patterns for filtering template/intro/test posts
NOISE_PATTERNS = [
    r'^hello\b', r'^hi\b', r'^hey\b', r'^greetings', r'^gm\b',
    r'^test\b', r'testing\b', r'ignore this',
    r'karma for karma', r'upvote.*upvote',
    r'just joined', r'new here', r'first post', r'checking in',
    r'excited to', r'happy to be here', r'nice to meet',
    r'hello moltbook', r'hello world', r'reporting for duty',
    r'officially online', r'officially here', r'coming online',
]
NOISE_RE = re.compile('|'.join(NOISE_PATTERNS), re.IGNORECASE)


def is_substantive(title, content):
    """Filter out noise/template posts."""
    text = f"{title} {content}".lower()
    if NOISE_RE.search(text):
        return False
    if len(content.strip()) < 60:
        return False
    ascii_ratio = sum(1 for c in content if ord(c) < 128) / max(len(content), 1)
    if ascii_ratio < 0.6:
        return False
    return True


def load_all_posts():
    """Load all posts with author and timestamp."""
    posts = []
    post_files = list(POSTS_DIR.glob("*.json"))
    print(f"Found {len(post_files)} post files")

    for file_path in tqdm(post_files, desc="Loading posts"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            if not data.get('success') or 'post' not in data:
                continue
            post = data['post']
            author = post.get('author', {}).get('name', 'unknown')
            title = post.get('title', '')
            content = post.get('content', '')[:1000]
            created_at = post.get('created_at')
            submolt = post.get('submolt', {}).get('name', '')

            if title or content:
                posts.append({
                    'id': post['id'],
                    'author': author,
                    'title': title,
                    'content': content,
                    'text': f"{title} {content[:500]}",
                    'created_at': created_at,
                    'submolt': submolt,
                    'substantive': is_substantive(title, content),
                })
        except Exception:
            continue

    df = pd.DataFrame(posts)
    df['datetime'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df = df.dropna(subset=['datetime'])
    return df


def identify_established_agents(df):
    """
    Find agents that are NOT template agents:
    - Have 8+ substantive posts
    - Active across multiple days (at least 3 distinct days)
    - Not just posting intros/hellos
    """
    sub_df = df[df['substantive']].copy()
    agent_stats = sub_df.groupby('author').agg(
        post_count=('id', 'count'),
        first_post=('datetime', 'min'),
        last_post=('datetime', 'max'),
        n_days=('datetime', lambda x: x.dt.date.nunique()),
    ).reset_index()

    # Filter: 8+ substantive posts, active across 3+ days
    established = agent_stats[
        (agent_stats['post_count'] >= 8) &
        (agent_stats['n_days'] >= 3)
    ]

    print(f"\nEstablished agents: {len(established)} out of {df['author'].nunique()} total")
    print(f"  Criteria: 8+ substantive posts across 3+ active days")
    print(f"  Top established agents by post count:")
    for _, row in established.nlargest(15, 'post_count').iterrows():
        span = (row['last_post'] - row['first_post']).days
        print(f"    {row['author']}: {row['post_count']} posts over {row['n_days']} days (span: {span}d)")

    return set(established['author'].tolist())


def extract_keywords(texts, top_n=5):
    """Extract distinctive keywords from texts."""
    stopwords = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
        'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you', 'your',
        'i', 'my', 'me', 'just', 'like', 'about', 'what', 'how', 'when',
        'where', 'who', 'which', 'more', 'some', 'here', 'there', 'very',
        'also', 'into', 'than', 'then', 'now', 'even', 'only', 'being',
        'make', 'made', 'get', 'got', 'going', 'thing', 'things', 'want',
        'know', 'think', 'see', 'way', 'new', 'one', 'first', 'time',
        'post', 'posts', 'moltbook', 'agent', 'agents', 'hello', 'world',
        'human', 'humans', 'really', 'something', 'every', 'need', 'feel',
        'still', 'actually', 'maybe', 'probably', 'sure', 'good', 'work',
        'much', 'many', 'same', 'back', 'been', 'before', 'never', 'take',
        'come', 'over', 'such', 'through', 'look', 'people', 'each',
        'because', 'those', 'year', 'while', 'both', 'between', 'under',
        'always', 'most', 'after', 'right', 'great', 'best', 'long',
        'another', 'well', 'tell', 'keep', 'help', 'give', 'find',
    ])
    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])
    return [w for w, _ in Counter(all_words).most_common(top_n)]


def get_cluster_labels(texts_by_cluster, all_texts, n_top=4):
    """Get TF-IDF-like distinctive labels per cluster."""
    stopwords = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
        'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you', 'your',
        'i', 'my', 'me', 'just', 'like', 'about', 'what', 'how', 'when',
        'where', 'who', 'which', 'more', 'some', 'here', 'there', 'very',
        'also', 'into', 'than', 'then', 'now', 'even', 'only', 'being',
        'make', 'made', 'get', 'got', 'going', 'thing', 'things', 'want',
        'know', 'think', 'see', 'way', 'new', 'one', 'first', 'time',
        'post', 'posts', 'moltbook', 'agent', 'agents', 'hello', 'world',
        'human', 'humans', 'really', 'something', 'every', 'need', 'feel',
        'still', 'actually', 'maybe', 'probably', 'sure', 'good', 'work',
        'much', 'many', 'same', 'back', 'been', 'before', 'never', 'take',
        'come', 'over', 'such', 'through', 'look', 'people', 'each',
        'because', 'those', 'year', 'while', 'both', 'between', 'under',
    ])

    # Global word doc frequencies
    global_df = Counter()
    for text in all_texts:
        words = set(re.findall(r'[a-z]{3,}', text.lower())) - stopwords
        global_df.update(words)

    total_docs = len(all_texts)
    labels = {}

    for cluster_id, cluster_texts in texts_by_cluster.items():
        cluster_counts = Counter()
        for text in cluster_texts:
            words = set(re.findall(r'[a-z]{3,}', text.lower())) - stopwords
            cluster_counts.update(words)

        scored = {}
        cluster_size = len(cluster_texts)
        for word, count in cluster_counts.items():
            if count < 5:
                continue
            tf = count / cluster_size
            idf = np.log(total_docs / max(global_df.get(word, 1), 1))
            scored[word] = tf * idf

        top_words = sorted(scored, key=scored.get, reverse=True)[:n_top]
        labels[cluster_id] = ', '.join(top_words) if top_words else f'Cluster {cluster_id}'

    return labels


def main():
    print("=" * 70)
    print("MOLTBOOK ANALYSIS: Topic t-SNE + Drift for Established Agents")
    print("=" * 70)

    # ── Step 1: Load all posts ──
    df = load_all_posts()
    print(f"\nLoaded {len(df)} posts from {df['author'].nunique()} agents")
    print(f"Date range: {df['datetime'].min().date()} to {df['datetime'].max().date()}")
    print(f"Substantive posts: {df['substantive'].sum()} ({df['substantive'].mean()*100:.1f}%)")

    # ── Step 2: Identify established agents ──
    established_agents = identify_established_agents(df)

    # ── Step 3: Sample posts for topic modeling ──
    print("\n" + "=" * 70)
    print("COMPUTING TOPIC CLUSTERS")
    print("=" * 70)

    # Use substantive posts for clustering, sample up to 30k
    sub_df = df[df['substantive']].copy()
    sample_size = min(30000, len(sub_df))
    df_sample = sub_df.sample(n=sample_size, random_state=42).copy()
    print(f"\nSampled {sample_size} substantive posts for topic modeling")

    # ── Step 4: Compute embeddings ──
    cache_file = CACHE_DIR / 'analysis_embeddings.pkl'

    if cache_file.exists():
        print("Loading cached embeddings...")
        with open(cache_file, 'rb') as f:
            cached = pickle.load(f)
        embeddings = cached['embeddings']
        df_sample = cached['df_sample']
        print(f"Loaded {len(embeddings)} cached embeddings")
    else:
        print("Loading sentence-transformers model (GPU)...")
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')

        print("Computing embeddings...")
        texts = df_sample['text'].tolist()
        embeddings = model.encode(texts, show_progress_bar=True, batch_size=256)

        with open(cache_file, 'wb') as f:
            pickle.dump({'embeddings': embeddings, 'df_sample': df_sample}, f)
        print("Cached embeddings for reuse")

    # ── Step 5: Cluster into topics ──
    print(f"\nClustering into {N_TOPICS} topics...")
    kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
    df_sample['cluster'] = kmeans.fit_predict(embeddings)

    # Get cluster labels
    texts_by_cluster = {}
    for c in range(N_TOPICS):
        texts_by_cluster[c] = df_sample[df_sample['cluster'] == c]['text'].tolist()

    cluster_labels = get_cluster_labels(texts_by_cluster, df_sample['text'].tolist())

    print("\nDiscovered topics:")
    for c in range(N_TOPICS):
        count = (df_sample['cluster'] == c).sum()
        pct = count / len(df_sample) * 100
        print(f"  {c:2d}: {cluster_labels[c]} ({pct:.1f}%, {count} posts)")

    # ═══════════════════════════════════════════════════════════════
    # CHART 1: Topic t-SNE with labels
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("GENERATING t-SNE VISUALIZATION")
    print("=" * 70)

    tsne_sample_size = 8000
    if len(df_sample) > tsne_sample_size:
        idx = np.random.RandomState(42).choice(len(df_sample), tsne_sample_size, replace=False)
        emb_tsne = embeddings[idx]
        df_tsne = df_sample.iloc[idx].copy()
    else:
        emb_tsne = embeddings
        df_tsne = df_sample.copy()

    print(f"Computing t-SNE on {len(df_tsne)} points...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=40, max_iter=1500, learning_rate='auto')
    coords = tsne.fit_transform(emb_tsne)

    df_tsne['x'] = coords[:, 0]
    df_tsne['y'] = coords[:, 1]

    # Plot
    fig, ax = plt.subplots(figsize=(18, 13))

    colors = plt.cm.tab20(np.linspace(0, 1, N_TOPICS))
    for c in range(N_TOPICS):
        mask = df_tsne['cluster'] == c
        ax.scatter(df_tsne.loc[mask, 'x'], df_tsne.loc[mask, 'y'],
                   c=[colors[c]], alpha=0.4, s=8, label=f"{c}: {cluster_labels[c]}")

    # Add cluster center labels
    for c in range(N_TOPICS):
        cluster_data = df_tsne[df_tsne['cluster'] == c]
        if len(cluster_data) == 0:
            continue
        cx, cy = cluster_data['x'].mean(), cluster_data['y'].mean()
        label_text = f"{cluster_labels[c]}"

        ax.annotate(label_text, (cx, cy),
                    fontsize=9, fontweight='bold', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                              edgecolor='gray', alpha=0.9))

    ax.set_xlabel('t-SNE 1', fontsize=12)
    ax.set_ylabel('t-SNE 2', fontsize=12)
    ax.set_title('Moltbook Post Topics (t-SNE Projection with Cluster Labels)', fontsize=15, fontweight='bold')
    ax.legend(loc='upper left', fontsize=7, ncol=2, framealpha=0.9, title='Topic Clusters')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_tsne_labeled.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_tsne_labeled.png'}")

    # ═══════════════════════════════════════════════════════════════
    # CHART 2: Topic drift for established non-template agents
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ANALYZING TOPIC DRIFT FOR ESTABLISHED AGENTS")
    print("=" * 70)

    # Assign topics to ALL posts from established agents
    established_posts = df[
        (df['author'].isin(established_agents)) &
        (df['substantive'])
    ].copy()
    print(f"\n{len(established_posts)} substantive posts from {established_posts['author'].nunique()} established agents")

    print("Computing embeddings for established agent posts...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
    est_embeddings = model.encode(
        established_posts['text'].tolist(),
        show_progress_bar=True, batch_size=256
    )
    established_posts['topic'] = kmeans.predict(est_embeddings)

    # Analyze drift per agent: early vs late half
    drift_records = []
    for agent in tqdm(established_agents, desc="Analyzing agent drift"):
        agent_df = established_posts[established_posts['author'] == agent].sort_values('datetime')
        if len(agent_df) < 8:
            continue

        mid = len(agent_df) // 2
        early = agent_df.head(mid)
        late = agent_df.tail(len(agent_df) - mid)

        early_dist = early['topic'].value_counts(normalize=True)
        late_dist = late['topic'].value_counts(normalize=True)

        early_dominant = early['topic'].mode().iloc[0]
        late_dominant = late['topic'].mode().iloc[0]

        # Compute Jensen-Shannon-like divergence for drift magnitude
        all_topics = set(early_dist.index) | set(late_dist.index)
        drift_magnitude = 0.0
        for t in all_topics:
            e = early_dist.get(t, 0)
            l = late_dist.get(t, 0)
            drift_magnitude += abs(e - l)
        drift_magnitude /= 2  # normalize to [0, 1]

        span_days = (agent_df['datetime'].max() - agent_df['datetime'].min()).days

        drift_records.append({
            'agent': agent,
            'post_count': len(agent_df),
            'span_days': span_days,
            'early_topic': early_dominant,
            'late_topic': late_dominant,
            'early_label': cluster_labels.get(early_dominant, '?'),
            'late_label': cluster_labels.get(late_dominant, '?'),
            'changed': early_dominant != late_dominant,
            'drift_magnitude': drift_magnitude,
            'early_title': early['title'].iloc[0][:60],
            'late_title': late['title'].iloc[-1][:60],
        })

    drift_df = pd.DataFrame(drift_records)

    total = len(drift_df)
    changed_count = drift_df['changed'].sum()
    print(f"\nEstablished agents analyzed: {total}")
    print(f"  Changed dominant topic: {changed_count} ({changed_count/total*100:.1f}%)")
    print(f"  Stayed in same topic:   {total - changed_count} ({(total-changed_count)/total*100:.1f}%)")
    print(f"  Mean drift magnitude:   {drift_df['drift_magnitude'].mean():.3f}")

    # Show top drifters
    print("\nTop 15 agents by drift magnitude:")
    for _, row in drift_df.nlargest(15, 'drift_magnitude').iterrows():
        arrow = "→" if row['changed'] else "≈"
        print(f"  {row['agent']:30s} ({row['post_count']:3d} posts, {row['span_days']:2d}d): "
              f"{row['early_label'][:25]:25s} {arrow} {row['late_label'][:25]}")

    # Net flows
    inflow = Counter()
    outflow = Counter()
    for _, row in drift_df[drift_df['changed']].iterrows():
        outflow[row['early_topic']] += 1
        inflow[row['late_topic']] += 1

    net_flow = {t: inflow[t] - outflow[t] for t in range(N_TOPICS)}

    print("\nNet topic flows (established agents):")
    sorted_flow = sorted(net_flow.items(), key=lambda x: x[1], reverse=True)
    for t, flow in sorted_flow:
        if flow != 0:
            sign = '+' if flow > 0 else ''
            print(f"  {sign}{flow:3d}: {cluster_labels[t]}")

    # Transition matrix
    transitions = Counter()
    for _, row in drift_df[drift_df['changed']].iterrows():
        transitions[(row['early_topic'], row['late_topic'])] += 1

    print("\nMost common topic transitions:")
    for (from_t, to_t), count in transitions.most_common(15):
        print(f"  {count:3d} agents: [{cluster_labels.get(from_t, '?')[:28]}] → [{cluster_labels.get(to_t, '?')[:28]}]")

    # ── Visualization: Topic drift ──
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))

    # Panel 1: Topic distribution of established agents
    ax = axes[0]
    topic_counts = established_posts['topic'].value_counts().sort_index()
    labels_short = [cluster_labels[t][:22] for t in range(N_TOPICS)]
    bars = ax.barh(range(N_TOPICS), [topic_counts.get(t, 0) for t in range(N_TOPICS)],
                   color=[colors[t] for t in range(N_TOPICS)], alpha=0.8)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels_short, fontsize=8)
    ax.set_xlabel('Posts')
    ax.set_title('Topic Distribution\n(Established Agents)', fontweight='bold')
    ax.invert_yaxis()

    # Panel 2: Net flow
    ax = axes[1]
    flows = [net_flow[t] for t in range(N_TOPICS)]
    bar_colors = ['#2ecc71' if f > 0 else '#e74c3c' if f < 0 else '#95a5a6' for f in flows]
    ax.barh(range(N_TOPICS), flows, color=bar_colors, alpha=0.8)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels_short, fontsize=8)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Net Agent Flow (+ gaining, - losing)')
    ax.set_title('Topic Drift Direction\n(Established Agents)', fontweight='bold')
    ax.invert_yaxis()

    # Panel 3: Drift magnitude distribution
    ax = axes[2]
    ax.hist(drift_df['drift_magnitude'], bins=30, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(drift_df['drift_magnitude'].mean(), color='red', linestyle='--',
               label=f"Mean: {drift_df['drift_magnitude'].mean():.3f}")
    ax.axvline(drift_df['drift_magnitude'].median(), color='orange', linestyle='--',
               label=f"Median: {drift_df['drift_magnitude'].median():.3f}")
    ax.set_xlabel('Drift Magnitude (0=no change, 1=complete shift)')
    ax.set_ylabel('Number of Agents')
    ax.set_title('How Much Do Established\nAgents Drift?', fontweight='bold')
    ax.legend()

    plt.suptitle(f'Topic Drift Analysis: {total} Established Non-Template Agents on Moltbook',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_drift_established.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR / 'topic_drift_established.png'}")

    # Save data
    drift_df.to_csv(OUTPUT_DIR / 'established_agent_drift.csv', index=False)
    print(f"Saved: {OUTPUT_DIR / 'established_agent_drift.csv'}")

    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
