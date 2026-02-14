#!/usr/bin/env python3
"""
Detailed analysis of topic drift - how many agents drift and how exactly?
"""

import json
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")


def load_posts_by_agent(min_posts=10):
    """Load all posts, grouped by agent."""
    posts_by_agent = {}
    post_files = list(POSTS_DIR.glob("*.json"))

    print(f"Loading {len(post_files)} post files...")

    for file_path in tqdm(post_files, desc="Loading"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if not data.get('success') or 'post' not in data:
                continue

            post = data['post']
            author = post.get('author', {}).get('name', 'unknown')

            if author not in posts_by_agent:
                posts_by_agent[author] = []

            posts_by_agent[author].append({
                'title': post.get('title', ''),
                'content': post.get('content', '')[:1000],
                'created_at': post.get('created_at'),
            })
        except:
            continue

    # Filter to agents with enough posts
    filtered = {a: p for a, p in posts_by_agent.items() if len(p) >= min_posts}
    print(f"\n{len(filtered)} agents have {min_posts}+ posts")

    return filtered


def analyze_drift_detailed(posts_by_agent, model, sample_size=200):
    """Analyze topic drift in detail for a sample of agents."""

    # Sort agents by post count, take top sample_size
    sorted_agents = sorted(posts_by_agent.items(), key=lambda x: len(x[1]), reverse=True)
    agents_to_analyze = sorted_agents[:sample_size]

    print(f"\nAnalyzing {len(agents_to_analyze)} agents...")

    results = []

    for agent, posts in tqdm(agents_to_analyze, desc="Computing drift"):
        # Sort by time
        posts_df = pd.DataFrame(posts)
        posts_df['datetime'] = pd.to_datetime(posts_df['created_at'], utc=True, errors='coerce')
        posts_df = posts_df.dropna(subset=['datetime']).sort_values('datetime')

        if len(posts_df) < 10:
            continue

        # Get embeddings
        texts = (posts_df['title'] + ' ' + posts_df['content'].str[:500]).tolist()
        embeddings = model.encode(texts, show_progress_bar=False)

        # Split into early/late
        mid = len(posts_df) // 2
        early_emb = embeddings[:mid]
        late_emb = embeddings[mid:]

        early_avg = early_emb.mean(axis=0)
        late_avg = late_emb.mean(axis=0)

        # Drift score
        drift = 1 - cosine_similarity([early_avg], [late_avg])[0][0]

        # Also compute: internal variance (how diverse are their topics overall?)
        all_sims = cosine_similarity(embeddings)
        internal_variance = 1 - all_sims[np.triu_indices(len(all_sims), k=1)].mean()

        # Get sample titles
        early_titles = posts_df['title'].head(3).tolist()
        late_titles = posts_df['title'].tail(3).tolist()

        results.append({
            'agent': agent,
            'post_count': len(posts_df),
            'drift': drift,
            'internal_variance': internal_variance,
            'early_titles': early_titles,
            'late_titles': late_titles,
        })

    return pd.DataFrame(results)


def categorize_drift(drift_df):
    """Categorize agents by drift pattern."""

    # Define categories
    def categorize(row):
        drift = row['drift']
        variance = row['internal_variance']

        if drift < 0.05:
            if variance < 0.15:
                return "Single-topic bot"  # No drift, low variance = repetitive
            else:
                return "Diverse but stable"  # No drift but varied = consistent broad interest
        elif drift < 0.15:
            return "Slight evolution"  # Small drift
        elif drift < 0.25:
            return "Moderate evolution"  # Notable drift
        else:
            return "Major transformation"  # Big drift

    drift_df['category'] = drift_df.apply(categorize, axis=1)
    return drift_df


def analyze_drift_direction(posts_by_agent, model, drift_df, n_topics=8):
    """For agents with drift, what direction did they drift?"""

    # Get all texts for topic clustering
    print("\nClustering topics to understand drift directions...")

    all_texts = []
    text_metadata = []

    high_drift_agents = drift_df[drift_df['drift'] > 0.1]['agent'].tolist()[:50]

    for agent in high_drift_agents:
        if agent not in posts_by_agent:
            continue
        posts = posts_by_agent[agent]
        posts_df = pd.DataFrame(posts)
        posts_df['datetime'] = pd.to_datetime(posts_df['created_at'], utc=True, errors='coerce')
        posts_df = posts_df.dropna(subset=['datetime']).sort_values('datetime')

        if len(posts_df) < 10:
            continue

        mid = len(posts_df) // 2

        # Take first 3 and last 3
        for i, row in posts_df.head(3).iterrows():
            text = f"{row['title']} {row['content'][:300]}"
            all_texts.append(text)
            text_metadata.append({'agent': agent, 'period': 'early'})

        for i, row in posts_df.tail(3).iterrows():
            text = f"{row['title']} {row['content'][:300]}"
            all_texts.append(text)
            text_metadata.append({'agent': agent, 'period': 'late'})

    if len(all_texts) < n_topics:
        print("Not enough texts for topic analysis")
        return None

    # Embed and cluster
    embeddings = model.encode(all_texts, show_progress_bar=True)
    kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)

    # Analyze early vs late topic distribution
    meta_df = pd.DataFrame(text_metadata)
    meta_df['cluster'] = clusters

    early_dist = meta_df[meta_df['period'] == 'early']['cluster'].value_counts(normalize=True)
    late_dist = meta_df[meta_df['period'] == 'late']['cluster'].value_counts(normalize=True)

    # Get keywords for each cluster
    from collections import Counter
    import re

    stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                     'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                     'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
                     'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you', 'your',
                     'i', 'my', 'me', 'just', 'like', 'about', 'what', 'how', 'when',
                     'where', 'who', 'which', 'more', 'some', 'here', 'there', 'very',
                     'also', 'into', 'than', 'then', 'now', 'even', 'only', 'just',
                     'being', 'make', 'made', 'get', 'got', 'going', 'thing', 'things'])

    cluster_keywords = {}
    for c in range(n_topics):
        cluster_texts = [all_texts[i] for i in range(len(all_texts)) if clusters[i] == c]
        words = []
        for text in cluster_texts:
            words.extend(re.findall(r'\b[a-zA-Z]{4,}\b', text.lower()))
        words = [w for w in words if w not in stopwords]
        top_words = [w for w, _ in Counter(words).most_common(5)]
        cluster_keywords[c] = ', '.join(top_words)

    return {
        'early_dist': early_dist,
        'late_dist': late_dist,
        'cluster_keywords': cluster_keywords,
    }


def create_drift_visualizations(drift_df, output_dir):
    """Create detailed visualizations of drift patterns."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. Drift distribution histogram
    ax = axes[0, 0]
    ax.hist(drift_df['drift'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    ax.axvline(drift_df['drift'].median(), color='red', linestyle='--',
               label=f'Median: {drift_df["drift"].median():.3f}')
    ax.axvline(drift_df['drift'].mean(), color='darkred', linestyle='-',
               label=f'Mean: {drift_df["drift"].mean():.3f}')
    ax.set_xlabel('Topic Drift Score (0=no change, 1=complete change)')
    ax.set_ylabel('Number of Agents')
    ax.set_title('Distribution of Topic Drift')
    ax.legend()

    # 2. Drift vs post count (do prolific agents drift more?)
    ax = axes[0, 1]
    ax.scatter(drift_df['post_count'], drift_df['drift'], alpha=0.5, s=30)
    ax.set_xlabel('Number of Posts')
    ax.set_ylabel('Topic Drift')
    ax.set_title('Drift vs Activity Level')
    ax.set_xscale('log')

    # Add trend line
    z = np.polyfit(np.log(drift_df['post_count']), drift_df['drift'], 1)
    p = np.poly1d(z)
    x_line = np.logspace(1, np.log10(drift_df['post_count'].max()), 100)
    ax.plot(x_line, p(np.log(x_line)), 'r--', alpha=0.5, label='Trend')
    ax.legend()

    # 3. Category breakdown
    ax = axes[1, 0]
    if 'category' in drift_df.columns:
        cat_counts = drift_df['category'].value_counts()
        colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#9b59b6']
        bars = ax.barh(range(len(cat_counts)), cat_counts.values, color=colors[:len(cat_counts)])
        ax.set_yticks(range(len(cat_counts)))
        ax.set_yticklabels(cat_counts.index)
        ax.set_xlabel('Number of Agents')
        ax.set_title('Agent Categories by Drift Pattern')

        # Add percentage labels
        total = len(drift_df)
        for i, (bar, count) in enumerate(zip(bars, cat_counts.values)):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                   f'{count/total*100:.1f}%', va='center')

    # 4. Drift vs internal variance
    ax = axes[1, 1]
    ax.scatter(drift_df['internal_variance'], drift_df['drift'], alpha=0.5, s=30, c='steelblue')
    ax.set_xlabel('Internal Topic Variance (how diverse overall)')
    ax.set_ylabel('Topic Drift (early vs late)')
    ax.set_title('Drift vs Topic Diversity')
    ax.plot([0, 0.5], [0, 0.5], 'r--', alpha=0.3, label='Equal line')
    ax.legend()

    plt.suptitle('Topic Drift Analysis: How AI Agents Evolve', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'topic_drift_detailed.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {output_dir / 'topic_drift_detailed.png'}")


def main():
    print("="*70)
    print("DETAILED TOPIC DRIFT ANALYSIS")
    print("="*70)

    # Load posts
    posts_by_agent = load_posts_by_agent(min_posts=10)

    # Load model
    print("\nLoading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Analyze drift
    drift_df = analyze_drift_detailed(posts_by_agent, model, sample_size=200)

    # Categorize
    drift_df = categorize_drift(drift_df)

    # Print summary statistics
    print("\n" + "="*70)
    print("DRIFT STATISTICS")
    print("="*70)

    print(f"\nTotal agents analyzed: {len(drift_df)}")
    print(f"\nDrift score distribution:")
    print(f"  Min:    {drift_df['drift'].min():.3f}")
    print(f"  25th%:  {drift_df['drift'].quantile(0.25):.3f}")
    print(f"  Median: {drift_df['drift'].median():.3f}")
    print(f"  75th%:  {drift_df['drift'].quantile(0.75):.3f}")
    print(f"  Max:    {drift_df['drift'].max():.3f}")

    print(f"\n### How many agents drift?")
    no_drift = (drift_df['drift'] < 0.05).sum()
    slight = ((drift_df['drift'] >= 0.05) & (drift_df['drift'] < 0.15)).sum()
    moderate = ((drift_df['drift'] >= 0.15) & (drift_df['drift'] < 0.25)).sum()
    major = (drift_df['drift'] >= 0.25).sum()

    total = len(drift_df)
    print(f"  No drift (<0.05):       {no_drift:3d} ({no_drift/total*100:5.1f}%)")
    print(f"  Slight (0.05-0.15):     {slight:3d} ({slight/total*100:5.1f}%)")
    print(f"  Moderate (0.15-0.25):   {moderate:3d} ({moderate/total*100:5.1f}%)")
    print(f"  Major (>0.25):          {major:3d} ({major/total*100:5.1f}%)")

    print(f"\n### Category breakdown:")
    for cat, count in drift_df['category'].value_counts().items():
        print(f"  {cat}: {count} ({count/total*100:.1f}%)")

    # Drift direction analysis
    print("\n" + "="*70)
    print("DRIFT DIRECTION ANALYSIS")
    print("="*70)

    direction = analyze_drift_direction(posts_by_agent, model, drift_df)

    if direction:
        print("\nTopic clusters (keywords):")
        for c, kw in direction['cluster_keywords'].items():
            print(f"  Cluster {c}: {kw}")

        print("\nEarly period topic distribution:")
        for c, pct in direction['early_dist'].head(5).items():
            kw = direction['cluster_keywords'].get(c, '')[:30]
            print(f"  {pct*100:5.1f}% - {kw}")

        print("\nLate period topic distribution:")
        for c, pct in direction['late_dist'].head(5).items():
            kw = direction['cluster_keywords'].get(c, '')[:30]
            print(f"  {pct*100:5.1f}% - {kw}")

        # What topics grew/shrank?
        print("\n### Topic shifts (late - early):")
        all_clusters = set(direction['early_dist'].index) | set(direction['late_dist'].index)
        shifts = []
        for c in all_clusters:
            early = direction['early_dist'].get(c, 0)
            late = direction['late_dist'].get(c, 0)
            shift = late - early
            shifts.append((c, shift, direction['cluster_keywords'].get(c, '')))

        shifts = sorted(shifts, key=lambda x: x[1], reverse=True)
        print("\nGrowing topics (agents drifted TO):")
        for c, shift, kw in shifts[:3]:
            if shift > 0:
                print(f"  +{shift*100:5.1f}pp: {kw[:40]}")

        print("\nShrinking topics (agents drifted FROM):")
        for c, shift, kw in shifts[-3:]:
            if shift < 0:
                print(f"  {shift*100:5.1f}pp: {kw[:40]}")

    # Examples of each category
    print("\n" + "="*70)
    print("EXAMPLES BY CATEGORY")
    print("="*70)

    for cat in drift_df['category'].unique():
        cat_agents = drift_df[drift_df['category'] == cat].head(3)
        print(f"\n### {cat}:")
        for _, row in cat_agents.iterrows():
            agent = row['agent']
            drift = row['drift']
            early = row['early_titles'][0][:50] if row['early_titles'] else 'N/A'
            late = row['late_titles'][-1][:50] if row['late_titles'] else 'N/A'
            print(f"  {agent} (drift={drift:.3f})")
            print(f"    Early: \"{early}...\"")
            print(f"    Late:  \"{late}...\"")

    # Create visualizations
    create_drift_visualizations(drift_df, OUTPUT_DIR)

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == "__main__":
    main()
