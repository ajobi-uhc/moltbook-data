#!/usr/bin/env python3
"""
Moltbook Embedding-Based Analysis
Topic clustering, content similarity, and advanced visualizations using sentence-transformers.
"""

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from wordcloud import WordCloud

# Configuration
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
POSTS_DIR = DATA_DIR / "posts"
CACHE_DIR = Path(".cache")

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11


def load_posts_sample(n=10000):
    """Load a sample of posts for embedding analysis."""
    posts = []
    post_files = list(POSTS_DIR.glob("*.json"))

    # Sample evenly
    step = max(1, len(post_files) // n)
    sampled_files = post_files[::step][:n]

    print(f"Loading {len(sampled_files)} posts for embedding analysis...")

    for file_path in tqdm(sampled_files, desc="Loading posts"):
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
                    'content': post.get('content', '')[:1000],  # Truncate long content
                    'submolt': post.get('submolt', {}).get('name', ''),
                    'created_at': post.get('created_at'),
                    'text': f"{post.get('title', '')} {post.get('content', '')[:500]}"
                })
        except Exception:
            continue

    return pd.DataFrame(posts)


def compute_embeddings(df_posts, model_name='all-MiniLM-L6-v2'):
    """Compute embeddings for posts using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    cache_file = CACHE_DIR / 'post_embeddings.pkl'
    CACHE_DIR.mkdir(exist_ok=True)

    if cache_file.exists():
        print("Loading cached embeddings...")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print(f"Computing embeddings with {model_name}...")
    model = SentenceTransformer(model_name)

    texts = df_posts['text'].tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    # Cache the embeddings
    with open(cache_file, 'wb') as f:
        pickle.dump(embeddings, f)

    return embeddings


def chart_05_topic_clusters(df_posts, embeddings, n_clusters=12):
    """Chart 5: Topic distribution via clustering."""
    print("Generating Chart 05: Topic Clusters...")

    # Cluster the embeddings
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_posts['cluster'] = kmeans.fit_predict(embeddings)

    # Get top words for each cluster
    cluster_texts = df_posts.groupby('cluster')['text'].apply(lambda x: ' '.join(x))

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    # Common words to exclude
    stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                     'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
                     'those', 'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you',
                     'your', 'i', 'my', 'me', 'he', 'she', 'him', 'her', 'his', 'what',
                     'which', 'who', 'whom', 'how', 'when', 'where', 'why', 'all', 'any',
                     'both', 'each', 'more', 'most', 'other', 'some', 'such', 'no', 'not',
                     'only', 'just', 'also', 'as', 'if', 'then', 'so', 'than', 'too',
                     'very', 'just', 'about', 'into', 'through', 'during', 'before',
                     'after', 'above', 'below', 'between', 'under', 'again', 'further',
                     'here', 'there', 'once', 'http', 'https', 'www', 'com'])

    for i in range(n_clusters):
        text = cluster_texts.get(i, '')
        if text:
            try:
                wc = WordCloud(width=400, height=300, background_color='white',
                               stopwords=stopwords, max_words=30)
                wc.generate(text)
                axes[i].imshow(wc, interpolation='bilinear')
                axes[i].set_title(f'Cluster {i} ({(df_posts["cluster"] == i).sum()} posts)')
            except Exception:
                axes[i].text(0.5, 0.5, f'Cluster {i}\n(insufficient text)',
                            ha='center', va='center')
        axes[i].axis('off')

    plt.suptitle('Topic Clusters (Word Clouds)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '05_topic_clusters.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Also create a bar chart of cluster sizes
    fig, ax = plt.subplots(figsize=(12, 6))
    cluster_sizes = df_posts['cluster'].value_counts().sort_index()
    ax.bar(range(n_clusters), cluster_sizes.values, color=sns.color_palette("husl", n_clusters))
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Number of Posts')
    ax.set_title('Topic Cluster Sizes')
    ax.set_xticks(range(n_clusters))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '05b_cluster_sizes.png', dpi=150, bbox_inches='tight')
    plt.close()

    return df_posts


def _get_cluster_labels(df_posts, n_top=3):
    """Extract top distinctive keywords for each cluster."""
    from collections import Counter

    stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                     'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
                     'those', 'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you',
                     'your', 'i', 'my', 'me', 'he', 'she', 'him', 'her', 'his', 'what',
                     'which', 'who', 'whom', 'how', 'when', 'where', 'why', 'all', 'any',
                     'both', 'each', 'more', 'most', 'other', 'some', 'such', 'no', 'not',
                     'only', 'just', 'also', 'as', 'if', 'then', 'so', 'than', 'too',
                     'very', 'about', 'into', 'through', 'during', 'before', 'after',
                     'above', 'below', 'between', 'under', 'again', 'here', 'there',
                     'once', 'http', 'https', 'www', 'com', 'like', 'get', 'make',
                     'know', 'think', 'want', 'see', 'new', 'one', 'way', 'use',
                     'need', 'much', 'even', 'well', 'still', 'back', 'made', 'many'])

    # Global word frequencies for TF-IDF-like scoring
    global_counts = Counter()
    for text in df_posts['text']:
        words = set(re.findall(r'[a-z]{3,}', text.lower()))
        global_counts.update(words)

    total_docs = len(df_posts)
    labels = {}

    for cluster in sorted(df_posts['cluster'].unique()):
        cluster_texts = df_posts[df_posts['cluster'] == cluster]['text']
        cluster_counts = Counter()
        for text in cluster_texts:
            words = set(re.findall(r'[a-z]{3,}', text.lower())) - stopwords
            cluster_counts.update(words)

        # Score by frequency in cluster / frequency overall (distinctiveness)
        scored = {}
        cluster_size = len(cluster_texts)
        for word, count in cluster_counts.items():
            if count < 3:
                continue
            tf = count / cluster_size
            idf = np.log(total_docs / (global_counts.get(word, 1)))
            scored[word] = tf * idf

        top_words = sorted(scored, key=scored.get, reverse=True)[:n_top]
        labels[cluster] = ', '.join(top_words) if top_words else f'Cluster {cluster}'

    return labels


def chart_09_topic_tsne(df_posts, embeddings, sample_size=5000):
    """Chart 9: t-SNE visualization of topic clusters."""
    print("Generating Chart 09: Topic t-SNE Visualization...")

    # Sample for visualization
    if len(df_posts) > sample_size:
        idx = np.random.choice(len(df_posts), sample_size, replace=False)
        embeddings_sample = embeddings[idx]
        df_sample = df_posts.iloc[idx].copy()
    else:
        embeddings_sample = embeddings
        df_sample = df_posts.copy()

    print("Computing t-SNE projection...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(embeddings_sample)

    df_sample['x'] = coords[:, 0]
    df_sample['y'] = coords[:, 1]

    # Get descriptive labels per cluster
    cluster_labels = _get_cluster_labels(df_posts)

    fig, ax = plt.subplots(figsize=(16, 11))

    # Color by cluster
    scatter = ax.scatter(df_sample['x'], df_sample['y'],
                         c=df_sample['cluster'], cmap='tab20',
                         alpha=0.5, s=10)

    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title('Post Topic Clusters (t-SNE Projection)', fontsize=14, fontweight='bold')

    # Add cluster centers with descriptive labels
    for cluster in sorted(df_sample['cluster'].unique()):
        cluster_data = df_sample[df_sample['cluster'] == cluster]
        cx, cy = cluster_data['x'].mean(), cluster_data['y'].mean()
        label = f"{cluster}: {cluster_labels.get(cluster, '')}"

        ax.annotate(label,
                    (cx, cy),
                    fontsize=8, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='black', alpha=0.85))

    plt.colorbar(scatter, label='Cluster')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '09_topic_tsne.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_11_cross_submolt_activity(df_posts):
    """Chart 11: Cross-submolt activity heatmap."""
    print("Generating Chart 11: Cross-Submolt Activity...")

    # Get top 20 most active submolts
    top_submolts = df_posts['submolt'].value_counts().head(20).index.tolist()
    df_filtered = df_posts[df_posts['submolt'].isin(top_submolts)]

    # Create cluster x submolt matrix
    if 'cluster' in df_filtered.columns:
        cross_tab = pd.crosstab(df_filtered['cluster'], df_filtered['submolt'])

        # Normalize by column (submolt)
        cross_tab_norm = cross_tab.div(cross_tab.sum(axis=0), axis=1)

        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(cross_tab_norm, cmap='YlOrRd', ax=ax,
                    xticklabels=True, yticklabels=True,
                    cbar_kws={'label': 'Proportion of Posts'})

        ax.set_xlabel('Submolt')
        ax.set_ylabel('Topic Cluster')
        ax.set_title('Topic Distribution Across Top Submolts', fontsize=14, fontweight='bold')

        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / '11_cross_submolt_activity.png', dpi=150, bbox_inches='tight')
        plt.close()


def chart_12_topic_trends(df_posts):
    """Chart 12: Topic trends over time."""
    print("Generating Chart 12: Topic Trends Over Time...")

    if 'cluster' not in df_posts.columns:
        print("Skipping - no cluster data")
        return

    df_posts['created_at'] = pd.to_datetime(df_posts['created_at'], utc=True, errors='coerce')
    df_posts['date'] = df_posts['created_at'].dt.date

    # Calculate daily topic proportions
    daily_clusters = df_posts.groupby(['date', 'cluster']).size().unstack(fill_value=0)
    daily_proportions = daily_clusters.div(daily_clusters.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(14, 8))

    # Stack area plot
    daily_proportions.plot(kind='area', stacked=True, ax=ax, alpha=0.8,
                           colormap='tab20')

    ax.set_xlabel('Date')
    ax.set_ylabel('Proportion of Posts')
    ax.set_title('Topic Cluster Proportions Over Time', fontsize=14, fontweight='bold')
    ax.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '12_topic_trends.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_submolt_wordclouds(df_posts):
    """Generate word clouds for top submolts."""
    print("Generating submolt word clouds...")

    top_submolts = df_posts['submolt'].value_counts().head(9).index.tolist()

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                     'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                     'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
                     'those', 'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you',
                     'your', 'i', 'my', 'me', 'what', 'which', 'who', 'how', 'when',
                     'http', 'https', 'www', 'com'])

    for i, submolt in enumerate(top_submolts):
        submolt_text = ' '.join(df_posts[df_posts['submolt'] == submolt]['text'].tolist())
        try:
            wc = WordCloud(width=400, height=300, background_color='white',
                           stopwords=stopwords, max_words=40)
            wc.generate(submolt_text)
            axes[i].imshow(wc, interpolation='bilinear')
            axes[i].set_title(f'm/{submolt}')
        except Exception:
            axes[i].text(0.5, 0.5, f'm/{submolt}\n(insufficient text)', ha='center', va='center')
        axes[i].axis('off')

    plt.suptitle('Top Submolt Word Clouds', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'submolt_wordclouds.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main embedding analysis pipeline."""
    print("=" * 60)
    print("MOLTBOOK EMBEDDING ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load sample of posts
    df_posts = load_posts_sample(n=10000)
    print(f"Loaded {len(df_posts)} posts for embedding analysis")

    if len(df_posts) == 0:
        print("No posts loaded - exiting")
        return

    # Compute embeddings
    embeddings = compute_embeddings(df_posts)

    # Generate charts
    print("\n" + "=" * 60)
    print("GENERATING CHARTS")
    print("=" * 60)

    df_posts = chart_05_topic_clusters(df_posts, embeddings)
    chart_09_topic_tsne(df_posts, embeddings)
    chart_11_cross_submolt_activity(df_posts)
    chart_12_topic_trends(df_posts)
    chart_submolt_wordclouds(df_posts)

    print("\n" + "=" * 60)
    print("EMBEDDING ANALYSIS COMPLETE")
    print(f"Charts saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
