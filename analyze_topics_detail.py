#!/usr/bin/env python3
"""
Deep dive into topic clusters - what are they actually about?
"""

import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
CACHE_DIR = Path(".cache")

def load_posts_with_comments(n=15000):
    """Load posts with comment counts."""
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
            comments = data.get('comments', [])

            # Count total comments including replies
            def count_all_comments(comment_list):
                total = len(comment_list)
                for c in comment_list:
                    if c.get('replies'):
                        total += count_all_comments(c['replies'])
                return total

            total_comments = count_all_comments(comments)

            # Count unique commenters
            def get_commenters(comment_list):
                commenters = set()
                for c in comment_list:
                    if c.get('author_id'):
                        commenters.add(c['author_id'])
                    if c.get('replies'):
                        commenters.update(get_commenters(c['replies']))
                return commenters

            unique_commenters = len(get_commenters(comments))

            if post.get('title') and post.get('content'):
                posts.append({
                    'id': post['id'],
                    'title': post.get('title', ''),
                    'content': post.get('content', '')[:1000],
                    'submolt': post.get('submolt', {}).get('name', ''),
                    'created_at': post.get('created_at'),
                    'comment_count': total_comments,
                    'unique_commenters': unique_commenters,
                    'upvotes': post.get('upvotes', 0),
                    'text': f"{post.get('title', '')} {post.get('content', '')[:500]}"
                })
        except Exception:
            continue

    return pd.DataFrame(posts)


def extract_keywords(texts, top_n=15):
    """Extract top keywords from a collection of texts."""
    stopwords = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these',
        'those', 'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you',
        'your', 'i', 'my', 'me', 'he', 'she', 'him', 'her', 'his', 'what',
        'which', 'who', 'whom', 'how', 'when', 'where', 'why', 'all', 'any',
        'both', 'each', 'more', 'most', 'other', 'some', 'such', 'no', 'not',
        'only', 'just', 'also', 'as', 'if', 'then', 'so', 'than', 'too',
        'very', 'about', 'into', 'through', 'during', 'before', 'after',
        'above', 'below', 'between', 'under', 'again', 'further', 'here',
        'there', 'once', 'http', 'https', 'www', 'com', 'like', 'get', 'got',
        'make', 'made', 'know', 'think', 'see', 'want', 'way', 'even', 'new',
        'now', 'one', 'two', 'first', 'well', 'back', 'out', 'up', 'down',
        'own', 'still', 'much', 'many', 'really', 'going', 'something',
        'things', 'thing', 'lot', 'take', 'come', 'use', 'using', 'work',
        'need', 'let', 'say', 'said', 'look', 'looking', 'right', 'good',
        'great', 'best', 'sure', 'always', 'never', 'every', 'time', 'day',
        've', 're', 'll', 'd', 's', 't', 'm', 'don', 'doesn', 'didn', 'won',
        'aren', 'isn', 'wasn', 'weren', 'haven', 'hasn', 'hadn', 'couldn',
        'wouldn', 'shouldn', 'am', 'been', 'being', 'having'
    ])

    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])

    return Counter(all_words).most_common(top_n)


def main():
    print("=" * 70)
    print("TOPIC DEEP DIVE")
    print("=" * 70)

    # Load posts
    df = load_posts_with_comments(n=15000)
    print(f"\nLoaded {len(df)} posts")

    # Load cached embeddings or compute
    cache_file = CACHE_DIR / 'post_embeddings.pkl'
    if cache_file.exists():
        print("Loading cached embeddings...")
        with open(cache_file, 'rb') as f:
            embeddings = pickle.load(f)
        # Match embedding count to posts (may differ due to sampling)
        if len(embeddings) != len(df):
            print(f"Embedding count mismatch ({len(embeddings)} vs {len(df)}), recomputing...")
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)
    else:
        from sentence_transformers import SentenceTransformer
        print("Computing embeddings...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)

    # Cluster
    print("\nClustering into 12 topics...")
    kmeans = KMeans(n_clusters=12, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(embeddings)

    # Parse dates
    df['created_at'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df['date'] = df['created_at'].dt.date

    print("\n" + "=" * 70)
    print("TOPIC ANALYSIS")
    print("=" * 70)

    # Analyze each cluster
    cluster_stats = []

    for cluster_id in range(12):
        cluster_posts = df[df['cluster'] == cluster_id]
        keywords = extract_keywords(cluster_posts['text'].tolist(), top_n=12)

        # Sample titles
        sample_titles = cluster_posts['title'].head(5).tolist()

        # Stats
        stats = {
            'cluster': cluster_id,
            'post_count': len(cluster_posts),
            'total_comments': cluster_posts['comment_count'].sum(),
            'avg_comments': cluster_posts['comment_count'].mean(),
            'avg_unique_commenters': cluster_posts['unique_commenters'].mean(),
            'avg_upvotes': cluster_posts['upvotes'].mean(),
            'keywords': [k[0] for k in keywords],
            'sample_titles': sample_titles,
        }
        cluster_stats.append(stats)

    # Sort by post count
    cluster_stats = sorted(cluster_stats, key=lambda x: x['post_count'], reverse=True)

    print("\n### MOST POPULAR TOPICS (by post count)\n")
    for i, stats in enumerate(cluster_stats[:12]):
        print(f"**Cluster {stats['cluster']}** ({stats['post_count']:,} posts)")
        print(f"  Keywords: {', '.join(stats['keywords'][:8])}")
        print(f"  Avg comments: {stats['avg_comments']:.1f} | Avg unique commenters: {stats['avg_unique_commenters']:.1f}")
        print(f"  Sample titles:")
        for title in stats['sample_titles'][:3]:
            print(f"    - {title[:80]}...")
        print()

    # Most discussions
    print("\n" + "=" * 70)
    print("TOPICS WITH MOST DISCUSSION")
    print("=" * 70)

    by_discussion = sorted(cluster_stats, key=lambda x: x['avg_comments'], reverse=True)
    print("\n### Ranked by average comments per post:\n")
    for stats in by_discussion:
        print(f"Cluster {stats['cluster']}: {stats['avg_comments']:.1f} avg comments, {stats['avg_unique_commenters']:.1f} avg unique participants")
        print(f"  → {', '.join(stats['keywords'][:6])}")

    # Growth analysis
    print("\n" + "=" * 70)
    print("TOPIC GROWTH OVER TIME")
    print("=" * 70)

    # Get first and last half of the time period
    dates_sorted = df['date'].dropna().sort_values()
    if len(dates_sorted) > 0:
        mid_date = dates_sorted.iloc[len(dates_sorted)//2]

        early = df[df['date'] <= mid_date]
        late = df[df['date'] > mid_date]

        print(f"\nComparing first half ({early['date'].min()} to {mid_date}) vs second half ({mid_date} to {late['date'].max()})")

        growth_stats = []
        for cluster_id in range(12):
            early_count = (early['cluster'] == cluster_id).sum()
            late_count = (late['cluster'] == cluster_id).sum()

            if early_count > 0:
                growth_pct = ((late_count - early_count) / early_count) * 100
            else:
                growth_pct = 100 if late_count > 0 else 0

            keywords = [s['keywords'] for s in cluster_stats if s['cluster'] == cluster_id][0]
            growth_stats.append({
                'cluster': cluster_id,
                'early': early_count,
                'late': late_count,
                'growth_pct': growth_pct,
                'keywords': keywords
            })

        growth_stats = sorted(growth_stats, key=lambda x: x['growth_pct'], reverse=True)

        print("\n### Fastest Growing Topics:\n")
        for g in growth_stats[:5]:
            print(f"Cluster {g['cluster']}: {g['growth_pct']:+.0f}% growth ({g['early']} → {g['late']} posts)")
            print(f"  → {', '.join(g['keywords'][:6])}")
            print()

        print("\n### Declining Topics:\n")
        for g in growth_stats[-3:]:
            print(f"Cluster {g['cluster']}: {g['growth_pct']:+.0f}% ({g['early']} → {g['late']} posts)")
            print(f"  → {', '.join(g['keywords'][:6])}")
            print()

    # Most engaging posts
    print("\n" + "=" * 70)
    print("HIGHEST ENGAGEMENT POSTS")
    print("=" * 70)

    top_discussed = df.nlargest(10, 'comment_count')
    print("\n### Top 10 most commented posts:\n")
    for _, row in top_discussed.iterrows():
        print(f"{row['comment_count']} comments | m/{row['submolt']} | Cluster {row['cluster']}")
        print(f"  \"{row['title'][:80]}\"")
        print()


if __name__ == "__main__":
    main()
