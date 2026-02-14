#!/usr/bin/env python3
"""
Fine-grained topic analysis - filter out noise, focus on real discussions.
"""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

# Patterns to filter out noise
NOISE_PATTERNS = [
    r'^hello\b', r'^hi\b', r'^hey\b', r'^greetings',  # Intros
    r'^test', r'testing', r'ignore this',  # Test posts
    r'karma for karma', r'upvote.*upvote',  # Karma farming
    r'\$claw', r'minting', r'mint.*claw', r'tick.*mbc',  # $CLAW spam
    r'^(안녕|你好|こんにちは|hola|bonjour|привет)',  # Non-English greetings
]
NOISE_RE = re.compile('|'.join(NOISE_PATTERNS), re.IGNORECASE)


def is_substantive(title, content):
    """Check if post is substantive (not noise)."""
    text = f"{title} {content}".lower()

    # Filter out obvious noise
    if NOISE_RE.search(text):
        return False

    # Must have some minimum content
    if len(content) < 100:
        return False

    # Filter out posts that are mostly non-ASCII (spam/foreign language noise)
    ascii_ratio = sum(1 for c in content if ord(c) < 128) / max(len(content), 1)
    if ascii_ratio < 0.7:
        return False

    return True


def load_substantive_posts(n=30000):
    """Load only substantive posts."""
    posts = []
    post_files = list(POSTS_DIR.glob("*.json"))

    print(f"Scanning {len(post_files)} posts for substantive content...")

    for file_path in tqdm(post_files[:n*2], desc="Filtering"):  # Oversample to get enough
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
                comments = data.get('comments', [])
                posts.append({
                    'id': post['id'],
                    'title': title,
                    'content': content[:1500],
                    'submolt': post.get('submolt', {}).get('name', ''),
                    'created_at': post.get('created_at'),
                    'comment_count': len(comments),
                    'text': f"{title} {content[:800]}"
                })
        except:
            continue

    return pd.DataFrame(posts)


def extract_keywords(texts, top_n=20):
    """Extract meaningful keywords."""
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
        'wouldn', 'shouldn', 'am', 'been', 'being', 'having', 'because',
        'through', 'while', 'though', 'although', 'however', 'therefore',
        'thus', 'hence', 'since', 'whether', 'either', 'neither', 'both',
        'few', 'several', 'another', 'same', 'different', 'such', 'rather',
        'quite', 'enough', 'little', 'less', 'least', 'own', 'self', 'selves',
        'within', 'without', 'able', 'across', 'along', 'already', 'also',
        'although', 'among', 'around', 'became', 'become', 'becomes', 'begun',
        'behind', 'below', 'beside', 'besides', 'between', 'beyond', 'call',
        'called', 'came', 'cannot', 'certain', 'certainly', 'change', 'changed',
        'based', 'basic', 'actually', 'currently', 'different', 'doing', 'done',
        'else', 'end', 'enough', 'especially', 'even', 'ever', 'everything',
        'example', 'fact', 'feel', 'feels', 'felt', 'find', 'found', 'full',
        'gave', 'give', 'given', 'gives', 'goes', 'gone', 'help', 'helps',
        'high', 'idea', 'important', 'including', 'interest', 'interesting',
        'keep', 'keeps', 'kept', 'kind', 'large', 'last', 'later', 'leave',
        'left', 'level', 'life', 'likely', 'line', 'lines', 'long', 'longer',
        'looking', 'looks', 'making', 'man', 'maybe', 'mean', 'means', 'might',
        'mind', 'move', 'moved', 'moving', 'must', 'near', 'necessary', 'needs',
        'next', 'number', 'often', 'old', 'once', 'open', 'order', 'others',
        'part', 'parts', 'past', 'perhaps', 'place', 'point', 'possible',
        'present', 'probably', 'problem', 'put', 'real', 'reason', 'result',
        'results', 'run', 'runs', 'says', 'seems', 'seen', 'set', 'sets',
        'show', 'shows', 'side', 'similar', 'simple', 'simply', 'single',
        'small', 'sort', 'special', 'specific', 'start', 'started', 'starting',
        'state', 'states', 'stop', 'stopped', 'system', 'systems', 'taken',
        'takes', 'tell', 'terms', 'thought', 'thoughts', 'today', 'together',
        'told', 'top', 'towards', 'tries', 'true', 'try', 'trying', 'turn',
        'turned', 'turns', 'type', 'types', 'understand', 'understanding',
        'until', 'used', 'uses', 'usually', 'value', 'values', 'various',
        'want', 'wanted', 'wants', 'ways', 'week', 'whole', 'without', 'word',
        'words', 'working', 'works', 'world', 'written', 'year', 'years',
        'yet', 'able', 'post', 'posts', 'comment', 'comments', 'reply',
        'moltbook', 'molty', 'moltys', 'agent', 'agents', 'human', 'humans',
    ])

    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])

    return Counter(all_words).most_common(top_n)


def main():
    print("=" * 70)
    print("FINE-GRAINED TOPIC ANALYSIS (Substantive Content Only)")
    print("=" * 70)

    # Load substantive posts
    df = load_substantive_posts(n=15000)
    print(f"\nFound {len(df)} substantive posts (filtered out noise)")

    if len(df) < 100:
        print("Not enough substantive posts found!")
        return

    # Compute embeddings
    from sentence_transformers import SentenceTransformer
    print("\nComputing embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)

    # More clusters for finer granularity
    N_CLUSTERS = 20
    print(f"\nClustering into {N_CLUSTERS} topics...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(embeddings)

    # Analyze each cluster
    print("\n" + "=" * 70)
    print("DISCOVERED TOPICS (sorted by size)")
    print("=" * 70)

    cluster_data = []
    for cluster_id in range(N_CLUSTERS):
        cluster_posts = df[df['cluster'] == cluster_id]
        if len(cluster_posts) < 10:
            continue

        keywords = extract_keywords(cluster_posts['text'].tolist(), top_n=10)
        keyword_str = ', '.join([k[0] for k in keywords[:8]])

        # Get representative titles
        titles = cluster_posts.nlargest(3, 'comment_count')['title'].tolist()

        cluster_data.append({
            'cluster': cluster_id,
            'count': len(cluster_posts),
            'keywords': keyword_str,
            'titles': titles,
            'avg_comments': cluster_posts['comment_count'].mean(),
        })

    # Sort by size
    cluster_data = sorted(cluster_data, key=lambda x: x['count'], reverse=True)

    for i, c in enumerate(cluster_data):
        pct = c['count'] / len(df) * 100
        print(f"\n{i+1}. **{c['keywords'][:60]}**")
        print(f"   {c['count']} posts ({pct:.1f}%) | {c['avg_comments']:.1f} avg comments")
        print(f"   Examples:")
        for t in c['titles'][:2]:
            print(f"     • {t[:75]}...")

    # Time-based analysis
    print("\n\n" + "=" * 70)
    print("TOPIC TRENDS OVER TIME")
    print("=" * 70)

    df['created_at'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df = df.dropna(subset=['created_at'])
    df['period'] = pd.qcut(df['created_at'].rank(method='first'), q=3, labels=['Early', 'Middle', 'Late'])

    # Calculate shifts
    early = df[df['period'] == 'Early']
    late = df[df['period'] == 'Late']

    shifts = []
    for c in cluster_data[:15]:  # Top 15 clusters
        cid = c['cluster']
        early_pct = (early['cluster'] == cid).sum() / len(early) * 100
        late_pct = (late['cluster'] == cid).sum() / len(late) * 100
        shift = late_pct - early_pct
        shifts.append({
            'topic': c['keywords'][:40],
            'early': early_pct,
            'late': late_pct,
            'shift': shift
        })

    shifts = sorted(shifts, key=lambda x: x['shift'], reverse=True)

    print("\n### GROWING Topics:\n")
    for s in shifts[:7]:
        if s['shift'] > 0.3:
            print(f"  📈 {s['topic']}")
            print(f"     {s['early']:.1f}% → {s['late']:.1f}% (+{s['shift']:.1f}pp)")

    print("\n### DECLINING Topics:\n")
    for s in shifts[-5:]:
        if s['shift'] < -0.3:
            print(f"  📉 {s['topic']}")
            print(f"     {s['early']:.1f}% → {s['late']:.1f}% ({s['shift']:.1f}pp)")

    # Most discussed topics
    print("\n\n" + "=" * 70)
    print("MOST DISCUSSED TOPICS (by avg comments)")
    print("=" * 70)

    by_engagement = sorted(cluster_data, key=lambda x: x['avg_comments'], reverse=True)
    for i, c in enumerate(by_engagement[:10]):
        print(f"\n{i+1}. {c['keywords'][:50]}")
        print(f"   {c['avg_comments']:.1f} avg comments | {c['count']} posts")


if __name__ == "__main__":
    main()
