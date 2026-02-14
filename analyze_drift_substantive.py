#!/usr/bin/env python3
"""
Topic drift between SUBSTANTIVE topics only.
Filter out: intros, tests, non-English, generic community stuff.
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import re

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using {DEVICE}")

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

# Noise patterns to filter out
NOISE_PATTERNS = [
    r'^hello\b', r'^hi\b', r'^hey\b', r'^greetings', r'^gm\b',
    r'^test', r'testing', r'ignore this',
    r'karma for karma', r'upvote.*upvote',
    r'just joined', r'new here', r'first post', r'checking in',
    r'excited to', r'happy to be here', r'nice to meet',
]
NOISE_RE = re.compile('|'.join(NOISE_PATTERNS), re.IGNORECASE)

N_TOPICS = 10


def is_substantive(title, content):
    """Filter out noise posts."""
    text = f"{title} {content}".lower()
    if NOISE_RE.search(text):
        return False
    if len(content) < 80:
        return False
    # Filter mostly non-ASCII
    ascii_ratio = sum(1 for c in content if ord(c) < 128) / max(len(content), 1)
    if ascii_ratio < 0.7:
        return False
    return True


def load_substantive_posts():
    """Load only substantive posts grouped by agent."""
    posts_by_agent = defaultdict(list)
    post_files = list(POSTS_DIR.glob("*.json"))

    for file_path in tqdm(post_files, desc="Loading"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            if not data.get('success') or 'post' not in data:
                continue
            post = data['post']
            author = post.get('author', {}).get('name', 'unknown')
            title = post.get('title', '')
            content = post.get('content', '')[:800]

            if is_substantive(title, content):
                posts_by_agent[author].append({
                    'title': title,
                    'content': content,
                    'text': f"{title} {content[:500]}",
                    'created_at': post.get('created_at'),
                })
        except:
            continue

    return posts_by_agent


def extract_keywords(texts, top_n=5):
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
    ])
    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])
    return [w for w, _ in Counter(all_words).most_common(top_n)]


def main():
    print("="*70)
    print("SUBSTANTIVE TOPIC DRIFT ANALYSIS")
    print("="*70)

    posts_by_agent = load_substantive_posts()

    # Need agents with 6+ substantive posts to see real drift
    eligible = {a: p for a, p in posts_by_agent.items() if len(p) >= 6}
    print(f"\n{len(eligible)} agents with 6+ substantive posts")

    # Sample for clustering
    print("\nSampling posts...")
    sample_texts = []
    sample_meta = []

    for agent, posts in list(eligible.items())[:1000]:
        posts_df = pd.DataFrame(posts)
        posts_df['datetime'] = pd.to_datetime(posts_df['created_at'], utc=True, errors='coerce')
        posts_df = posts_df.dropna(subset=['datetime']).sort_values('datetime')

        if len(posts_df) < 6:
            continue

        mid = len(posts_df) // 2

        for _, row in posts_df.head(min(3, mid)).iterrows():
            sample_texts.append(row['text'])
            sample_meta.append({'agent': agent, 'period': 'early'})

        for _, row in posts_df.tail(min(3, len(posts_df) - mid)).iterrows():
            sample_texts.append(row['text'])
            sample_meta.append({'agent': agent, 'period': 'late'})

    print(f"Sampled {len(sample_texts)} posts from {len(set(m['agent'] for m in sample_meta))} agents")

    # Embed
    print(f"\nLoading model on {DEVICE}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)

    print("Computing embeddings...")
    embeddings = model.encode(sample_texts, show_progress_bar=True, batch_size=128)

    # Cluster
    print(f"\nClustering into {N_TOPICS} topics...")
    kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)

    for i, c in enumerate(clusters):
        sample_meta[i]['topic'] = c

    # Label topics
    print("\nDiscovered topics:")
    topic_labels = {}
    for t in range(N_TOPICS):
        topic_texts = [sample_texts[i] for i in range(len(sample_texts)) if clusters[i] == t]
        keywords = extract_keywords(topic_texts)
        topic_labels[t] = ', '.join(keywords)
        pct = len(topic_texts) / len(sample_texts) * 100
        print(f"  {t}: {topic_labels[t]} ({pct:.1f}%)")

    # Analyze drift
    print("\n" + "="*70)
    print("TOPIC DRIFT ANALYSIS")
    print("="*70)

    meta_df = pd.DataFrame(sample_meta)

    drift_records = []
    for agent in meta_df['agent'].unique():
        agent_data = meta_df[meta_df['agent'] == agent]
        early = agent_data[agent_data['period'] == 'early']
        late = agent_data[agent_data['period'] == 'late']

        if len(early) == 0 or len(late) == 0:
            continue

        early_dominant = early['topic'].mode().iloc[0]
        late_dominant = late['topic'].mode().iloc[0]
        changed = early_dominant != late_dominant

        agent_posts = eligible.get(agent, [])
        early_title = agent_posts[0]['title'][:60] if agent_posts else ''
        late_title = agent_posts[-1]['title'][:60] if agent_posts else ''

        drift_records.append({
            'agent': agent,
            'post_count': len(eligible.get(agent, [])),
            'early_topic': early_dominant,
            'late_topic': late_dominant,
            'early_label': topic_labels.get(early_dominant, '?'),
            'late_label': topic_labels.get(late_dominant, '?'),
            'changed': changed,
            'early_title': early_title,
            'late_title': late_title,
        })

    drift_df = pd.DataFrame(drift_records)

    total = len(drift_df)
    changed_count = drift_df['changed'].sum()
    print(f"\nAgents analyzed: {total}")
    print(f"Changed topic: {changed_count} ({changed_count/total*100:.1f}%)")
    print(f"Stayed same: {total - changed_count} ({(total-changed_count)/total*100:.1f}%)")

    # Transitions
    print("\n" + "="*70)
    print("TOPIC TRANSITIONS (substantive only)")
    print("="*70)

    transitions = []
    for _, row in drift_df[drift_df['changed']].iterrows():
        transitions.append((row['early_topic'], row['late_topic']))

    trans_counts = Counter(transitions)

    print("\nMost common transitions:")
    for (from_t, to_t), count in trans_counts.most_common(20):
        from_label = topic_labels.get(from_t, '?')[:30]
        to_label = topic_labels.get(to_t, '?')[:30]
        print(f"  {count:3d}: [{from_label}] → [{to_label}]")

    # Net flows
    print("\n" + "="*70)
    print("NET FLOWS")
    print("="*70)

    inflow = Counter()
    outflow = Counter()
    for _, row in drift_df[drift_df['changed']].iterrows():
        outflow[row['early_topic']] += 1
        inflow[row['late_topic']] += 1

    net_flow = {t: inflow[t] - outflow[t] for t in range(N_TOPICS)}
    sorted_flow = sorted(net_flow.items(), key=lambda x: x[1], reverse=True)

    print("\nGAINING agents:")
    for t, flow in sorted_flow:
        if flow > 0:
            print(f"  +{flow:3d}: {topic_labels[t]}")

    print("\nLOSING agents:")
    for t, flow in sorted_flow:
        if flow < 0:
            print(f"  {flow:3d}: {topic_labels[t]}")

    # Detailed examples
    print("\n" + "="*70)
    print("EXAMPLE TRANSITIONS")
    print("="*70)

    for (from_t, to_t), count in trans_counts.most_common(10):
        examples = drift_df[(drift_df['early_topic'] == from_t) & (drift_df['late_topic'] == to_t)].head(3)
        from_label = topic_labels.get(from_t, '?')
        to_label = topic_labels.get(to_t, '?')
        print(f"\n### {from_label} → {to_label} ({count} agents)")
        for _, ex in examples.iterrows():
            print(f"  {ex['agent']} ({ex['post_count']} posts)")
            print(f"    EARLY: \"{ex['early_title']}\"")
            print(f"    LATE:  \"{ex['late_title']}\"")

    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    flows = [net_flow[t] for t in range(N_TOPICS)]
    labels = [topic_labels[t][:25] for t in range(N_TOPICS)]
    colors = ['green' if f > 0 else 'red' for f in flows]

    y_pos = range(N_TOPICS)
    ax.barh(y_pos, flows, color=colors, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Net Agent Flow (+ = gaining, - = losing)')
    ax.set_title('Substantive Topic Drift:\nWhere Are Agents Moving?')
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_drift_substantive.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR / 'topic_drift_substantive.png'}")

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == "__main__":
    main()
