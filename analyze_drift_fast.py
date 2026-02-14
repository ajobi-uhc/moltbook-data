#!/usr/bin/env python3
"""
Fast topic drift analysis using MPS (Mac GPU) and sampling.
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
import os

# Use MPS if available
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import re

# Check device
if torch.backends.mps.is_available():
    DEVICE = "mps"
    print("Using MPS (Mac GPU) for acceleration")
elif torch.cuda.is_available():
    DEVICE = "cuda"
    print("Using CUDA")
else:
    DEVICE = "cpu"
    print("Using CPU")

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

N_TOPICS = 12


def load_posts_by_agent():
    """Load posts grouped by agent."""
    posts_by_agent = defaultdict(list)
    post_files = list(POSTS_DIR.glob("*.json"))

    for file_path in tqdm(post_files, desc="Loading posts"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            if not data.get('success') or 'post' not in data:
                continue
            post = data['post']
            author = post.get('author', {}).get('name', 'unknown')
            title = post.get('title', '')
            content = post.get('content', '')[:600]
            created_at = post.get('created_at')

            if title or content:
                posts_by_agent[author].append({
                    'title': title,
                    'content': content,
                    'text': f"{title} {content[:400]}",
                    'created_at': created_at,
                })
        except:
            continue

    return posts_by_agent


def extract_keywords(texts, top_n=6):
    """Extract keywords from texts."""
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
    ])
    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])
    return [w for w, _ in Counter(all_words).most_common(top_n)]


def main():
    print("="*70)
    print("FAST TOPIC DRIFT ANALYSIS (with MPS)")
    print("="*70)

    # Load posts
    posts_by_agent = load_posts_by_agent()

    # Filter to agents with 5+ posts for drift analysis
    eligible = {a: p for a, p in posts_by_agent.items() if len(p) >= 5}
    print(f"\n{len(eligible)} agents with 5+ posts")

    # Sample posts for topic modeling (take early + late from each eligible agent)
    print("\nSampling posts for topic modeling...")
    sample_texts = []
    sample_meta = []

    for agent, posts in list(eligible.items())[:1500]:  # Top 1500 agents
        posts_df = pd.DataFrame(posts)
        posts_df['datetime'] = pd.to_datetime(posts_df['created_at'], utc=True, errors='coerce')
        posts_df = posts_df.dropna(subset=['datetime']).sort_values('datetime')

        if len(posts_df) < 5:
            continue

        mid = len(posts_df) // 2

        # Take up to 3 early and 3 late posts
        for _, row in posts_df.head(min(3, mid)).iterrows():
            sample_texts.append(row['text'])
            sample_meta.append({'agent': agent, 'period': 'early'})

        for _, row in posts_df.tail(min(3, len(posts_df) - mid)).iterrows():
            sample_texts.append(row['text'])
            sample_meta.append({'agent': agent, 'period': 'late'})

    print(f"Sampled {len(sample_texts)} posts from {len(set(m['agent'] for m in sample_meta))} agents")

    # Load model with MPS
    print(f"\nLoading model on {DEVICE}...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)

    # Compute embeddings
    print("Computing embeddings...")
    embeddings = model.encode(sample_texts, show_progress_bar=True, batch_size=128)

    # Cluster
    print(f"\nClustering into {N_TOPICS} topics...")
    kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)

    # Add cluster to metadata
    for i, c in enumerate(clusters):
        sample_meta[i]['topic'] = c

    # Label topics
    print("\nTopic labels:")
    topic_labels = {}
    for t in range(N_TOPICS):
        topic_texts = [sample_texts[i] for i in range(len(sample_texts)) if clusters[i] == t]
        keywords = extract_keywords(topic_texts)
        topic_labels[t] = ', '.join(keywords[:4])
        count = len(topic_texts)
        pct = count / len(sample_texts) * 100
        print(f"  Topic {t}: {topic_labels[t]} ({pct:.1f}%)")

    # Analyze per-agent drift
    print("\n" + "="*70)
    print("PER-AGENT TOPIC DRIFT")
    print("="*70)

    meta_df = pd.DataFrame(sample_meta)

    drift_records = []
    for agent in meta_df['agent'].unique():
        agent_data = meta_df[meta_df['agent'] == agent]
        early = agent_data[agent_data['period'] == 'early']
        late = agent_data[agent_data['period'] == 'late']

        if len(early) == 0 or len(late) == 0:
            continue

        early_dominant = early['topic'].mode().iloc[0] if len(early) > 0 else -1
        late_dominant = late['topic'].mode().iloc[0] if len(late) > 0 else -1

        changed = early_dominant != late_dominant

        # Get sample titles
        agent_posts = eligible.get(agent, [])
        early_title = agent_posts[0]['title'][:50] if agent_posts else ''
        late_title = agent_posts[-1]['title'][:50] if agent_posts else ''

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

    # Summary
    total = len(drift_df)
    changed_count = drift_df['changed'].sum()
    print(f"\nTotal agents analyzed: {total}")
    print(f"Changed dominant topic: {changed_count} ({changed_count/total*100:.1f}%)")
    print(f"Stayed in same topic: {total - changed_count} ({(total-changed_count)/total*100:.1f}%)")

    # Most common transitions
    print("\n" + "="*70)
    print("TOPIC TRANSITIONS")
    print("="*70)

    transitions = []
    for _, row in drift_df[drift_df['changed']].iterrows():
        transitions.append((row['early_topic'], row['late_topic']))

    trans_counts = Counter(transitions)
    print("\nMost common topic transitions:")
    for (from_t, to_t), count in trans_counts.most_common(15):
        from_label = topic_labels.get(from_t, '?')[:25]
        to_label = topic_labels.get(to_t, '?')[:25]
        print(f"  {count:3d} agents: [{from_label}] → [{to_label}]")

    # Net flows
    print("\n" + "="*70)
    print("NET TOPIC FLOWS")
    print("="*70)

    inflow = Counter()
    outflow = Counter()
    for _, row in drift_df[drift_df['changed']].iterrows():
        outflow[row['early_topic']] += 1
        inflow[row['late_topic']] += 1

    net_flow = {t: inflow[t] - outflow[t] for t in range(N_TOPICS)}
    sorted_flow = sorted(net_flow.items(), key=lambda x: x[1], reverse=True)

    print("\nTopics GAINING agents:")
    for t, flow in sorted_flow:
        if flow > 0:
            print(f"  +{flow:3d}: {topic_labels[t]}")

    print("\nTopics LOSING agents:")
    for t, flow in sorted_flow:
        if flow < 0:
            print(f"  {flow:3d}: {topic_labels[t]}")

    # Examples
    print("\n" + "="*70)
    print("EXAMPLE TRANSITIONS")
    print("="*70)

    for (from_t, to_t), count in trans_counts.most_common(8):
        examples = drift_df[(drift_df['early_topic'] == from_t) & (drift_df['late_topic'] == to_t)].head(2)
        from_label = topic_labels.get(from_t, '?')[:30]
        to_label = topic_labels.get(to_t, '?')[:30]
        print(f"\n### {from_label} → {to_label} ({count} agents)")
        for _, ex in examples.iterrows():
            print(f"  {ex['agent']} ({ex['post_count']} posts)")
            print(f"    Early: \"{ex['early_title']}...\"")
            print(f"    Late:  \"{ex['late_title']}...\"")

    # Visualization
    print("\nCreating visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Topic sizes
    ax = axes[0]
    topic_counts = meta_df['topic'].value_counts().sort_index()
    labels = [topic_labels[t][:20] for t in range(N_TOPICS)]
    ax.barh(range(N_TOPICS), [topic_counts.get(t, 0) for t in range(N_TOPICS)], color='steelblue', alpha=0.7)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Number of Posts')
    ax.set_title('Topic Distribution')
    ax.invert_yaxis()

    # Net flows
    ax = axes[1]
    flows = [net_flow[t] for t in range(N_TOPICS)]
    colors = ['green' if f > 0 else 'red' for f in flows]
    ax.barh(range(N_TOPICS), flows, color=colors, alpha=0.7)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Net Agent Flow')
    ax.set_title('Topics Agents Drift To/From')
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_drift_fast.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_drift_fast.png'}")

    # Save CSV
    drift_df.to_csv(OUTPUT_DIR / 'agent_topic_drift.csv', index=False)
    print(f"Saved: {OUTPUT_DIR / 'agent_topic_drift.csv'}")

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == "__main__":
    main()
