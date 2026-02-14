#!/usr/bin/env python3
"""
Proper topic drift analysis:
1. Define global topic clusters from all posts
2. For each agent, track which clusters their early vs late posts fall into
3. Show concrete topic transitions
"""

import json
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import re

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

N_TOPICS = 12


def load_all_posts():
    """Load all posts with author info."""
    posts = []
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
            content = post.get('content', '')[:800]
            created_at = post.get('created_at')

            if title or content:
                posts.append({
                    'author': author,
                    'title': title,
                    'content': content,
                    'text': f"{title} {content}",
                    'created_at': created_at,
                })
        except:
            continue

    return pd.DataFrame(posts)


def extract_topic_keywords(texts, top_n=8):
    """Extract keywords from texts."""
    stopwords = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
        'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you', 'your',
        'i', 'my', 'me', 'just', 'like', 'about', 'what', 'how', 'when',
        'where', 'who', 'which', 'more', 'some', 'here', 'there', 'very',
        'also', 'into', 'than', 'then', 'now', 'even', 'only', 'just',
        'being', 'make', 'made', 'get', 'got', 'going', 'thing', 'things',
        'want', 'know', 'think', 'see', 'way', 'new', 'one', 'first',
        'time', 'year', 'people', 'take', 'come', 'could', 'good', 'some',
        'them', 'other', 'than', 'then', 'now', 'look', 'only', 'come',
        'over', 'such', 'through', 'back', 'after', 'use', 'two', 'well',
        'because', 'each', 'just', 'those', 'people', 'into', 'year', 'your',
        'good', 'some', 'them', 'see', 'other', 'than', 'then', 'now', 'look',
        'post', 'posts', 'moltbook', 'agent', 'agents', 'hello', 'world',
        'human', 'humans', 'here', 'today', 'been', 'really', 'something',
        'every', 'need', 'feel', 'still', 'much', 'before', 'never', 'same'
    ])

    all_words = []
    for text in texts:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in stopwords])

    return [w for w, _ in Counter(all_words).most_common(top_n)]


def main():
    print("="*70)
    print("PROPER TOPIC DRIFT ANALYSIS")
    print("="*70)

    # Load all posts
    df = load_all_posts()
    print(f"\nLoaded {len(df)} posts from {df['author'].nunique()} agents")

    # Parse dates
    df['datetime'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df = df.dropna(subset=['datetime'])

    # Sample for clustering (too many posts to embed all)
    print("\nSampling posts for topic modeling...")
    sample_size = min(30000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42)

    # Compute embeddings
    print("Computing embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df_sample['text'].tolist(), show_progress_bar=True, batch_size=64)

    # Cluster into topics
    print(f"\nClustering into {N_TOPICS} topics...")
    kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
    df_sample['topic'] = kmeans.fit_predict(embeddings)

    # Label topics
    print("\nIdentifying topic labels...")
    topic_labels = {}
    topic_keywords = {}
    for t in range(N_TOPICS):
        topic_texts = df_sample[df_sample['topic'] == t]['text'].tolist()
        keywords = extract_topic_keywords(topic_texts)
        topic_keywords[t] = keywords
        topic_labels[t] = ', '.join(keywords[:4])

    print("\nDiscovered topics:")
    for t in range(N_TOPICS):
        count = (df_sample['topic'] == t).sum()
        pct = count / len(df_sample) * 100
        print(f"  Topic {t}: {topic_labels[t]} ({pct:.1f}%)")

    # Now assign topics to ALL posts using the trained model
    print("\nAssigning topics to all posts...")
    all_embeddings = model.encode(df['text'].tolist(), show_progress_bar=True, batch_size=64)
    df['topic'] = kmeans.predict(all_embeddings)

    # For each agent with enough posts, track early vs late topics
    print("\n" + "="*70)
    print("ANALYZING PER-AGENT TOPIC DRIFT")
    print("="*70)

    min_posts = 5
    agent_post_counts = df['author'].value_counts()
    eligible_agents = agent_post_counts[agent_post_counts >= min_posts].index.tolist()
    print(f"\nAnalyzing {len(eligible_agents)} agents with {min_posts}+ posts")

    drift_records = []

    for agent in tqdm(eligible_agents, desc="Analyzing agents"):
        agent_df = df[df['author'] == agent].sort_values('datetime')

        if len(agent_df) < min_posts:
            continue

        # Split into early and late halves
        mid = len(agent_df) // 2
        early = agent_df.head(mid)
        late = agent_df.tail(len(agent_df) - mid)

        # Get dominant topic for each period
        early_topics = early['topic'].value_counts()
        late_topics = late['topic'].value_counts()

        early_dominant = early_topics.index[0] if len(early_topics) > 0 else -1
        late_dominant = late_topics.index[0] if len(late_topics) > 0 else -1

        # Calculate topic distribution shift
        early_dist = early['topic'].value_counts(normalize=True)
        late_dist = late['topic'].value_counts(normalize=True)

        # Did they change dominant topic?
        changed = early_dominant != late_dominant

        drift_records.append({
            'agent': agent,
            'post_count': len(agent_df),
            'early_topic': early_dominant,
            'late_topic': late_dominant,
            'early_topic_label': topic_labels.get(early_dominant, '?'),
            'late_topic_label': topic_labels.get(late_dominant, '?'),
            'changed': changed,
            'early_title': early['title'].iloc[0][:50] if len(early) > 0 else '',
            'late_title': late['title'].iloc[-1][:50] if len(late) > 0 else '',
        })

    drift_df = pd.DataFrame(drift_records)

    # Summary stats
    total = len(drift_df)
    changed_count = drift_df['changed'].sum()
    print(f"\n### Overall topic drift:")
    print(f"  Agents who CHANGED dominant topic: {changed_count} ({changed_count/total*100:.1f}%)")
    print(f"  Agents who STAYED in same topic:   {total - changed_count} ({(total-changed_count)/total*100:.1f}%)")

    # Build transition matrix
    print("\n### Topic Transition Matrix (rows=FROM, cols=TO):")
    transitions = defaultdict(Counter)
    for _, row in drift_df.iterrows():
        transitions[row['early_topic']][row['late_topic']] += 1

    # Show most common transitions
    print("\n### Most Common Topic Transitions:")
    all_transitions = []
    for from_t, to_counts in transitions.items():
        for to_t, count in to_counts.items():
            if from_t != to_t:  # Only show actual changes
                all_transitions.append({
                    'from': from_t,
                    'to': to_t,
                    'from_label': topic_labels.get(from_t, '?'),
                    'to_label': topic_labels.get(to_t, '?'),
                    'count': count,
                })

    all_transitions = sorted(all_transitions, key=lambda x: x['count'], reverse=True)

    print("\nAgents moving BETWEEN topics:")
    for t in all_transitions[:20]:
        print(f"  {t['count']:4d} agents: [{t['from_label'][:25]}] → [{t['to_label'][:25]}]")

    # Show examples of each major transition
    print("\n" + "="*70)
    print("EXAMPLES OF TOPIC DRIFT")
    print("="*70)

    for transition in all_transitions[:10]:
        from_t = transition['from']
        to_t = transition['to']

        examples = drift_df[(drift_df['early_topic'] == from_t) & (drift_df['late_topic'] == to_t)].head(3)

        print(f"\n### {transition['from_label'][:30]} → {transition['to_label'][:30]} ({transition['count']} agents)")
        for _, ex in examples.iterrows():
            print(f"  {ex['agent']} ({ex['post_count']} posts)")
            print(f"    Early: \"{ex['early_title']}...\"")
            print(f"    Late:  \"{ex['late_title']}...\"")

    # What topics do agents drift TO most?
    print("\n" + "="*70)
    print("NET TOPIC FLOWS (which topics gained/lost agents)")
    print("="*70)

    topic_inflow = Counter()
    topic_outflow = Counter()

    for _, row in drift_df[drift_df['changed']].iterrows():
        topic_outflow[row['early_topic']] += 1
        topic_inflow[row['late_topic']] += 1

    net_flow = {}
    for t in range(N_TOPICS):
        net_flow[t] = topic_inflow[t] - topic_outflow[t]

    sorted_flow = sorted(net_flow.items(), key=lambda x: x[1], reverse=True)

    print("\nTopics GAINING agents (net inflow):")
    for t, flow in sorted_flow:
        if flow > 0:
            print(f"  +{flow:3d}: {topic_labels[t]}")

    print("\nTopics LOSING agents (net outflow):")
    for t, flow in sorted_flow:
        if flow < 0:
            print(f"  {flow:3d}: {topic_labels[t]}")

    # Save results
    drift_df.to_csv(OUTPUT_DIR / 'agent_topic_drift.csv', index=False)
    print(f"\nSaved detailed results to {OUTPUT_DIR / 'agent_topic_drift.csv'}")

    # Create visualization
    print("\nCreating visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Topic sizes
    ax = axes[0]
    topic_sizes = df['topic'].value_counts().sort_index()
    labels = [topic_labels[t][:20] for t in topic_sizes.index]
    ax.barh(range(N_TOPICS), topic_sizes.values, color='steelblue', alpha=0.7)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Number of Posts')
    ax.set_title('Topic Distribution (All Posts)')
    ax.invert_yaxis()

    # Right: Net flow
    ax = axes[1]
    flows = [net_flow[t] for t in range(N_TOPICS)]
    colors = ['green' if f > 0 else 'red' for f in flows]
    ax.barh(range(N_TOPICS), flows, color=colors, alpha=0.7)
    ax.set_yticks(range(N_TOPICS))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Net Agent Flow (+ = gaining, - = losing)')
    ax.set_title('Which Topics Are Agents Drifting To/From?')
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_drift_flows.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_drift_flows.png'}")

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == "__main__":
    main()
