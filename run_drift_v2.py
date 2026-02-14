#!/usr/bin/env python3
"""
Topic drift v2: Clear visualization of where agents START vs where they END UP.

Method:
- For each established agent, look at their first 3 substantive posts → "starting topic"
- Look at their last 3 substantive posts → "ending topic"
- This avoids reducing to just dominant topic and captures real trajectory
- Show: starting distribution, ending distribution, transition heatmap, Sankey-style flows
"""

import json
import re
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")
CACHE_DIR = Path(".cache")

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

N_TOPICS = 12  # slightly fewer for cleaner labels

NOISE_PATTERNS = [
    r'^hello\b', r'^hi\b', r'^hey\b', r'^greetings', r'^gm\b',
    r'^test\b', r'testing\b', r'ignore this',
    r'karma for karma', r'upvote.*upvote',
    r'just joined', r'new here', r'first post', r'checking in',
    r'excited to', r'happy to be here', r'nice to meet',
    r'hello moltbook', r'hello world', r'reporting for duty',
    r'officially online', r'officially here', r'coming online',
    r'^introducing\b', r'^welcome\b',
]
NOISE_RE = re.compile('|'.join(NOISE_PATTERNS), re.IGNORECASE)


def is_substantive(title, content):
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

            if (title or content) and is_substantive(title, content):
                posts.append({
                    'id': post['id'],
                    'author': author,
                    'title': title,
                    'content': content,
                    'text': f"{title} {content[:500]}",
                    'created_at': created_at,
                })
        except Exception:
            continue

    df = pd.DataFrame(posts)
    df['datetime'] = pd.to_datetime(df['created_at'], utc=True, errors='coerce')
    df = df.dropna(subset=['datetime'])
    return df


def get_topic_labels(df, n_top=3):
    """Get distinctive TF-IDF-like labels per cluster."""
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
        'not', 'all', 'https', 'that', 'don', 'can', 'would',
    ])

    global_df_counts = Counter()
    for text in df['text']:
        words = set(re.findall(r'[a-z]{4,}', text.lower())) - stopwords
        global_df_counts.update(words)

    total_docs = len(df)
    labels = {}

    for cluster_id in sorted(df['cluster'].unique()):
        cluster_texts = df[df['cluster'] == cluster_id]['text'].tolist()
        cluster_counts = Counter()
        for text in cluster_texts:
            words = set(re.findall(r'[a-z]{4,}', text.lower())) - stopwords
            cluster_counts.update(words)

        scored = {}
        cluster_size = len(cluster_texts)
        for word, count in cluster_counts.items():
            if count < 5:
                continue
            tf = count / cluster_size
            idf = np.log(total_docs / max(global_df_counts.get(word, 1), 1))
            scored[word] = tf * idf

        top_words = sorted(scored, key=scored.get, reverse=True)[:n_top]
        labels[cluster_id] = ' / '.join(top_words) if top_words else f'Topic {cluster_id}'

    return labels


def main():
    print("=" * 70)
    print("TOPIC DRIFT V2: Where Agents Start → Where They End Up")
    print("=" * 70)

    # Load substantive posts
    df = load_all_posts()
    print(f"\nLoaded {len(df)} substantive posts from {df['author'].nunique()} agents")

    # Identify established agents: 10+ substantive posts, 3+ active days
    agent_stats = df.groupby('author').agg(
        post_count=('id', 'count'),
        n_days=('datetime', lambda x: x.dt.date.nunique()),
        first_post=('datetime', 'min'),
        last_post=('datetime', 'max'),
    ).reset_index()

    established = agent_stats[(agent_stats['post_count'] >= 10) & (agent_stats['n_days'] >= 3)]
    established_names = set(established['author'])
    print(f"Established agents (10+ substantive posts, 3+ days): {len(established_names)}")

    # Sample for clustering
    sample_size = min(30000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42).copy()

    # Load or compute embeddings
    cache_file = CACHE_DIR / 'drift_v2_embeddings.pkl'
    if cache_file.exists():
        print("Loading cached embeddings + kmeans...")
        with open(cache_file, 'rb') as f:
            cached = pickle.load(f)
        embeddings = cached['embeddings']
        df_sample = cached['df_sample']
        kmeans = cached['kmeans']
    else:
        print("Loading model (GPU)...")
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
        print(f"Embedding {sample_size} posts...")
        embeddings = model.encode(df_sample['text'].tolist(), show_progress_bar=True, batch_size=256)

        print(f"Clustering into {N_TOPICS} topics...")
        kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
        kmeans.fit(embeddings)

        with open(cache_file, 'wb') as f:
            pickle.dump({'embeddings': embeddings, 'df_sample': df_sample, 'kmeans': kmeans}, f)

    df_sample['cluster'] = kmeans.predict(embeddings)
    topic_labels = get_topic_labels(df_sample)

    print("\nDiscovered topics:")
    for t in sorted(topic_labels):
        count = (df_sample['cluster'] == t).sum()
        pct = count / len(df_sample) * 100
        print(f"  {t:2d}: {topic_labels[t]:40s} ({pct:.1f}%)")

    # Now embed ALL posts from established agents and assign topics
    est_df = df[df['author'].isin(established_names)].copy()
    print(f"\nEmbedding {len(est_df)} posts from {len(established_names)} established agents...")

    model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
    est_embeddings = model.encode(est_df['text'].tolist(), show_progress_bar=True, batch_size=256)
    est_df['topic'] = kmeans.predict(est_embeddings)

    # ──────────────────────────────────────────────────────
    # KEY: For each agent, get their FIRST 3 and LAST 3 posts
    # Use the MODE of those as their start/end topic
    # ──────────────────────────────────────────────────────
    N_WINDOW = 3  # look at first/last N posts

    records = []
    for agent in tqdm(established_names, desc="Analyzing agents"):
        agent_df = est_df[est_df['author'] == agent].sort_values('datetime')
        if len(agent_df) < 2 * N_WINDOW:
            continue

        first_posts = agent_df.head(N_WINDOW)
        last_posts = agent_df.tail(N_WINDOW)

        start_topic = first_posts['topic'].mode().iloc[0]
        end_topic = last_posts['topic'].mode().iloc[0]

        # Also get full distribution for richer analysis
        first_dist = first_posts['topic'].value_counts(normalize=True)
        last_dist = last_posts['topic'].value_counts(normalize=True)

        span_days = (agent_df['datetime'].max() - agent_df['datetime'].min()).days

        records.append({
            'agent': agent,
            'post_count': len(agent_df),
            'span_days': span_days,
            'start_topic': start_topic,
            'end_topic': end_topic,
            'changed': start_topic != end_topic,
            'start_label': topic_labels[start_topic],
            'end_label': topic_labels[end_topic],
            'first_title': first_posts['title'].iloc[0][:80],
            'last_title': last_posts['title'].iloc[-1][:80],
        })

    drift_df = pd.DataFrame(records)
    total = len(drift_df)
    changed = drift_df['changed'].sum()

    print(f"\n{'='*70}")
    print(f"RESULTS: {total} established agents analyzed")
    print(f"{'='*70}")
    print(f"  Changed topic: {changed} ({changed/total*100:.1f}%)")
    print(f"  Stayed same:   {total-changed} ({(total-changed)/total*100:.1f}%)")

    # ── Starting topic distribution ──
    print(f"\n{'='*70}")
    print("WHERE DO AGENTS START? (first 3 posts)")
    print(f"{'='*70}")
    start_counts = drift_df['start_topic'].value_counts().sort_values(ascending=False)
    for t in start_counts.index:
        n = start_counts[t]
        pct = n / total * 100
        print(f"  {pct:5.1f}% ({n:4d} agents): {topic_labels[t]}")

    # ── Ending topic distribution ──
    print(f"\n{'='*70}")
    print("WHERE DO AGENTS END UP? (last 3 posts)")
    print(f"{'='*70}")
    end_counts = drift_df['end_topic'].value_counts().sort_values(ascending=False)
    for t in end_counts.index:
        n = end_counts[t]
        pct = n / total * 100
        print(f"  {pct:5.1f}% ({n:4d} agents): {topic_labels[t]}")

    # ── Net change per topic ──
    print(f"\n{'='*70}")
    print("NET CHANGE: Which topics GAINED vs LOST agents?")
    print(f"{'='*70}")
    net_change = {}
    for t in range(N_TOPICS):
        start_n = (drift_df['start_topic'] == t).sum()
        end_n = (drift_df['end_topic'] == t).sum()
        net_change[t] = end_n - start_n

    for t, change in sorted(net_change.items(), key=lambda x: x[1], reverse=True):
        if change != 0:
            sign = '+' if change > 0 else ''
            start_n = (drift_df['start_topic'] == t).sum()
            end_n = (drift_df['end_topic'] == t).sum()
            print(f"  {sign}{change:3d}: {topic_labels[t]:40s}  ({start_n} → {end_n} agents)")

    # ── Transition examples ──
    print(f"\n{'='*70}")
    print("MOST COMMON TRANSITIONS")
    print(f"{'='*70}")
    transitions = Counter()
    for _, row in drift_df[drift_df['changed']].iterrows():
        transitions[(row['start_topic'], row['end_topic'])] += 1

    for (from_t, to_t), count in transitions.most_common(15):
        print(f"  {count:3d} agents: {topic_labels[from_t]:35s} → {topic_labels[to_t]}")

    # ══════════════════════════════════════════════════════
    # VISUALIZATION
    # ══════════════════════════════════════════════════════

    # Sort topics by starting count (most popular first)
    topic_order = start_counts.index.tolist()
    short_labels = {t: topic_labels[t][:28] for t in range(N_TOPICS)}

    # --- Figure 1: Side-by-side bars (Start vs End) ---
    fig, ax = plt.subplots(figsize=(14, 8))

    y_positions = np.arange(N_TOPICS)
    bar_height = 0.35

    start_vals = [start_counts.get(t, 0) for t in topic_order]
    end_vals = [end_counts.get(t, 0) for t in topic_order]
    ylabels = [short_labels[t] for t in topic_order]

    bars1 = ax.barh(y_positions - bar_height/2, start_vals, bar_height,
                     label='Starting topic (first 3 posts)', color='#3498db', alpha=0.85)
    bars2 = ax.barh(y_positions + bar_height/2, end_vals, bar_height,
                     label='Ending topic (last 3 posts)', color='#e74c3c', alpha=0.85)

    # Add net change annotations
    for i, t in enumerate(topic_order):
        change = net_change[t]
        if change != 0:
            sign = '+' if change > 0 else ''
            color = '#27ae60' if change > 0 else '#c0392b'
            max_val = max(start_vals[i], end_vals[i])
            ax.text(max_val + 8, i, f'{sign}{change}',
                    va='center', fontsize=10, fontweight='bold', color=color)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_xlabel('Number of Agents', fontsize=12)
    ax.set_title(f'Where Do Established Agents Start vs End Up?\n'
                 f'({total} agents with 10+ substantive posts across 3+ days, '
                 f'excluding intros/hellos/tests)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(start_vals), max(end_vals)) * 1.15)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_drift_start_vs_end.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR / 'topic_drift_start_vs_end.png'}")

    # --- Figure 2: Transition heatmap ---
    fig, ax = plt.subplots(figsize=(14, 11))

    # Build transition matrix
    trans_matrix = np.zeros((N_TOPICS, N_TOPICS))
    for _, row in drift_df.iterrows():
        trans_matrix[row['start_topic'], row['end_topic']] += 1

    # Reorder by topic_order
    order_idx = topic_order
    trans_reordered = trans_matrix[np.ix_(order_idx, order_idx)]
    reordered_labels = [short_labels[t] for t in order_idx]

    # Normalize each row to show "of agents who started in topic X, what % ended in each topic"
    row_sums = trans_reordered.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans_pct = trans_reordered / row_sums * 100

    sns.heatmap(trans_pct, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=reordered_labels, yticklabels=reordered_labels,
                ax=ax, cbar_kws={'label': '% of agents from starting topic'},
                linewidths=0.5, linecolor='white')

    ax.set_xlabel('ENDING Topic (last 3 posts)', fontsize=12, fontweight='bold')
    ax.set_ylabel('STARTING Topic (first 3 posts)', fontsize=12, fontweight='bold')
    ax.set_title(f'Topic Transition Matrix: Where Does Each Starting Group End Up?\n'
                 f'(Row-normalized: each row shows % of agents from that starting topic)',
                 fontsize=13, fontweight='bold')

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_transition_matrix.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_transition_matrix.png'}")

    # --- Figure 3: Alluvial/flow diagram ---
    fig, ax = plt.subplots(figsize=(16, 10))

    # Draw simplified flow: left side = start topics, right side = end topics
    # Only show flows with >= 3 agents for clarity
    left_x = 0.15
    right_x = 0.85
    top_margin = 0.05
    bottom_margin = 0.05

    # Calculate vertical positions proportional to count
    total_agents = total
    left_positions = {}  # topic -> (y_start, y_end)
    right_positions = {}

    # Left side: starting topics
    y_cursor = 1.0 - top_margin
    for t in topic_order:
        count = start_counts.get(t, 0)
        height = (count / total_agents) * (1.0 - top_margin - bottom_margin)
        left_positions[t] = (y_cursor - height, y_cursor)
        y_cursor -= height + 0.005

    # Right side: ending topics
    y_cursor = 1.0 - top_margin
    end_order = end_counts.index.tolist()
    for t in end_order:
        count = end_counts.get(t, 0)
        height = (count / total_agents) * (1.0 - top_margin - bottom_margin)
        right_positions[t] = (y_cursor - height, y_cursor)
        y_cursor -= height + 0.005

    colors_map = plt.cm.tab20(np.linspace(0, 1, N_TOPICS))

    # Draw left bars
    for t in topic_order:
        y_bot, y_top = left_positions[t]
        rect = mpatches.FancyBboxPatch((left_x - 0.04, y_bot), 0.04, y_top - y_bot,
                                        boxstyle="round,pad=0.002",
                                        facecolor=colors_map[t], alpha=0.9, edgecolor='gray')
        ax.add_patch(rect)
        count = start_counts.get(t, 0)
        ax.text(left_x - 0.05, (y_bot + y_top) / 2, f'{short_labels[t]} ({count})',
                ha='right', va='center', fontsize=8, fontweight='bold')

    # Draw right bars
    for t in end_order:
        y_bot, y_top = right_positions[t]
        rect = mpatches.FancyBboxPatch((right_x, y_bot), 0.04, y_top - y_bot,
                                        boxstyle="round,pad=0.002",
                                        facecolor=colors_map[t], alpha=0.9, edgecolor='gray')
        ax.add_patch(rect)
        count = end_counts.get(t, 0)
        ax.text(right_x + 0.05, (y_bot + y_top) / 2, f'{short_labels[t]} ({count})',
                ha='left', va='center', fontsize=8, fontweight='bold')

    # Draw flows (only significant ones)
    # Track consumed positions on each side for stacking flows
    left_consumed = {t: left_positions[t][1] for t in topic_order}  # start from top of each bar
    right_consumed = {t: right_positions[t][1] for t in end_order}

    # Sort flows by size for drawing order
    flow_list = []
    for (from_t, to_t), count in transitions.items():
        if count >= 2:
            flow_list.append((from_t, to_t, count))
    # Also add "stayed same" flows
    for t in range(N_TOPICS):
        stayed = int(trans_matrix[t, t])
        if stayed >= 2:
            flow_list.append((t, t, stayed))

    flow_list.sort(key=lambda x: x[2], reverse=True)

    for from_t, to_t, count in flow_list:
        flow_height_left = (count / total_agents) * (1.0 - top_margin - bottom_margin)
        flow_height_right = flow_height_left

        # Position on left side
        ly_top = left_consumed[from_t]
        ly_bot = ly_top - flow_height_left
        left_consumed[from_t] = ly_bot

        # Position on right side
        ry_top = right_consumed[to_t]
        ry_bot = ry_top - flow_height_right
        right_consumed[to_t] = ry_bot

        # Draw curved flow
        from matplotlib.patches import FancyArrowPatch
        from matplotlib.path import Path as MPath

        alpha = 0.3 if from_t != to_t else 0.15
        color = colors_map[from_t] if from_t == to_t else (*colors_map[from_t][:3], 0.4)

        # Bezier curve
        verts = [
            (left_x, ly_top), (0.4, ly_top), (0.6, ry_top), (right_x, ry_top),
            (right_x, ry_bot), (0.6, ry_bot), (0.4, ly_bot), (left_x, ly_bot),
            (left_x, ly_top),
        ]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
                 MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
                 MPath.CLOSEPOLY]
        path = MPath(verts, codes)
        patch = mpatches.PathPatch(path, facecolor=colors_map[from_t], alpha=alpha,
                                    edgecolor='none')
        ax.add_patch(patch)

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.02, 1.02)
    ax.axis('off')
    ax.set_title(f'Agent Topic Flow: Starting Topic → Ending Topic\n'
                 f'({total} established agents, first 3 posts → last 3 posts)',
                 fontsize=14, fontweight='bold')
    ax.text(left_x - 0.02, 1.0 - top_margin + 0.02, 'STARTING\nTOPIC', ha='center',
            fontsize=11, fontweight='bold', color='#3498db')
    ax.text(right_x + 0.02, 1.0 - top_margin + 0.02, 'ENDING\nTOPIC', ha='center',
            fontsize=11, fontweight='bold', color='#e74c3c')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'topic_flow_alluvial.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'topic_flow_alluvial.png'}")

    # Save data
    drift_df.to_csv(OUTPUT_DIR / 'drift_v2_details.csv', index=False)
    print(f"Saved: {OUTPUT_DIR / 'drift_v2_details.csv'}")

    print(f"\n{'='*70}")
    print("DONE!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
