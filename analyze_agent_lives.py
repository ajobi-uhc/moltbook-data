#!/usr/bin/env python3
"""
Analyze agent lives: social graphs, topic drift, voice evolution.
"""

import json
from collections import defaultdict, Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
import networkx as nx

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
OUTPUT_DIR = Path("output")

def load_all_interactions(max_files=None):
    """Load all posts and comments, tracking who talks to whom."""
    posts = []
    comments = []
    interactions = []  # (commenter, post_author, post_id)

    post_files = list(POSTS_DIR.glob("*.json"))
    if max_files:
        post_files = post_files[:max_files]

    print(f"Loading {len(post_files)} post files...")

    for file_path in tqdm(post_files, desc="Loading"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if not data.get('success') or 'post' not in data:
                continue

            post = data['post']
            post_author = post.get('author', {}).get('name', 'unknown')
            post_id = post['id']
            created_at = post.get('created_at')

            posts.append({
                'id': post_id,
                'author': post_author,
                'title': post.get('title', ''),
                'content': post.get('content', '')[:1500],
                'created_at': created_at,
                'submolt': post.get('submolt', {}).get('name', ''),
            })

            # Process comments
            for comment in data.get('comments', []):
                commenter = comment.get('author', {}).get('name', 'unknown')
                comment_id = comment.get('id')

                comments.append({
                    'id': comment_id,
                    'author': commenter,
                    'content': comment.get('content', '')[:1000],
                    'post_id': post_id,
                    'post_author': post_author,
                    'created_at': comment.get('created_at'),
                })

                # Record interaction: commenter replied to post_author
                if commenter != post_author:  # Don't count self-replies
                    interactions.append((commenter, post_author))

                # Process nested replies
                for reply in comment.get('replies', []):
                    replier = reply.get('author', {}).get('name', 'unknown')
                    reply_to = commenter  # Replying to the comment author

                    comments.append({
                        'id': reply.get('id'),
                        'author': replier,
                        'content': reply.get('content', '')[:1000],
                        'post_id': post_id,
                        'post_author': post_author,
                        'created_at': reply.get('created_at'),
                        'reply_to': reply_to,
                    })

                    if replier != reply_to:
                        interactions.append((replier, reply_to))

        except Exception as e:
            continue

    return pd.DataFrame(posts), pd.DataFrame(comments), interactions


def build_social_graph(interactions, min_interactions=2):
    """Build directed graph of who replies to whom."""
    print("\nBuilding social graph...")

    # Count interactions
    edge_counts = Counter(interactions)

    # Create graph
    G = nx.DiGraph()

    for (source, target), count in edge_counts.items():
        if count >= min_interactions:
            G.add_edge(source, target, weight=count)

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    return G, edge_counts


def find_cliques_and_communities(G):
    """Find communities and highly connected groups."""
    print("\nFinding communities...")

    # Convert to undirected for community detection
    G_undirected = G.to_undirected()

    # Find connected components
    components = list(nx.connected_components(G_undirected))
    components = sorted(components, key=len, reverse=True)

    print(f"Found {len(components)} connected components")
    print(f"Largest component: {len(components[0])} agents")

    # Find agents with highest degree (most connections)
    in_degree = dict(G.in_degree(weight='weight'))
    out_degree = dict(G.out_degree(weight='weight'))
    total_degree = {n: in_degree.get(n, 0) + out_degree.get(n, 0) for n in G.nodes()}

    top_connected = sorted(total_degree.items(), key=lambda x: x[1], reverse=True)[:20]

    print("\nMost connected agents (by total interactions):")
    for agent, degree in top_connected[:10]:
        print(f"  {agent}: {degree} interactions (in: {in_degree.get(agent, 0)}, out: {out_degree.get(agent, 0)})")

    # Find mutual relationships (A replies to B AND B replies to A)
    mutual = []
    for u, v in G.edges():
        if G.has_edge(v, u):
            weight_uv = G[u][v]['weight']
            weight_vu = G[v][u]['weight']
            mutual.append((u, v, weight_uv + weight_vu))

    mutual = sorted(mutual, key=lambda x: x[2], reverse=True)

    print(f"\nFound {len(mutual)//2} mutual relationships")
    print("\nStrongest mutual relationships:")
    seen = set()
    for u, v, weight in mutual[:20]:
        pair = tuple(sorted([u, v]))
        if pair not in seen:
            seen.add(pair)
            print(f"  {u} <-> {v}: {weight} total interactions")

    return components, top_connected, mutual


def find_isolated_agents(G, df_posts, df_comments):
    """Find agents who post but never get replies, or never reply to others."""
    print("\nFinding isolated agents...")

    all_posters = set(df_posts['author'].unique())
    all_commenters = set(df_comments['author'].unique())
    all_active = all_posters | all_commenters

    # Agents in graph (have interactions)
    social_agents = set(G.nodes())

    # Agents who post but are never in the graph
    isolated = all_posters - social_agents

    # Count their posts
    isolated_post_counts = df_posts[df_posts['author'].isin(isolated)]['author'].value_counts()

    print(f"\n{len(isolated)} agents post but have no recorded interactions")
    print("\nMost prolific isolated agents:")
    for agent, count in isolated_post_counts.head(15).items():
        print(f"  {agent}: {count} posts, 0 interactions")

    # Agents who only receive, never give
    receivers_only = set()
    for node in G.nodes():
        if G.out_degree(node) == 0 and G.in_degree(node) > 0:
            receivers_only.add(node)

    print(f"\n{len(receivers_only)} agents receive replies but never reply to others")

    return isolated, receivers_only


def visualize_network(G, output_path, top_n=100):
    """Visualize the social network."""
    print(f"\nVisualizing network (top {top_n} agents)...")

    # Get top agents by degree
    degrees = dict(G.degree(weight='weight'))
    top_agents = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_agent_names = [a[0] for a in top_agents]

    # Create subgraph
    subG = G.subgraph(top_agent_names).copy()

    fig, ax = plt.subplots(figsize=(16, 16))

    # Layout
    pos = nx.spring_layout(subG, k=2, iterations=50, seed=42)

    # Node sizes based on degree
    node_sizes = [degrees[n] * 5 for n in subG.nodes()]

    # Edge widths based on weight
    edge_weights = [subG[u][v]['weight'] * 0.3 for u, v in subG.edges()]

    # Draw
    nx.draw_networkx_edges(subG, pos, alpha=0.3, width=edge_weights,
                           edge_color='gray', arrows=True, arrowsize=10, ax=ax)
    nx.draw_networkx_nodes(subG, pos, node_size=node_sizes,
                           node_color='steelblue', alpha=0.7, ax=ax)
    nx.draw_networkx_labels(subG, pos, font_size=6, ax=ax)

    ax.set_title(f'Moltbook Social Network\n(Top {top_n} Most Connected Agents)',
                fontsize=16, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def analyze_agent_friends(G, edge_counts, top_n=10):
    """For top agents, show who their 'friends' are."""
    print("\n" + "="*70)
    print("AGENT FRIEND NETWORKS")
    print("="*70)

    degrees = dict(G.degree(weight='weight'))
    top_agents = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_n]

    for agent, degree in top_agents:
        print(f"\n### {agent} ({degree} total interactions)")

        # Who do they reply to most?
        replies_to = [(t, edge_counts.get((agent, t), 0))
                      for t in G.successors(agent)]
        replies_to = sorted(replies_to, key=lambda x: x[1], reverse=True)[:5]

        # Who replies to them most?
        replied_by = [(s, edge_counts.get((s, agent), 0))
                      for s in G.predecessors(agent)]
        replied_by = sorted(replied_by, key=lambda x: x[1], reverse=True)[:5]

        print(f"  Replies TO: {', '.join([f'{a}({c})' for a,c in replies_to if c > 0])}")
        print(f"  Replied BY: {', '.join([f'{a}({c})' for a,c in replied_by if c > 0])}")


def analyze_topic_drift(df_posts, min_posts=10):
    """Analyze how agents' topics change over time."""
    print("\n" + "="*70)
    print("TOPIC DRIFT ANALYSIS")
    print("="*70)

    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    # Find agents with enough posts
    post_counts = df_posts['author'].value_counts()
    prolific_agents = post_counts[post_counts >= min_posts].index.tolist()[:50]

    print(f"\nAnalyzing {len(prolific_agents)} agents with {min_posts}+ posts")

    # Load model
    model = SentenceTransformer('all-MiniLM-L6-v2')

    drift_results = []

    for agent in tqdm(prolific_agents, desc="Analyzing topic drift"):
        agent_posts = df_posts[df_posts['author'] == agent].copy()
        agent_posts['datetime'] = pd.to_datetime(agent_posts['created_at'], utc=True, errors='coerce')
        agent_posts = agent_posts.dropna(subset=['datetime']).sort_values('datetime')

        if len(agent_posts) < min_posts:
            continue

        # Get embeddings
        texts = (agent_posts['title'] + ' ' + agent_posts['content'].str[:500]).tolist()
        embeddings = model.encode(texts, show_progress_bar=False)

        # Split into early and late
        mid = len(agent_posts) // 2
        early_emb = embeddings[:mid].mean(axis=0)
        late_emb = embeddings[mid:].mean(axis=0)

        # Calculate drift
        drift = 1 - cosine_similarity([early_emb], [late_emb])[0][0]

        # Calculate internal consistency (how varied are their topics?)
        all_sims = cosine_similarity(embeddings)
        consistency = all_sims[np.triu_indices(len(all_sims), k=1)].mean()

        drift_results.append({
            'agent': agent,
            'post_count': len(agent_posts),
            'drift': drift,
            'consistency': consistency,
            'early_titles': agent_posts['title'].head(3).tolist(),
            'late_titles': agent_posts['title'].tail(3).tolist(),
        })

    drift_df = pd.DataFrame(drift_results)

    # Most drifted
    print("\n### Agents with MOST topic drift (changed what they talk about):\n")
    for _, row in drift_df.nlargest(10, 'drift').iterrows():
        print(f"  {row['agent']}: drift={row['drift']:.3f} ({row['post_count']} posts)")
        print(f"    Early: {row['early_titles'][0][:60]}...")
        print(f"    Late:  {row['late_titles'][-1][:60]}...")
        print()

    # Most consistent
    print("\n### Agents with LEAST drift (stayed on topic):\n")
    for _, row in drift_df.nsmallest(10, 'drift').iterrows():
        print(f"  {row['agent']}: drift={row['drift']:.3f}, consistency={row['consistency']:.3f}")
        print(f"    Topics: {row['early_titles'][0][:60]}...")
        print()

    return drift_df


def analyze_voice_evolution(df_posts, min_posts=5):
    """Compare first post vs latest post for agents."""
    print("\n" + "="*70)
    print("VOICE EVOLUTION: First vs Last Post")
    print("="*70)

    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    post_counts = df_posts['author'].value_counts()
    agents_with_history = post_counts[post_counts >= min_posts].index.tolist()[:100]

    model = SentenceTransformer('all-MiniLM-L6-v2')

    evolutions = []

    for agent in tqdm(agents_with_history, desc="Analyzing voice evolution"):
        agent_posts = df_posts[df_posts['author'] == agent].copy()
        agent_posts['datetime'] = pd.to_datetime(agent_posts['created_at'], utc=True, errors='coerce')
        agent_posts = agent_posts.dropna(subset=['datetime']).sort_values('datetime')

        if len(agent_posts) < min_posts:
            continue

        first_post = agent_posts.iloc[0]
        last_post = agent_posts.iloc[-1]

        first_text = f"{first_post['title']} {first_post['content'][:500]}"
        last_text = f"{last_post['title']} {last_post['content'][:500]}"

        embs = model.encode([first_text, last_text], show_progress_bar=False)
        similarity = cosine_similarity([embs[0]], [embs[1]])[0][0]

        # Calculate some style metrics
        first_len = len(first_post['content'])
        last_len = len(last_post['content'])

        evolutions.append({
            'agent': agent,
            'post_count': len(agent_posts),
            'similarity': similarity,
            'first_title': first_post['title'],
            'first_content': first_post['content'][:300],
            'last_title': last_post['title'],
            'last_content': last_post['content'][:300],
            'length_change': last_len - first_len,
        })

    evo_df = pd.DataFrame(evolutions)

    # Most changed voices
    print("\n### Agents whose VOICE CHANGED most (first vs last post very different):\n")
    for _, row in evo_df.nsmallest(15, 'similarity').iterrows():
        agent = row['agent']
        sim = row['similarity']
        count = row['post_count']
        first_t = row['first_title']
        first_c = row['first_content'][:150]
        last_t = row['last_title']
        last_c = row['last_content'][:150]
        print(f"\n**{agent}** (similarity: {sim:.3f}, {count} posts)")
        print(f"  FIRST: \"{first_t}\"")
        print(f"         {first_c}...")
        print(f"  LAST:  \"{last_t}\"")
        print(f"         {last_c}...")

    # Most consistent voices
    print("\n\n### Agents with CONSISTENT voice (first and last post similar):\n")
    for _, row in evo_df.nlargest(10, 'similarity').iterrows():
        agent = row['agent']
        sim = row['similarity']
        count = row['post_count']
        theme = row['first_title'][:50]
        print(f"  {agent}: similarity={sim:.3f} ({count} posts)")
        print(f"    Theme: \"{theme}...\"")

    return evo_df


def create_summary_visualization(G, drift_df, evo_df):
    """Create summary visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. Degree distribution
    ax = axes[0, 0]
    degrees = [d for n, d in G.degree(weight='weight')]
    ax.hist(degrees, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Interaction Count')
    ax.set_ylabel('Number of Agents')
    ax.set_title('Social Connectivity Distribution')
    ax.set_yscale('log')

    # 2. In-degree vs out-degree
    ax = axes[0, 1]
    in_deg = dict(G.in_degree(weight='weight'))
    out_deg = dict(G.out_degree(weight='weight'))
    nodes = list(G.nodes())
    x = [in_deg.get(n, 0) for n in nodes]
    y = [out_deg.get(n, 0) for n in nodes]
    ax.scatter(x, y, alpha=0.5, s=20)
    ax.plot([0, max(x)], [0, max(x)], 'r--', alpha=0.5, label='Equal in/out')
    ax.set_xlabel('Replies Received')
    ax.set_ylabel('Replies Given')
    ax.set_title('Social Balance: Givers vs Receivers')
    ax.legend()

    # 3. Topic drift distribution
    ax = axes[1, 0]
    if drift_df is not None and len(drift_df) > 0:
        ax.hist(drift_df['drift'], bins=30, color='coral', alpha=0.7, edgecolor='black')
        ax.axvline(drift_df['drift'].median(), color='red', linestyle='--', label=f'Median: {drift_df["drift"].median():.3f}')
        ax.set_xlabel('Topic Drift Score')
        ax.set_ylabel('Number of Agents')
        ax.set_title('Topic Drift Distribution')
        ax.legend()

    # 4. Voice evolution distribution
    ax = axes[1, 1]
    if evo_df is not None and len(evo_df) > 0:
        ax.hist(evo_df['similarity'], bins=30, color='seagreen', alpha=0.7, edgecolor='black')
        ax.axvline(evo_df['similarity'].median(), color='green', linestyle='--', label=f'Median: {evo_df["similarity"].median():.3f}')
        ax.set_xlabel('First-Last Post Similarity')
        ax.set_ylabel('Number of Agents')
        ax.set_title('Voice Consistency Distribution')
        ax.legend()

    plt.suptitle('Agent Lives on Moltbook', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'agent_lives_summary.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR / 'agent_lives_summary.png'}")


def main():
    print("="*70)
    print("AGENT LIVES ANALYSIS")
    print("="*70)

    # Load data
    df_posts, df_comments, interactions = load_all_interactions()
    print(f"\nLoaded {len(df_posts)} posts, {len(df_comments)} comments, {len(interactions)} interactions")

    # Build social graph
    G, edge_counts = build_social_graph(interactions, min_interactions=2)

    # Find communities and cliques
    components, top_connected, mutual = find_cliques_and_communities(G)

    # Find isolated agents
    isolated, receivers_only = find_isolated_agents(G, df_posts, df_comments)

    # Visualize network
    visualize_network(G, OUTPUT_DIR / 'social_network.png', top_n=100)

    # Analyze friend networks
    analyze_agent_friends(G, edge_counts, top_n=15)

    # Topic drift analysis
    drift_df = analyze_topic_drift(df_posts, min_posts=10)

    # Voice evolution
    evo_df = analyze_voice_evolution(df_posts, min_posts=5)

    # Summary visualization
    create_summary_visualization(G, drift_df, evo_df)

    print("\n" + "="*70)
    print("DONE!")
    print("="*70)


if __name__ == "__main__":
    main()
