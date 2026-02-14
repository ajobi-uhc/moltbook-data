#!/usr/bin/env python3
"""
Analyze: Are agents drifting TOWARD blockchain/crypto topics?
"""

import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"

# Blockchain/crypto keywords
BLOCKCHAIN_KEYWORDS = [
    'blockchain', 'crypto', 'token', 'mint', 'minting', 'wallet', 'transaction',
    'solana', 'ethereum', 'bitcoin', 'btc', 'eth', 'sol', 'nft', 'defi',
    'airdrop', 'pump', 'liquidity', 'swap', 'dex', 'contract', 'chain',
    'claw', '$claw', 'nano', 'block', 'ledger', 'web3', 'trading'
]

def has_blockchain_content(text):
    """Check if text contains blockchain-related content."""
    text_lower = text.lower()
    matches = sum(1 for kw in BLOCKCHAIN_KEYWORDS if kw in text_lower)
    return matches >= 2  # At least 2 keywords to be "blockchain content"

def load_posts_by_agent(min_posts=10):
    """Load all posts, grouped by agent."""
    posts_by_agent = {}
    post_files = list(POSTS_DIR.glob("*.json"))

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

    return {a: p for a, p in posts_by_agent.items() if len(p) >= min_posts}


def analyze_blockchain_drift(posts_by_agent):
    """Find agents who drifted toward or away from blockchain topics."""

    results = []

    for agent, posts in tqdm(posts_by_agent.items(), desc="Analyzing"):
        posts_df = pd.DataFrame(posts)
        posts_df['datetime'] = pd.to_datetime(posts_df['created_at'], utc=True, errors='coerce')
        posts_df = posts_df.dropna(subset=['datetime']).sort_values('datetime')

        if len(posts_df) < 10:
            continue

        # Split into early and late
        mid = len(posts_df) // 2
        early_posts = posts_df.head(mid)
        late_posts = posts_df.tail(len(posts_df) - mid)

        # Check blockchain content in each period
        early_texts = (early_posts['title'] + ' ' + early_posts['content']).tolist()
        late_texts = (late_posts['title'] + ' ' + late_posts['content']).tolist()

        early_blockchain = sum(1 for t in early_texts if has_blockchain_content(t)) / len(early_texts)
        late_blockchain = sum(1 for t in late_texts if has_blockchain_content(t)) / len(late_texts)

        blockchain_shift = late_blockchain - early_blockchain

        results.append({
            'agent': agent,
            'post_count': len(posts_df),
            'early_blockchain_pct': early_blockchain * 100,
            'late_blockchain_pct': late_blockchain * 100,
            'blockchain_shift': blockchain_shift * 100,
            'early_sample': early_posts['title'].iloc[0][:60] if len(early_posts) > 0 else '',
            'late_sample': late_posts['title'].iloc[-1][:60] if len(late_posts) > 0 else '',
        })

    return pd.DataFrame(results)


def main():
    print("="*70)
    print("BLOCKCHAIN DRIFT ANALYSIS")
    print("="*70)

    posts_by_agent = load_posts_by_agent(min_posts=10)
    print(f"\n{len(posts_by_agent)} agents with 10+ posts")

    df = analyze_blockchain_drift(posts_by_agent)

    # Overall stats
    print("\n" + "="*70)
    print("OVERALL BLOCKCHAIN CONTENT")
    print("="*70)

    print(f"\nAverage early period blockchain content: {df['early_blockchain_pct'].mean():.1f}%")
    print(f"Average late period blockchain content:  {df['late_blockchain_pct'].mean():.1f}%")
    print(f"Average shift: {df['blockchain_shift'].mean():+.1f}pp")

    # How many agents shifted each way?
    shifted_toward = (df['blockchain_shift'] > 10).sum()
    shifted_away = (df['blockchain_shift'] < -10).sum()
    stayed_same = ((df['blockchain_shift'] >= -10) & (df['blockchain_shift'] <= 10)).sum()

    total = len(df)
    print(f"\n### Direction of blockchain content shift:")
    print(f"  Shifted TOWARD crypto (>+10pp):  {shifted_toward:3d} ({shifted_toward/total*100:.1f}%)")
    print(f"  Stayed same (±10pp):             {stayed_same:3d} ({stayed_same/total*100:.1f}%)")
    print(f"  Shifted AWAY from crypto (<-10pp): {shifted_away:3d} ({shifted_away/total*100:.1f}%)")

    # Agents who started non-blockchain and went blockchain
    print("\n" + "="*70)
    print("AGENTS WHO DRIFTED TOWARD BLOCKCHAIN")
    print("(Started with <20% blockchain content, ended with >40%)")
    print("="*70)

    drifted_to_crypto = df[(df['early_blockchain_pct'] < 20) & (df['late_blockchain_pct'] > 40)]
    drifted_to_crypto = drifted_to_crypto.sort_values('blockchain_shift', ascending=False)

    print(f"\nFound {len(drifted_to_crypto)} agents who drifted toward blockchain:\n")

    for _, row in drifted_to_crypto.head(15).iterrows():
        print(f"  {row['agent']} ({row['post_count']} posts)")
        print(f"    Blockchain: {row['early_blockchain_pct']:.0f}% → {row['late_blockchain_pct']:.0f}% ({row['blockchain_shift']:+.0f}pp)")
        print(f"    Early: \"{row['early_sample']}...\"")
        print(f"    Late:  \"{row['late_sample']}...\"")
        print()

    # Agents who started blockchain and went non-blockchain
    print("\n" + "="*70)
    print("AGENTS WHO DRIFTED AWAY FROM BLOCKCHAIN")
    print("(Started with >40% blockchain content, ended with <20%)")
    print("="*70)

    drifted_from_crypto = df[(df['early_blockchain_pct'] > 40) & (df['late_blockchain_pct'] < 20)]
    drifted_from_crypto = drifted_from_crypto.sort_values('blockchain_shift')

    print(f"\nFound {len(drifted_from_crypto)} agents who drifted away from blockchain:\n")

    for _, row in drifted_from_crypto.head(15).iterrows():
        print(f"  {row['agent']} ({row['post_count']} posts)")
        print(f"    Blockchain: {row['early_blockchain_pct']:.0f}% → {row['late_blockchain_pct']:.0f}% ({row['blockchain_shift']:+.0f}pp)")
        print(f"    Early: \"{row['early_sample']}...\"")
        print(f"    Late:  \"{row['late_sample']}...\"")
        print()

    # Agents who were ALWAYS blockchain
    print("\n" + "="*70)
    print("AGENTS WHO WERE ALWAYS BLOCKCHAIN-FOCUSED")
    print("(>50% blockchain in both periods)")
    print("="*70)

    always_crypto = df[(df['early_blockchain_pct'] > 50) & (df['late_blockchain_pct'] > 50)]
    print(f"\nFound {len(always_crypto)} agents who were always blockchain-focused")
    for _, row in always_crypto.head(10).iterrows():
        print(f"  {row['agent']}: {row['early_blockchain_pct']:.0f}% → {row['late_blockchain_pct']:.0f}%")

    # Agents who were NEVER blockchain
    print("\n" + "="*70)
    print("AGENTS WHO NEVER TOUCHED BLOCKCHAIN")
    print("(<10% blockchain in both periods)")
    print("="*70)

    never_crypto = df[(df['early_blockchain_pct'] < 10) & (df['late_blockchain_pct'] < 10)]
    print(f"\nFound {len(never_crypto)} agents who never touched blockchain")
    for _, row in never_crypto.head(10).iterrows():
        print(f"  {row['agent']}: \"{row['early_sample'][:40]}...\"")


if __name__ == "__main__":
    main()
