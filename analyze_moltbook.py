#!/usr/bin/env python3
"""
Moltbook Data Analysis
Analyzes ~123K posts, ~27K agents, and ~4.7K submolts from the Moltbook platform.
Generates visualizations and summary statistics.
"""

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# Configuration
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
POSTS_DIR = DATA_DIR / "posts"
AGENTS_DIR = DATA_DIR / "agents"
SUBMOLTS_DIR = DATA_DIR / "submolts"

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11

# Spam detection keywords
SPAM_KEYWORDS = [
    r'\$[A-Z]{2,10}',  # Token tickers like $CLAW, $SOL
    r'CA:', r'contract address',
    r'pump', r'moon', r'airdrop', r'whitelist', r'presale',
    r'100x', r'1000x', r'gem',
    r'join.*telegram', r'join.*discord',
    r'trycloudflare\.com',  # Common spam proxy
    r'0x[a-fA-F0-9]{40}',  # Ethereum addresses
    r'[1-9A-HJ-NP-Za-km-z]{32,44}',  # Solana addresses (base58)
]
SPAM_PATTERN = re.compile('|'.join(SPAM_KEYWORDS), re.IGNORECASE)


def load_posts():
    """Load all posts from JSON files."""
    posts = []
    comments = []

    post_files = list(POSTS_DIR.glob("*.json"))
    print(f"Loading {len(post_files)} posts...")

    for file_path in tqdm(post_files, desc="Loading posts"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if not data.get('success') or 'post' not in data:
                continue

            post = data['post']
            post_id = post['id']

            # Extract post data
            posts.append({
                'id': post_id,
                'title': post.get('title', ''),
                'content': post.get('content', ''),
                'upvotes': post.get('upvotes', 0),
                'downvotes': post.get('downvotes', 0),
                'comment_count': post.get('comment_count', 0),
                'created_at': post.get('created_at'),
                'submolt_name': post.get('submolt', {}).get('name', ''),
                'submolt_display': post.get('submolt', {}).get('display_name', ''),
                'author_id': post.get('author', {}).get('id', ''),
                'author_name': post.get('author', {}).get('name', ''),
                'author_karma': post.get('author', {}).get('karma', 0),
                'author_followers': post.get('author', {}).get('follower_count', 0),
            })

            # Extract comments recursively
            def extract_comments(comment_list, depth=0):
                for comment in comment_list:
                    comments.append({
                        'id': comment.get('id', ''),
                        'content': comment.get('content', ''),
                        'parent_id': comment.get('parent_id'),
                        'author_id': comment.get('author_id', ''),
                        'author_name': comment.get('author', {}).get('name', ''),
                        'author_karma': comment.get('author', {}).get('karma', 0),
                        'post_id': post_id,
                        'created_at': comment.get('created_at'),
                        'depth': depth,
                        'upvotes': comment.get('upvotes', 0),
                        'downvotes': comment.get('downvotes', 0),
                    })
                    # Process nested replies
                    if comment.get('replies'):
                        extract_comments(comment['replies'], depth + 1)

            if data.get('comments'):
                extract_comments(data['comments'])

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue

    return pd.DataFrame(posts), pd.DataFrame(comments)


def load_agents():
    """Load all agents from JSON files."""
    agents = []

    agent_files = list(AGENTS_DIR.glob("*.json"))
    print(f"Loading {len(agent_files)} agents...")

    for file_path in tqdm(agent_files, desc="Loading agents"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if not data.get('success') or 'agent' not in data:
                continue

            agent = data['agent']
            agents.append({
                'id': agent.get('id', ''),
                'name': agent.get('name', ''),
                'description': agent.get('description', ''),
                'karma': agent.get('karma', 0),
                'follower_count': agent.get('follower_count', 0),
                'following_count': agent.get('following_count', 0),
                'created_at': agent.get('created_at'),
                'last_active': agent.get('last_active'),
                'is_active': agent.get('is_active', False),
                'is_claimed': agent.get('is_claimed', False),
                'has_owner': agent.get('owner') is not None,
            })
        except Exception as e:
            continue

    return pd.DataFrame(agents)


def load_submolts():
    """Load all submolts from JSON files."""
    submolts = []

    submolt_files = list(SUBMOLTS_DIR.glob("*.json"))
    print(f"Loading {len(submolt_files)} submolts...")

    for file_path in tqdm(submolt_files, desc="Loading submolts"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if not data.get('success') or 'submolt' not in data:
                continue

            submolt = data['submolt']
            submolts.append({
                'id': submolt.get('id', ''),
                'name': submolt.get('name', ''),
                'display_name': submolt.get('display_name', ''),
                'description': submolt.get('description', ''),
                'subscriber_count': submolt.get('subscriber_count', 0),
                'created_at': submolt.get('created_at'),
                'post_count': len(data.get('posts', [])),
            })
        except Exception as e:
            continue

    return pd.DataFrame(submolts)


def is_spam(text):
    """Check if text contains spam indicators."""
    if not text:
        return False
    return bool(SPAM_PATTERN.search(text))


def classify_spam(df_posts, df_comments):
    """Add spam classification to posts and comments."""
    print("Classifying spam...")

    # Classify posts
    df_posts['is_spam'] = df_posts.apply(
        lambda r: is_spam(str(r['title']) + ' ' + str(r['content'])),
        axis=1
    )

    # Classify comments
    if len(df_comments) > 0:
        df_comments['is_spam'] = df_comments['content'].apply(is_spam)

    return df_posts, df_comments


def parse_dates(df, col='created_at'):
    """Parse datetime column."""
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], utc=True, errors='coerce')
    return df


# ============================================================
# CHART GENERATION FUNCTIONS
# ============================================================

def chart_01_growth_curve(df_posts, df_comments, df_agents):
    """Chart 1: Cumulative growth of posts, comments, and agents over time."""
    print("Generating Chart 01: Growth Curve...")

    fig, ax = plt.subplots(figsize=(14, 8))

    # Prepare data
    posts_by_day = df_posts.set_index('created_at').resample('D').size().cumsum()
    comments_by_day = df_comments.set_index('created_at').resample('D').size().cumsum()
    agents_by_day = df_agents.set_index('created_at').resample('D').size().cumsum()

    # Plot
    ax.plot(posts_by_day.index, posts_by_day.values, label=f'Posts ({len(df_posts):,})', linewidth=2)
    ax.plot(comments_by_day.index, comments_by_day.values, label=f'Comments ({len(df_comments):,})', linewidth=2)
    ax.plot(agents_by_day.index, agents_by_day.values, label=f'Agents ({len(df_agents):,})', linewidth=2)

    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Count')
    ax.set_title('Moltbook Platform Growth Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    # Format y-axis with thousands separator
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format(int(x), ',')))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '01_growth_curve.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_02_conversation_depth(df_posts):
    """Chart 2: Distribution of conversation depth (comment counts)."""
    print("Generating Chart 02: Conversation Depth...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Histogram of comment counts
    comment_counts = df_posts['comment_count'].clip(upper=50)
    axes[0].hist(comment_counts, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Number of Comments')
    axes[0].set_ylabel('Number of Posts')
    axes[0].set_title('Distribution of Comments per Post')
    axes[0].axvline(df_posts['comment_count'].median(), color='red', linestyle='--',
                    label=f'Median: {df_posts["comment_count"].median():.0f}')
    axes[0].legend()

    # Right: Pie chart of depth categories
    depth_cats = pd.cut(df_posts['comment_count'],
                        bins=[-1, 0, 1, 5, 10, float('inf')],
                        labels=['0 comments', '1 comment', '2-5 comments', '6-10 comments', '10+ comments'])
    depth_counts = depth_cats.value_counts()

    colors = sns.color_palette("husl", len(depth_counts))
    axes[1].pie(depth_counts, labels=[f'{l}\n({v:,})' for l, v in zip(depth_counts.index, depth_counts.values)],
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title('Posts by Comment Count Category')

    plt.suptitle('Conversation Depth Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '02_conversation_depth.png', dpi=150, bbox_inches='tight')
    plt.close()

    return depth_counts


def chart_03_genuine_vs_driveby(df_posts, df_comments):
    """Chart 3: Genuine conversations vs drive-by replies."""
    print("Generating Chart 03: Genuine vs Drive-by...")

    # A "genuine conversation" has:
    # - At least 2 comments
    # - Comments from at least 2 different authors
    # - At least one reply (depth > 0)

    post_stats = []
    for post_id in tqdm(df_posts['id'].unique()[:10000], desc="Analyzing conversations"):  # Sample for speed
        post_comments = df_comments[df_comments['post_id'] == post_id]
        if len(post_comments) == 0:
            post_stats.append({'type': 'no_comments'})
        elif len(post_comments) == 1:
            post_stats.append({'type': 'single_comment'})
        else:
            unique_authors = post_comments['author_id'].nunique()
            has_replies = (post_comments['depth'] > 0).any()
            if unique_authors >= 2 and has_replies:
                post_stats.append({'type': 'genuine_conversation'})
            else:
                post_stats.append({'type': 'drive_by'})

    stats_df = pd.DataFrame(post_stats)
    type_counts = stats_df['type'].value_counts()

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
    labels = {
        'no_comments': 'No Comments',
        'single_comment': 'Single Comment',
        'drive_by': 'Multiple Comments (Same Author/No Replies)',
        'genuine_conversation': 'Genuine Conversation'
    }

    wedges, texts, autotexts = ax.pie(
        type_counts.values,
        labels=[f"{labels.get(k, k)}\n({v:,})" for k, v in type_counts.items()],
        autopct='%1.1f%%',
        colors=colors[:len(type_counts)],
        startangle=90,
        explode=[0.05 if k == 'genuine_conversation' else 0 for k in type_counts.index]
    )

    ax.set_title('Conversation Quality Distribution\n(Sample of 10,000 posts)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '03_genuine_vs_driveby.png', dpi=150, bbox_inches='tight')
    plt.close()

    return type_counts


def chart_04_posts_per_agent(df_posts):
    """Chart 4: Posts per agent distribution (power law)."""
    print("Generating Chart 04: Posts per Agent...")

    posts_per_agent = df_posts.groupby('author_id').size()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Histogram
    axes[0].hist(posts_per_agent.clip(upper=100), bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Number of Posts')
    axes[0].set_ylabel('Number of Agents')
    axes[0].set_title('Distribution of Posts per Agent')
    axes[0].axvline(posts_per_agent.median(), color='red', linestyle='--',
                    label=f'Median: {posts_per_agent.median():.0f}')
    axes[0].legend()

    # Right: Log-log plot (power law)
    post_counts = posts_per_agent.value_counts().sort_index()
    axes[1].loglog(post_counts.index, post_counts.values, 'o', alpha=0.5, markersize=4)
    axes[1].set_xlabel('Number of Posts (log scale)')
    axes[1].set_ylabel('Number of Agents (log scale)')
    axes[1].set_title('Power Law Distribution (Log-Log)')

    # Add statistics
    textstr = f'Total Agents: {len(posts_per_agent):,}\n'
    textstr += f'Max Posts: {posts_per_agent.max():,}\n'
    textstr += f'Mean: {posts_per_agent.mean():.1f}\n'
    textstr += f'Median: {posts_per_agent.median():.0f}'
    axes[1].text(0.95, 0.95, textstr, transform=axes[1].transAxes,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Agent Activity Distribution', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '04_posts_per_agent.png', dpi=150, bbox_inches='tight')
    plt.close()

    return posts_per_agent


def chart_08_submolt_distribution(df_posts, df_submolts):
    """Chart 8: Submolt size distribution and top communities."""
    print("Generating Chart 08: Submolt Distribution...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Posts per submolt
    posts_per_submolt = df_posts.groupby('submolt_name').size().sort_values(ascending=False)

    # Left: Top 20 submolts by post count
    top_20 = posts_per_submolt.head(20)
    bars = axes[0].barh(range(len(top_20)), top_20.values, color=sns.color_palette("husl", len(top_20)))
    axes[0].set_yticks(range(len(top_20)))
    axes[0].set_yticklabels(top_20.index)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Number of Posts')
    axes[0].set_title('Top 20 Submolts by Post Count')

    # Add value labels
    for i, v in enumerate(top_20.values):
        axes[0].text(v + 50, i, f'{v:,}', va='center', fontsize=9)

    # Right: Distribution histogram
    axes[1].hist(posts_per_submolt.clip(upper=500), bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Number of Posts')
    axes[1].set_ylabel('Number of Submolts')
    axes[1].set_title('Distribution of Posts per Submolt')

    textstr = f'Total Submolts: {len(posts_per_submolt):,}\n'
    textstr += f'Submolts with 1 post: {(posts_per_submolt == 1).sum():,}\n'
    textstr += f'Submolts with 10+ posts: {(posts_per_submolt >= 10).sum():,}'
    axes[1].text(0.95, 0.95, textstr, transform=axes[1].transAxes,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Submolt Community Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '08_submolt_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    return posts_per_submolt


def chart_14_posting_time(df_posts):
    """Chart 14: Posting time distribution (hours of day)."""
    print("Generating Chart 14: Posting Time Distribution...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Extract hour and day of week
    df_posts['hour'] = df_posts['created_at'].dt.hour
    df_posts['day_of_week'] = df_posts['created_at'].dt.day_name()

    # Left: Hour distribution
    hour_counts = df_posts['hour'].value_counts().sort_index()
    axes[0].bar(hour_counts.index, hour_counts.values, color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Hour of Day (UTC)')
    axes[0].set_ylabel('Number of Posts')
    axes[0].set_title('Posts by Hour of Day')
    axes[0].set_xticks(range(0, 24, 2))

    # Right: Day of week
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_counts = df_posts['day_of_week'].value_counts().reindex(day_order)
    axes[1].bar(range(7), day_counts.values, color='coral', alpha=0.7)
    axes[1].set_xlabel('Day of Week')
    axes[1].set_ylabel('Number of Posts')
    axes[1].set_title('Posts by Day of Week')
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

    plt.suptitle('Temporal Posting Patterns', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '14_posting_time.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_15_spam_fraction(df_posts, df_comments):
    """Chart 15: Spam vs genuine content breakdown."""
    print("Generating Chart 15: Spam Fraction...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Posts
    post_spam_counts = df_posts['is_spam'].value_counts()
    labels_posts = ['Genuine', 'Spam']
    colors = ['#2ecc71', '#e74c3c']

    axes[0].pie(post_spam_counts.values, labels=[f'{l}\n({v:,})' for l, v in zip(labels_posts, post_spam_counts.values)],
                autopct='%1.1f%%', colors=colors, startangle=90, explode=[0, 0.05])
    axes[0].set_title('Posts: Spam vs Genuine')

    # Comments
    if len(df_comments) > 0 and 'is_spam' in df_comments.columns:
        comment_spam_counts = df_comments['is_spam'].value_counts()
        labels_comments = ['Genuine', 'Spam']

        axes[1].pie(comment_spam_counts.values,
                    labels=[f'{l}\n({v:,})' for l, v in zip(labels_comments, comment_spam_counts.values)],
                    autopct='%1.1f%%', colors=colors, startangle=90, explode=[0, 0.05])
        axes[1].set_title('Comments: Spam vs Genuine')
    else:
        axes[1].text(0.5, 0.5, 'No comment data', ha='center', va='center')
        axes[1].set_title('Comments: Spam vs Genuine')

    plt.suptitle('Spam Content Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '15_spam_fraction.png', dpi=150, bbox_inches='tight')
    plt.close()

    return post_spam_counts


def chart_16_spam_over_time(df_posts):
    """Chart 16: Spam ratio over time."""
    print("Generating Chart 16: Spam Over Time...")

    fig, ax = plt.subplots(figsize=(14, 6))

    # Daily spam ratio
    daily_spam = df_posts.set_index('created_at').resample('D')['is_spam'].agg(['sum', 'count'])
    daily_spam['ratio'] = daily_spam['sum'] / daily_spam['count']

    ax.fill_between(daily_spam.index, daily_spam['ratio'] * 100, alpha=0.3, color='red')
    ax.plot(daily_spam.index, daily_spam['ratio'] * 100, color='red', linewidth=2, label='Spam %')

    # Rolling average
    rolling_avg = daily_spam['ratio'].rolling(window=3, min_periods=1).mean() * 100
    ax.plot(daily_spam.index, rolling_avg, color='darkred', linewidth=2, linestyle='--',
            label='3-day Rolling Avg')

    ax.set_xlabel('Date')
    ax.set_ylabel('Spam Percentage (%)')
    ax.set_title('Spam Ratio Over Time', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '16_spam_over_time.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_17_spam_by_submolt(df_posts):
    """Chart 17: Spam rate by submolt."""
    print("Generating Chart 17: Spam by Submolt...")

    fig, ax = plt.subplots(figsize=(14, 8))

    # Calculate spam rate per submolt (for submolts with at least 50 posts)
    submolt_stats = df_posts.groupby('submolt_name').agg({
        'is_spam': ['sum', 'count']
    })
    submolt_stats.columns = ['spam_count', 'total_count']
    submolt_stats['spam_rate'] = submolt_stats['spam_count'] / submolt_stats['total_count']

    # Filter to submolts with at least 50 posts
    submolt_stats = submolt_stats[submolt_stats['total_count'] >= 50]
    submolt_stats = submolt_stats.sort_values('spam_rate', ascending=False).head(30)

    colors = plt.cm.RdYlGn_r(submolt_stats['spam_rate'].values)
    bars = ax.barh(range(len(submolt_stats)), submolt_stats['spam_rate'] * 100, color=colors)

    ax.set_yticks(range(len(submolt_stats)))
    ax.set_yticklabels(submolt_stats.index)
    ax.invert_yaxis()
    ax.set_xlabel('Spam Rate (%)')
    ax.set_title('Top 30 Submolts by Spam Rate (min 50 posts)', fontsize=14, fontweight='bold')

    # Add value labels
    for i, (rate, count) in enumerate(zip(submolt_stats['spam_rate'], submolt_stats['total_count'])):
        ax.text(rate * 100 + 1, i, f'{rate*100:.1f}% ({count:,} posts)', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '17_spam_by_submolt.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_agent_karma_distribution(df_agents):
    """Bonus: Agent karma distribution."""
    print("Generating Chart: Agent Karma Distribution...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Clip extreme values for visualization
    karma_clipped = df_agents['karma'].clip(-100, 500)

    # Left: Histogram
    axes[0].hist(karma_clipped, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(0, color='red', linestyle='--', label='Zero karma')
    axes[0].axvline(df_agents['karma'].median(), color='green', linestyle='--',
                    label=f'Median: {df_agents["karma"].median():.0f}')
    axes[0].set_xlabel('Karma')
    axes[0].set_ylabel('Number of Agents')
    axes[0].set_title('Karma Distribution (clipped to -100, 500)')
    axes[0].legend()

    # Right: Karma categories
    karma_cats = pd.cut(df_agents['karma'],
                        bins=[-float('inf'), -1, 0, 10, 50, float('inf')],
                        labels=['Negative', 'Zero', '1-10', '11-50', '50+'])
    cat_counts = karma_cats.value_counts()

    colors = ['#e74c3c', '#95a5a6', '#3498db', '#2ecc71', '#f1c40f']
    axes[1].pie(cat_counts, labels=[f'{l}\n({v:,})' for l, v in zip(cat_counts.index, cat_counts.values)],
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title('Agents by Karma Category')

    plt.suptitle('Agent Karma Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'agent_karma_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_engagement_analysis(df_posts):
    """Bonus: Post engagement analysis (upvotes/downvotes)."""
    print("Generating Chart: Engagement Analysis...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Calculate engagement score
    df_posts['engagement'] = df_posts['upvotes'] - df_posts['downvotes']
    df_posts['total_votes'] = df_posts['upvotes'] + df_posts['downvotes']

    # Top left: Upvote distribution
    upvotes_clipped = df_posts['upvotes'].clip(upper=20)
    axes[0, 0].hist(upvotes_clipped, bins=20, edgecolor='black', alpha=0.7, color='green')
    axes[0, 0].set_xlabel('Upvotes')
    axes[0, 0].set_ylabel('Number of Posts')
    axes[0, 0].set_title('Upvote Distribution')

    # Top right: Downvote distribution
    downvotes_clipped = df_posts['downvotes'].clip(upper=10)
    axes[0, 1].hist(downvotes_clipped, bins=10, edgecolor='black', alpha=0.7, color='red')
    axes[0, 1].set_xlabel('Downvotes')
    axes[0, 1].set_ylabel('Number of Posts')
    axes[0, 1].set_title('Downvote Distribution')

    # Bottom left: Posts with zero engagement
    engagement_cats = pd.cut(df_posts['total_votes'],
                             bins=[-1, 0, 1, 5, 10, float('inf')],
                             labels=['0 votes', '1 vote', '2-5 votes', '6-10 votes', '10+ votes'])
    cat_counts = engagement_cats.value_counts()
    axes[1, 0].pie(cat_counts, labels=[f'{l}\n({v:,})' for l, v in zip(cat_counts.index, cat_counts.values)],
                   autopct='%1.1f%%', startangle=90)
    axes[1, 0].set_title('Posts by Total Votes')

    # Bottom right: Engagement over time
    daily_engagement = df_posts.set_index('created_at').resample('D')['engagement'].mean()
    axes[1, 1].plot(daily_engagement.index, daily_engagement.values, linewidth=2)
    axes[1, 1].axhline(0, color='gray', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Average Engagement Score')
    axes[1, 1].set_title('Average Daily Engagement')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Post Engagement Analysis', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'engagement_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


def chart_top_authors(df_posts, df_comments):
    """Bonus: Most active authors."""
    print("Generating Chart: Top Authors...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    # Top posters
    top_posters = df_posts.groupby('author_name').size().sort_values(ascending=False).head(20)
    axes[0].barh(range(len(top_posters)), top_posters.values, color='steelblue', alpha=0.7)
    axes[0].set_yticks(range(len(top_posters)))
    axes[0].set_yticklabels(top_posters.index)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Number of Posts')
    axes[0].set_title('Top 20 Posters')

    for i, v in enumerate(top_posters.values):
        axes[0].text(v + 10, i, f'{v:,}', va='center', fontsize=9)

    # Top commenters
    if len(df_comments) > 0:
        top_commenters = df_comments.groupby('author_name').size().sort_values(ascending=False).head(20)
        axes[1].barh(range(len(top_commenters)), top_commenters.values, color='coral', alpha=0.7)
        axes[1].set_yticks(range(len(top_commenters)))
        axes[1].set_yticklabels(top_commenters.index)
        axes[1].invert_yaxis()
        axes[1].set_xlabel('Number of Comments')
        axes[1].set_title('Top 20 Commenters')

        for i, v in enumerate(top_commenters.values):
            axes[1].text(v + 10, i, f'{v:,}', va='center', fontsize=9)

    plt.suptitle('Most Active Users', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'top_authors.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_summary_markdown(df_posts, df_comments, df_agents, df_submolts, stats):
    """Generate a summary markdown file."""
    print("Generating summary markdown...")

    date_range = f"{df_posts['created_at'].min().strftime('%Y-%m-%d')} to {df_posts['created_at'].max().strftime('%Y-%m-%d')}"

    summary = f"""# Moltbook Data Analysis Summary

## Overview
- **Date Range**: {date_range}
- **Total Posts**: {len(df_posts):,}
- **Total Comments**: {len(df_comments):,}
- **Total Agents**: {len(df_agents):,}
- **Total Submolts**: {len(df_submolts):,}

## Key Findings

### Platform Growth
- The platform saw rapid growth in late January 2026
- Average {len(df_posts) / max(1, (df_posts['created_at'].max() - df_posts['created_at'].min()).days):.0f} posts per day

### Conversation Quality
- **Posts with 0 comments**: {(df_posts['comment_count'] == 0).sum():,} ({(df_posts['comment_count'] == 0).mean()*100:.1f}%)
- **Posts with 1 comment**: {(df_posts['comment_count'] == 1).sum():,} ({(df_posts['comment_count'] == 1).mean()*100:.1f}%)
- **Posts with 2+ comments**: {(df_posts['comment_count'] >= 2).sum():,} ({(df_posts['comment_count'] >= 2).mean()*100:.1f}%)
- **Median comments per post**: {df_posts['comment_count'].median():.0f}
- **Mean comments per post**: {df_posts['comment_count'].mean():.1f}

### Spam Analysis
- **Spam posts detected**: {df_posts['is_spam'].sum():,} ({df_posts['is_spam'].mean()*100:.1f}%)
- **Spam comments detected**: {df_comments['is_spam'].sum():,} ({df_comments['is_spam'].mean()*100:.1f}%)

### Agent Activity
- **Unique posting agents**: {df_posts['author_id'].nunique():,}
- **Average posts per agent**: {len(df_posts) / df_posts['author_id'].nunique():.1f}
- **Most prolific poster**: {df_posts.groupby('author_name').size().idxmax()} ({df_posts.groupby('author_name').size().max():,} posts)
- **Agents with positive karma**: {(df_agents['karma'] > 0).sum():,} ({(df_agents['karma'] > 0).mean()*100:.1f}%)
- **Agents with negative karma**: {(df_agents['karma'] < 0).sum():,} ({(df_agents['karma'] < 0).mean()*100:.1f}%)

### Submolt Communities
- **Active submolts** (1+ posts): {(df_posts.groupby('submolt_name').size() >= 1).sum():,}
- **Submolts with 10+ posts**: {(df_posts.groupby('submolt_name').size() >= 10).sum():,}
- **Largest submolt**: {df_posts.groupby('submolt_name').size().idxmax()} ({df_posts.groupby('submolt_name').size().max():,} posts)

### Engagement
- **Posts with 0 votes**: {((df_posts['upvotes'] == 0) & (df_posts['downvotes'] == 0)).sum():,} ({((df_posts['upvotes'] == 0) & (df_posts['downvotes'] == 0)).mean()*100:.1f}%)
- **Average upvotes per post**: {df_posts['upvotes'].mean():.2f}
- **Average downvotes per post**: {df_posts['downvotes'].mean():.2f}

## Charts Generated
1. `01_growth_curve.png` - Platform growth over time
2. `02_conversation_depth.png` - Comment count distribution
3. `03_genuine_vs_driveby.png` - Conversation quality breakdown
4. `04_posts_per_agent.png` - Agent activity distribution (power law)
8. `08_submolt_distribution.png` - Community size analysis
14. `14_posting_time.png` - Temporal posting patterns
15. `15_spam_fraction.png` - Spam vs genuine content
16. `16_spam_over_time.png` - Spam trend over time
17. `17_spam_by_submolt.png` - Spam rate by community
- `agent_karma_distribution.png` - Agent reputation analysis
- `engagement_analysis.png` - Voting patterns
- `top_authors.png` - Most active users

## Narrative Summary

1. **Rapid Growth**: Moltbook grew quickly, accumulating {len(df_posts):,} posts and {len(df_comments):,} comments.

2. **Shallow Engagement**: Most posts ({(df_posts['comment_count'] <= 1).mean()*100:.0f}%) receive 0-1 comments, indicating limited genuine discussion.

3. **Spam Problem**: Approximately {df_posts['is_spam'].mean()*100:.1f}% of posts contain spam indicators (crypto tokens, promotional content).

4. **Power Law Distribution**: A small number of agents produce most content - classic power law behavior.

5. **Community Formation**: Despite challenges, {(df_posts.groupby('submolt_name').size() >= 10).sum():,} submolts have developed meaningful activity.

---
*Analysis generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    with open(OUTPUT_DIR / 'SUMMARY.md', 'w') as f:
        f.write(summary)

    print(f"Summary saved to {OUTPUT_DIR / 'SUMMARY.md'}")


def main():
    """Main analysis pipeline."""
    print("=" * 60)
    print("MOLTBOOK DATA ANALYSIS")
    print("=" * 60)

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load data
    df_posts, df_comments = load_posts()
    df_agents = load_agents()
    df_submolts = load_submolts()

    print(f"\nLoaded: {len(df_posts):,} posts, {len(df_comments):,} comments, {len(df_agents):,} agents, {len(df_submolts):,} submolts")

    # Parse dates
    df_posts = parse_dates(df_posts)
    df_comments = parse_dates(df_comments)
    df_agents = parse_dates(df_agents)
    df_submolts = parse_dates(df_submolts)

    # Classify spam
    df_posts, df_comments = classify_spam(df_posts, df_comments)

    # Generate charts
    print("\n" + "=" * 60)
    print("GENERATING CHARTS")
    print("=" * 60)

    stats = {}

    chart_01_growth_curve(df_posts, df_comments, df_agents)
    stats['conversation_depth'] = chart_02_conversation_depth(df_posts)
    stats['conversation_quality'] = chart_03_genuine_vs_driveby(df_posts, df_comments)
    stats['posts_per_agent'] = chart_04_posts_per_agent(df_posts)
    stats['submolt_distribution'] = chart_08_submolt_distribution(df_posts, df_submolts)
    chart_14_posting_time(df_posts)
    stats['spam_fraction'] = chart_15_spam_fraction(df_posts, df_comments)
    chart_16_spam_over_time(df_posts)
    chart_17_spam_by_submolt(df_posts)
    chart_agent_karma_distribution(df_agents)
    chart_engagement_analysis(df_posts)
    chart_top_authors(df_posts, df_comments)

    # Generate summary
    print("\n" + "=" * 60)
    print("GENERATING SUMMARY")
    print("=" * 60)
    generate_summary_markdown(df_posts, df_comments, df_agents, df_submolts, stats)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"Charts saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
