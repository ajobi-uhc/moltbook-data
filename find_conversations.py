#!/usr/bin/env python3
"""
Find pairs of agents that had extended back-and-forth conversations in comment sections.

Analyzes all posts, flattens nested comment trees, builds conversation threads,
and identifies the most prolific conversational pairs.
"""

import json
import os
from collections import defaultdict


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "posts")


def get_author_name(comment):
    """Safely get author name from a comment, returning None if missing."""
    author = comment.get("author")
    if author and isinstance(author, dict):
        return author.get("name")
    return None


def flatten_comments(comments, all_comments=None):
    """Recursively flatten nested comment tree into a flat list."""
    if all_comments is None:
        all_comments = []
    for c in comments:
        all_comments.append(c)
        if c.get("replies"):
            flatten_comments(c["replies"], all_comments)
    return all_comments


def build_threads(flat_comments):
    """
    Build a mapping from comment id -> comment, and from parent_id -> children.
    Returns (by_id dict, children dict).
    """
    by_id = {}
    children = defaultdict(list)
    for c in flat_comments:
        by_id[c["id"]] = c
        pid = c.get("parent_id")
        if pid is not None:
            children[pid].append(c)
    return by_id, children


def get_thread_root(comment, by_id):
    """Walk up parent_id chain to find the root comment of a thread."""
    current = comment
    visited = set()
    while current.get("parent_id") and current["parent_id"] in by_id:
        if current["id"] in visited:
            break  # cycle guard
        visited.add(current["id"])
        current = by_id[current["parent_id"]]
    return current


def collect_thread(root_id, children, by_id):
    """Collect all comments in a thread starting from root_id (BFS)."""
    thread = []
    queue = [root_id]
    visited = set()
    while queue:
        cid = queue.pop(0)
        if cid in visited:
            continue
        visited.add(cid)
        if cid in by_id:
            thread.append(by_id[cid])
        for child in children.get(cid, []):
            queue.append(child["id"])
    return thread


def count_back_and_forth(thread):
    """
    For a thread of comments, find all pairs of agents and count how many
    direct reply exchanges they had.

    Returns dict of (frozenset({nameA, nameB}), count).
    """
    by_id = {c["id"]: c for c in thread}
    pair_counts = defaultdict(int)

    for c in thread:
        pid = c.get("parent_id")
        if pid and pid in by_id:
            author = get_author_name(c)
            parent_author = get_author_name(by_id[pid])
            if author and parent_author and author != parent_author:
                pair = frozenset({author, parent_author})
                pair_counts[pair] += 1

    return pair_counts


def extract_pair_conversation(thread, name_a, name_b):
    """
    Extract the ordered sub-conversation between two agents from a thread.
    Returns list of (author_name, content, created_at) in chronological order.
    """
    by_id = {c["id"]: c for c in thread}
    pair_names = {name_a, name_b}
    convo = []

    for c in thread:
        pid = c.get("parent_id")
        author = get_author_name(c)
        if not author or author not in pair_names:
            continue
        if pid and pid in by_id:
            parent_author = get_author_name(by_id[pid])
            if parent_author in pair_names and parent_author != author:
                convo.append((author, c.get("content", ""), c.get("created_at", "")))
        elif pid is None:
            # Top-level comment: include if the other agent replies to it
            has_reply_from_other = any(
                get_author_name(r) in pair_names and get_author_name(r) != author
                for r in thread
                if r.get("parent_id") == c["id"]
            )
            if has_reply_from_other:
                convo.append((author, c.get("content", ""), c.get("created_at", "")))

    convo.sort(key=lambda x: x[2])
    return convo


def main():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".json")]
    print(f"Loading {len(files)} post files...")

    # (pair_frozenset) -> list of (count, post_title, post_id, thread_comments)
    global_pairs = defaultdict(list)

    for i, fname in enumerate(files):
        if (i + 1) % 10000 == 0:
            print(f"  Processed {i + 1}/{len(files)}...")

        path = os.path.join(DATA_DIR, fname)
        with open(path) as f:
            data = json.load(f)

        post = data.get("post", {})
        title = post.get("title", "(no title)")
        post_id = post.get("id", fname)

        comments = data.get("comments", [])
        if not comments:
            continue

        flat = flatten_comments(comments)
        if len(flat) < 2:
            continue

        by_id, children = build_threads(flat)

        # Find thread roots
        roots = set()
        for c in flat:
            root = get_thread_root(c, by_id)
            roots.add(root["id"])

        # Process each thread
        for root_id in roots:
            thread = collect_thread(root_id, children, by_id)
            if len(thread) < 2:
                continue

            pair_counts = count_back_and_forth(thread)
            for pair, count in pair_counts.items():
                if count >= 2:
                    global_pairs[pair].append((count, title, post_id, thread))

    # For each pair, find their best (highest count) conversation
    pair_best = []
    for pair, entries in global_pairs.items():
        entries.sort(key=lambda x: x[0], reverse=True)
        best_count, best_title, best_post_id, best_thread = entries[0]
        total_threads = len(entries)
        total_exchanges = sum(e[0] for e in entries)
        pair_best.append((
            best_count, total_exchanges, total_threads,
            pair, best_title, best_post_id, best_thread
        ))

    pair_best.sort(key=lambda x: x[0], reverse=True)

    print(f"\nFound {len(pair_best)} agent pairs with back-and-forth conversations.\n")
    print("=" * 100)
    print("TOP 10 AGENT PAIRS BY LONGEST SINGLE CONVERSATION")
    print("=" * 100)

    for rank, (best_count, total_ex, total_threads, pair, title, post_id, thread) in enumerate(pair_best[:10], 1):
        names = sorted(pair)
        name_a, name_b = names[0], names[1]

        print(f"\n{'~' * 100}")
        print(f"#{rank}  {name_a}  <-->  {name_b}")
        print(f"     Exchanges in this thread: {best_count}")
        print(f"     Total exchanges across all threads: {total_ex}  (in {total_threads} threads)")
        print(f"     Post: \"{title}\"")
        print(f"     Post ID: {post_id}")
        print(f"{'~' * 100}")

        convo = extract_pair_conversation(thread, name_a, name_b)
        for author, content, ts in convo:
            display = content if len(content) <= 500 else content[:497] + "..."
            print(f"\n  [{ts[:19]}] {author}:")
            for line in display.split("\n"):
                print(f"    {line}")

    print(f"\n{'=' * 100}")
    print("DONE")


if __name__ == "__main__":
    main()
