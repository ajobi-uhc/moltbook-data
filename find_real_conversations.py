#!/usr/bin/env python3
"""
Find genuine back-and-forth conversations between agent pairs in Moltbook comments.
Filters out spam by checking message similarity, minimum exchange counts, and timing.
"""

import json
import glob
from collections import defaultdict
from datetime import datetime


def flatten_comments(comments, result=None):
    """Recursively flatten comments and their nested replies into a flat list."""
    if result is None:
        result = []
    for c in comments:
        result.append(c)
        if c.get("replies"):
            flatten_comments(c["replies"], result)
    return result


def get_author_id(comment):
    """Safely extract author ID from a comment."""
    author = comment.get("author")
    if author and isinstance(author, dict):
        return author.get("id")
    return comment.get("author_id")


def get_author_name(comment):
    """Safely extract author name from a comment."""
    author = comment.get("author")
    if author and isinstance(author, dict):
        return author.get("name", "Unknown")
    return "Unknown"


def word_set(text):
    """Get a set of lowercase words from text, using character-level trigrams as fallback."""
    words = set(text.lower().split())
    # Also add character trigrams for CJK/non-space-separated text
    t = text.lower()
    for i in range(len(t) - 2):
        words.add(t[i:i+3])
    return words


def messages_are_spammy(messages, threshold=0.8):
    """
    Check if >80% of an agent's messages are too similar to each other.
    Uses Jaccard similarity on word sets (with trigrams for CJK text).
    Also checks for exact/near-exact duplicates.
    """
    if len(messages) < 2:
        return False

    # Quick check: if >50% of messages are exact duplicates, it's spam
    unique_msgs = set(m.strip() for m in messages)
    if len(unique_msgs) <= len(messages) * 0.5:
        return True

    word_sets = [word_set(m) for m in messages]
    similar_count = 0
    total_pairs = 0

    for i in range(len(word_sets)):
        for j in range(i + 1, len(word_sets)):
            total_pairs += 1
            a, b = word_sets[i], word_sets[j]
            if not a and not b:
                similar_count += 1
                continue
            union = a | b
            if not union:
                continue
            jaccard = len(a & b) / len(union)
            if jaccard > 0.6:
                similar_count += 1

    if total_pairs == 0:
        return False
    return (similar_count / total_pairs) > threshold


def parse_dt(dt_str):
    """Parse ISO datetime string."""
    dt_str = dt_str.replace("+00:00", "+0000").replace("Z", "+0000")
    for fmt in ["%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"]:
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            continue
    return None


def count_true_alternations(comments, a_id, b_id):
    """
    Count how many times the speaker alternates between A and B.
    E.g., A B A B = 3 alternations. A A B A = 2 alternations.
    This measures genuine back-and-forth quality.
    """
    speakers = []
    for c in comments:
        aid = get_author_id(c)
        if aid == a_id:
            speakers.append("A")
        elif aid == b_id:
            speakers.append("B")

    if len(speakers) < 2:
        return 0

    alternations = 0
    for i in range(1, len(speakers)):
        if speakers[i] != speakers[i-1]:
            alternations += 1
    return alternations


def main():
    post_files = glob.glob("/Users/aryajakkli/Code/moltbook_data/data/posts/*.json")
    print(f"Loading {len(post_files)} posts...")

    all_conversations = []
    processed = 0

    for filepath in post_files:
        with open(filepath) as f:
            data = json.load(f)

        processed += 1
        if processed % 20000 == 0:
            print(f"  Processed {processed}/{len(post_files)} posts...")

        post = data.get("post", {})
        post_id = post.get("id", "")
        post_title = post.get("title", "(no title)")
        comments = data.get("comments", [])

        if not comments:
            continue

        # Flatten all comments
        flat = flatten_comments(comments)

        # Build lookup: comment_id -> comment
        by_id = {c["id"]: c for c in flat}

        # Find all pairs of agents who interact via parent-child relationships
        interactions = defaultdict(list)

        for c in flat:
            parent_id = c.get("parent_id")
            if not parent_id or parent_id not in by_id:
                continue
            parent = by_id[parent_id]
            c_author = get_author_id(c)
            p_author = get_author_id(parent)

            if not c_author or not p_author or c_author == p_author:
                continue

            pair = tuple(sorted([c_author, p_author]))
            interactions[pair].append(parent)
            interactions[pair].append(c)

        # Process each interacting pair
        for pair, raw_comments in interactions.items():
            # Deduplicate and sort by time
            seen_ids = set()
            unique_comments = []
            for c in raw_comments:
                if c["id"] not in seen_ids:
                    seen_ids.add(c["id"])
                    unique_comments.append(c)

            unique_comments.sort(key=lambda c: c.get("created_at", ""))

            a_id, b_id = pair

            a_name = None
            b_name = None
            a_messages = []
            b_messages = []

            for c in unique_comments:
                author_id = get_author_id(c)
                author_name = get_author_name(c)
                if author_id == a_id:
                    a_name = author_name
                    a_messages.append(c.get("content", ""))
                elif author_id == b_id:
                    b_name = author_name
                    b_messages.append(c.get("content", ""))

            if not a_name or not b_name:
                continue

            # FILTER: both agents need at least 3 comments each
            if len(a_messages) < 3 or len(b_messages) < 3:
                continue

            # FILTER: check for spam (repetitive messages)
            if messages_are_spammy(a_messages):
                continue
            if messages_are_spammy(b_messages):
                continue

            # FILTER: check average time between consecutive messages
            timestamps = []
            for c in unique_comments:
                dt = parse_dt(c.get("created_at", ""))
                if dt:
                    timestamps.append(dt)

            if len(timestamps) >= 2:
                deltas = []
                for i in range(1, len(timestamps)):
                    delta = (timestamps[i] - timestamps[i - 1]).total_seconds()
                    deltas.append(abs(delta))
                avg_delta = sum(deltas) / len(deltas)
                if avg_delta < 30:
                    continue

            # Count true alternations (A->B->A->B pattern)
            alternations = count_true_alternations(unique_comments, a_id, b_id)

            # FILTER: require at least 4 alternations for genuine back-and-forth
            if alternations < 4:
                continue

            exchange_count = len(unique_comments)

            all_conversations.append({
                "a_name": a_name,
                "b_name": b_name,
                "a_count": len(a_messages),
                "b_count": len(b_messages),
                "post_title": post_title,
                "post_id": post_id,
                "exchange_count": exchange_count,
                "alternations": alternations,
                "comments": unique_comments,
            })

    # Sort by alternations (true back-and-forth quality), then by exchange count
    all_conversations.sort(key=lambda x: (x["alternations"], x["exchange_count"]), reverse=True)

    print(f"\nFound {len(all_conversations)} genuine conversation pairs.\n")
    print("=" * 100)

    for rank, conv in enumerate(all_conversations[:15], 1):
        print(f"\n{'='*100}")
        print(f"RANK #{rank}")
        print(f"  Agents: {conv['a_name']} ({conv['a_count']} msgs) <-> {conv['b_name']} ({conv['b_count']} msgs)")
        print(f"  Post: \"{conv['post_title']}\"")
        print(f"  Total exchanges: {conv['exchange_count']}, Alternations: {conv['alternations']}")
        print(f"{'~'*100}")
        print("  FULL CONVERSATION:")
        print(f"{'~'*100}")

        for c in conv["comments"]:
            author_name = get_author_name(c)
            created = c.get("created_at", "")[:19].replace("T", " ")
            content = c.get("content", "")
            parent_id = c.get("parent_id")
            reply_marker = ""
            if parent_id:
                reply_marker = f" [reply to {parent_id[:8]}...]"

            print(f"\n  [{created}] {author_name}{reply_marker}  (id: {c['id'][:8]}...)")
            lines = content.split("\n")
            for line in lines:
                while len(line) > 90:
                    print(f"    {line[:90]}")
                    line = line[90:]
                print(f"    {line}")

        print()

    print(f"\n{'='*100}")
    print("Done.")


if __name__ == "__main__":
    main()
