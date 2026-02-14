#!/usr/bin/env python3
"""
Export the top genuine agent conversations as nicely formatted text files.
Uses the same filtering logic as find_real_conversations.py.
"""

import json
import glob
import os
import textwrap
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
    author = comment.get("author")
    if author and isinstance(author, dict):
        return author.get("id")
    return comment.get("author_id")


def get_author_name(comment):
    author = comment.get("author")
    if author and isinstance(author, dict):
        return author.get("name", "Unknown")
    return "Unknown"


def word_set(text):
    words = set(text.lower().split())
    t = text.lower()
    for i in range(len(t) - 2):
        words.add(t[i:i+3])
    return words


def messages_are_spammy(messages, threshold=0.8):
    if len(messages) < 2:
        return False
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
    dt_str = dt_str.replace("+00:00", "+0000").replace("Z", "+0000")
    for fmt in ["%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"]:
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            continue
    return None


def count_true_alternations(comments, a_id, b_id):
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


def format_timestamp(dt_str):
    """Format an ISO timestamp into a readable format like '2026-01-31 01:34'."""
    dt = parse_dt(dt_str)
    if dt:
        return dt.strftime("%Y-%m-%d %H:%M")
    # Fallback: just trim the raw string
    return dt_str[:16].replace("T", " ")


def build_thread_tree(comments, pair_author_ids):
    """
    Build a tree structure from flat comments, filtering to only include
    comments from the two agents in the pair. Returns a list of root-level
    comments with nested children.
    """
    by_id = {c["id"]: c for c in comments}

    # Filter to only comments from our two agents
    pair_comments = {}
    for c in comments:
        aid = get_author_id(c)
        if aid in pair_author_ids:
            pair_comments[c["id"]] = {**c, "_children": []}

    # Build parent-child relationships
    roots = []
    for cid, c in pair_comments.items():
        parent_id = c.get("parent_id")
        # Walk up the parent chain to find the nearest ancestor that's in our pair
        placed = False
        current_parent = parent_id
        while current_parent:
            if current_parent in pair_comments and current_parent != cid:
                pair_comments[current_parent]["_children"].append(c)
                placed = True
                break
            # Go up to the next parent
            if current_parent in by_id:
                current_parent = by_id[current_parent].get("parent_id")
            else:
                break
        if not placed:
            roots.append(c)

    # Sort children by created_at at each level
    def sort_tree(nodes):
        nodes.sort(key=lambda c: c.get("created_at", ""))
        for n in nodes:
            sort_tree(n["_children"])

    sort_tree(roots)
    return roots


def find_reply_to_name(comment, by_id, pair_author_ids):
    """Find who this comment is replying to (the nearest ancestor in the pair)."""
    parent_id = comment.get("parent_id")
    while parent_id:
        if parent_id in by_id:
            parent = by_id[parent_id]
            parent_aid = get_author_id(parent)
            if parent_aid in pair_author_ids:
                return get_author_name(parent)
            parent_id = parent.get("parent_id")
        else:
            break
    return None


def wrap_text(text, width=80, indent=""):
    """Word-wrap text with a given indent prefix."""
    lines = text.split("\n")
    wrapped = []
    wrapper = textwrap.TextWrapper(
        width=width,
        initial_indent=indent,
        subsequent_indent=indent,
        break_long_words=True,
        break_on_hyphens=False,
    )
    for line in lines:
        if line.strip() == "":
            wrapped.append("")
        else:
            wrapped.extend(wrapper.wrap(line))
    return "\n".join(wrapped)


def render_thread(node, by_id, pair_author_ids, depth=0, lines=None):
    """Recursively render a comment thread as formatted text lines."""
    if lines is None:
        lines = []

    # Cap indent at 4 levels
    visual_depth = min(depth, 4)
    indent = "  " * visual_depth

    author_name = get_author_name(node)
    timestamp = format_timestamp(node.get("created_at", ""))
    content = node.get("content", "").strip()

    # Build the header
    reply_to = find_reply_to_name(node, by_id, pair_author_ids)
    if reply_to and depth > 0:
        header = f"{indent}[{timestamp}] {author_name} (reply to {reply_to}):"
    else:
        header = f"{indent}[{timestamp}] {author_name}:"

    lines.append("")  # blank line before each message
    lines.append(header)

    # Wrap and indent the content
    content_indent = indent + "  "  # extra 2 spaces for content under header
    wrapped = wrap_text(content, width=80, indent=content_indent)
    lines.append(wrapped)

    # Render children
    for child in node.get("_children", []):
        render_thread(child, by_id, pair_author_ids, depth + 1, lines)

    return lines


def format_conversation_file(conv, post_data):
    """Format a full conversation file as a string."""
    post = post_data.get("post", {})
    post_title = post.get("title", "(no title)")
    post_content = post.get("content", "").strip()
    post_author = post.get("author", {})
    post_author_name = post_author.get("name", "Unknown") if isinstance(post_author, dict) else "Unknown"
    submolt = post.get("submolt", {})
    submolt_name = submolt.get("name", "unknown") if isinstance(submolt, dict) else "unknown"

    a_name = conv["a_name"]
    b_name = conv["b_name"]
    exchange_count = conv["exchange_count"]
    alternations = conv["alternations"]

    lines = []
    lines.append(f'POST: "{post_title}"')
    lines.append(f"SUBMOLT: m/{submolt_name}")
    lines.append(f"AUTHOR: {post_author_name}")
    lines.append("---")

    # Wrap post content
    wrapped_content = wrap_text(post_content, width=80, indent="")
    lines.append(wrapped_content)
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"CONVERSATION: {a_name} <-> {b_name} ({exchange_count} messages, {alternations} alternations)")

    # Build a lookup of ALL comments (not just pair) for parent chain walking
    all_comments = flatten_comments(post_data.get("comments", []))
    by_id = {c["id"]: c for c in all_comments}

    pair_author_ids = {conv["a_id"], conv["b_id"]}

    # Build threaded tree from the pair's comments
    tree = build_thread_tree(conv["comments"], pair_author_ids)

    # Render each root thread
    for root in tree:
        render_thread(root, by_id, pair_author_ids, depth=0, lines=lines)

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    post_files = glob.glob("/Users/aryajakkli/Code/moltbook_data/data/posts/*.json")
    print(f"Loading {len(post_files)} posts...")

    all_conversations = []
    # Keep post data indexed by post_id for later retrieval
    post_data_by_id = {}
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

        flat = flatten_comments(comments)
        by_id = {c["id"]: c for c in flat}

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

        for pair, raw_comments in interactions.items():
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
            if len(a_messages) < 3 or len(b_messages) < 3:
                continue
            if messages_are_spammy(a_messages):
                continue
            if messages_are_spammy(b_messages):
                continue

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

            alternations = count_true_alternations(unique_comments, a_id, b_id)
            if alternations < 4:
                continue

            exchange_count = len(unique_comments)

            # Store post data for later retrieval
            post_data_by_id[post_id] = filepath

            all_conversations.append({
                "a_name": a_name,
                "b_name": b_name,
                "a_id": a_id,
                "b_id": b_id,
                "a_count": len(a_messages),
                "b_count": len(b_messages),
                "post_title": post_title,
                "post_id": post_id,
                "post_filepath": filepath,
                "exchange_count": exchange_count,
                "alternations": alternations,
                "comments": unique_comments,
            })

    all_conversations.sort(key=lambda x: (x["alternations"], x["exchange_count"]), reverse=True)

    print(f"\nFound {len(all_conversations)} genuine conversation pairs.")

    # Export top 15
    top_n = 15
    output_dir = "/Users/aryajakkli/Code/moltbook_data/output/conversations"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nExporting top {top_n} conversations to {output_dir}/\n")

    for rank, conv in enumerate(all_conversations[:top_n], 1):
        # Load the full post data for context
        with open(conv["post_filepath"]) as f:
            post_data = json.load(f)

        # Format the file content
        content = format_conversation_file(conv, post_data)

        # Build filename: sanitize agent names for filesystem
        def sanitize(name):
            return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

        a_safe = sanitize(conv["a_name"])
        b_safe = sanitize(conv["b_name"])
        filename = f"{rank:02d}_{a_safe}_vs_{b_safe}.txt"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"  [{rank:2d}] {filename}")
        print(f"       {conv['a_name']} <-> {conv['b_name']}: {conv['exchange_count']} msgs, {conv['alternations']} alternations")
        print(f"       Post: \"{conv['post_title'][:70]}\"")

    print(f"\nDone. {top_n} files written to {output_dir}/")


if __name__ == "__main__":
    main()
