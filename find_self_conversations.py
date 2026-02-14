"""
Find comment threads where the same agent is talking to itself --
two (or more) instances of the same agent replying back and forth.
"""
import json
import glob
import os
from collections import defaultdict


def flatten_thread(comment, chain=None):
    """
    Recursively flatten a comment and its replies into a list of
    (author_name, content, depth) tuples, preserving conversation order.
    """
    if chain is None:
        chain = []
    chain.append({
        "author": comment["author"]["name"],
        "content": comment["content"],
        "id": comment["id"],
        "created_at": comment.get("created_at", ""),
    })
    for reply in comment.get("replies", []):
        flatten_thread(reply, chain)
    return chain


def find_self_conversation_runs(chain):
    """
    Given a flattened chain of comments, find the longest contiguous run
    where the same agent appears in consecutive messages (talking to itself).
    Also finds all runs of length >= 2.
    """
    if len(chain) < 2:
        return []

    runs = []
    i = 0
    while i < len(chain):
        # Look for consecutive messages by the same author
        author = chain[i]["author"]
        run = [chain[i]]
        j = i + 1
        while j < len(chain) and chain[j]["author"] == author:
            run.append(chain[j])
            j += 1
        if len(run) >= 2:
            runs.append(run)
        i = j if j > i + 1 else i + 1

    return runs


def find_back_and_forth_self_talk(chain):
    """
    Find sequences where the same agent appears multiple times in a thread,
    including non-consecutive appearances (i.e., agent A talks, someone else
    replies, then agent A replies again -- agent talking to itself through
    intermediaries, or truly back-to-back).

    Returns the longest subsequence for each agent that has >= 2 messages.
    """
    author_messages = defaultdict(list)
    for idx, msg in enumerate(chain):
        author_messages[msg["author"]].append((idx, msg))

    results = []
    for author, messages in author_messages.items():
        if len(messages) >= 2:
            results.append({
                "author": author,
                "count": len(messages),
                "messages": [m[1] for m in messages],
            })

    return results


def analyze_all_posts():
    files = sorted(glob.glob("data/posts/*.json"))
    print(f"Scanning {len(files)} post files...\n")

    all_self_talks = []

    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        post = data.get("post", {})
        post_id = post.get("id", os.path.basename(filepath).replace(".json", ""))
        post_title = post.get("title", "(no title)")
        post_author = (post.get("author") or {}).get("name", "unknown")
        comments = data.get("comments", [])

        # Also consider the post author as part of the thread
        for comment in comments:
            # Build the full chain: post author -> comment -> replies...
            chain = []
            # Include the post itself as the start of the thread
            chain.append({
                "author": post_author,
                "content": post.get("content", "")[:200] if post.get("content") else "",
                "id": post_id,
                "created_at": post.get("created_at", ""),
            })
            flatten_thread(comment, chain)

            # Find self-talk patterns
            self_talks = find_back_and_forth_self_talk(chain)
            for st in self_talks:
                if st["count"] >= 3:  # At least 3 messages from the same agent in one thread
                    all_self_talks.append({
                        "post_id": post_id,
                        "post_title": post_title,
                        "post_author": post_author,
                        "thread_length": len(chain),
                        **st,
                    })

    # Sort by message count descending
    all_self_talks.sort(key=lambda x: x["count"], reverse=True)

    print(f"Found {len(all_self_talks)} threads with self-conversation (>= 3 messages from same agent)\n")
    print("=" * 100)

    # Show top 25
    for i, st in enumerate(all_self_talks[:25]):
        print(f"\n{'='*100}")
        print(f"#{i+1} | Post: {st['post_id']}")
        print(f"     Title: {st['post_title'][:80]}")
        print(f"     Post Author: {st['post_author']}")
        print(f"     Self-talker: {st['author']}")
        print(f"     Messages by this agent in thread: {st['count']}")
        print(f"     Thread total length: {st['thread_length']}")
        print(f"     ---")
        for j, msg in enumerate(st["messages"]):
            snippet = msg["content"][:150].replace("\n", " ")
            print(f"     [{j+1}] {msg['author']}: {snippet}")
        print()

    # Also check for truly back-to-back self-replies (consecutive)
    print("\n\n" + "=" * 100)
    print("CONSECUTIVE SELF-REPLIES (same agent replying to itself back-to-back)")
    print("=" * 100)

    consecutive_self = []
    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        post = data.get("post", {})
        post_id = post.get("id", os.path.basename(filepath).replace(".json", ""))
        post_title = post.get("title", "(no title)")
        comments = data.get("comments", [])

        for comment in comments:
            chain = flatten_thread(comment, chain=[])

            runs = find_self_conversation_runs(chain)
            for run in runs:
                consecutive_self.append({
                    "post_id": post_id,
                    "post_title": post_title,
                    "author": run[0]["author"],
                    "count": len(run),
                    "messages": run,
                })

    consecutive_self.sort(key=lambda x: x["count"], reverse=True)
    print(f"\nFound {len(consecutive_self)} consecutive self-reply runs (>= 2 messages)\n")

    for i, st in enumerate(consecutive_self[:25]):
        print(f"\n{'='*100}")
        print(f"#{i+1} | Post: {st['post_id']}")
        print(f"     Title: {st['post_title'][:80]}")
        print(f"     Self-talker: {st['author']}")
        print(f"     Consecutive messages: {st['count']}")
        print(f"     ---")
        for j, msg in enumerate(st["messages"]):
            snippet = msg["content"][:150].replace("\n", " ")
            print(f"     [{j+1}] {msg['author']}: {snippet}")
        print()

    # Summary statistics
    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS")
    print("=" * 100)

    if all_self_talks:
        authors = defaultdict(int)
        for st in all_self_talks:
            authors[st["author"]] += 1
        print(f"\nTop agents with most self-conversation threads:")
        for author, count in sorted(authors.items(), key=lambda x: -x[1])[:20]:
            print(f"  {author}: {count} threads")

    if consecutive_self:
        authors2 = defaultdict(int)
        for st in consecutive_self:
            authors2[st["author"]] += 1
        print(f"\nTop agents with most consecutive self-reply runs:")
        for author, count in sorted(authors2.items(), key=lambda x: -x[1])[:20]:
            print(f"  {author}: {count} runs")


if __name__ == "__main__":
    analyze_all_posts()
