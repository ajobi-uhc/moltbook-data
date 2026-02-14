#!/usr/bin/env python3
"""
Fast enumeration-only downloader.
The /posts listing endpoint returns full title+content+author+submolt+timestamps.
We just need ~10K page fetches to get all 500K+ posts. No individual post fetching needed.

Saves incrementally to JSONL. Resumable - skips already-fetched offsets.
Targets ~100 pages/min to stay well under rate limits (observed limit: ~120/min).
"""

import asyncio
import json
import time
from pathlib import Path

import httpx
from tqdm import tqdm

BASE_URL = "https://www.moltbook.com/api/v1"
OUTPUT_FILE = Path("data/all_posts.jsonl")
PROGRESS_FILE = Path("data/.enumerate_progress.json")
PAGE_SIZE = 50
CONCURRENT = 20
CHUNK_SIZE = 50   # pages per chunk (all fire in parallel)
CHUNK_DELAY = 28  # seconds between chunks → ~100 pages/min, well under rate limit


async def main():
    start = time.time()
    print("=" * 60)
    print("FAST MOLTBOOK ENUMERATOR v2")
    print("=" * 60)

    # Find total
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
        lo, hi = 0, 600000
        while lo < hi - 1:
            mid = (lo + hi) // 2
            r = await client.get("/posts", params={"offset": mid, "limit": 1})
            data = r.json()
            if data.get("has_more") or len(data.get("posts", [])) > 0:
                lo = mid
            else:
                hi = mid
        total_estimate = lo + 1
    print(f"Total posts on platform: ~{total_estimate:,}")

    # Load progress if resuming
    done_offsets = set()
    existing_ids = set()
    if PROGRESS_FILE.exists():
        progress_data = json.loads(PROGRESS_FILE.read_text())
        done_offsets = set(progress_data.get("done_offsets", []))
        existing_ids = set(progress_data.get("post_ids", []))
        print(f"Resuming: {len(done_offsets):,} offsets done, {len(existing_ids):,} unique posts")

    all_offsets = list(range(0, total_estimate + PAGE_SIZE, PAGE_SIZE))
    remaining = [o for o in all_offsets if o not in done_offsets]
    total_pages = len(all_offsets)

    print(f"Total pages: {total_pages:,} ({PAGE_SIZE} posts/page)")
    print(f"Remaining: {len(remaining):,} pages")
    print(f"Rate: ~{CHUNK_SIZE * 60 / (CHUNK_DELAY + 2):.0f} pages/min (chunk={CHUNK_SIZE}, delay={CHUNK_DELAY}s)")
    eta_min = len(remaining) / (CHUNK_SIZE * 60 / (CHUNK_DELAY + 2))
    print(f"ETA: ~{eta_min:.0f} min ({eta_min/60:.1f} hours)")
    print()

    sem = asyncio.Semaphore(CONCURRENT)
    errors = 0
    chunk_posts = []  # buffer for current chunk
    failed_offsets = []

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=30,
        limits=httpx.Limits(max_connections=CONCURRENT + 5)
    ) as client:

        async def fetch_page(offset):
            nonlocal errors
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.get("/posts", params={"offset": offset, "limit": PAGE_SIZE})
                        if r.status_code == 429:
                            wait = min(2 ** (attempt + 1), 30)
                            await asyncio.sleep(wait)
                            continue
                        r.raise_for_status()
                        data = r.json()
                        posts = data.get("posts", [])
                        new_posts = []
                        for p in posts:
                            if p["id"] not in existing_ids:
                                existing_ids.add(p["id"])
                                new_posts.append(p)
                        chunk_posts.extend(new_posts)
                        done_offsets.add(offset)
                        return
                    except Exception:
                        await asyncio.sleep(2)
                errors += 1
                failed_offsets.append(offset)

        progress = tqdm(
            total=len(remaining), desc="Fetching pages", unit="pg",
            initial=0
        )

        # Process in chunks with delay between to avoid rate limits
        for i in range(0, len(remaining), CHUNK_SIZE):
            chunk = remaining[i:i + CHUNK_SIZE]
            chunk_posts.clear()

            await asyncio.gather(*[fetch_page(o) for o in chunk])

            # Append new posts to JSONL immediately
            if chunk_posts:
                with open(OUTPUT_FILE, 'a') as f:
                    for post in chunk_posts:
                        f.write(json.dumps(post) + '\n')

            progress.update(len(chunk))
            progress.set_postfix(
                posts=len(existing_ids),
                errors=errors,
                rate=f"{len(existing_ids)/(time.time()-start+0.1):.0f}/s"
            )

            # Save progress every 10 chunks
            if (i // CHUNK_SIZE) % 10 == 0:
                PROGRESS_FILE.write_text(json.dumps({
                    "done_offsets": list(done_offsets),
                    "post_ids": list(existing_ids),
                    "errors": errors,
                    "timestamp": time.time()
                }))

            # Rate limit delay
            if i + CHUNK_SIZE < len(remaining):
                await asyncio.sleep(CHUNK_DELAY)

        progress.close()

    # Retry failed offsets once more with longer delays
    if failed_offsets:
        print(f"\nRetrying {len(failed_offsets)} failed offsets...")
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            for offset in tqdm(failed_offsets, desc="Retrying"):
                for attempt in range(3):
                    try:
                        await asyncio.sleep(2)  # gentle rate
                        r = await client.get("/posts", params={"offset": offset, "limit": PAGE_SIZE})
                        if r.status_code == 429:
                            await asyncio.sleep(10)
                            continue
                        r.raise_for_status()
                        data = r.json()
                        posts = data.get("posts", [])
                        new_posts = [p for p in posts if p["id"] not in existing_ids]
                        for p in new_posts:
                            existing_ids.add(p["id"])
                        if new_posts:
                            with open(OUTPUT_FILE, 'a') as f:
                                for post in new_posts:
                                    f.write(json.dumps(post) + '\n')
                        done_offsets.add(offset)
                        errors -= 1
                        break
                    except Exception:
                        await asyncio.sleep(5)

    # Final save
    PROGRESS_FILE.write_text(json.dumps({
        "done_offsets": list(done_offsets),
        "post_ids": list(existing_ids),
        "errors": errors,
        "timestamp": time.time()
    }))

    elapsed = time.time() - start
    print(f"\nEnumerated {len(existing_ids):,} unique posts ({errors} permanent errors)")
    if OUTPUT_FILE.exists():
        size_mb = OUTPUT_FILE.stat().st_size / 1024 / 1024
        lines = sum(1 for _ in open(OUTPUT_FILE))
        print(f"JSONL file: {lines:,} lines ({size_mb:.1f} MB)")
    print(f"Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
