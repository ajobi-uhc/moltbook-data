#!/usr/bin/env python3
"""
Fast parallel downloader for Moltbook posts.
Phase 1: Enumerate all post IDs in parallel (30 concurrent, ~630 posts/sec)
Phase 2: Fetch missing post details in parallel (50 concurrent)
"""

import asyncio
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import httpx
from tqdm import tqdm

BASE_URL = "https://www.moltbook.com/api/v1"
DATA_DIR = Path("data")
POSTS_DIR = DATA_DIR / "posts"
POSTS_DIR.mkdir(parents=True, exist_ok=True)

ENUM_CONCURRENT = 30
FETCH_CONCURRENT = 50
PAGE_SIZE = 50


async def enumerate_all_posts():
    """Enumerate all post IDs using parallel offset requests."""
    print("Phase 1: Enumerating all post IDs...")

    # First, find the total by binary search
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
        print(f"  Estimated total posts: ~{total_estimate:,}")

    # Enumerate all pages in parallel
    total_pages = (total_estimate // PAGE_SIZE) + 1
    all_post_ids = {}  # id -> basic info

    sem = asyncio.Semaphore(ENUM_CONCURRENT)
    progress = tqdm(total=total_pages, desc="  Enumerating pages", unit="pg")

    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=30,
        limits=httpx.Limits(max_connections=ENUM_CONCURRENT + 5)
    ) as client:

        async def fetch_page(offset):
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.get("/posts", params={"offset": offset, "limit": PAGE_SIZE})
                        if r.status_code == 429:
                            await asyncio.sleep(2 ** attempt)
                            continue
                        r.raise_for_status()
                        data = r.json()
                        posts = data.get("posts", [])
                        for p in posts:
                            all_post_ids[p["id"]] = p
                        progress.update(1)
                        return
                    except Exception:
                        await asyncio.sleep(1)
                progress.update(1)

        offsets = list(range(0, total_estimate + PAGE_SIZE, PAGE_SIZE))
        # Process in chunks to avoid overwhelming
        chunk_size = ENUM_CONCURRENT * 3
        for i in range(0, len(offsets), chunk_size):
            chunk = offsets[i:i + chunk_size]
            await asyncio.gather(*[fetch_page(o) for o in chunk])

    progress.close()
    print(f"  Enumerated {len(all_post_ids):,} unique post IDs")
    return all_post_ids


async def fetch_missing_posts(all_post_ids: dict):
    """Fetch post details for posts we don't already have."""

    # Find what we already have
    existing = set()
    for f in POSTS_DIR.glob("*.json"):
        existing.add(f.stem)

    missing_ids = [pid for pid in all_post_ids if pid not in existing]
    print(f"\nPhase 2: Fetching {len(missing_ids):,} missing posts ({len(existing):,} already on disk)")

    if not missing_ids:
        print("  Nothing to fetch!")
        return

    sem = asyncio.Semaphore(FETCH_CONCURRENT)
    completed = 0
    failed = 0
    progress = tqdm(total=len(missing_ids), desc="  Downloading posts", unit="post")

    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=30,
        limits=httpx.Limits(max_connections=FETCH_CONCURRENT + 5)
    ) as client:

        async def fetch_post(post_id):
            nonlocal completed, failed
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.get(f"/posts/{post_id}")
                        if r.status_code == 429:
                            await asyncio.sleep(2 ** attempt)
                            continue
                        if r.status_code in (404, 405):
                            failed += 1
                            progress.update(1)
                            return
                        r.raise_for_status()
                        data = r.json()
                        if data.get("success"):
                            data["_downloaded_at"] = datetime.now(timezone.utc).isoformat()
                            data["_endpoint"] = f"/posts/{post_id}"
                            filepath = POSTS_DIR / f"{post_id}.json"
                            filepath.write_text(json.dumps(data, indent=2, default=str))
                            completed += 1
                        else:
                            failed += 1
                        progress.update(1)
                        return
                    except Exception:
                        await asyncio.sleep(1)
                failed += 1
                progress.update(1)

        # Process in chunks
        chunk_size = FETCH_CONCURRENT * 4
        for i in range(0, len(missing_ids), chunk_size):
            chunk = missing_ids[i:i + chunk_size]
            await asyncio.gather(*[fetch_post(pid) for pid in chunk])

            # Periodic status
            if (i // chunk_size) % 50 == 0 and i > 0:
                progress.set_postfix(ok=completed, fail=failed)

    progress.close()
    print(f"  Done: {completed:,} downloaded, {failed:,} failed")


async def main():
    start = time.time()
    print("=" * 60)
    print("FAST MOLTBOOK DOWNLOADER")
    print("=" * 60)

    all_post_ids = await enumerate_all_posts()
    await fetch_missing_posts(all_post_ids)

    elapsed = time.time() - start
    total_posts = len(list(POSTS_DIR.glob("*.json")))
    print(f"\nTotal posts on disk: {total_posts:,}")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
