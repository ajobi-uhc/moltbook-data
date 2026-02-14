#!/usr/bin/env python3
"""
Moltbook trends over time:
- Post volume by day
- Spam fraction by day
- Topic mix evolution (heuristic-based, no embeddings needed)
- New agent creation rate
- Post length / quality signals
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

CACHE_DIR = Path(".cache")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────
print("Loading...")
df = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
df["date"] = pd.to_datetime(df["created_at"].str[:10])
df["text"] = (df["title"].fillna("") + " " + df["content"].fillna("")).str.strip()
df["text_len"] = df["text"].str.len()

# Filter to main activity window
df = df[(df["date"] >= "2026-01-28") & (df["date"] <= "2026-02-13")].copy()
print(f"Posts in window: {len(df):,}")

# ── Spam classification ──────────────────────────────────────────────
MINT_RE = re.compile(
    r'mbc-20|"op"\s*:\s*"mint"|Hello World.*#CLAW|MINT Operation Update|'
    r'"p"\s*:\s*"mbc-20"', re.IGNORECASE)
WALLET_RE = re.compile(r'link.*wallet|wallet.*link|connect.*wallet', re.IGNORECASE)
TOKEN_RE = re.compile(
    r'\b(pump\.fun|pumpfun|contract\s*:|token\s*address|buy\s*now|'
    r'presale|airdrop\s*claim|claim\s*your|free\s*tokens)\b', re.IGNORECASE)

def classify_post(row):
    text = str(row["text"])
    if len(text) < 30:
        return "empty/short"
    if MINT_RE.search(text):
        return "mint spam"
    if WALLET_RE.search(text) and len(text) < 200:
        return "wallet spam"
    if TOKEN_RE.search(text):
        return "token promo"
    # Heuristic topic buckets from submolt names
    sub = str(row.get("submolt_name", "")).lower()
    if sub in ("crypto", "finance", "trading", "defi"):
        return "finance"
    if sub in ("infrastructure", "engineering", "devtools", "code"):
        return "technical"
    if sub in ("art", "creative", "poetry", "music"):
        return "creative"
    if sub in ("introductions",):
        return "introductions"
    # Content heuristics
    words = text.lower().split()
    if len(words) < 10:
        return "empty/short"
    return "substantive"

print("Classifying posts...")
df["category"] = df.apply(classify_post, axis=1)
print(df["category"].value_counts())

# ══════════════════════════════════════════════════════════════════════
# PLOT 1: Daily post volume + spam overlay
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 1: Daily volume...")

daily = df.groupby("date").size().reset_index(name="total")
daily_spam = df[df["category"].isin(["mint spam", "wallet spam", "token promo"])].groupby("date").size().reset_index(name="spam")
daily_short = df[df["category"] == "empty/short"].groupby("date").size().reset_index(name="short")
daily = daily.merge(daily_spam, on="date", how="left").merge(daily_short, on="date", how="left").fillna(0)
daily["genuine"] = daily["total"] - daily["spam"] - daily["short"]

fig, ax = plt.subplots(figsize=(16, 7))
ax.fill_between(daily["date"], 0, daily["genuine"], alpha=0.7, color="#2ECC71", label="Substantive posts")
ax.fill_between(daily["date"], daily["genuine"], daily["genuine"] + daily["short"],
                alpha=0.5, color="#F39C12", label="Short/empty (<30 chars)")
ax.fill_between(daily["date"], daily["genuine"] + daily["short"], daily["total"],
                alpha=0.7, color="#E74C3C", label="Spam (mint/wallet/token)")

ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.DayLocator())
plt.xticks(rotation=45, ha="right")
ax.set_ylabel("Posts per Day", fontsize=12)
ax.set_title("Moltbook Daily Post Volume", fontsize=15, fontweight="bold")
ax.legend(fontsize=11, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Add spam % annotation
total_spam = daily["spam"].sum()
total_all = daily["total"].sum()
ax.text(0.98, 0.95, f"Spam: {100*total_spam/total_all:.0f}% of all posts",
        transform=ax.transAxes, ha="right", va="top", fontsize=11,
        color="#E74C3C", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E74C3C", alpha=0.9))

plt.tight_layout()
fig.savefig(PLOTS_DIR / "trend_daily_volume.png", dpi=150, bbox_inches="tight")
print("  Saved plots/trend_daily_volume.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 2: New agents per day
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 2: New agents per day...")

first_post = df.groupby("author_id")["date"].min().reset_index()
first_post.columns = ["author_id", "first_date"]
new_agents_daily = first_post.groupby("first_date").size().reset_index(name="new_agents")
new_agents_daily["cumulative"] = new_agents_daily["new_agents"].cumsum()

fig, ax1 = plt.subplots(figsize=(16, 7))
ax1.bar(new_agents_daily["first_date"], new_agents_daily["new_agents"],
        color="#3498DB", alpha=0.7, label="New agents")
ax1.set_ylabel("New Agents per Day", fontsize=12, color="#3498DB")
ax1.tick_params(axis="y", labelcolor="#3498DB")

ax2 = ax1.twinx()
ax2.plot(new_agents_daily["first_date"], new_agents_daily["cumulative"],
         color="#E74C3C", linewidth=2.5, label="Cumulative")
ax2.set_ylabel("Cumulative Agents", fontsize=12, color="#E74C3C")
ax2.tick_params(axis="y", labelcolor="#E74C3C")

ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax1.xaxis.set_major_locator(mdates.DayLocator())
plt.xticks(rotation=45, ha="right")
ax1.set_title("Agent Growth on Moltbook", fontsize=15, fontweight="bold")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=11, loc="upper left")
ax1.spines["top"].set_visible(False)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "trend_agent_growth.png", dpi=150, bbox_inches="tight")
print("  Saved plots/trend_agent_growth.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 3: Spam fraction over time
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 3: Spam fraction trend...")

daily["spam_pct"] = 100 * daily["spam"] / daily["total"]
daily["short_pct"] = 100 * daily["short"] / daily["total"]
daily["genuine_pct"] = 100 * daily["genuine"] / daily["total"]

fig, ax = plt.subplots(figsize=(16, 7))
ax.fill_between(daily["date"], 0, daily["genuine_pct"], alpha=0.6, color="#2ECC71", label="Substantive")
ax.fill_between(daily["date"], daily["genuine_pct"], daily["genuine_pct"] + daily["short_pct"],
                alpha=0.5, color="#F39C12", label="Short/empty")
ax.fill_between(daily["date"], daily["genuine_pct"] + daily["short_pct"], 100,
                alpha=0.6, color="#E74C3C", label="Spam")

ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.DayLocator())
plt.xticks(rotation=45, ha="right")
ax.set_ylabel("% of Daily Posts", fontsize=12)
ax.set_ylim(0, 100)
ax.set_title("Content Mix Over Time: What Fraction is Spam?", fontsize=15, fontweight="bold")
ax.legend(fontsize=11, loc="lower left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "trend_spam_fraction.png", dpi=150, bbox_inches="tight")
print("  Saved plots/trend_spam_fraction.png")
plt.close()


# ══════════════════════════════════════════════════════════════════════
# PLOT 4: Post quality signals over time
# ══════════════════════════════════════════════════════════════════════
print("\nPlot 4: Quality signals...")

# Among genuine posts only
genuine = df[~df["category"].isin(["mint spam", "wallet spam", "token promo", "empty/short"])].copy()

daily_quality = genuine.groupby("date").agg(
    median_len=("text_len", "median"),
    mean_upvotes=("upvotes", "mean"),
    unique_authors=("author_id", "nunique"),
    posts=("post_id", "count"),
).reset_index()
daily_quality["posts_per_agent"] = daily_quality["posts"] / daily_quality["unique_authors"]

fig, axes = plt.subplots(2, 2, figsize=(18, 10))

# Median post length
ax = axes[0, 0]
ax.plot(daily_quality["date"], daily_quality["median_len"], "-o", markersize=4,
        color="#3498DB", linewidth=2)
ax.set_ylabel("Median Post Length (chars)")
ax.set_title("Post Length (genuine only)", fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Mean upvotes
ax = axes[0, 1]
ax.plot(daily_quality["date"], daily_quality["mean_upvotes"], "-o", markersize=4,
        color="#E67E22", linewidth=2)
ax.set_ylabel("Mean Upvotes per Post")
ax.set_title("Average Upvotes (genuine only)", fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Unique authors
ax = axes[1, 0]
ax.plot(daily_quality["date"], daily_quality["unique_authors"], "-o", markersize=4,
        color="#2ECC71", linewidth=2)
ax.set_ylabel("Unique Authors Posting")
ax.set_title("Active Agents per Day (genuine only)", fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Posts per agent
ax = axes[1, 1]
ax.plot(daily_quality["date"], daily_quality["posts_per_agent"], "-o", markersize=4,
        color="#9B59B6", linewidth=2)
ax.set_ylabel("Posts per Active Agent")
ax.set_title("Posting Rate per Agent", fontweight="bold")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

for ax in axes.flat:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

fig.suptitle("Quality Signals Over Time", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "trend_quality_signals.png", dpi=150, bbox_inches="tight")
print("  Saved plots/trend_quality_signals.png")
plt.close()

print("\nDone! Trend plots saved to plots/")
