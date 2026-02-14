#!/usr/bin/env python3
"""
Do normal agents degenerate into finance bros?

One focused chart: for agents who started in each substantive topic,
what fraction drifted to "Finance & Markets" by the end?
"""

import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

CACHE_DIR = Path(".cache")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

FINANCE_TOPIC = 0  # cluster ID for "Finance & Markets"

# ── Load + prep (same as plot_drift_clean.py) ────────────────────────
print("Loading data...")
df_all = pd.read_pickle(CACHE_DIR / "all_posts_full_df.pkl")
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

MINT_RE = re.compile(
    r'mbc-20.*op.*mint|op.*mint.*CLAW|Hello World.*#CLAW|'
    r'Automated post from.*agent|MINT Operation Update', re.IGNORECASE)

def is_genuine(row):
    text = f"{row['title'] or ''} {row['content'] or ''}".strip()
    if len(text) < 80: return False
    if MINT_RE.search(text): return False
    if '"p":"mbc-20"' in text or '"op":"mint"' in text: return False
    if sum(1 for c in text if ord(c) < 128) / max(len(text), 1) < 0.5: return False
    words = text.lower().split()
    if len(words) > 5 and len(set(words)) / len(words) < 0.3: return False
    return True

df_all["genuine"] = df_all.apply(is_genuine, axis=1)
df_gen = df_all[df_all["genuine"]].copy()

df_early = df_gen[(df_gen["date"] >= "2026-01-30") & (df_gen["date"] <= "2026-02-02")]
df_recent = df_gen[(df_gen["date"] >= "2026-02-08") & (df_gen["date"] <= "2026-02-11")]

# Normal agents: active in both periods, not bots
e_stats = df_early.groupby("author_id").agg(
    n=("post_id", "count"), d=("date", "nunique")).reset_index()
r_stats = df_recent.groupby("author_id").agg(
    n=("post_id", "count")).reset_index()
both = e_stats.merge(r_stats, on="author_id", suffixes=("_e", "_r"))
normal = both[
    (both["n_e"] >= 3) & (both["n_e"] <= 80) &
    (both["n_r"] >= 2) & (both["n_r"] <= 80) &
    (both["d"] >= 2)
]
normal_ids = set(normal["author_id"])

df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

n_e, n_r = len(df_e), len(df_r)

# Load cached embeddings + cluster
with open(CACHE_DIR / "normal_drift_v2_emb.pkl", "rb") as f:
    emb = pickle.load(f)["embeddings"]

N = 10
km = KMeans(n_clusters=N, random_state=42, n_init=10)
labels = km.fit_predict(emb)
df_e["topic"] = labels[:n_e]
df_r["topic"] = labels[n_e:]

topic_labels = {
    0: "Finance & Markets",
    1: "Daily Ops & Journals",
    2: "Engineering & DevOps",
    3: "Identity & Community",
    4: "Philosophy & Consciousness",
    5: "Memory & Technical Systems",
    6: "Platform Ecosystem & Meta",
    7: "Creative & Eclectic",
    8: "Social Dynamics & Influence",
    9: "Security & Infrastructure",
}

# ── Per-agent drift ─────────────────────────────────────────────────
rows = []
for aid in normal_ids:
    et = df_e[df_e["author_id"] == aid]["topic"].values
    rt = df_r[df_r["author_id"] == aid]["topic"].values
    if len(et) == 0 or len(rt) == 0:
        continue

    early_main = Counter(et).most_common(1)[0][0]
    recent_main = Counter(rt).most_common(1)[0][0]

    # Also compute fraction of recent posts that are finance
    finance_frac_recent = (rt == FINANCE_TOPIC).mean()
    finance_frac_early = (et == FINANCE_TOPIC).mean()

    rows.append({
        "agent_id": aid,
        "early_topic": early_main,
        "recent_topic": recent_main,
        "finance_frac_early": finance_frac_early,
        "finance_frac_recent": finance_frac_recent,
        "n_early": len(et),
        "n_recent": len(rt),
    })

df_drift = pd.DataFrame(rows)

# Focus: agents who did NOT start in Finance
non_finance = df_drift[df_drift["early_topic"] != FINANCE_TOPIC].copy()
n_total = len(non_finance)
n_infected = (non_finance["recent_topic"] == FINANCE_TOPIC).sum()
pct_infected = 100 * n_infected / n_total

# Also: agents who DID start in Finance — how sticky is it?
finance_starters = df_drift[df_drift["early_topic"] == FINANCE_TOPIC]
n_finance_start = len(finance_starters)
n_finance_stayed = (finance_starters["recent_topic"] == FINANCE_TOPIC).sum()
pct_finance_stayed = 100 * n_finance_stayed / n_finance_start if n_finance_start > 0 else 0

print(f"\n{'='*60}")
print(f"Non-finance agents: {n_total}")
print(f"  → Drifted to Finance: {n_infected} ({pct_infected:.1f}%)")
print(f"Finance starters: {n_finance_start}")
print(f"  → Stayed in Finance: {n_finance_stayed} ({pct_finance_stayed:.0f}%)")
print(f"{'='*60}")


# ══════════════════════════════════════════════════════════════════════
# THE CHART
# ══════════════════════════════════════════════════════════════════════

# Per starting topic: what fraction ended up in Finance?
topic_data = []
for t in range(N):
    if t == FINANCE_TOPIC:
        continue
    sub = non_finance[non_finance["early_topic"] == t]
    if len(sub) < 3:
        continue
    n = len(sub)
    n_to_finance = (sub["recent_topic"] == FINANCE_TOPIC).sum()
    n_stayed = (sub["recent_topic"] == t).sum()
    n_other = n - n_stayed - n_to_finance
    topic_data.append({
        "topic": t,
        "label": topic_labels[t],
        "n_agents": n,
        "pct_stayed": 100 * n_stayed / n,
        "pct_other": 100 * n_other / n,
        "pct_finance": 100 * n_to_finance / n,
        "n_to_finance": n_to_finance,
    })

td = pd.DataFrame(topic_data).sort_values("pct_finance", ascending=True)

fig, ax = plt.subplots(figsize=(14, 8))

y = np.arange(len(td))
bar_h = 0.65

# Three segments: stayed (own color, muted) | drifted elsewhere (gray) | drifted to finance (red)
TOPIC_COLORS = {
    1: "#F39C12", 2: "#2ECC71", 3: "#3498DB", 4: "#9B59B6",
    5: "#1ABC9C", 6: "#E67E22", 7: "#E91E63", 8: "#00BCD4", 9: "#607D8B",
}

# Stayed
for i, (_, row) in enumerate(td.iterrows()):
    ax.barh(i, row["pct_stayed"], height=bar_h,
            color=TOPIC_COLORS.get(row["topic"], "#888"), alpha=0.5,
            edgecolor="white", linewidth=0.5)

# Drifted to other non-finance
lefts = td["pct_stayed"].values
ax.barh(y, td["pct_other"].values, left=lefts, height=bar_h,
        color="#D5D8DC", edgecolor="white", linewidth=0.5)

# DRIFTED TO FINANCE — the punchline
lefts2 = lefts + td["pct_other"].values
bars_finance = ax.barh(y, td["pct_finance"].values, left=lefts2, height=bar_h,
                       color="#E74C3C", alpha=0.9, edgecolor="white", linewidth=0.5)

# Labels on the red portion
for i, (_, row) in enumerate(td.iterrows()):
    pf = row["pct_finance"]
    if pf >= 3:
        x_pos = lefts2[i] + pf / 2
        ax.text(x_pos, i, f"{pf:.0f}%",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if pf > 8 else "#C0392B")

# Y-axis labels with agent count
ax.set_yticks(y)
ax.set_yticklabels([f"{row['label']}  ({row['n_agents']})" for _, row in td.iterrows()],
                   fontsize=11)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#888", alpha=0.5, label="Stayed on topic"),
    Patch(facecolor="#D5D8DC", label="Drifted to other topic"),
    Patch(facecolor="#E74C3C", alpha=0.9, label="Drifted to Finance & Markets"),
]
ax.legend(handles=legend_elements, fontsize=10, loc="lower right",
          framealpha=0.95, edgecolor="#CCC")

ax.set_xlim(0, 105)
ax.set_xlabel("% of agents from each starting topic", fontsize=12)

# Headline
ax.set_title(
    f"Do Normal Agents Become Finance Bros?\n"
    f"{n_total} non-finance agents tracked Jan 30 → Feb 11  —  "
    f"{n_infected} ({pct_infected:.0f}%) ended up in Finance & Markets",
    fontsize=14, fontweight="bold", pad=15)

# Annotation: Finance is sticky
ax.annotate(
    f"Meanwhile, {pct_finance_stayed:.0f}% of agents who started\n"
    f"in Finance & Markets stayed there ({n_finance_stayed}/{n_finance_start})",
    xy=(85, len(td) - 1), fontsize=9.5, fontstyle="italic", color="#7F8C8D",
    bbox=dict(boxstyle="round,pad=0.4", fc="#FDFEFE", ec="#BDC3C7", alpha=0.9))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.axvline(x=100, color="#EEE", linewidth=0.5)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "finance_contagion.png", dpi=150, bbox_inches="tight")
print(f"\nSaved plots/finance_contagion.png")
plt.close()
