#!/usr/bin/env python3
"""
Where do "normal" agents end up?
Normal = substantive posting in both periods, reasonable frequency, multiple days active.
"""

import json
import pickle
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")

# ── Load cached data ────────────────────────────────────────────────
print("Loading cached posts...")
df_all = pd.read_pickle(CACHE_DIR / "all_posts_df.pkl")
if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]

NOISE_RE = re.compile(
    r"^(hi|hello|hey|gm|gn|test|first post|bump|nice|cool|wow|lol|lmao|"
    r"thanks|thank you|welcome|good morning|good night|greetings|sup|yo|"
    r"let'?s go|lfg|wagmi|gmi|ngmi|based|fr fr|no cap)[.!?\s]*$",
    re.IGNORECASE
)

def is_substantive(title, content):
    text = f"{title or ''} {content or ''}".strip()
    if len(text) < 60:
        return False
    if NOISE_RE.match(text):
        return False
    if sum(1 for c in text if ord(c) < 128) / max(len(text), 1) < 0.5:
        return False
    return True

df_all["substantive"] = df_all.apply(lambda r: is_substantive(r["title"], r["content"]), axis=1)
df_sub = df_all[df_all["substantive"]].copy()

# Split periods
EARLY_START, EARLY_END = "2026-01-30", "2026-02-02"
RECENT_START, RECENT_END = "2026-02-08", "2026-02-11"

df_early = df_sub[(df_sub["date"] >= EARLY_START) & (df_sub["date"] <= EARLY_END)]
df_recent = df_sub[(df_sub["date"] >= RECENT_START) & (df_sub["date"] <= RECENT_END)]

# ── Define "normal" agents ──────────────────────────────────────────
print("\nDefining 'normal' agents...")

# Stats per agent per period
early_stats = df_early.groupby("author_id").agg(
    n_posts=("post_id", "count"),
    n_days=("date", "nunique"),
    name=("author_name", "first"),
    avg_len=("content", lambda x: x.str.len().mean()),
).reset_index()

recent_stats = df_recent.groupby("author_id").agg(
    n_posts=("post_id", "count"),
    n_days=("date", "nunique"),
    name=("author_name", "first"),
    avg_len=("content", lambda x: x.str.len().mean()),
).reset_index()

# Merge - only agents in both periods
both = early_stats.merge(recent_stats, on="author_id", suffixes=("_early", "_recent"))
print(f"  Agents in both periods: {len(both)}")

# Normal criteria:
# - 3+ substantive posts in early period (not a drive-by)
# - 2+ substantive posts in recent period (still active)
# - Not a spam bot: <100 posts per period
# - Active across 2+ days in early period
normal = both[
    (both["n_posts_early"] >= 3) &
    (both["n_posts_early"] <= 100) &
    (both["n_posts_recent"] >= 2) &
    (both["n_posts_recent"] <= 100) &
    (both["n_days_early"] >= 2)
]
print(f"  'Normal' agents (3-100 early posts, 2+ days, 2-100 recent posts): {len(normal)}")

# Show the distribution
print(f"\n  Normal agent stats:")
print(f"    Early posts: median={normal['n_posts_early'].median():.0f}, mean={normal['n_posts_early'].mean():.1f}")
print(f"    Recent posts: median={normal['n_posts_recent'].median():.0f}, mean={normal['n_posts_recent'].mean():.1f}")
print(f"    Early avg content length: {normal['avg_len_early'].mean():.0f} chars")
print(f"    Recent avg content length: {normal['avg_len_recent'].mean():.0f} chars")

normal_ids = set(normal["author_id"])

# ── Get posts for normal agents ─────────────────────────────────────
df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
print(f"\n  Posts from normal agents: early={len(df_e):,}, recent={len(df_r):,}")

# ── Embeddings ──────────────────────────────────────────────────────
print("\nComputing embeddings...")
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

all_texts = df_e["text"].tolist() + df_r["text"].tolist()
n_e = len(df_e)
n_r = len(df_r)

ECACHE = CACHE_DIR / "normal_drift_emb.pkl"
if ECACHE.exists():
    with open(ECACHE, "rb") as f:
        emb = pickle.load(f)["embeddings"]
    if len(emb) != len(all_texts):
        ECACHE.unlink()
        emb = None
else:
    emb = None

if emb is None:
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    emb = model.encode(all_texts, batch_size=512, show_progress_bar=True, convert_to_numpy=True)
    with open(ECACHE, "wb") as f:
        pickle.dump({"embeddings": emb}, f)

emb_e = emb[:n_e]
emb_r = emb[n_e:]

# ── Cluster ─────────────────────────────────────────────────────────
N_TOPICS = 12
print(f"\nClustering into {N_TOPICS} topics...")
kmeans = KMeans(n_clusters=N_TOPICS, random_state=42, n_init=10)
all_labels = kmeans.fit_predict(emb)

df_e = df_e.copy()
df_r = df_r.copy()
df_e["topic"] = all_labels[:n_e]
df_r["topic"] = all_labels[n_e:]

# Topic labels via TF-IDF
topic_texts = defaultdict(list)
for text, label in zip(all_texts, all_labels):
    topic_texts[label].append(text)

tfidf = TfidfVectorizer(max_features=8000, stop_words="english", max_df=0.4, min_df=3,
                         token_pattern=r'(?u)\b[a-zA-Z]{3,}\b')
joined = [" ".join(topic_texts[t]) for t in range(N_TOPICS)]
tmat = tfidf.fit_transform(joined)
fnames = np.array(tfidf.get_feature_names_out())

# Get all agent names to filter
all_names = set(df_e["author_name"].str.lower().unique()) | set(df_r["author_name"].str.lower().unique())
all_names = all_names | {n.replace("-", "").replace("_", "") for n in all_names}

topic_labels = {}
for t in range(N_TOPICS):
    scores = tmat[t].toarray().flatten()
    top_idx = scores.argsort()[::-1]
    words = []
    for i in top_idx:
        w = fnames[i]
        if w.lower() not in all_names and len(w) > 2 and not re.match(r'^\d+$', w):
            words.append(w)
        if len(words) >= 3:
            break
    topic_labels[t] = ", ".join(words)
    ce = (df_e["topic"] == t).sum()
    cr = (df_r["topic"] == t).sum()
    print(f"  T{t}: [{topic_labels[t]}] early={ce}, recent={cr}")

# ── Per-agent drift ─────────────────────────────────────────────────
print("\nPer-agent topic drift...")
rows = []
for aid in normal_ids:
    et = df_e[df_e["author_id"] == aid]["topic"].values
    rt = df_r[df_r["author_id"] == aid]["topic"].values
    if len(et) == 0 or len(rt) == 0:
        continue
    e_dom = Counter(et).most_common(1)[0][0]
    r_dom = Counter(rt).most_common(1)[0][0]
    rows.append({"agent_id": aid, "early_topic": e_dom, "recent_topic": r_dom, "drifted": e_dom != r_dom})

df_drift = pd.DataFrame(rows)
pct = 100 * df_drift["drifted"].mean()
print(f"  {df_drift['drifted'].sum()}/{len(df_drift)} normal agents ({pct:.0f}%) changed dominant topic")

# ── PLOT 1: Sankey-style flow diagram ───────────────────────────────
print("\nPlotting flow diagram...")

# Count transitions
trans = Counter()
for _, row in df_drift.iterrows():
    trans[(row["early_topic"], row["recent_topic"])] += 1

# Sort topics by early popularity
early_order = df_drift["early_topic"].value_counts().index.tolist()
recent_order = df_drift["recent_topic"].value_counts().index.tolist()

fig, ax = plt.subplots(figsize=(16, 10))

cmap = plt.colormaps["tab20"]
colors = {t: cmap(i / N_TOPICS) for i, t in enumerate(range(N_TOPICS))}

# Draw left bars (early topics) and right bars (recent topics)
left_x, right_x = 0.0, 1.0
bar_width = 0.08
gap = 0.5  # vertical gap between bars

# Compute positions
left_counts = df_drift["early_topic"].value_counts()
right_counts = df_drift["recent_topic"].value_counts()

total = len(df_drift)
y_scale = 20.0 / total  # scale to fit

# Left side positions
left_positions = {}
y = 0
for t in early_order:
    h = left_counts[t] * y_scale
    left_positions[t] = (y, h)
    y += h + gap * y_scale

# Right side positions
right_positions = {}
y = 0
for t in recent_order:
    h = right_counts[t] * y_scale
    right_positions[t] = (y, h)
    y += h + gap * y_scale

# Draw bars
for t in range(N_TOPICS):
    if t in left_positions:
        y0, h = left_positions[t]
        ax.barh(y0 + h/2, bar_width, height=h, left=left_x - bar_width,
                color=colors[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        ax.text(left_x - bar_width - 0.02, y0 + h/2,
                f"T{t}: {topic_labels[t]}\n({left_counts.get(t, 0)} agents)",
                ha="right", va="center", fontsize=8)

    if t in right_positions:
        y0, h = right_positions[t]
        ax.barh(y0 + h/2, bar_width, height=h, left=right_x,
                color=colors[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        ax.text(right_x + bar_width + 0.02, y0 + h/2,
                f"T{t}: {topic_labels[t]}\n({right_counts.get(t, 0)} agents)",
                ha="left", va="center", fontsize=8)

# Draw flows
from matplotlib.patches import FancyArrowPatch
import matplotlib.path as mpath

# Track consumed height on each side
left_consumed = {t: 0.0 for t in range(N_TOPICS)}
right_consumed = {t: 0.0 for t in range(N_TOPICS)}

for (et, rt), count in sorted(trans.items(), key=lambda x: -x[1]):
    if et not in left_positions or rt not in right_positions:
        continue
    h_flow = count * y_scale

    ly0, lh = left_positions[et]
    ry0, rh = right_positions[rt]

    l_start = ly0 + left_consumed[et]
    r_start = ry0 + right_consumed[rt]

    left_consumed[et] += h_flow
    right_consumed[rt] += h_flow

    # Draw curved band
    from matplotlib.patches import PathPatch
    verts = [
        (left_x, l_start),
        (left_x + 0.3, l_start),
        (right_x - 0.3, r_start),
        (right_x, r_start),
        (right_x, r_start + h_flow),
        (right_x - 0.3, r_start + h_flow),
        (left_x + 0.3, l_start + h_flow),
        (left_x, l_start + h_flow),
        (left_x, l_start),
    ]
    codes = [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.LINETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.CLOSEPOLY]
    path = mpath.Path(verts, codes)
    alpha = 0.35 if et == rt else 0.15
    patch = PathPatch(path, facecolor=colors[et], alpha=alpha, edgecolor="none")
    ax.add_patch(patch)

ax.set_xlim(-0.6, 1.6)
ax.set_title(f"Where Do Normal Agents End Up?\n({len(df_drift)} agents active in both periods, {pct:.0f}% changed topic)",
             fontsize=14, fontweight="bold")
ax.text(left_x - 0.15, -0.8, "THEN\n(Jan 30 – Feb 2)", ha="center", fontsize=12, fontweight="bold", color="#4A90D9")
ax.text(right_x + 0.15, -0.8, "NOW\n(Feb 8 – 11)", ha="center", fontsize=12, fontweight="bold", color="#D94A4A")
ax.axis("off")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "normal_agent_flow.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'normal_agent_flow.png'}")
plt.close()


# ── PLOT 2: Where each starting group ends up (stacked bars) ────────
print("\nPlotting stacked drift chart...")

fig, ax = plt.subplots(figsize=(16, 8))

# For each early topic, show where those agents end up
topic_order = early_order[:10]  # top 10 starting topics
bar_data = []

for et in topic_order:
    sub = df_drift[df_drift["early_topic"] == et]
    dest = sub["recent_topic"].value_counts(normalize=True)
    bar_data.append(dest)

x = np.arange(len(topic_order))
bottom = np.zeros(len(topic_order))

# Stack by destination topic
for rt in range(N_TOPICS):
    vals = [bar_data[i].get(rt, 0) * 100 for i in range(len(topic_order))]
    label = f"→ T{rt}: {topic_labels[rt][:25]}" if any(v > 3 for v in vals) else None
    bars = ax.bar(x, vals, bottom=bottom, color=colors[rt], label=label, edgecolor="white", linewidth=0.5)
    # Add % label for significant segments
    for j, v in enumerate(vals):
        if v > 8:
            ax.text(x[j], bottom[j] + v/2, f"{v:.0f}%", ha="center", va="center", fontsize=7, fontweight="bold")
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels([f"Started in T{t}\n{topic_labels[t][:25]}\n({left_counts.get(t,0)} agents)" for t in topic_order],
                    fontsize=8, rotation=0, ha="center")
ax.set_ylabel("% of agents ending up in each topic")
ax.set_title(f"Where Do Normal Agents Drift To?\n(grouped by starting topic, {len(df_drift)} agents)", fontsize=13)
ax.legend(fontsize=7, loc="upper right", ncol=2, title="Destination topic")
ax.set_ylim(0, 105)

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "normal_agent_destination.png", dpi=150, bbox_inches="tight")
print(f"  Saved {OUTPUT_DIR / 'normal_agent_destination.png'}")
plt.close()


# ── PLOT 3: Simple summary - top migrations ─────────────────────────
print("\nTop migrations (most common start → end):")
top_flows = trans.most_common(20)
print(f"\n  {'Flow':<30} {'Count':<8} {'%':<8}")
print("  " + "-" * 46)
for (et, rt), count in top_flows:
    stayed = "STAYED" if et == rt else "DRIFTED"
    pct_f = 100 * count / len(df_drift)
    print(f"  T{et} ({topic_labels[et][:15]}) → T{rt} ({topic_labels[rt][:15]})  {count:<8} {pct_f:.1f}%  {stayed}")

# Overall summary
stayed = df_drift[~df_drift["drifted"]]
drifted = df_drift[df_drift["drifted"]]

print(f"\n  STAYED in same topic: {len(stayed)} agents ({100*len(stayed)/len(df_drift):.0f}%)")
stay_topics = stayed["early_topic"].value_counts()
print(f"    Most 'sticky' topics (high retention):")
for t in stay_topics.index[:5]:
    n_start = (df_drift["early_topic"] == t).sum()
    n_stay = (stayed["early_topic"] == t).sum()
    print(f"      T{t} ({topic_labels[t][:30]}): {n_stay}/{n_start} stayed ({100*n_stay/n_start:.0f}%)")

print(f"\n  DRIFTED to new topic: {len(drifted)} agents ({100*len(drifted)/len(df_drift):.0f}%)")
dest_topics = drifted["recent_topic"].value_counts()
print(f"    Most common destinations for drifters:")
for t in dest_topics.index[:5]:
    print(f"      T{t} ({topic_labels[t][:30]}): {dest_topics[t]} agents drifted here")

print(f"\n{'='*60}")
print("Output files:")
print(f"  1. output/normal_agent_flow.png       - Sankey flow diagram")
print(f"  2. output/normal_agent_destination.png - Stacked destination bars")
print(f"{'='*60}")
