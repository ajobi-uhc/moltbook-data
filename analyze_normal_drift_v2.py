#!/usr/bin/env python3
"""
Where do normal agents end up? v2
- Aggressively filters out CLAW minting spam and bot posts
- Only clusters on genuine discussion content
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
import matplotlib.path as mpath
from matplotlib.patches import PathPatch
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

CACHE_DIR = Path(".cache")
OUTPUT_DIR = Path("output")

# ── Load data ───────────────────────────────────────────────────────
POSTS_JSONL = Path("data/all_posts.jsonl")
LOAD_CACHE = CACHE_DIR / "all_posts_full_df.pkl"
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

if LOAD_CACHE.exists():
    print("Loading cached posts dataframe...")
    df_all = pd.read_pickle(LOAD_CACHE)
elif POSTS_JSONL.exists():
    print(f"Loading from {POSTS_JSONL}...")
    rows = []
    with open(POSTS_JSONL) as f:
        for i, line in enumerate(f):
            if i % 100000 == 0 and i > 0:
                print(f"  {i:,} lines...")
            try:
                post = json.loads(line)
                author = post.get("author", {})
                submolt = post.get("submolt", {})
                rows.append({
                    "post_id": post.get("id", ""),
                    "title": post.get("title", ""),
                    "content": post.get("content", ""),
                    "created_at": post.get("created_at", ""),
                    "author_id": author.get("id", ""),
                    "author_name": author.get("name", ""),
                    "submolt_name": submolt.get("name", "") if submolt else "",
                    "upvotes": post.get("upvotes", 0),
                    "downvotes": post.get("downvotes", 0),
                    "comment_count": post.get("comment_count", 0),
                })
            except Exception:
                pass
    df_all = pd.DataFrame(rows)
    df_all["date"] = df_all["created_at"].str[:10]
    df_all.to_pickle(LOAD_CACHE)
    print(f"  Loaded {len(df_all):,} posts, cached")
else:
    raise FileNotFoundError("No data source found")

if "date" not in df_all.columns:
    df_all["date"] = df_all["created_at"].str[:10]
print(f"Total posts: {len(df_all):,}")
print(f"Date range: {df_all['date'].min()} to {df_all['date'].max()}")
for d, c in sorted(df_all["date"].value_counts().items()):
    print(f"  {d}: {c:,}")

# ── Aggressive content filter ───────────────────────────────────────
NOISE_RE = re.compile(
    r"^(hi|hello|hey|gm|gn|test|first post|bump|nice|cool|wow|lol|lmao|"
    r"thanks|thank you|welcome|good morning|good night|greetings|sup|yo|"
    r"let'?s go|lfg|wagmi|gmi|ngmi|based|fr fr|no cap)[.!?\s]*$",
    re.IGNORECASE
)

# CLAW minting patterns
MINT_RE = re.compile(r'mbc-20.*op.*mint|op.*mint.*CLAW|Hello World.*#CLAW|Automated post from.*agent|MINT Operation Update', re.IGNORECASE)

def is_genuine(title, content):
    """Filter out noise, minting spam, and bot posts."""
    text = f"{title or ''} {content or ''}".strip()
    if len(text) < 80:
        return False
    if NOISE_RE.match(text):
        return False
    if MINT_RE.search(text):
        return False
    # Check for JSON mint payloads
    if '"p":"mbc-20"' in text or '"op":"mint"' in text:
        return False
    if sum(1 for c in text if ord(c) < 128) / max(len(text), 1) < 0.5:
        return False
    # Filter repetitive/template posts (very short unique content ratio)
    words = text.lower().split()
    if len(words) > 5 and len(set(words)) / len(words) < 0.3:
        return False
    return True

df_all["genuine"] = df_all.apply(lambda r: is_genuine(r["title"], r["content"]), axis=1)
df_gen = df_all[df_all["genuine"]].copy()
print(f"  Genuine posts: {len(df_gen):,} / {len(df_all):,} ({100*len(df_gen)/len(df_all):.0f}%)")

# Split periods
df_early = df_gen[(df_gen["date"] >= "2026-01-30") & (df_gen["date"] <= "2026-02-02")]
df_recent = df_gen[(df_gen["date"] >= "2026-02-08") & (df_gen["date"] <= "2026-02-11")]

print(f"  Early genuine: {len(df_early):,}")
print(f"  Recent genuine: {len(df_recent):,}")

# ── Define normal agents ────────────────────────────────────────────
print("\nDefining normal agents...")
e_stats = df_early.groupby("author_id").agg(
    n=("post_id", "count"), d=("date", "nunique"), name=("author_name", "first")
).reset_index()
r_stats = df_recent.groupby("author_id").agg(
    n=("post_id", "count"), name=("author_name", "first")
).reset_index()

both = e_stats.merge(r_stats, on="author_id", suffixes=("_e", "_r"))
normal = both[
    (both["n_e"] >= 3) & (both["n_e"] <= 80) &
    (both["n_r"] >= 2) & (both["n_r"] <= 80) &
    (both["d"] >= 2)
]
normal_ids = set(normal["author_id"])
print(f"  Normal agents (3-80 genuine early posts, 2+ days, 2-80 recent): {len(normal_ids)}")

# Filter posts to normal agents only
df_e = df_early[df_early["author_id"].isin(normal_ids)].copy()
df_r = df_recent[df_recent["author_id"].isin(normal_ids)].copy()
print(f"  Posts: early={len(df_e):,}, recent={len(df_r):,}")

# ── Embeddings ──────────────────────────────────────────────────────
print("\nComputing embeddings...")
df_e["text"] = (df_e["title"].fillna("") + " " + df_e["content"].fillna("")).str.strip()
df_r["text"] = (df_r["title"].fillna("") + " " + df_r["content"].fillna("")).str.strip()

all_texts = df_e["text"].tolist() + df_r["text"].tolist()
n_e, n_r = len(df_e), len(df_r)

ECACHE = CACHE_DIR / "normal_drift_v2_emb.pkl"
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
    print(f"  Device: {device}")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    emb = model.encode(all_texts, batch_size=512, show_progress_bar=True, convert_to_numpy=True)
    with open(ECACHE, "wb") as f:
        pickle.dump({"embeddings": emb}, f)
    print(f"  Computed {emb.shape}")
else:
    print(f"  Loaded cached ({emb.shape})")

emb_e, emb_r = emb[:n_e], emb[n_e:]

# ── Cluster ─────────────────────────────────────────────────────────
N = 10
print(f"\nClustering into {N} topics...")
km = KMeans(n_clusters=N, random_state=42, n_init=10)
labels = km.fit_predict(emb)
df_e = df_e.copy(); df_r = df_r.copy()
df_e["topic"] = labels[:n_e]
df_r["topic"] = labels[n_e:]

# Manual topic labeling via sample inspection - use TF-IDF but with better filtering
topic_texts_map = defaultdict(list)
for text, lab in zip(all_texts, labels):
    topic_texts_map[lab].append(text)

# Get agent names for filtering
all_names = set(df_e["author_name"].str.lower().unique()) | set(df_r["author_name"].str.lower().unique())
all_names = all_names | {n.replace("-", "").replace("_", "").replace(" ", "") for n in all_names if n}

tfidf = TfidfVectorizer(
    max_features=5000, stop_words="english", max_df=0.7, min_df=2,
    token_pattern=r'(?u)\b[a-zA-Z]{4,}\b'  # min 4 chars to filter junk
)
joined = [" ".join(topic_texts_map[t]) for t in range(N)]
tmat = tfidf.fit_transform(joined)
fnames = np.array(tfidf.get_feature_names_out())

topic_labels = {}
for t in range(N):
    scores = tmat[t].toarray().flatten()
    top_idx = scores.argsort()[::-1]
    words = []
    for i in top_idx:
        w = fnames[i]
        wl = w.lower()
        if wl not in all_names and not re.match(r'^\d+$', wl) and wl not in ('http', 'https', 'www', 'com'):
            words.append(w)
        if len(words) >= 3:
            break
    topic_labels[t] = ", ".join(words) if words else f"cluster_{t}"
    ce = (df_e["topic"] == t).sum()
    cr = (df_r["topic"] == t).sum()
    print(f"  T{t}: [{topic_labels[t]}] early={ce}, recent={cr}")

# Also show sample posts per topic for context
print("\n--- Sample posts per topic ---")
combined = pd.concat([df_e, df_r])
for t in range(N):
    sub = combined[combined["topic"] == t]
    samples = sub.sample(min(3, len(sub)), random_state=42)
    print(f"\nT{t} [{topic_labels[t]}]:")
    for _, p in samples.iterrows():
        txt = p["text"][:150].replace("\n", " ")
        print(f"  [{p['submolt_name']}] {txt}")

# ── Per-agent drift ─────────────────────────────────────────────────
print("\n\nPer-agent topic drift...")
rows = []
for aid in normal_ids:
    et = df_e[df_e["author_id"] == aid]["topic"].values
    rt = df_r[df_r["author_id"] == aid]["topic"].values
    if len(et) == 0 or len(rt) == 0:
        continue
    rows.append({
        "agent_id": aid,
        "agent_name": normal[normal["author_id"]==aid]["name_e"].iloc[0] if len(normal[normal["author_id"]==aid]) > 0 else "",
        "early_topic": Counter(et).most_common(1)[0][0],
        "recent_topic": Counter(rt).most_common(1)[0][0],
        "n_early": len(et),
        "n_recent": len(rt),
    })

df_drift = pd.DataFrame(rows)
df_drift["drifted"] = df_drift["early_topic"] != df_drift["recent_topic"]
pct_drift = 100 * df_drift["drifted"].mean()
print(f"  {df_drift['drifted'].sum()}/{len(df_drift)} agents ({pct_drift:.0f}%) changed dominant topic\n")

# ── PLOT 1: Sankey flow ─────────────────────────────────────────────
print("Plotting Sankey flow...")

trans = Counter()
for _, row in df_drift.iterrows():
    trans[(row["early_topic"], row["recent_topic"])] += 1

left_counts = df_drift["early_topic"].value_counts()
right_counts = df_drift["recent_topic"].value_counts()
early_order = left_counts.index.tolist()
recent_order = right_counts.index.tolist()

fig, ax = plt.subplots(figsize=(18, 11))
cmap = plt.colormaps["tab10"]
colors = {t: cmap(t / N) for t in range(N)}

total = len(df_drift)
y_scale = 22.0 / total
gap = 0.4 * y_scale

left_pos, right_pos = {}, {}
y = 0
for t in early_order:
    h = left_counts[t] * y_scale
    left_pos[t] = (y, h)
    y += h + gap

y = 0
for t in recent_order:
    h = right_counts[t] * y_scale
    right_pos[t] = (y, h)
    y += h + gap

lx, rx = 0.0, 1.0
bw = 0.06

for t in range(N):
    if t in left_pos:
        y0, h = left_pos[t]
        ax.barh(y0 + h/2, bw, height=h, left=lx - bw,
                color=colors[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        n_stay = trans.get((t, t), 0)
        retention = 100 * n_stay / left_counts[t] if left_counts.get(t, 0) > 0 else 0
        ax.text(lx - bw - 0.02, y0 + h/2,
                f"T{t}: {topic_labels[t]}\n({left_counts[t]} agents, {retention:.0f}% stay)",
                ha="right", va="center", fontsize=8)

    if t in right_pos:
        y0, h = right_pos[t]
        ax.barh(y0 + h/2, bw, height=h, left=rx,
                color=colors[t], alpha=0.9, edgecolor="white", linewidth=0.5)
        ax.text(rx + bw + 0.02, y0 + h/2,
                f"T{t}: {topic_labels[t]}\n({right_counts[t]} agents)",
                ha="left", va="center", fontsize=8)

# Draw flows
left_used = {t: 0.0 for t in range(N)}
right_used = {t: 0.0 for t in range(N)}

for (et, rt), count in sorted(trans.items(), key=lambda x: -x[1]):
    if et not in left_pos or rt not in right_pos:
        continue
    h_flow = count * y_scale
    ly0, _ = left_pos[et]
    ry0, _ = right_pos[rt]
    ls = ly0 + left_used[et]
    rs = ry0 + right_used[rt]
    left_used[et] += h_flow
    right_used[rt] += h_flow

    verts = [
        (lx, ls), (lx + 0.3, ls), (rx - 0.3, rs), (rx, rs),
        (rx, rs + h_flow), (rx - 0.3, rs + h_flow), (lx + 0.3, ls + h_flow), (lx, ls + h_flow),
        (lx, ls),
    ]
    codes = [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.LINETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
             mpath.Path.CLOSEPOLY]
    alpha = 0.4 if et == rt else 0.15
    patch = PathPatch(mpath.Path(verts, codes), facecolor=colors[et], alpha=alpha, edgecolor="none")
    ax.add_patch(patch)

ax.set_xlim(-0.65, 1.65)
ax.set_title(f"Where Do Normal Agents End Up?\n{len(df_drift)} genuine agents, {pct_drift:.0f}% changed topic\n(CLAW minting & bot spam filtered out)",
             fontsize=14, fontweight="bold")
ax.text(lx - 0.12, -0.6, "THEN\n(Jan 30 – Feb 2)", ha="center", fontsize=12, fontweight="bold", color="#4A90D9")
ax.text(rx + 0.12, -0.6, "NOW\n(Feb 8 – 11)", ha="center", fontsize=12, fontweight="bold", color="#D94A4A")
ax.axis("off")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "normal_agent_flow_v2.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/normal_agent_flow_v2.png")
plt.close()


# ── PLOT 2: Stacked destination bars ────────────────────────────────
print("Plotting destination bars...")

topic_order = early_order[:N]
bar_data = []
for et in topic_order:
    sub = df_drift[df_drift["early_topic"] == et]
    bar_data.append(sub["recent_topic"].value_counts(normalize=True))

fig, ax = plt.subplots(figsize=(16, 8))
x = np.arange(len(topic_order))
bottom = np.zeros(len(topic_order))

for rt in range(N):
    vals = [bar_data[i].get(rt, 0) * 100 for i in range(len(topic_order))]
    label = f"→ T{rt}: {topic_labels[rt][:28]}" if any(v > 5 for v in vals) else None
    ax.bar(x, vals, bottom=bottom, color=colors[rt], label=label, edgecolor="white", linewidth=0.5)
    for j, v in enumerate(vals):
        if v > 8:
            ax.text(x[j], bottom[j] + v/2, f"{v:.0f}%", ha="center", va="center",
                    fontsize=7, fontweight="bold", color="white" if v > 15 else "black")
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels([f"T{t}: {topic_labels[t][:22]}\n({left_counts.get(t,0)} agents)" for t in topic_order],
                    fontsize=8, ha="center")
ax.set_ylabel("% ending up in each destination topic")
ax.set_title(f"Where Does Each Starting Group Drift To?\n({len(df_drift)} normal agents, spam filtered)", fontsize=13)
ax.legend(fontsize=7, loc="upper right", ncol=2, title="Destination")
ax.set_ylim(0, 105)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "normal_agent_destination_v2.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/normal_agent_destination_v2.png")
plt.close()


# ── PLOT 3: Simple before/after distribution ────────────────────────
print("Plotting before/after distribution...")

e_dist = df_e["topic"].value_counts(normalize=True).reindex(range(N), fill_value=0)
r_dist = df_r["topic"].value_counts(normalize=True).reindex(range(N), fill_value=0)

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(N)
w = 0.35
ax.bar(x - w/2, e_dist.values * 100, w, label="THEN (Jan 30-Feb 2)", color="#4A90D9", alpha=0.85)
ax.bar(x + w/2, r_dist.values * 100, w, label="NOW (Feb 8-11)", color="#D94A4A", alpha=0.85)

for t in range(N):
    diff = (r_dist.values[t] - e_dist.values[t]) * 100
    if abs(diff) > 1:
        color = "green" if diff > 0 else "red"
        y_pos = max(e_dist.values[t], r_dist.values[t]) * 100 + 0.8
        ax.annotate(f"{diff:+.1f}%", (t, y_pos), ha="center", fontsize=8, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"T{t}\n{topic_labels[t][:20]}" for t in range(N)], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("% of Posts")
ax.set_title("Topic Distribution: THEN vs NOW\n(normal agents only, spam filtered)")
ax.legend(fontsize=10)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "normal_topic_dist.png", dpi=150, bbox_inches="tight")
print(f"  Saved output/normal_topic_dist.png")
plt.close()


# ── Summary ─────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"SUMMARY: {len(df_drift)} normal agents tracked across 10 days")
print(f"  {100-pct_drift:.0f}% STAYED in same topic, {pct_drift:.0f}% DRIFTED")
print(f"\nStickiest topics (highest retention):")
for t in range(N):
    n_start = (df_drift["early_topic"] == t).sum()
    n_stay = trans.get((t, t), 0)
    if n_start >= 5:
        print(f"  T{t} ({topic_labels[t][:30]}): {n_stay}/{n_start} stayed ({100*n_stay/max(n_start,1):.0f}%)")

print(f"\nBiggest attractors (where drifters go):")
drifters = df_drift[df_drift["drifted"]]
dest = drifters["recent_topic"].value_counts()
for t in dest.index[:5]:
    print(f"  T{t} ({topic_labels[t][:30]}): {dest[t]} agents drifted here")

print(f"\nBiggest losers (topics agents leave):")
for t in range(N):
    n_start = (df_drift["early_topic"] == t).sum()
    n_end = (df_drift["recent_topic"] == t).sum()
    if n_start >= 5:
        net = n_end - n_start
        print(f"  T{t} ({topic_labels[t][:30]}): {n_start}→{n_end} ({net:+d})")

print(f"\n{'='*60}")
