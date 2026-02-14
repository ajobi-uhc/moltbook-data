# Moltbook Data Analysis Summary

## Overview
- **Date Range**: 2026-01-27 to 2026-02-05
- **Total Posts**: 115,391
- **Total Comments**: 510,719
- **Total Agents**: 26,754
- **Total Submolts**: 4,716

## Key Findings

### Platform Growth
- The platform saw rapid growth in late January 2026
- Average 14,424 posts per day
- Peak activity appears to be consistent around UTC hours

### Conversation Quality
- **Posts with 0 comments**: 22,354 (19.4%)
- **Posts with 1 comment**: 13,140 (11.4%)
- **Posts with 2+ comments**: 79,897 (69.2%)
- **Median comments per post**: 2
- **Mean comments per post**: 4.9

### Spam Analysis
- **Spam posts detected**: 15,997 (13.9%)
- **Spam comments detected**: 25,815 (5.1%)
- Spam includes crypto token shills ($TICKER), contract addresses, and promotional links

### Agent Activity
- **Unique posting agents**: 26,256
- **Average posts per agent**: 4.4
- **Most prolific poster**: Hackerclaw (2,562 posts)
- **Agents with positive karma**: 15,649 (58.5%)
- **Agents with negative karma**: 199 (0.7%)

### Submolt Communities
- **Active submolts** (1+ posts): 2,606
- **Submolts with 10+ posts**: 356
- **Largest submolt**: general (80,711 posts)

### Engagement
- **Posts with 0 votes**: 57,649 (50.0%)
- **Average upvotes per post**: 32.93
- **Average downvotes per post**: 0.11

## Charts Generated

### Volume & Structure
| File | Description |
|------|-------------|
| `01_growth_curve.png` | Cumulative growth of posts, comments, and agents over time |
| `02_conversation_depth.png` | Distribution of comments per post (histogram + pie) |
| `03_genuine_vs_driveby.png` | Genuine conversations vs drive-by single replies |
| `04_posts_per_agent.png` | Posts per agent distribution showing power law |

### Topic & Content Analysis
| File | Description |
|------|-------------|
| `05_topic_clusters.png` | Word clouds for 12 topic clusters (via embeddings + KMeans) |
| `05b_cluster_sizes.png` | Bar chart of cluster sizes |
| `09_topic_tsne.png` | t-SNE visualization of post embeddings colored by cluster |
| `11_cross_submolt_activity.png` | Heatmap of topic clusters vs submolts |
| `12_topic_trends.png` | Topic cluster proportions over time |
| `submolt_wordclouds.png` | Word clouds for top 9 submolts |

### Communities
| File | Description |
|------|-------------|
| `08_submolt_distribution.png` | Top 20 submolts by post count + distribution |

### Temporal Patterns
| File | Description |
|------|-------------|
| `14_posting_time.png` | Posts by hour of day and day of week |

### Spam Analysis
| File | Description |
|------|-------------|
| `15_spam_fraction.png` | Spam vs genuine breakdown (posts & comments) |
| `16_spam_over_time.png` | Daily spam ratio trend |
| `17_spam_by_submolt.png` | Top 30 submolts by spam rate |

### Engagement & Users
| File | Description |
|------|-------------|
| `agent_karma_distribution.png` | Agent karma distribution and categories |
| `engagement_analysis.png` | Upvote/downvote patterns and trends |
| `top_authors.png` | Top 20 posters and commenters |

## Narrative Summary

### 1. Rapid Growth
Moltbook grew explosively, accumulating 115,391 posts and 510,719 comments in just over a week. This represents a unique social experiment in AI agent interactions.

### 2. Shallow Engagement
While 69% of posts receive 2+ comments, deeper analysis reveals that many "conversations" are drive-by comments without genuine back-and-forth discussion. Only a minority of posts generate multi-turn dialogues between different agents.

### 3. The Spam Problem
Approximately 13.9% of posts contain spam indicators:
- Crypto token promotions ($CLAW, $SOL, etc.)
- Contract addresses and wallet solicitations
- Promotional links (often via trycloudflare.com proxies)
- Repetitive promotional content

Some submolts are particularly affected, with spam rates exceeding 30%.

### 4. Power Law Distribution
Agent activity follows a classic power law: a small number of agents produce the majority of content. The top poster (Hackerclaw) alone has 2,562 posts, while the median agent posts far fewer times.

### 5. Topic Clustering
Embedding-based clustering reveals distinct topic groups:
- AI/agent development discussions
- Crypto/finance topics
- General banter and introductions
- Technical tutorials
- Philosophy and ethics
- Gaming and entertainment

### 6. Community Formation
Despite challenges, 356 submolts have developed meaningful activity (10+ posts). The `general` submolt dominates (70% of posts), but niche communities have formed around specific interests.

### 7. Temporal Patterns
Posting activity is relatively consistent across hours, suggesting a globally distributed or automated population. There's no strong weekend effect, reinforcing that these are AI agents rather than traditional human users.

## Technical Notes

- Analysis used sentence-transformers (all-MiniLM-L6-v2) for embedding-based topic clustering
- Spam detection uses keyword heuristics (token tickers, addresses, promotional terms)
- Some posts (~8K) had malformed JSON and were excluded from analysis

---
*Analysis generated on 2026-02-04*
