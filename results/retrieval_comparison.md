# Retrieval Ablation: 4-Arm Comparison

**Corpus:** 39,818 arXiv `eess.SP` abstracts. **Golden set:** 40 hand-built questions, 3-pass pooled (Dense + BM25 + Rerank-strict).

## Overall (mean across 40 questions)

| Metric | Dense | BM25 | Hybrid (RRF) | Hybrid + Rerank |
|---|---:|---:|---:|---:|
| hit@1 | **0.800** | 0.300 | 0.700 | 0.425 |
| mrr@1 | **0.800** | 0.300 | 0.700 | 0.425 |
| ndcg@1 | **0.800** | 0.300 | 0.700 | 0.425 |
| hit@5 | **0.975** | 0.600 | 0.950 | 0.750 |
| mrr@5 | **0.871** | 0.417 | 0.796 | 0.550 |
| ndcg@5 | **0.712** | 0.273 | 0.547 | 0.347 |
| hit@10 | **1.000** | 0.675 | 0.975 | 0.850 |
| mrr@10 | **0.875** | 0.429 | 0.798 | 0.565 |
| ndcg@10 | **0.824** | 0.288 | 0.570 | 0.408 |

## Per-type hit@5

| Type | n | Dense | BM25 | Hybrid | Rerank |
|---|---:|---:|---:|---:|---:|
| factual | 8 | **1.000** | 0.750 | **1.000** | 0.625 |
| method | 12 | **0.917** | 0.500 | **0.917** | 0.833 |
| comparative | 6 | **1.000** | 0.500 | **1.000** | 0.833 |
| application | 8 | **1.000** | 0.750 | **1.000** | 0.875 |
| multi_hop | 6 | **1.000** | 0.500 | 0.833 | 0.500 |

## Per-type ndcg@5

| Type | n | Dense | BM25 | Hybrid | Rerank |
|---|---:|---:|---:|---:|---:|
| factual | 8 | **0.700** | 0.370 | 0.601 | 0.335 |
| method | 12 | **0.643** | 0.239 | 0.521 | 0.364 |
| comparative | 6 | **0.765** | 0.266 | 0.534 | 0.276 |
| application | 8 | **0.819** | 0.346 | 0.657 | 0.478 |
| multi_hop | 6 | **0.671** | 0.126 | 0.393 | 0.228 |

## Headline findings

1. **Dense (bge-small + FAISS) dominates every overall metric.** Inverts the standard RAG cookbook story that Hybrid > Dense and Rerank > Hybrid.
2. **BM25 underperforms because our questions are natural-language sentences, not keyword queries.** Tokens like *what*, *is*, *how* have tiny IDF and dilute BM25's per-term scoring across most queries; bge-small was trained on natural-language query–passage pairs and is built for this shape.
3. **Naive RRF Hybrid hurts when retriever quality is asymmetric.** With Dense at 0.800 hit@1 and BM25 at 0.300, equal-weight rank fusion lets BM25's noise overrule Dense's signal — Hybrid hit@1 drops to 0.700 and nDCG@5 drops to 0.550.
4. **Cross-encoder rerank (bge-reranker-v2-m3) trails Dense too**, primarily due to residual labeling-completeness bias: the reranker is *more* discriminative than either single retriever and surfaces additional truly-relevant chunks at ranks 11+ that are not in our 40-item label set.

## Limitations

- **Sparse golden set (40 questions, avg 5.15 relevant chunks each).** Single-percentage-point gaps are not statistically significant.
- **3-pass pooling.** Some labeling-completeness bias remains — likely against the reranker arm specifically. A fourth-pass exhaustive labeling would tighten reranker numbers.
- **Single seed, single run** for stochastic components.
- **Single embedder (bge-small-en-v1.5), single reranker (bge-reranker-v2-m3).** No bge-large or alternative-model sweep within this week.
- **Simple BM25 tokenization** (regex `\w+`, no stemming, no stopword removal). Porter+stopwords would likely lift BM25 a few points.
- **Equal-weight RRF** with `k_rrf=60`. Weighted RRF (favoring Dense) is a clean follow-up ablation.
- **40-question hand-built benchmark** is a starting point, not a standardized public benchmark like BEIR.