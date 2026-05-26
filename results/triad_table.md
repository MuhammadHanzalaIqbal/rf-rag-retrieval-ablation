# RAG Triad Evaluation

**Retriever**: Dense (bge-small + FAISS), top-5 chunks per query.  
**Generator**: Groq `llama-3.1-8b-instant`, grounded prompt with `[chunk N]` citations.  
**Judge**: Groq `llama-3.1-8b-instant` (same model — LLM-as-judge self-bias caveat).  
**Embedder for answer_relevancy**: bge-small-en-v1.5 (local GPU).  
**Questions scored**: 40 / 40

## Overall

| Metric | Mean | What it measures |
|---|---:|---|
| **context_precision** | **0.757** | Fraction of retrieved chunks judged useful for the reference answer |
| **faithfulness**      | **0.797** | Fraction of answer claims supported by retrieved context |
| **answer_relevancy**  | **0.898** | Cosine sim of original Q vs reverse-generated Q from answer |

## Per-type

| Type | n | context_precision | faithfulness | answer_relevancy |
|---|---:|---:|---:|---:|
| factual | 8 | 0.793 | 0.946 | 0.882 |
| method | 12 | 0.665 | 0.701 | 0.912 |
| comparative | 6 | 0.833 | 0.593 | 0.833 |
| application | 8 | 0.898 | 0.923 | 0.897 |
| multi_hop | 6 | 0.627 | 0.831 | 0.958 |

## Limitations

- **LLM-as-judge self-bias**: same model generates and judges (`llama-3.1-8b-instant`).
- **Custom triad implementation** bypasses ragas due to ragas+langchain-groq async hangs on Kaggle. Metric definitions mirror ragas (context_precision = position-weighted per-chunk YES/NO; faithfulness = mean per-claim support; answer_relevancy = cosine similarity of reverse-generated question) but absolute scores will differ from a ragas-native run.
- **Smaller judge** (`llama-3.1-8b-instant`) after exhausting the 70B daily token quota — tends slightly more lenient than the 70B.
- **Truncated chunks** (400 chars/chunk in triad calls) to fit free-tier token budget.
- **Reference (ideal) answers** authored from general domain knowledge (not extracted from corpus) to avoid lexical leak to BM25 in Day 3.
- **40-question benchmark, single seed** — small-gap differences not statistically significant.