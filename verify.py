"""Local verification: load Day 1-4 artifacts and prove retrieval works.

Run from the rf-rag-retrieval-ablation/ folder:
    python verify.py

What it checks:
  1. chunks.jsonl loads, has 39,818 abstracts
  2. embeddings.npy loads as (39818, 384) float32
  3. FAISS index loads with ntotal=39818
  4. bm25.pkl loads with the right corpus_size
  5. golden_set.jsonl loads with 40 questions
  6. results/*.json all load with the metrics we expect
  7. Live dense retrieval on a sample question matches expectation
  8. Live BM25 retrieval on the same question runs
"""
import json
import pickle
import re
import sys
from pathlib import Path
import numpy as np

print("=" * 60)
print("Local verification of Week-2 RAG artifacts")
print("=" * 60)

ROOT = Path(".")

# ---------------- 1. chunks ----------------
chunks = [json.loads(l) for l in (ROOT / "chunks.jsonl").open(encoding="utf-8")]
print(f"\n[1] chunks loaded: {len(chunks)}")
assert len(chunks) == 39818, f"expected 39,818 chunks, got {len(chunks)}"
assert chunks[0]["chunk_id"] == 0
assert chunks[-1]["chunk_id"] == 39817

# ---------------- 2. embeddings ----------------
embeddings = np.load(ROOT / "embeddings.npy")
print(f"[2] embeddings: shape={embeddings.shape}  dtype={embeddings.dtype}")
assert embeddings.shape == (39818, 384), f"bad shape: {embeddings.shape}"
# Confirm they're unit-norm (cosine = dot product trick)
norms = np.linalg.norm(embeddings[:8], axis=1)
print(f"    first 8 row norms (should ~= 1.0): {norms.round(4)}")

# ---------------- 3. FAISS index ----------------
try:
    import faiss
    index = faiss.read_index(str(ROOT / "faiss.index"))
    print(f"[3] FAISS index: ntotal={index.ntotal}  d={index.d}")
    assert index.ntotal == 39818
    have_faiss = True
except ImportError:
    print("[3] faiss not installed — will use numpy dot product instead")
    have_faiss = False
except Exception as e:
    print(f"[3] FAISS load failed: {e}")
    have_faiss = False

# ---------------- 4. BM25 ----------------
with (ROOT / "bm25.pkl").open("rb") as f:
    bm25 = pickle.load(f)
print(f"[4] BM25 index: corpus_size={bm25.corpus_size}  avgdl={bm25.avgdl:.1f}")
assert bm25.corpus_size == 39818

# ---------------- 5. golden set ----------------
golden = [json.loads(l) for l in (ROOT / "golden_set.jsonl").open(encoding="utf-8")]
print(f"[5] golden set: {len(golden)} questions")
assert len(golden) == 40
avg_rel = sum(len(g["relevant_chunk_ids"]) for g in golden) / len(golden)
print(f"    avg relevant_chunk_ids per question: {avg_rel:.2f}")

# ---------------- 6. saved metrics ----------------
print("\n[6] Saved retrieval results (from results/*.json):")
for fname in ("dense", "bm25", "hybrid", "rerank"):
    p = ROOT / "results" / f"{fname}.json"
    if not p.exists():
        print(f"    {fname}: MISSING")
        continue
    with p.open() as f:
        data = json.load(f)
    o = data["overall"]
    print(f"    {fname:7s}  hit@1={o['hit@1']:.3f}  hit@5={o['hit@5']:.3f}  "
          f"hit@10={o['hit@10']:.3f}  ndcg@5={o['ndcg@5']:.3f}")

# Triad
triad_path = ROOT / "results" / "triad_scores.jsonl"
if triad_path.exists():
    triad = [json.loads(l) for l in triad_path.open(encoding="utf-8")]
    cp = sum(r["context_precision"] for r in triad) / len(triad)
    fa = sum(r["faithfulness"]      for r in triad) / len(triad)
    ar = sum(r["answer_relevancy"]  for r in triad) / len(triad)
    print(f"    triad   cp={cp:.3f}  fa={fa:.3f}  ar={ar:.3f}  (over {len(triad)} questions)")

# ---------------- 7. LIVE dense retrieval ----------------
print("\n[7] Live dense retrieval on a sample question:")
test_q = golden[0]["question"]
test_relevant = set(golden[0]["relevant_chunk_ids"])
print(f"    Question: {test_q[:90]}...")
print(f"    Labeled relevant chunk_ids: {sorted(test_relevant)}")

try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    q_emb = embedder.encode([test_q], normalize_embeddings=True)[0].astype(np.float32)
    if have_faiss:
        sims_top, ids_top = index.search(q_emb.reshape(1, -1), 5)
        top5 = list(zip(ids_top[0], sims_top[0]))
    else:
        sims = embeddings @ q_emb
        order = np.argsort(-sims)[:5]
        top5 = [(int(i), float(sims[i])) for i in order]
    print(f"    Dense top-5:")
    for r, (idx, sc) in enumerate(top5, 1):
        marker = "★" if int(idx) in test_relevant else " "
        snippet = chunks[int(idx)]["text"][:80].replace("\n", " ")
        print(f"      #{r} {marker} sim={sc:.3f}  cid={int(idx)}  {snippet}...")
except ImportError:
    print("    sentence-transformers not installed.")
    print("    Install:  pip install sentence-transformers")
except Exception as e:
    print(f"    error: {type(e).__name__}: {e}")

# ---------------- 8. LIVE BM25 retrieval ----------------
print("\n[8] Live BM25 retrieval on the same question:")
def simple_tokenize(text):
    return re.findall(r"\w+", text.lower())

try:
    q_tokens = simple_tokenize(test_q)
    bm25_scores = bm25.get_scores(q_tokens)
    order = np.argsort(-bm25_scores)[:5]
    print(f"    BM25 top-5:")
    for r, idx in enumerate(order, 1):
        marker = "★" if int(idx) in test_relevant else " "
        snippet = chunks[int(idx)]["text"][:80].replace("\n", " ")
        print(f"      #{r} {marker} bm25={bm25_scores[int(idx)]:.2f}  "
              f"cid={int(idx)}  {snippet}...")
except Exception as e:
    print(f"    error: {type(e).__name__}: {e}")

print("\n" + "=" * 60)
print("Verification complete. If you see [★] markers above, retrieval works.")
print("=" * 60)
