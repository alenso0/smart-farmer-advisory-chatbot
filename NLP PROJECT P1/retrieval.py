import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ── PATHS ─────────────────────────────────────────────────────────────────────
_HERE      = Path(__file__).parent
_IDX_BIN   = _HERE / "faiss_index" / "faiss_index.bin"
_META_PATH = _HERE / "faiss_index" / "faiss_meta.json"
_MODEL     = "intfloat/multilingual-e5-base"

# ── THRESHOLD (FIXED) ─────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.82   # 🔥 CRITICAL FIX

# ── LAZY LOAD ────────────────────────────────────────────────────────────────
_index       = None
_meta        = None
_embed_model = None


def _load():
    global _index, _meta, _embed_model

    if _index is None:
        print("[retrieval] Loading FAISS index...")
        _index = faiss.read_index(str(_IDX_BIN))
        print(f"[retrieval]  → {_index.ntotal} vectors loaded")

    if _meta is None:
        _meta = json.loads(_META_PATH.read_text(encoding="utf-8"))

    if _embed_model is None:
        print(f"[retrieval] Loading embedding model: {_MODEL}")
        _embed_model = SentenceTransformer(_MODEL)
        print("[retrieval]  → Model ready")


# ── DOMAIN FILTER (NEW) ───────────────────────────────────────────────────────
AGRI_KEYWORDS = [
    "wheat", "rice", "maize", "crop", "disease", "pest",
    "fertilizer", "soil", "irrigation",
    "gehu", "chawal", "makka", "fasal", "kheti"
]

def is_agri_query(query: str) -> bool:
    q = query.lower()
    return any(word in q for word in AGRI_KEYWORDS)


# ── EMBEDDING ────────────────────────────────────────────────────────────────
def _embed_query(query: str) -> np.ndarray:
    return _embed_model.encode(
        ["query: " + query.strip()],   # ✅ correct for E5
        normalize_embeddings=True
    ).astype("float32")


# ── MAIN FUNCTION ────────────────────────────────────────────────────────────
def retrieve(query: str, top_k: int = 5) -> list[dict]:

    if not query or not query.strip():
        return []

    # 🚨 DOMAIN CHECK (NEW)
    if not is_agri_query(query):
        return []

    _load()

    # Embed query
    q_vec = _embed_query(query)

    # Search
    k_search = min(top_k * 3, _index.ntotal)
    scores, indices = _index.search(q_vec, k=k_search)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        score = float(score)

        # 🚨 THRESHOLD FILTER
        if score < SIMILARITY_THRESHOLD:
            continue

        m = _meta[idx]

        results.append({
            "text"    : m["text"],
            "score"   : round(score, 4),
            "crop"    : m["crop"],
            "category": m["category"],
            "source"  : m["source"],
            "chunk_id": m["chunk_id"],
        })

        if len(results) >= top_k:
            break

    return results