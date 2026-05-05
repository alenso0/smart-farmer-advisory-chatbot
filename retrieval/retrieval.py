"""
retrieval/retrieval.py  —  Person 1 (real FAISS implementation)
Ported from NLP PROJECT P1/retrieval.py into the main package.
Uses the real FAISS index built from 10 ICAR PDFs (530+ chunks).
"""

import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# Paths (relative to this file)
# ─────────────────────────────────────────────

_HERE = Path(__file__).parent
_IDX_BIN = _HERE / "faiss_index.bin"
_META_PATH = _HERE / "faiss_meta.json"
_MODEL = "intfloat/multilingual-e5-base"

# ─────────────────────────────────────────────
# Retrieval threshold (PRD §4.2.5)
# Chunks below this score are discarded.
# ─────────────────────────────────────────────

SIMILARITY_THRESHOLD = 0.45

# ─────────────────────────────────────────────
# Domain filter — reject non-agricultural queries
# before hitting FAISS (saves compute)
# ─────────────────────────────────────────────

AGRI_KEYWORDS = [
    "wheat", "rice", "maize", "crop", "disease", "pest",
    "fertilizer", "soil", "irrigation", "mustard", "chickpea",
    "fungal", "blight", "rust", "nutrient", "nitrogen",
    "potassium", "phosphorus", "zinc", "urea", "seed",
    "sowing", "harvesting", "yield", "weed", "insect",
    "spray", "fungicide", "pesticide", "leaf", "leaves",
    "root", "stem", "grain", "paddy", "corn",
    # Hinglish terms
    "gehu", "gehun", "chawal", "dhan", "makka", "makki",
    "sarson", "chana", "fasal", "kheti", "khet",
    "khad", "urvarak", "keede", "kide", "bimari", "rog",
    "sinchai", "paani", "patte", "peele", "dawaai",
    "mitti", "zameen", "kisan", "krishi",
]


def is_agri_query(query: str) -> bool:
    """Check if query is agriculture-related."""
    q = query.lower()
    return any(word in q for word in AGRI_KEYWORDS)


# ─────────────────────────────────────────────
# Lazy-loaded globals
# ─────────────────────────────────────────────

_index = None
_meta = None
_embed_model = None


def _load():
    """Lazy-load FAISS index, metadata, and embedding model."""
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


def _embed_query(query: str) -> np.ndarray:
    """Embed a query using the E5 'query: ' prefix convention."""
    return _embed_model.encode(
        ["query: " + query.strip()],
        normalize_embeddings=True,
    ).astype("float32")


# ─────────────────────────────────────────────
# Main retrieval function (PRD contract)
# ─────────────────────────────────────────────

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Retrieve top-k relevant agricultural documents for a query.

    Input:  cleaned query string
    Output: list of dicts with text, score, crop, category, source, chunk_id
    Threshold: chunks with score < 0.45 are discarded
    Returns empty list if no chunk exceeds threshold or query is off-topic.
    """
    if not query or not query.strip():
        return []

    # Domain filter — reject non-agricultural queries
    if not is_agri_query(query):
        print(f"[retrieval] Off-topic query rejected: {query[:50]}")
        return []

    _load()

    # Embed the query
    q_vec = _embed_query(query)

    # Search FAISS (over-fetch then filter)
    k_search = min(top_k * 3, _index.ntotal)
    scores, indices = _index.search(q_vec, k=k_search)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        score = float(score)

        # Threshold filter
        if score < SIMILARITY_THRESHOLD:
            continue

        m = _meta[idx]
        results.append({
            "text": m["text"],
            "score": round(score, 4),
            "crop": m["crop"],
            "category": m["category"],
            "source": m["source"],
            "chunk_id": m["chunk_id"],
        })

        if len(results) >= top_k:
            break

    print(f"[retrieval] Query: '{query[:40]}' → {len(results)} docs returned")
    return results
