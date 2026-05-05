"""
PERSON 1 — STEP 4: VECTOR DATABASE (FAISS)
============================================
Builds a FAISS IndexFlatIP from the embeddings.
Inner Product on L2-normalised vectors = cosine similarity.

Input  : nlp_project/data/embeddings.npy
         nlp_project/data/metadata_idx.json
Output : nlp_project/faiss_index/faiss_index.bin
         nlp_project/faiss_index/faiss_meta.json

HOW TO RUN:
    cd nlp_project
    pip install faiss-cpu numpy
    python step4_vector_db.py

WHY IndexFlatIP?
  - Exact search (no approximation loss)
  - ~600 vectors is tiny — speed is not a concern
  - Inner product on normalised vectors = cosine similarity
"""

import json
import numpy as np
import faiss
from pathlib import Path

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(".")
EMBED_PATH = BASE_DIR / "data" / "embeddings.npy"
META_PATH  = BASE_DIR / "data" / "metadata_idx.json"
IDX_DIR    = BASE_DIR / "faiss_index"
IDX_BIN    = IDX_DIR  / "faiss_index.bin"
IDX_META   = IDX_DIR  / "faiss_meta.json"
IDX_DIR.mkdir(parents=True, exist_ok=True)


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim   = embeddings.shape[1]       # 768 for e5-base
    index = faiss.IndexFlatIP(dim)    # cosine similarity via inner product
    index.add(embeddings)             # add all vectors in one shot
    return index


def main():
    print("=" * 58)
    print("  STEP 4 — VECTOR DATABASE (FAISS)")
    print("=" * 58)

    if not EMBED_PATH.exists():
        print("  ❌  data/embeddings.npy not found — run Step 3 first!")
        return

    # Load
    embeddings = np.load(EMBED_PATH).astype("float32")
    metadata   = json.loads(META_PATH.read_text(encoding="utf-8"))
    print(f"  Embeddings shape : {embeddings.shape}")
    print(f"  Metadata rows    : {len(metadata)}")

    assert len(metadata) == embeddings.shape[0], \
        f"❌  Mismatch: {len(metadata)} meta rows vs {embeddings.shape[0]} vectors"

    # Build index
    print("\n  Building FAISS IndexFlatIP...")
    index = build_index(embeddings)
    print(f"  ✅  Index built — {index.ntotal} vectors, dim={embeddings.shape[1]}")

    # Save index
    faiss.write_index(index, str(IDX_BIN))
    print(f"  ✅  Saved → faiss_index/faiss_index.bin")

    # Save slim metadata sidecar (only what retrieval.py needs)
    slim = [
        {
            "chunk_id": m["chunk_id"],
            "text"    : m["text"],
            "crop"    : m["crop"],
            "category": m["category"],
            "source"  : m["source"],
            "language": m["language"],
        }
        for m in metadata
    ]
    IDX_META.write_text(
        json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  ✅  Saved → faiss_index/faiss_meta.json")

    # ── Round-trip verification ──────────────────────────────────────────────
    print("\n  Verifying round-trip load...")
    idx2   = faiss.read_index(str(IDX_BIN))
    meta2  = json.loads(IDX_META.read_text())
    print(f"  Loaded index : {idx2.ntotal} vectors")
    print(f"  Loaded meta  : {len(meta2)} rows")

    # Self-retrieval test: query with first vector, should get itself back at rank 1
    q_vec              = embeddings[0:1]
    scores, ids        = idx2.search(q_vec, k=3)
    print(f"\n  Self-retrieval test (first chunk):")
    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
        print(f"    Rank {rank} : chunk_id={meta2[idx]['chunk_id'][:40]}  "
              f"score={score:.4f}  crop={meta2[idx]['crop']}")

    if ids[0][0] == 0:
        print("  ✅  Self-retrieval passed (rank 1 = itself)")
    else:
        print("  ⚠️   Unexpected rank — check embeddings")

    print(f"\n{'='*58}")
    print("  STEP 4 COMPLETE — FAISS index ready")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
