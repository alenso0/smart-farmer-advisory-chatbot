"""
PERSON 1 — STEP 3: EMBEDDING PIPELINE
=========================================
Embeds all clean chunks using intfloat/multilingual-e5-base.
Handles Hindi + English in ONE vector space — no translation needed.

Input  : nlp_project/data/metadata.json      (from Step 2)
Output : nlp_project/data/embeddings.npy     (float32 array, shape [N, 768])
         nlp_project/data/metadata_idx.json  (metadata with vector row index)

HOW TO RUN:
    cd nlp_project
    pip install sentence-transformers torch numpy tqdm
    python step3_embedding.py

NOTE:
    First run downloads ~1.1 GB (multilingual-e5-base model).
    CPU  → ~10–20 min for 600 chunks
    GPU  → ~1–2 min
"""

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(".")
META_IN     = BASE_DIR / "data" / "metadata.json"
EMBED_OUT   = BASE_DIR / "data" / "embeddings.npy"
META_IDX    = BASE_DIR / "data" / "metadata_idx.json"

# ── MODEL ─────────────────────────────────────────────────────────────────────
MODEL_NAME  = "intfloat/multilingual-e5-base"   # 768-dim, ~1.1 GB download
BATCH_SIZE  = 32    # lower to 8 or 16 if you get memory errors on CPU


def add_passage_prefix(texts: list[str]) -> list[str]:
    """
    E5 models REQUIRE prefixes — without them similarity drops 15-20%.
    Documents in corpus  →  "passage: <text>"
    User queries         →  "query: <text>"   (done in retrieval.py)
    """
    return ["passage: " + t for t in texts]


def embed_batches(model, texts: list[str]) -> np.ndarray:
    """Embed in batches, return shape (N, 768) float32 array."""
    all_vecs = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="  Embedding batches"):
        batch = texts[i : i + BATCH_SIZE]
        vecs  = model.encode(
            batch,
            normalize_embeddings=True,   # L2-norm → cosine = dot product
            show_progress_bar=False,
        )
        all_vecs.append(vecs)
    return np.vstack(all_vecs).astype("float32")


def main():
    print("=" * 58)
    print("  STEP 3 — EMBEDDING PIPELINE")
    print("=" * 58)

    if not META_IN.exists():
        print("  ❌  data/metadata.json not found — run Step 2 first!")
        return

    metadata = json.loads(META_IN.read_text(encoding="utf-8"))
    texts    = [m["text"] for m in metadata]
    print(f"  Chunks to embed : {len(texts)}")
    print(f"  Model           : {MODEL_NAME}")
    print(f"  Batch size      : {BATCH_SIZE}")
    print()

    print("  Loading model (first run downloads ~1.1 GB)...")
    model = SentenceTransformer(MODEL_NAME)
    dim   = model.get_sentence_embedding_dimension()
    print(f"  ✅  Model loaded — embedding dim = {dim}\n")

    prefixed = add_passage_prefix(texts)
    embeddings = embed_batches(model, prefixed)
    print(f"\n  Embeddings shape : {embeddings.shape}")

    # Save embeddings
    np.save(EMBED_OUT, embeddings)
    print(f"  ✅  Saved → data/embeddings.npy")

    # Tag each metadata row with its vector index
    for i, row in enumerate(metadata):
        row["vector_idx"] = i
    META_IDX.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  ✅  Saved → data/metadata_idx.json")

    # Sanity check: self-similarity of first vector should be ~1.0
    self_sim = float(np.dot(embeddings[0], embeddings[0]))
    print(f"\n  Sanity check — self-similarity[0]: {self_sim:.4f}  (expected ~1.0)")

    if abs(self_sim - 1.0) < 0.01:
        print("  ✅  Embeddings are properly L2-normalised")
    else:
        print("  ⚠️   Normalisation may have failed — check model output")

    print(f"\n{'='*58}")
    print("  STEP 3 COMPLETE")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
