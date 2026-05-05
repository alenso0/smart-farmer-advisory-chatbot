"""
PERSON 1 — STEP 2: DATA PREPROCESSING
=========================================
Clean → Chunk (300-400 tokens, 50-token overlap) → Deduplicate

Input  : nlp_project/data/raw_texts/*.txt       (from Step 1)
Output : nlp_project/data/clean_corpus/         (chunk .txt files)
         nlp_project/data/metadata.json          (all chunk metadata)

HOW TO RUN:
    cd nlp_project
    python step2_preprocessing.py
"""

import re
import json
import hashlib
from pathlib import Path
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(".")
RAW_DIR      = BASE_DIR / "data" / "raw_texts"
CORPUS_DIR   = BASE_DIR / "data" / "clean_corpus"
META_OUT     = BASE_DIR / "data" / "metadata.json"
LOG_PATH     = BASE_DIR / "data" / "extraction_log.json"
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

# ── CHUNKING SETTINGS ─────────────────────────────────────────────────────────
TARGET_WORDS  = 280    # ~350 tokens  (1 token ≈ 0.75 words)
OVERLAP_WORDS = 38     # ~50 tokens overlap between chunks
MIN_WORDS     = 40     # discard chunks shorter than this


# ─────────────────────────────────────────────────────────────────────────────
# CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Remove typical noise from academic/ICAR PDFs:
    - Page markers added in Step 1
    - Page numbers (standalone lines like "42", "Page 3")
    - Figure/Table captions
    - Reference entries (e.g. [1] Author, 2020)
    - DOI lines, URL lines
    - Excessive whitespace
    """
    lines = text.split("\n")
    kept  = []

    for line in lines:
        s = line.strip()

        # Skip blank
        if not s:
            kept.append("")
            continue

        # Skip our own PAGE markers
        if re.match(r"^--- PAGE \d+ ---$", s):
            continue

        # Skip standalone page numbers: "42", "- 42 -", "Page 42"
        if re.match(r"^[-–\s]*\d{1,3}[-–\s]*$", s):
            continue
        if re.match(r"^[Pp]age\s+\d+", s):
            continue

        # Skip Figure / Table captions
        if re.match(r"^(Fig(ure)?\.?|Table|Plate|Scheme)\s*[\d\.]+", s, re.I):
            continue

        # Skip reference list lines: "[1] Smith..." or "1. Smith..."
        if re.match(r"^\[?\d{1,3}\]?[\.\s]+[A-Z][a-z]", s):
            continue

        # Skip DOI / URL lines
        if re.match(r"^(doi|DOI|http|www\.|©|Copyright)", s):
            continue

        # Drop non-ASCII characters (handles garbled PDF encoding)
        s = s.encode("ascii", "ignore").decode("ascii")

        # Collapse multiple spaces
        s = re.sub(r" {2,}", " ", s)

        if s:
            kept.append(s)

    result = "\n".join(kept)
    result = re.sub(r"\n{3,}", "\n\n", result)   # max 2 consecutive blank lines
    return result.strip()


# ─────────────────────────────────────────────────────────────────────────────
# CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """Simple sentence splitter — splits on '. ', '.\n', '!', '?'."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(text: str) -> list[str]:
    """
    Paragraph-aware sliding-window chunker.
    Never splits mid-sentence.
    Uses 50-token (~38-word) overlap between consecutive chunks.
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buffer: list[str] = []   # word list for current chunk

    for para in paragraphs:
        sentences = split_sentences(para)

        for sent in sentences:
            words = sent.split()

            # If adding this sentence would exceed target, flush
            if buffer and len(buffer) + len(words) > TARGET_WORDS:
                chunks.append(" ".join(buffer))
                # Keep last OVERLAP_WORDS words for continuity
                buffer = buffer[-OVERLAP_WORDS:]

            buffer.extend(words)

    if buffer:
        chunks.append(" ".join(buffer))

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# DEDUPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 58)
    print("  STEP 2 — PREPROCESSING")
    print("=" * 58)

    # Load extraction log for crop/category metadata
    meta_lookup = {}
    if LOG_PATH.exists():
        for entry in json.loads(LOG_PATH.read_text()):
            if entry.get("status") == "success":
                meta_lookup[entry["stem"]] = entry

    raw_files = list(RAW_DIR.glob("*.txt"))
    print(f"  Raw files found: {len(raw_files)}\n")

    if not raw_files:
        print("  ❌  Run Step 1 first!")
        return

    all_meta    = []
    seen_hashes = set()
    total_chunks = 0
    total_dups   = 0

    for raw_path in tqdm(raw_files, desc="Processing"):
        stem    = raw_path.stem
        src     = meta_lookup.get(stem, {})
        crop    = src.get("crop",     "unknown")
        cat     = src.get("category", "general")
        lang    = src.get("language", "en")
        fname   = src.get("filename", stem + ".pdf")

        raw_text = raw_path.read_text(encoding="utf-8")
        cleaned  = clean_text(raw_text)
        chunks   = chunk_document(cleaned)

        doc_chunks = 0
        for i, chunk in enumerate(chunks):
            word_count = len(chunk.split())
            if word_count < MIN_WORDS:
                continue                        # too short → skip

            h = sha256(chunk)
            if h in seen_hashes:
                total_dups += 1
                continue                        # duplicate → skip
            seen_hashes.add(h)

            chunk_id = f"{stem}_c{i:04d}"
            # Save individual chunk file
            (CORPUS_DIR / f"{chunk_id}.txt").write_text(chunk, encoding="utf-8")

            all_meta.append({
                "chunk_id"    : chunk_id,
                "text"        : chunk,
                "crop"        : crop,
                "category"    : cat,
                "source"      : fname,
                "language"    : lang,
                "word_count"  : word_count,
                "token_approx": int(word_count / 0.75),
                "hash"        : h,
            })
            doc_chunks  += 1
            total_chunks += 1

        print(f"  {stem[:40]:<40} → {doc_chunks} chunks")

    # Save metadata
    META_OUT.write_text(
        json.dumps(all_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n{'='*58}")
    print(f"  ✅  Total chunks saved : {total_chunks}")
    print(f"  🗑️   Duplicates removed : {total_dups}")
    print(f"  📁  Chunks in          : data/clean_corpus/")
    print(f"  📄  Metadata           : data/metadata.json")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
