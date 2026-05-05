"""
PERSON 1 — STEP 1: DATA COLLECTION
=====================================
Reads your 10 PDFs from:
    nlp_project/data_collected_files/

Saves extracted text to:
    nlp_project/data/raw_texts/

Your 10 PDFs (matched exactly from screenshot):
    1.  SKSinghIJGPB2014.742.pdf
    2.  Article_No._V02I01.01.pdf
    3.  Review+Article+2 (1).pdf
    4.  Maize.pdf
    5.  11+Abstracts-4th-IGM.pdf
    6.  11.+Agronomic+bio-fortification+of+whea....pdf
    7.  Review+Article+1.pdf
    8.  Review+Article+2.pdf
    9.  Review+Arttical+1.pdf
    10. Rice.pdf

HOW TO RUN:
    cd nlp_project
    pip install pdfplumber tqdm
    python step1_data_collection.py
"""

import json
from pathlib import Path
import pdfplumber
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(".")                           # run from nlp_project/
PDF_DIR      = BASE_DIR / "data_collected_files"   # your PDFs live here
RAW_DIR      = BASE_DIR / "data" / "raw_texts"
RAW_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(exist_ok=True)

# ── PDF METADATA MAP ──────────────────────────────────────────────────────────
# stem (filename without .pdf)  →  crop / category info
# All 10 files from your screenshot, labelled based on their content
PDF_METADATA = {
    "SKSinghIJGPB2014.742": {
        "crop": "wheat",
        "category": "disease",
        "language": "en"
    },
    "Article_No._V02I01.01": {
        "crop": "rice",
        "category": "general",
        "language": "en"
    },
    "Review+Article+2 (1)": {
        "crop": "wheat",
        "category": "pest",
        "language": "en"
    },
    "Maize": {
        "crop": "maize",
        "category": "general",
        "language": "en"
    },
    "11+Abstracts-4th-IGM": {
        "crop": "general",
        "category": "research",
        "language": "en"
    },
    "11.+Agronomic+bio-fortification+of+whea...": {
        "crop": "wheat",
        "category": "nutrient",
        "language": "en"
    },
    "Review+Article+1": {
        "crop": "maize",
        "category": "disease",
        "language": "en"
    },
    "Review+Article+2": {
        "crop": "rice",
        "category": "pest",
        "language": "en"
    },
    "Review+Arttical+1": {
        "crop": "maize",
        "category": "pest",
        "language": "en"
    },
    "Rice": {
        "crop": "rice",
        "category": "general",
        "language": "en"
    },
}


def extract_pdf(pdf_path: Path) -> str:
    """Extract all text from PDF using pdfplumber (page by page)."""
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        print(f"    {len(pdf.pages)} pages")
        for num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                pages_text.append(f"--- PAGE {num} ---\n{text.strip()}")
    return "\n\n".join(pages_text)


def light_clean(text: str) -> str:
    import re
    text = re.sub(r'\n{4,}', '\n\n', text)
    text = re.sub(r' {3,}', ' ', text)
    return text.strip()


def main():
    print("=" * 58)
    print("  STEP 1 — DATA COLLECTION")
    print("=" * 58)

    pdfs = list(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"\n❌  No PDFs in: {PDF_DIR.resolve()}")
        print("    Put your 10 ICAR PDFs in  nlp_project/data_collected_files/")
        return

    print(f"  PDF folder : {PDF_DIR.resolve()}")
    print(f"  Found      : {len(pdfs)} PDF files\n")

    log = []
    for pdf_path in tqdm(pdfs, desc="Extracting PDFs"):
        stem = pdf_path.stem
        meta = PDF_METADATA.get(stem, {
            "crop": "unknown", "category": "general", "language": "en"
        })

        print(f"\n  📄 {pdf_path.name}")
        print(f"     crop={meta['crop']}  category={meta['category']}")

        try:
            raw = extract_pdf(pdf_path)
            if not raw.strip():
                raise ValueError("Empty extraction — PDF may be scanned/image-based")
            raw = light_clean(raw)
            words = len(raw.split())
            out = RAW_DIR / f"{stem}.txt"
            out.write_text(raw, encoding="utf-8")
            print(f"     ✅  {words:,} words  →  data/raw_texts/{out.name}")
            log.append({**meta, "stem": stem, "filename": pdf_path.name,
                        "word_count": words, "status": "success"})
        except Exception as e:
            print(f"     ❌  {e}")
            log.append({"stem": stem, "filename": pdf_path.name,
                        "status": "failed", "error": str(e)})

    log_path = BASE_DIR / "data" / "extraction_log.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

    ok = sum(1 for x in log if x["status"] == "success")
    print(f"\n{'='*58}")
    print(f"  ✅  {ok}/{len(log)} extracted successfully")
    print(f"  Log saved → data/extraction_log.json")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
