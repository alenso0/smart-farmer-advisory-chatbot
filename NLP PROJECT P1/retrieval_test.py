"""
PERSON 1 — RETRIEVAL TEST SUITE
=================================
20 queries covering your actual 10 PDFs:
  - Wheat (disease, nutrient, pest)
  - Rice  (disease, pest, general)
  - Maize (disease, pest, general)
  - Hinglish queries
  - Off-topic queries (must return empty — tests threshold)

HOW TO RUN (after all 4 steps complete):
    cd nlp_project
    python retrieval_test.py

PASS criteria:
  ✅ PASS  — agri query returned ≥ 1 result with score ≥ 0.45
  ✅ PASS  — off-topic query correctly returned []
  ⚠️  WARN  — agri query returned [] → corpus gap for that topic
  ❌ FAIL  — off-topic query returned results → threshold too low
"""

from retrieval import retrieve

# (query, expected_crop_hint, should_return_results)
TEST_CASES = [

    # ── WHEAT (3 papers in your corpus) ──────────────────────────────────────
    ("wheat yellow rust brown rust disease treatment",
     "wheat", True),

    ("wheat stem rust leaf rust Puccinia fungus",
     "wheat", True),

    ("wheat bio-fortification zinc iron micronutrient agronomic",
     "wheat", True),

    ("wheat nitrogen phosphorus fertilizer dose",
     "wheat", True),

    # ── RICE (3 papers in your corpus) ───────────────────────────────────────
    ("rice blast disease Magnaporthe oryzae fungal",
     "rice",  True),

    ("paddy brown spot Helminthosporium disease management",
     "rice",  True),

    ("rice pest stem borer yellow borer control",
     "rice",  True),

    ("rice transplanting seedling water level irrigation",
     "rice",  True),

    # ── MAIZE (3 papers in your corpus) ──────────────────────────────────────
    ("maize fall armyworm Spodoptera frugiperda pest",
     "maize", True),

    ("corn stalk rot Fusarium disease symptoms control",
     "maize", True),

    ("maize zinc deficiency white stripe interveinal chlorosis",
     "maize", True),

    # ── GENERAL / MIXED ───────────────────────────────────────────────────────
    ("crop disease management integrated pest control",
     "general", True),

    ("agronomic practices yield improvement cereal crops",
     "general", True),

    # ── HINGLISH QUERIES (critical multilingual test) ─────────────────────────
    ("gehu mein peele patte kyun hote hain disease",
     "wheat", True),

    ("chawal ki fasal mein kide aur rog ka ilaj",
     "rice",  True),

    ("makke mein keede pest control spray kab karein",
     "maize", True),

    ("gehu ko kitna urvarak khad dena chahiye",
     "wheat", True),

    # ── OFF-TOPIC (MUST return []) ─────────────────────────────────────────────
    ("best smartphone to buy 2024 amazon flipkart",
     None, False),

    ("cricket world cup IPL match schedule today",
     None, False),

    ("how to make biryani recipe steps cooking",
     None, False),
]


def run():
    print("=" * 68)
    print("  RETRIEVAL TEST SUITE — 20 Queries")
    print("=" * 68)

    passed = 0
    warned = 0
    failed = 0

    for i, (query, crop_hint, should_have_results) in enumerate(TEST_CASES, 1):
        docs = retrieve(query, top_k=5)
        got_results = len(docs) > 0

        if should_have_results and got_results:
            top     = docs[0]
            ok_thr  = top["score"] >= 0.45
            status  = "✅ PASS" if ok_thr else "❌ FAIL (score < 0.45)"
            note    = f"score={top['score']:.3f}  crop={top['crop']}  cat={top['category']}"
            if ok_thr:
                passed += 1
            else:
                failed += 1

        elif should_have_results and not got_results:
            status = "⚠️  WARN (no result — corpus gap?)"
            note   = "Add more PDFs covering this topic"
            warned += 1

        elif not should_have_results and not got_results:
            status = "✅ PASS (correctly empty)"
            note   = "Off-topic correctly rejected"
            passed += 1

        else:
            status = "❌ FAIL (off-topic returned results!)"
            note   = f"score={docs[0]['score']:.3f} — lower threshold or check corpus"
            failed += 1

        print(f"\n  [{i:02d}] {status}")
        print(f"        Q: {query[:62]}")
        print(f"        → {note}")

    print(f"\n{'='*68}")
    print(f"  RESULTS : {passed} passed  |  {warned} warnings  |  {failed} failed")

    if failed == 0 and warned == 0:
        print("  🎉  All 20 tests passed — retrieval system is ready for P2 & P3!")
    elif failed == 0:
        print("  ⚠️   Warnings only — add more PDFs for those crops/topics.")
    else:
        print("  ❌  Failures found — check threshold (0.45) and embedding pipeline.")
    print(f"{'='*68}\n")


if __name__ == "__main__":
    run()
