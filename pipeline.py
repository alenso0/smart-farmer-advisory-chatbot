"""
pipeline.py  —  Person 3
Master orchestrator: connects retrieval → LLM → safety into one clean function.
This is the single entry point for the entire advisory system.
"""

from llm.language_utils import process_query
from llm.context_builder import build_context
from llm.llm_client import generate_response
from llm.prompts import FALLBACK_RESPONSES
from retrieval.retrieval import retrieve
from weather.weather import get_weather
from safety.hallucination_control import validate_response, confidence_score

# ─────────────────────────────────────────────
# Post-processing: strip fallback phrases that
# the LLM incorrectly appends after real content
# ─────────────────────────────────────────────

FALLBACK_PHRASES = [
    "Maafi kijiye, is vishay mein mujhe sahi jaankari nahi hai",
    "Maafi kijiye, is prashn ka sahi jawab",
    "Maafi kijiye",
    "I don't have enough information on this topic",
    "I was unable to find sufficient information",
    "Please contact your local agriculture center",
    "Please contact your nearest Krishi Vigyan Kendra",
    "Kripya nazdiki krishi kendra se sampark karein",
    "Kripya apne nazdiki Krishi Vigyan Kendra",
]


def clean_response(response: str) -> str:
    """Remove fallback phrases that the LLM appends incorrectly after real content."""
    for phrase in FALLBACK_PHRASES:
        idx = response.find(phrase)
        if idx > 100:  # Only strip if it appears after real content (>100 chars)
            response = response[:idx].rstrip(" \n.,-")
            print(f"[pipeline] Cleaned trailing fallback phrase: '{phrase[:40]}...'")
    return response


def run_pipeline(query: str, location: str = "Delhi") -> dict:
    """
    End-to-end advisory pipeline.

    Args:
        query:    Raw user question (Hindi / English / Hinglish)
        location: City name for weather context

    Returns:
        {
            "query":            str,   # original query
            "cleaned_query":    str,   # after normalization
            "language":         str,   # hi / en / hinglish
            "response":         str,   # final advisory text
            "confidence_tier":  str,   # HIGH / MEDIUM / LOW / FALLBACK
            "confidence_score": float,
            "verification":     str,   # SUPPORTED / UNSUPPORTED / SKIPPED
            "weather":          dict,  # weather data used
            "retrieved_docs":   list,  # top docs used
        }
    """
    print(f"\n{'='*60}")
    print(f"  PIPELINE START")
    print(f"  Query: {query[:60]}")
    print(f"  Location: {location}")
    print(f"{'='*60}")

    # ── Step 1: Process query (language detection + normalization) ──
    cleaned_query, language = process_query(query)
    print(f"[pipeline] Language: {language} | Cleaned: {cleaned_query[:50]}")

    # ── Step 2: Fetch weather ─────────────────────────────────────
    weather = get_weather(location)

    # ── Step 3: Retrieve relevant documents ───────────────────────
    retrieved_docs = retrieve(cleaned_query)
    print(f"[pipeline] Retrieved {len(retrieved_docs)} documents")

    # ── Early exit: no docs at all → fallback immediately ─────────
    if not retrieved_docs:
        tier, score = confidence_score(retrieved_docs)
        fallback = FALLBACK_RESPONSES.get(language, FALLBACK_RESPONSES["en"])
        print(f"[pipeline] No documents retrieved → FALLBACK")
        return {
            "query": query,
            "cleaned_query": cleaned_query,
            "language": language,
            "response": fallback,
            "confidence_tier": "FALLBACK",
            "confidence_score": 0.0,
            "verification": "SKIPPED",
            "weather": weather,
            "retrieved_docs": [],
        }

    # ── Step 4: Build context (prompt assembly) ───────────────────
    system_prompt, user_prompt = build_context(
        query=cleaned_query,
        retrieved_docs=retrieved_docs,
        weather=weather,
        language=language,
    )

    # ── Step 5: Generate LLM response ────────────────────────────
    raw_response = generate_response(system_prompt, user_prompt)

    # ── Guard: if LLM call failed, return fallback immediately ───
    if raw_response is None:
        print("[pipeline] ⚠️  LLM call failed — returning fallback")
        fallback = FALLBACK_RESPONSES.get(language, FALLBACK_RESPONSES["en"])
        return {
            "query": query,
            "cleaned_query": cleaned_query,
            "language": language,
            "response": fallback,
            "confidence_tier": "FALLBACK",
            "confidence_score": 0.0,
            "verification": "LLM_ERROR",
            "weather": weather,
            "retrieved_docs": retrieved_docs[:3],
        }

    print(f"[pipeline] LLM response generated ({len(raw_response)} chars)")

    # ── Step 6: Hallucination control (3-layer validation) ────────
    safety_result = validate_response(
        response=raw_response,
        retrieved_docs=retrieved_docs,
        language=language,
    )

    # ── Assemble final result ─────────────────────────────────────
    result = {
        "query": query,
        "cleaned_query": cleaned_query,
        "language": language,
        "response": clean_response(safety_result["final_response"]),
        "confidence_tier": safety_result["confidence_tier"],
        "confidence_score": safety_result["confidence_score"],
        "verification": safety_result["verification"],
        "weather": weather,
        "retrieved_docs": retrieved_docs[:3],
    }

    print(f"[pipeline] ✅ Done — tier={result['confidence_tier']}, "
          f"score={result['confidence_score']:.2f}")
    print(f"{'='*60}\n")

    return result
