"""
safety/hallucination_control.py  —  Person 3
3-layer hallucination control system + confidence scoring.

Layer 1: Retrieval confidence gating (score thresholds)
Layer 2: 2-pass LLM verification (via llm_client.verify_response)
Layer 3: Fallback response in Hindi/English
"""

from llm.llm_client import verify_response
from llm.prompts import FALLBACK_RESPONSES

# ─────────────────────────────────────────────
# Confidence Thresholds (from PRD §4.4)
# ─────────────────────────────────────────────

THRESHOLD_HIGH = 0.85
THRESHOLD_MEDIUM = 0.60
THRESHOLD_LOW = 0.50


# ─────────────────────────────────────────────
# Layer 1: Confidence Scoring
# ─────────────────────────────────────────────

def confidence_score(retrieved_docs: list[dict]) -> tuple[str, float]:
    """
    Compute confidence tier from the best retrieval score.

    Returns:
        (tier, score) where tier ∈ {HIGH, MEDIUM, LOW, FALLBACK}
    """
    if not retrieved_docs:
        return "FALLBACK", 0.0

    top_score = max(doc.get("score", 0.0) for doc in retrieved_docs)

    if top_score >= THRESHOLD_HIGH:
        return "HIGH", top_score
    elif top_score >= THRESHOLD_MEDIUM:
        return "MEDIUM", top_score
    elif top_score >= THRESHOLD_LOW:
        return "LOW", top_score
    else:
        return "FALLBACK", top_score


# ─────────────────────────────────────────────
# Layers 2 + 3: Full Validation Pipeline
# ─────────────────────────────────────────────

def validate_response(
    response: str,
    retrieved_docs: list[dict],
    language: str = "en",
) -> dict:
    """
    Runs the 3-layer hallucination control pipeline.

    Args:
        response:       Raw LLM-generated advisory text
        retrieved_docs: Documents used to generate the response
        language:       'hi', 'en', or 'hinglish'

    Returns:
        {
            "is_safe":           bool,
            "confidence_tier":   str,    # HIGH / MEDIUM / LOW / FALLBACK
            "confidence_score":  float,
            "verification":      str,    # SUPPORTED / UNSUPPORTED / SKIPPED
            "final_response":    str,    # original response or fallback
        }
    """
    # ── Layer 1: Confidence gating ───────────────────
    tier, score = confidence_score(retrieved_docs)

    if tier == "FALLBACK":
        print("[safety] Layer 1 triggered — no confident docs → fallback")
        return {
            "is_safe": False,
            "confidence_tier": "FALLBACK",
            "confidence_score": score,
            "verification": "SKIPPED",
            "final_response": FALLBACK_RESPONSES.get(
                language, FALLBACK_RESPONSES["en"]
            ),
        }

    # ── Layer 2: 2-pass LLM verification (LOW / MEDIUM only) ──
    verification = "SKIPPED"

    if tier in ("LOW", "MEDIUM"):
        print(f"[safety] Layer 2 — verifying {tier}-confidence response...")
        try:
            is_supported = verify_response(response, retrieved_docs)
            verification = "SUPPORTED" if is_supported else "UNSUPPORTED"
        except Exception as e:
            print(f"[safety] Verifier error: {e}")
            verification = "UNSUPPORTED"  # fail-safe

        # ── Layer 3: Fallback if unsupported ─────────
        if verification == "UNSUPPORTED":
            print("[safety] Layer 3 triggered — response unsupported → fallback")
            return {
                "is_safe": False,
                "confidence_tier": tier,
                "confidence_score": score,
                "verification": verification,
                "final_response": FALLBACK_RESPONSES.get(
                    language, FALLBACK_RESPONSES["en"]
                ),
            }

    # ── HIGH confidence or verified → pass through ───
    print(f"[safety] ✅ Response approved — tier={tier}, verification={verification}")
    return {
        "is_safe": True,
        "confidence_tier": tier,
        "confidence_score": score,
        "verification": verification,
        "final_response": response,
    }
