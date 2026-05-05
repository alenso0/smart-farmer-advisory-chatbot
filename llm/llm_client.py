"""
llm_client.py  —  Person 2
Calls Gemini API to generate the advisory response.
Also exposes verify_response() for Person 3's hallucination control.
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv

from llm.prompts import VERIFIER_PROMPT, FALLBACK_RESPONSES

load_dotenv()

# ─────────────────────────────────────────────
# Gemini setup
# ─────────────────────────────────────────────

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

_model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",          # free tier, fast
    generation_config=genai.GenerationConfig(
        temperature=0.2,                    # low = factual, consistent
        max_output_tokens=400,              # ~150 words headroom
    ),
)


# ─────────────────────────────────────────────
# Main response generator
# ─────────────────────────────────────────────

def generate_response(system_prompt: str, user_prompt: str) -> str:
    """
    Calls Gemini with the assembled context and returns advisory text.

    Args:
        system_prompt: From build_context() — rules + language instruction
        user_prompt:   From build_context() — query + weather + docs

    Returns:
        Advisory string in Hindi or English.
    """
    try:
        # Gemini doesn't have a separate system role in the basic API,
        # so we prefix the system prompt into the user turn.
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        response = _model.generate_content(full_prompt)
        return response.text.strip()

    except Exception as e:
        print(f"[llm_client] Gemini API error: {e}")
        return FALLBACK_RESPONSES["en"]


# ─────────────────────────────────────────────
# 2-pass verifier (used by Person 3)
# ─────────────────────────────────────────────

def verify_response(response: str, retrieved_docs: list[dict]) -> bool:
    """
    Asks Gemini to verify if the response is grounded in the retrieved docs.
    Returns True if SUPPORTED, False if UNSUPPORTED.
    Used by Person 3's hallucination_control.py.
    """
    if not retrieved_docs:
        return False

    context_text = "\n\n".join(
        doc.get("text", "") for doc in retrieved_docs[:3]
    )

    verifier_prompt = VERIFIER_PROMPT.format(
        context=context_text,
        response=response,
    )

    try:
        verifier_model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config=genai.GenerationConfig(
                temperature=0.0,            # deterministic for verification
                max_output_tokens=5,
            ),
        )
        result = verifier_model.generate_content(verifier_prompt)
        verdict = result.text.strip().upper()
        return verdict == "SUPPORTED"

    except Exception as e:
        print(f"[llm_client] Verifier error: {e}")
        return False  # fail safe — treat as unsupported
