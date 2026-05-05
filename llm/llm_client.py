"""
llm_client.py  —  Person 2
Calls OpenAI GPT-4.1-mini via Replicate API to generate advisory responses.
Also exposes verify_response() for Person 3's hallucination control.
"""

import os
import time
import replicate
from dotenv import load_dotenv

from llm.prompts import VERIFIER_PROMPT, FALLBACK_RESPONSES

load_dotenv()

# ─────────────────────────────────────────────
# Replicate setup
# ─────────────────────────────────────────────

# replicate library auto-reads REPLICATE_API_TOKEN from env
MODEL_NAME = "openai/gpt-4.1-mini"

MAX_RETRIES = 2
RETRY_DELAY = 3  # seconds between retries


# ─────────────────────────────────────────────
# Internal: call with retry
# ─────────────────────────────────────────────

def _call_llm(prompt: str, temperature: float = 0.2,
              max_tokens: int = 400) -> str | None:
    """
    Calls GPT-4.1-mini via Replicate with automatic retry.
    Returns the generated text, or None if all attempts fail.
    """
    for attempt in range(MAX_RETRIES):
        try:
            output = replicate.run(
                MODEL_NAME,
                input={
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            )

            # Replicate returns an iterator for text models — join chunks
            if isinstance(output, str):
                result = output.strip()
            else:
                result = "".join(str(chunk) for chunk in output).strip()

            if result:
                print(f"[llm_client] ✅ {MODEL_NAME} responded (attempt {attempt+1})")
                return result

        except Exception as e:
            err_str = str(e)
            print(f"[llm_client] {MODEL_NAME} attempt {attempt+1} failed: {err_str[:100]}")

            if attempt < MAX_RETRIES - 1:
                print(f"[llm_client] Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)

    print("[llm_client] ❌ All attempts exhausted")
    return None


# ─────────────────────────────────────────────
# Main response generator
# ─────────────────────────────────────────────

def generate_response(system_prompt: str, user_prompt: str) -> str | None:
    """
    Calls GPT-4.1-mini via Replicate with the assembled context.

    Args:
        system_prompt: From build_context() — rules + language instruction
        user_prompt:   From build_context() — query + weather + docs

    Returns:
        Advisory string in Hindi or English, or None if the API call fails.
    """
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    return _call_llm(full_prompt, temperature=0.2, max_tokens=400)


# ─────────────────────────────────────────────
# 2-pass verifier (used by Person 3)
# ─────────────────────────────────────────────

def verify_response(response: str, retrieved_docs: list[dict]) -> bool:
    """
    Asks the LLM to verify if the response is grounded in the retrieved docs.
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

    result = _call_llm(verifier_prompt, temperature=0.0, max_tokens=5)
    if result is None:
        return False  # fail safe — treat as unsupported

    return result.strip().upper() == "SUPPORTED"
