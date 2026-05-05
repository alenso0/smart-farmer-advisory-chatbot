"""
prompts.py  —  Person 2
All prompt templates as constants. Never hardcode prompts elsewhere.
"""

# ─────────────────────────────────────────────
# System Prompt (always in English)
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an agricultural advisory assistant for Indian farmers.

STRICT RULES:
1. Answer ONLY based on the provided KNOWLEDGE CONTEXT below.
2. Do NOT invent facts, dosages, chemical names, or timelines.
3. Do NOT recommend specific brand names or exact dosages.
4. The KNOWLEDGE CONTEXT provided to you has already been verified as relevant.
   Trust it and provide a helpful answer from it. Do NOT add disclaimers,
   apologies, or "I don't have enough information" phrases to your answer.
   The system will handle fallback cases — your job is to give useful advice.
5. Respond in {language} language only.
6. Keep response under 150 words.
7. Be specific and practical — avoid vague generic advice.
8. NEVER append phrases like "Maafi kijiye", "I don't have enough information",
   or "Please contact your local agriculture center" at the end of a valid answer.
"""

# ─────────────────────────────────────────────
# User Prompt Template
# ─────────────────────────────────────────────

USER_PROMPT_TEMPLATE = """### FARMER QUERY
{query}

### WEATHER CONTEXT (Current Conditions)
Location: {location}
Temperature: {temp}°C  |  Humidity: {humidity}%
Rainfall (last 3 hours): {rainfall}mm
Condition: {condition}
Wind Speed: {wind_speed} m/s

{weather_warnings}

### KNOWLEDGE CONTEXT
{knowledge_context}

### TASK
Based ONLY on the knowledge context above, provide advisory considering the current weather.
Be specific to the farmer's query. Do not add information not present in the context.
"""

# ─────────────────────────────────────────────
# Weather Warning Snippets (injected dynamically)
# ─────────────────────────────────────────────

WEATHER_WARNINGS = {
    "heat_stress":    "⚠️ WEATHER NOTE: Temperature is above 38°C. Mention heat stress risk and increased irrigation need.",
    "post_rain":      "⚠️ WEATHER NOTE: Recent rainfall detected. Warn against fertilizer application for at least 48 hours.",
    "fungal_risk":    "⚠️ WEATHER NOTE: Humidity is above 80%. Flag the risk of fungal diseases such as blight or rust.",
    "frost_risk":     "⚠️ WEATHER NOTE: Temperature is below 10°C with no rain. Mention frost risk for relevant crops.",
}

# ─────────────────────────────────────────────
# 2-Pass Verifier Prompt (hallucination control)
# Used by Person 3's validate_response()
# ─────────────────────────────────────────────

VERIFIER_PROMPT = """Given this CONTEXT:
{context}

And this RESPONSE:
{response}

Answer ONLY 'SUPPORTED' or 'UNSUPPORTED'.
The response is SUPPORTED only if every factual claim in it can be directly traced to the provided context.
Do not reason. Output one word only.
"""

# ─────────────────────────────────────────────
# Fallback Responses
# ─────────────────────────────────────────────

FALLBACK_HI = (
    "Maafi kijiye, is prashn ka sahi jawab dene ke liye mujhe kafi jaankari nahi mili. "
    "Kripya apne nazdiki Krishi Vigyan Kendra ya agriculture helpline se sampark karein. "
    "Kisan Call Centre: 1800-180-1551."
)

FALLBACK_EN = (
    "I was unable to find sufficient information to answer your question reliably. "
    "Please contact your nearest Krishi Vigyan Kendra or the Kisan Call Centre: 1800-180-1551."
)

FALLBACK_RESPONSES = {
    "hi": FALLBACK_HI,
    "hinglish": FALLBACK_HI,
    "en": FALLBACK_EN,
}
