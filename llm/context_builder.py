"""
context_builder.py  —  Person 2
Assembles the structured prompt from retrieved docs + weather + query.
Does NOT call the LLM. Only builds the prompt string.
"""

from llm.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    WEATHER_WARNINGS,
)


def _build_weather_warnings(weather: dict) -> str:
    """
    Check weather conditions and return relevant warning strings
    to inject into the prompt.
    """
    warnings = []
    temp = weather.get("temp", 25)
    humidity = weather.get("humidity", 50)
    rainfall = weather.get("rainfall_3h", 0)
    condition = weather.get("condition", "").lower()

    if temp > 38:
        warnings.append(WEATHER_WARNINGS["heat_stress"])
    if rainfall > 10 or "rain" in condition:
        warnings.append(WEATHER_WARNINGS["post_rain"])
    if humidity > 80:
        warnings.append(WEATHER_WARNINGS["fungal_risk"])
    if temp < 10 and rainfall == 0:
        warnings.append(WEATHER_WARNINGS["frost_risk"])

    return "\n".join(warnings)


def _format_docs(retrieved_docs: list[dict]) -> str:
    """
    Format top-3 retrieved docs into readable knowledge context block.
    """
    if not retrieved_docs:
        return "[No relevant documents found in knowledge base]"

    top_docs = retrieved_docs[:3]
    lines = []
    for i, doc in enumerate(top_docs, start=1):
        score = doc.get("score", 0)
        text = doc.get("text", "").strip()
        crop = doc.get("crop", "unknown")
        category = doc.get("category", "general")
        source = doc.get("source", "unknown")
        lines.append(
            f"[Doc {i} | Crop: {crop} | Category: {category} | "
            f"Score: {score:.2f} | Source: {source}]\n{text}"
        )

    return "\n\n".join(lines)


def _language_label(lang: str) -> str:
    """Convert language tag to human-readable label for the system prompt."""
    return {"hi": "Hindi", "en": "English", "hinglish": "Hindi"}.get(lang, "English")


def build_context(
    query: str,
    retrieved_docs: list[dict],
    weather: dict,
    language: str,
) -> tuple[str, str]:
    """
    Assembles structured prompt for the LLM.

    Args:
        query:         Cleaned user query string
        retrieved_docs: Output of retrieve() from Person 1
        weather:       Output of get_weather() from Person 3
        language:      'hi' | 'en' | 'hinglish'

    Returns:
        (system_prompt, user_prompt) tuple — both passed to Gemini
    """
    # System prompt with language filled in
    lang_label = _language_label(language)
    system = SYSTEM_PROMPT.format(language=lang_label)

    # Weather warnings block
    weather_warnings = _build_weather_warnings(weather)

    # Knowledge context block
    knowledge_context = _format_docs(retrieved_docs)

    # User prompt
    user = USER_PROMPT_TEMPLATE.format(
        query=query,
        location=weather.get("location", "Unknown"),
        temp=weather.get("temp", "N/A"),
        humidity=weather.get("humidity", "N/A"),
        rainfall=weather.get("rainfall_3h", 0),
        condition=weather.get("condition", "Unknown"),
        wind_speed=weather.get("wind_speed", "N/A"),
        weather_warnings=weather_warnings,
        knowledge_context=knowledge_context,
    )

    return system, user
