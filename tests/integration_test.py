"""
tests/integration_test.py  —  Person 3
10+ end-to-end integration tests for the full pipeline.

Tests cover: English, Hindi, Hinglish, off-topic, weather fallback,
confidence tiers, pipeline output structure, and weather warnings.

Run with:  pytest tests/integration_test.py -v
"""

import pytest
from unittest.mock import patch, MagicMock

# ─────────────────────────────────────────────
# Import modules under test
# ─────────────────────────────────────────────

from weather.weather import get_weather, DEFAULT_WEATHER
from safety.hallucination_control import (
    confidence_score,
    validate_response,
    THRESHOLD_HIGH,
    THRESHOLD_LOW,
)
from llm.language_utils import process_query
from llm.prompts import FALLBACK_RESPONSES


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

MOCK_DOCS_HIGH = [
    {
        "text": "Wheat yellow leaves are caused by nitrogen deficiency. Apply urea at 50 kg/ha.",
        "score": 0.81,
        "crop": "wheat",
        "category": "nutrient",
        "source": "ICAR_wheat_guide",
        "chunk_id": "wheat_001",
    },
    {
        "text": "Yellow rust spreads rapidly in cool humid conditions.",
        "score": 0.74,
        "crop": "wheat",
        "category": "disease",
        "source": "ICAR_wheat_disease_bulletin",
        "chunk_id": "wheat_002",
    },
]

MOCK_DOCS_LOW = [
    {
        "text": "General information about farming practices.",
        "score": 0.48,
        "crop": "general",
        "category": "general",
        "source": "unknown",
        "chunk_id": "gen_001",
    },
]

MOCK_WEATHER = {
    "temp": 28.0,
    "humidity": 55,
    "rainfall_3h": 0.0,
    "condition": "Clear",
    "wind_speed": 2.5,
    "location": "Delhi",
    "timestamp": "2026-05-05T10:00:00",
}

MOCK_WEATHER_HOT = {**MOCK_WEATHER, "temp": 42.0}


# ═════════════════════════════════════════════
# TEST 1: Pipeline output structure
# ═════════════════════════════════════════════

def test_pipeline_output_has_all_keys():
    """run_pipeline() must return all expected keys."""
    from pipeline import run_pipeline

    with patch("pipeline.get_weather", return_value=MOCK_WEATHER), \
         patch("pipeline.retrieve", return_value=MOCK_DOCS_HIGH), \
         patch("pipeline.generate_response", return_value="Apply urea for nitrogen."), \
         patch("pipeline.validate_response", return_value={
             "is_safe": True,
             "confidence_tier": "HIGH",
             "confidence_score": 0.81,
             "verification": "SKIPPED",
             "final_response": "Apply urea for nitrogen.",
         }):
        result = run_pipeline("wheat leaves turning yellow", "Delhi")

    expected_keys = {
        "query", "cleaned_query", "language", "response",
        "confidence_tier", "confidence_score", "verification",
        "weather", "retrieved_docs",
    }
    assert expected_keys.issubset(result.keys()), \
        f"Missing keys: {expected_keys - result.keys()}"


# ═════════════════════════════════════════════
# TEST 2: English query detection
# ═════════════════════════════════════════════

def test_english_query_detection():
    """English queries should be detected as 'en'."""
    cleaned, lang = process_query("wheat leaves turning yellow")
    assert lang == "en"


# ═════════════════════════════════════════════
# TEST 3: Hindi query detection
# ═════════════════════════════════════════════

def test_hindi_query_detection():
    """Devanagari text should be detected as 'hi'."""
    cleaned, lang = process_query("गेहूं में पत्ते पीले हो रहे हैं")
    assert lang == "hi"


# ═════════════════════════════════════════════
# TEST 4: Hinglish query normalization
# ═════════════════════════════════════════════

def test_hinglish_normalization():
    """Hinglish should be detected and normalized to English."""
    cleaned, lang = process_query("gehu me patte peele ho rahe hai")
    assert lang == "hinglish"
    assert "wheat" in cleaned


# ═════════════════════════════════════════════
# TEST 5: Off-topic query → FALLBACK
# ═════════════════════════════════════════════

def test_offtopic_returns_fallback():
    """Non-agricultural queries must return FALLBACK tier."""
    from pipeline import run_pipeline

    with patch("pipeline.get_weather", return_value=MOCK_WEATHER):
        result = run_pipeline("best smartphone to buy 2024", "Delhi")

    assert result["confidence_tier"] == "FALLBACK"
    assert "1800" in result["response"] or "Krishi" in result["response"] or \
           "information" in result["response"].lower()


# ═════════════════════════════════════════════
# TEST 6: Weather API fallback
# ═════════════════════════════════════════════

def test_weather_fallback_when_no_key():
    """get_weather() returns DEFAULT_WEATHER when API key is missing."""
    with patch("weather.weather.API_KEY", None):
        weather = get_weather("Delhi")

    assert weather["location"] == "Delhi"
    assert weather["temp"] == DEFAULT_WEATHER["temp"]


# ═════════════════════════════════════════════
# TEST 7: HIGH confidence scoring
# ═════════════════════════════════════════════

def test_high_confidence_tier():
    """Docs with score >= 0.75 should yield HIGH tier."""
    tier, score = confidence_score(MOCK_DOCS_HIGH)
    assert tier == "HIGH"
    assert score >= THRESHOLD_HIGH


# ═════════════════════════════════════════════
# TEST 8: LOW confidence triggers verification
# ═════════════════════════════════════════════

def test_low_confidence_triggers_verifier():
    """LOW-tier responses must go through LLM verification."""
    with patch("safety.hallucination_control.verify_response", return_value=True) as mock_verify:
        result = validate_response(
            "Some advice about farming.",
            MOCK_DOCS_LOW,
            "en",
        )

    mock_verify.assert_called_once()
    assert result["verification"] in ("SUPPORTED", "UNSUPPORTED")


# ═════════════════════════════════════════════
# TEST 9: Empty retrieval → FALLBACK
# ═════════════════════════════════════════════

def test_empty_retrieval_returns_fallback():
    """When no docs are retrieved, validate_response returns FALLBACK."""
    result = validate_response("anything", [], "en")
    assert result["confidence_tier"] == "FALLBACK"
    assert result["is_safe"] is False
    assert "1800" in result["final_response"] or \
           "Krishi" in result["final_response"]


# ═════════════════════════════════════════════
# TEST 10: Hot weather warning in context
# ═════════════════════════════════════════════

def test_hot_weather_warning_injected():
    """Temperatures > 38°C must trigger heat stress warning in prompt."""
    from llm.context_builder import build_context

    _, user_prompt = build_context(
        query="wheat irrigation",
        retrieved_docs=MOCK_DOCS_HIGH,
        weather=MOCK_WEATHER_HOT,
        language="en",
    )
    assert "38°C" in user_prompt or "heat" in user_prompt.lower()


# ═════════════════════════════════════════════
# TEST 11: Fallback responses exist for all languages
# ═════════════════════════════════════════════

def test_fallback_responses_all_languages():
    """FALLBACK_RESPONSES must have entries for hi, hinglish, and en."""
    for lang in ("hi", "hinglish", "en"):
        assert lang in FALLBACK_RESPONSES
        assert len(FALLBACK_RESPONSES[lang]) > 20


# ═════════════════════════════════════════════
# TEST 12: Weather dict has all required keys
# ═════════════════════════════════════════════

def test_weather_dict_structure():
    """Weather output must have all keys expected by context_builder."""
    required_keys = {"temp", "humidity", "rainfall_3h", "condition",
                     "wind_speed", "location", "timestamp"}
    assert required_keys.issubset(DEFAULT_WEATHER.keys())
