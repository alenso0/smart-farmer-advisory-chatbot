"""
prompt_test.py  —  Person 2
15 tests covering language detection, Hinglish normalization,
context building, and prompt structure.

Run with: pytest llm/prompt_test.py -v
"""

import pytest
from llm.language_utils import detect_language, normalize_hinglish, process_query
from llm.context_builder import build_context, _build_weather_warnings, _format_docs
from llm.prompts import FALLBACK_RESPONSES, WEATHER_WARNINGS

# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

MOCK_DOCS = [
    {
        "text": "Wheat yellow leaves are caused by nitrogen deficiency. Apply urea at 50 kg/ha.",
        "score": 0.81,
        "crop": "wheat",
        "category": "nutrient",
        "source": "ICAR_wheat_guide",
        "chunk_id": "wheat_001",
    },
    {
        "text": "Yellow rust spreads rapidly in cool humid conditions. Apply fungicide at first sign.",
        "score": 0.74,
        "crop": "wheat",
        "category": "disease",
        "source": "ICAR_wheat_disease_bulletin",
        "chunk_id": "wheat_002",
    },
]

MOCK_WEATHER_NORMAL = {
    "temp": 28.0,
    "humidity": 55,
    "rainfall_3h": 0.0,
    "condition": "Clear",
    "wind_speed": 2.5,
    "location": "Lucknow",
    "timestamp": "2026-05-05T10:00:00",
}

MOCK_WEATHER_HOT = {**MOCK_WEATHER_NORMAL, "temp": 42.0}
MOCK_WEATHER_RAINY = {**MOCK_WEATHER_NORMAL, "rainfall_3h": 15.0, "condition": "Rain"}
MOCK_WEATHER_HUMID = {**MOCK_WEATHER_NORMAL, "humidity": 85}
MOCK_WEATHER_FROST = {**MOCK_WEATHER_NORMAL, "temp": 7.0, "rainfall_3h": 0.0}

# ─────────────────────────────────────────────
# Language Detection Tests (5)
# ─────────────────────────────────────────────

def test_detects_english():
    assert detect_language("wheat leaves turning yellow") == "en"

def test_detects_hindi_devanagari():
    lang = detect_language("गेहूं में पत्ते पीले हो रहे हैं")
    assert lang == "hi"

def test_detects_hinglish_by_dict():
    assert detect_language("gehu me patte peele ho rahe hai") == "hinglish"

def test_detects_hinglish_mixed():
    assert detect_language("mera gehu ki fasal kharab ho rahi hai") == "hinglish"

def test_detects_english_generic():
    assert detect_language("how to irrigate rice crop") == "en"

# ─────────────────────────────────────────────
# Hinglish Normalization Tests (3)
# ─────────────────────────────────────────────

def test_normalizes_crop_name():
    result = normalize_hinglish("gehu ki fasal")
    assert "wheat" in result

def test_normalizes_multiple_terms():
    result = normalize_hinglish("gehu me khad kab dena chahiye")
    assert "wheat" in result
    assert "fertilizer" in result

def test_process_query_hinglish_returns_cleaned_and_tag():
    cleaned, lang = process_query("gehu me keede lag rahe hain")
    assert lang == "hinglish"
    assert "wheat" in cleaned
    assert "pest" in cleaned or "insects" in cleaned

# ─────────────────────────────────────────────
# Weather Warning Tests (4)
# ─────────────────────────────────────────────

def test_heat_warning_triggered():
    warnings = _build_weather_warnings(MOCK_WEATHER_HOT)
    assert "38°C" in warnings or "heat" in warnings.lower()

def test_rain_warning_triggered():
    warnings = _build_weather_warnings(MOCK_WEATHER_RAINY)
    assert "fertilizer" in warnings.lower() or "rain" in warnings.lower()

def test_fungal_warning_triggered():
    warnings = _build_weather_warnings(MOCK_WEATHER_HUMID)
    assert "fungal" in warnings.lower() or "humidity" in warnings.lower()

def test_frost_warning_triggered():
    warnings = _build_weather_warnings(MOCK_WEATHER_FROST)
    assert "frost" in warnings.lower()

# ─────────────────────────────────────────────
# Context Builder Tests (3)
# ─────────────────────────────────────────────

def test_build_context_returns_two_strings():
    system, user = build_context("wheat leaves yellow", MOCK_DOCS, MOCK_WEATHER_NORMAL, "en")
    assert isinstance(system, str) and len(system) > 0
    assert isinstance(user, str) and len(user) > 0

def test_build_context_hindi_sets_language():
    system, _ = build_context("गेहूं पीला", MOCK_DOCS, MOCK_WEATHER_NORMAL, "hi")
    assert "Hindi" in system

def test_build_context_includes_query_and_docs():
    _, user = build_context("wheat leaves turning yellow", MOCK_DOCS, MOCK_WEATHER_NORMAL, "en")
    assert "wheat leaves turning yellow" in user
    assert "nitrogen" in user or "ICAR" in user

# ─────────────────────────────────────────────
# Fallback Response Tests (2) — no API needed
# ─────────────────────────────────────────────

def test_fallback_hindi_exists():
    assert len(FALLBACK_RESPONSES["hi"]) > 20
    assert "Krishi" in FALLBACK_RESPONSES["hi"] or "krishi" in FALLBACK_RESPONSES["hi"].lower()

def test_fallback_english_exists():
    assert len(FALLBACK_RESPONSES["en"]) > 20
    assert "1800" in FALLBACK_RESPONSES["en"]  # helpline number
