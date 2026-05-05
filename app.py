"""
app.py  —  Person 3
Streamlit UI for the Smart Farmer Advisory Chatbot.
Features: chat interface, weather panel, confidence badges, source accordion.

Run with:  streamlit run app.py
"""

import sys
import os
import streamlit as st

# ─────────────────────────────────────────────
# Ensure project root is on sys.path so all
# package imports (llm, retrieval, weather, safety)
# resolve correctly regardless of how Streamlit
# is launched.
# ─────────────────────────────────────────────

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from pipeline import run_pipeline  # noqa: E402 — after path fix

# ─────────────────────────────────────────────
# Page Config  (must be the first st.* call)
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Farmer Advisory",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — injected once via cache
# ─────────────────────────────────────────────

_CSS = """
<style>
    /* ── Global ────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header ────────────────────────────── */
    .main-header {
        background: linear-gradient(135deg, #1a5e1f 0%, #2d8a34 50%, #4CAF50 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 4px 20px rgba(76, 175, 80, 0.25);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: white;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.85;
        font-size: 0.95rem;
        color: white;
    }

    /* ── Confidence Badges ─────────────────── */
    .badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        vertical-align: middle;
    }
    .badge-high {
        background: rgba(46, 125, 50, 0.2);
        color: #81c784;
        border: 1px solid #4CAF50;
    }
    .badge-medium {
        background: rgba(255, 183, 77, 0.15);
        color: #ffb74d;
        border: 1px solid #ff9800;
    }
    .badge-low {
        background: rgba(255, 138, 101, 0.15);
        color: #ff8a65;
        border: 1px solid #ff5722;
    }
    .badge-fallback {
        background: rgba(229, 115, 115, 0.15);
        color: #ef5350;
        border: 1px solid #f44336;
    }

    /* ── Weather Card ──────────────────────── */
    .weather-card {
        background: linear-gradient(135deg, rgba(30, 90, 50, 0.5) 0%, rgba(46, 125, 50, 0.3) 100%);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(76, 175, 80, 0.3);
    }
    .weather-card h4 {
        margin: 0 0 0.5rem 0;
        color: #a5d6a7 !important;
        font-size: 1rem;
    }

    /* ── Source Card ────────────────────────── */
    .source-card {
        background: rgba(255, 255, 255, 0.05);
        border-left: 4px solid #4CAF50;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
        line-height: 1.5;
    }
    .source-card .score {
        color: #81c784;
        font-weight: 600;
    }
    .source-card .meta-line {
        color: #b0bec5;
        margin-bottom: 0.4rem;
    }
    .source-card .meta-line code {
        color: #a5d6a7;
    }
    .source-card .snippet {
        color: #e0e0e0;
    }

    /* ── Sidebar ────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b3a1f 0%, #14291a 100%) !important;
    }
    section[data-testid="stSidebar"] > div,
    section[data-testid="stSidebar"] > div > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        background: transparent !important;
    }
    /* Force all sidebar text to be readable */
    section[data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #a5d6a7 !important;
    }
    section[data-testid="stSidebar"] .stMetricValue {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stMetricLabel {
        color: #b0bec5 !important;
    }

    /* ── Chat Messages ─────────────────────── */
    .stChatMessage {
        border-radius: 12px;
    }

    /* ── Info strip under responses ─────────── */
    .info-strip {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-top: 0.5rem;
        flex-wrap: wrap;
    }
    .info-strip .detail {
        font-size: 0.8rem;
        color: #b0bec5;
    }
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "weather_data" not in st.session_state:
    st.session_state.weather_data = None

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

BADGE_MAP = {
    "HIGH":     ("🟢 HIGH",     "badge badge-high"),
    "MEDIUM":   ("🟡 MEDIUM",   "badge badge-medium"),
    "LOW":      ("🟠 LOW",      "badge badge-low"),
    "FALLBACK": ("🔴 FALLBACK", "badge badge-fallback"),
}

LANG_LABELS = {
    "hi":       "🇮🇳 Hindi",
    "en":       "🇬🇧 English",
    "hinglish": "🔀 Hinglish",
}

# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────


def _badge_html(tier: str, score: float) -> str:
    """Return the HTML string for a confidence badge."""
    label, css_class = BADGE_MAP.get(tier, ("❓ UNKNOWN", "badge"))
    return f'<span class="{css_class}">{label} ({score:.2f})</span>'


def _render_response_meta(tier: str, score: float, lang: str, verification: str):
    """Render confidence badge + language + verification in one row."""
    badge = _badge_html(tier, score)
    lang_label = LANG_LABELS.get(lang, lang)
    st.markdown(
        f"""<div class="info-strip">
            {badge}
            <span class="detail">Language: {lang_label}</span>
            <span class="detail">Verification: {verification}</span>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_sources(docs: list[dict]):
    """Render source documents in a collapsible expander."""
    if not docs:
        return
    with st.expander("📚 Sources & Retrieved Documents", expanded=False):
        for i, doc in enumerate(docs, 1):
            text = doc.get("text", "")
            snippet = text[:300] + ("…" if len(text) > 300 else "")
            st.markdown(
                f"""<div class="source-card">
                    <div class="meta-line">
                        <strong>Doc {i}</strong> &nbsp;|&nbsp;
                        Crop: <code>{doc.get('crop', 'N/A')}</code> &nbsp;|&nbsp;
                        Category: <code>{doc.get('category', 'N/A')}</code> &nbsp;|&nbsp;
                        Score: <span class="score">{doc.get('score', 0):.3f}</span> &nbsp;|&nbsp;
                        Source: <code>{doc.get('source', 'N/A')}</code>
                    </div>
                    <div class="snippet">{snippet}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def _render_weather_panel(weather: dict):
    """Render weather metrics in the sidebar."""
    if not weather:
        return

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""<div class="weather-card">
            <h4>🌤️ Weather — {weather.get('location', 'N/A')}</h4>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.sidebar.columns(2)
    c1.metric("🌡️ Temp", f"{weather.get('temp', 'N/A')}°C")
    c2.metric("💧 Humidity", f"{weather.get('humidity', 'N/A')}%")

    c3, c4 = st.sidebar.columns(2)
    c3.metric("🌧️ Rain (3h)", f"{weather.get('rainfall_3h', 0)} mm")
    c4.metric("💨 Wind", f"{weather.get('wind_speed', 'N/A')} m/s")

    st.sidebar.caption(f"Condition: **{weather.get('condition', 'N/A')}**")


def _display_assistant_msg(content: str, meta: dict):
    """Display a single assistant message with its metadata."""
    st.markdown(content)
    _render_response_meta(
        meta.get("confidence_tier", ""),
        meta.get("confidence_score", 0),
        meta.get("language", "en"),
        meta.get("verification", "N/A"),
    )
    _render_sources(meta.get("retrieved_docs", []))


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌾 Settings")
    location = st.text_input(
        "📍 City / Location",
        value="Delhi",
        help="Enter an Indian city name for weather context",
    )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "RAG-based multilingual advisory chatbot for Indian farmers. "
        "Supports **Hindi**, **English**, and **Hinglish**."
    )
    st.markdown(
        "🌾 Crops: Wheat, Rice, Maize, Mustard, Chickpea\n\n"
        "📋 Categories: Disease, Pest, Nutrient, Irrigation"
    )

    if st.session_state.weather_data:
        _render_weather_panel(st.session_state.weather_data)

# ─────────────────────────────────────────────
# Main Area — Header
# ─────────────────────────────────────────────

st.markdown(
    """<div class="main-header">
        <h1>🌾 Smart Farmer Advisory Chatbot</h1>
        <p>RAG-powered multilingual agricultural advisory — Hindi • English • Hinglish</p>
    </div>""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Chat History
# ─────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "metadata" in msg:
            _display_assistant_msg(msg["content"], msg["metadata"])
        else:
            st.markdown(msg["content"])

# ─────────────────────────────────────────────
# Chat Input + Pipeline Execution
# ─────────────────────────────────────────────

if prompt := st.chat_input("🌱 Ask your farming question (Hindi / English / Hinglish)..."):
    # ── Show & store user message ────────────
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── Run pipeline & display result ────────
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge base & generating advisory..."):
            result = run_pipeline(query=prompt, location=location)

        # Update sidebar weather
        st.session_state.weather_data = result.get("weather")

        # Build metadata dict (stored once, rendered everywhere)
        meta = {
            "confidence_tier":  result["confidence_tier"],
            "confidence_score": result["confidence_score"],
            "verification":     result.get("verification", "N/A"),
            "language":         result.get("language", "en"),
            "retrieved_docs":   result.get("retrieved_docs", []),
        }

        _display_assistant_msg(result["response"], meta)

        # Store in history
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "metadata": meta,
        })

    # Rerun so sidebar weather panel updates
    st.rerun()
