# Smart Farmer Advisory Chatbot

> **RAG-Based Multilingual Agricultural Advisory System**
>
> *Hindi + English | Weather-Aware | Hallucination-Controlled*

---

## Executive Summary

A Retrieval-Augmented Generation (RAG) powered advisory chatbot designed for Indian farmers speaking Hindi, Hinglish, and English.

It combines:

- curated agriculture knowledge,
- real-time weather context,
- multilingual retrieval,
- and safety-first hallucination controls.

The result is grounded, actionable advice for crop health, pest management, irrigation, and fertilizer guidance.

---

## What This Solves

| Problem | Why It Happens | Our Approach |
| --- | --- | --- |
| Language barrier | Hindi/Hinglish queries and English knowledge sources | Multilingual embeddings, language detection, and normalization |
| Generic or irrelevant advice | No weather/context signal | Real-time weather integration into the prompt |
| LLM hallucination | Ungrounded generation | Retrieval Augmented Generation + 2-pass verification + fallback |
| Hidden agricultural knowledge | ICAR/govt docs not searchable | Vector store over curated corpus |

---

## Architecture Overview

1. **Query Processing**
   - Detects Hindi, English, or Hinglish.
   - Normalizes Hinglish terms for better retrieval.
2. **Document Retrieval**
   - Uses `intfloat/multilingual-e5-base`.
   - Performs FAISS similarity search over agricultural documents.
3. **Weather Context**
   - Fetches live weather (temperature, humidity, rain) from OpenWeatherMap.
4. **Context Builder**
   - Combines retrieved knowledge, weather data, and the user query.
5. **LLM Response Generation**
   - Produces a grounded advisory response in the requested language.
6. **Hallucination Control**
   - Adds confidence scoring.
   - Runs 2-pass verification to detect ungrounded output.
   - Falls back to safe advice when needed.
7. **UI Output**
   - Streamlit frontend showing advisory text, confidence badge, and weather summary.

---

## Technology Stack

- Python 3.10+
- Embeddings: `intfloat/multilingual-e5-base`
- Vector DB: FAISS
- Primary LLMs: gpt-4.1-mini
- Fallback LLM: Gemini 1.5 Flash
- PDF Parsing: `pdfplumber`
- Language Detection: `langdetect`
- Weather API: OpenWeatherMap
- UI: Streamlit
- Testing: `pytest`

---

## Team Responsibilities

### Person 1: Retrieval & Knowledge Engineer
- Build the knowledge retrieval engine.
- Collect and preprocess documents from ICAR, KVK, and government sources.
- Chunk text intelligently with 300–400 token spans and overlap.
- Create embeddings and FAISS indexes.
- Target: Recall@5 > 0.70.

### Person 2: LLM & Multilingual Engineer
- Design prompts and assemble multilingual context.
- Normalize Hinglish and support English/Hindi responses.
- Integrate LLM APIs and optimize prompts.
- Target: > 80% correct or partially correct answers.

### Person 3: Weather, Safety & Integration Engineer
- Integrate real-time weather data.
- Implement multi-layer hallucination control.
- Orchestrate the ingestion-to-response pipeline.
- Build the Streamlit interface.
- Target: < 10% hallucination rate.

---

## Data Strategy

- Sources:
  - ICAR publications (English)
  - Kisan Suvidha Portal (Hindi + English)
  - DACFW portal (English)
  - KVK bulletins (Hindi)
  - Manual FAQs
- Target crops: Wheat, Rice, Maize, Mustard, Chickpea
- Coverage: Disease diagnosis, nutrient deficiency, irrigation, pest management
- Chunking strategy: 300–400 tokens, 50-token overlap, with section headers preserved and tables flattened

---

## Setup instructions 
- You need openweather API and openAI API and gemini API
- Create a virutal environment (python -m venv "env_name")
- Install the library (pip install -r requirements.txt)
- run streamlit UI (streamlit run app.py)


## Scope Boundaries

### In Scope
- Text queries in Hindi, English, and Hinglish
- Single-turn advisory conversations
- City-level weather-aware recommendations
- 5 target crops and 4 advisory categories

### Out of Scope (Phase 1)
- Image-based disease detection
- Voice input / speech-to-text
- Exact chemical dosages or brand recommendations
- Medical or veterinary advice
- Multi-turn conversational history
