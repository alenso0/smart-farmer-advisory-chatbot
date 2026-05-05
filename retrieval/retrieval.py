"""
retrieval/retrieval.py  —  MOCK STUB
This is a placeholder so Person 2 can develop and test independently.
Person 1 will replace this with the real FAISS implementation.
The function signature MUST stay identical.
"""

MOCK_DOCS = [
    {
        "text": (
            "Wheat yellow leaves are often caused by nitrogen deficiency. "
            "Apply urea at 50 kg/hectare in split doses. "
            "First dose at sowing, second at first irrigation. "
            "Ensure soil moisture before application."
        ),
        "score": 0.81,
        "crop": "wheat",
        "category": "nutrient",
        "source": "ICAR_wheat_guide",
        "chunk_id": "wheat_nutrient_001",
    },
    {
        "text": (
            "Yellow rust in wheat appears as yellow stripes on leaves. "
            "It spreads rapidly in cool and humid conditions (temp 10-15°C, humidity >80%). "
            "Apply propiconazole fungicide at first sign of infection. "
            "Remove infected plant material to prevent spread."
        ),
        "score": 0.74,
        "crop": "wheat",
        "category": "disease",
        "source": "ICAR_wheat_disease_bulletin",
        "chunk_id": "wheat_disease_002",
    },
    {
        "text": (
            "Wheat requires 4-6 irrigations depending on soil type. "
            "Critical stages: crown root initiation (21 DAS), tillering, "
            "jointing, flowering, and grain filling. "
            "Avoid irrigation during windy conditions to prevent lodging."
        ),
        "score": 0.61,
        "crop": "wheat",
        "category": "irrigation",
        "source": "KVK_wheat_advisory",
        "chunk_id": "wheat_irrigation_003",
    },
]

MOCK_DOCS_RICE = [
    {
        "text": (
            "Brown plant hopper (BPH) is a major pest of rice. "
            "It causes 'hopper burn' — circular yellowing patches in the field. "
            "Drain field water for 3-4 days. Apply imidacloprid or buprofezin. "
            "Avoid excessive nitrogen which attracts BPH."
        ),
        "score": 0.79,
        "crop": "rice",
        "category": "pest",
        "source": "ICAR_rice_pest_guide",
        "chunk_id": "rice_pest_001",
    },
]

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    MOCK: Returns sample docs for testing Person 2's components.
    Person 1 replaces this with real FAISS-based retrieval.

    Input:  cleaned query string
    Output: list of dicts with text, score, crop, category, source, chunk_id
    Threshold: chunks with score < 0.45 are discarded (Person 1 handles this)
    Returns empty list if no chunk exceeds threshold.
    """
    query_lower = query.lower()

    if "rice" in query_lower or "paddy" in query_lower:
        return MOCK_DOCS_RICE[:top_k]

    # Default: return wheat docs
    return MOCK_DOCS[:top_k]
