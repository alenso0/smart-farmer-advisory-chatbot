"""
language_utils.py  —  Person 2
Handles language detection and Hinglish normalization.
"""

from langdetect import detect, DetectorFactory

# Make langdetect deterministic
DetectorFactory.seed = 0

# ─────────────────────────────────────────────
# Hinglish → English dictionary (~100 agri terms)
# ─────────────────────────────────────────────
HINGLISH_DICT = {
    # Crops
    "gehu": "wheat", "gehun": "wheat", "gahu": "wheat",
    "chawal": "rice", "dhan": "rice", "paddy": "rice",
    "makka": "maize", "makki": "maize", "bhutta": "maize",
    "sarson": "mustard", "sarso": "mustard",
    "chana": "chickpea", "chanaa": "chickpea", "gram": "chickpea",

    # Plant parts / symptoms
    "patte": "leaves", "patta": "leaf",
    "patte peele ho rahe": "leaves turning yellow",
    "peele patte": "yellow leaves",
    "peela": "yellow", "peeli": "yellow",
    "jaad": "root", "jaadein": "roots",
    "tana": "stem", "phool": "flower", "daana": "grain",
    "chilka": "husk", "beej": "seed",

    # Problems
    "bimari": "disease", "rog": "disease",
    "keede": "pest", "kide": "insects", "kira": "insect",
    "fungus": "fungal infection", "saadna": "rot",
    "jhulsa": "blight", "kaala": "black", "laal": "red",
    "sukha": "drought", "sukh": "dry",

    # Inputs / actions
    "khad": "fertilizer", "urvarak": "fertilizer",
    "dawaai": "pesticide", "spray": "spray",
    "sinchai": "irrigation", "paani": "water",
    "dena": "apply", "daalana": "add",
    "upchar": "treatment", "bachav": "prevention",
    "katai": "harvesting", "bunai": "sowing",
    "boona": "sow", "ugana": "grow",
    "cutting": "pruning",

    # Nutrients
    "naajaan": "nitrogen", "potash": "potassium",
    "phosphorus": "phosphorus", "zinc": "zinc",
    "sulfur": "sulfur", "calcium": "calcium",

    # Weather / season
    "barish": "rain", "baarish": "rain",
    "garmi": "heat", "sardi": "cold",
    "mausam": "weather", "ritu": "season",
    "kharif": "kharif season", "rabi": "rabi season",

    # General agri terms
    "zameen": "soil", "mitti": "soil",
    "fasal": "crop", "kheti": "farming",
    "khet": "field", "baag": "garden",
    "kisan": "farmer", "krishi": "agriculture",
    "upaj": "yield", "pedawar": "production",
    "mandi": "market",

    # Common connectors (drop or map)
    "me": "in", "mein": "in", "ka": "of", "ki": "of",
    "ko": "to", "se": "from", "ke": "of", "hai": "is",
    "ho": "are", "rahe": "happening", "raha": "happening",
    "kaise": "how", "kya": "what", "kyun": "why",
    "kab": "when", "kaun": "which",
}


def detect_language(text: str) -> str:
    """
    Detect query language.
    Returns: 'hi' | 'en' | 'hinglish'
    """
    # Count Devanagari characters
    hindi_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')

    if hindi_chars > 3:
        # Pure Hindi script
        return "hi"

    # Check if Hinglish: Latin text but contains known Hinglish words
    words = text.lower().split()
    hinglish_hits = sum(1 for w in words if w in HINGLISH_DICT)

    if hinglish_hits >= 1:
        return "hinglish"

    # Fall back to langdetect
    try:
        lang = detect(text)
        if lang == "hi":
            return "hi"
    except Exception:
        pass

    return "en"


def normalize_hinglish(text: str) -> str:
    """
    Replace known Hinglish agri-terms with English equivalents.
    Handles multi-word phrases first, then single words.
    Used before retrieval so the vector search works better.
    """
    lowered = text.lower()

    # Multi-word phrases first (order matters)
    for phrase, replacement in sorted(HINGLISH_DICT.items(), key=lambda x: -len(x[0])):
        if " " in phrase and phrase in lowered:
            lowered = lowered.replace(phrase, replacement)

    # Single words
    words = lowered.split()
    normalized = [HINGLISH_DICT.get(w, w) for w in words]

    return " ".join(normalized)


def process_query(text: str) -> tuple[str, str]:
    """
    Master function called by the pipeline.
    Returns (cleaned_normalized_query, language_tag)
    """
    lang = detect_language(text)

    # For Hinglish: normalize to English for better retrieval
    if lang == "hinglish":
        cleaned = normalize_hinglish(text)
    else:
        cleaned = text.strip()

    return cleaned, lang
