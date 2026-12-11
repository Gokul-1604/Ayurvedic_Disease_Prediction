"""Unicode script detection and multilingual translation (English, Tamil, Hindi, Malayalam)."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Dict, Tuple

from config import SUPPORTED_LANGUAGES

logger = logging.getLogger(__name__)

try:
    from deep_translator import GoogleTranslator
except ImportError:  # pragma: no cover
    GoogleTranslator = None

# Offline symptom & Ayurvedic lexicon fallback (used if network/translator is unavailable)
OFFLINE_TO_ENGLISH: Dict[str, Dict[str, str]] = {
    "ta": {
        "காய்ச்சல்": "fever",
        "சோர்வு": "fatigue",
        "உடல் வலி": "body aches",
        "தலைவலி": "migraine anxiety dizziness",
        "இருமல்": "cough",
        "வறட்டு இருமல்": "dry cough",
        "சளி": "runny nose sneezing nasal congestion",
        "மூக்கடைப்பு": "nasal congestion",
        "தொண்டை வலி": "sore throat",
        "மூச்சு திணறல்": "breathlessness",
        "வயிற்று வலி": "abdominal pain",
        "வயிறு உப்புசம்": "bloating",
        "நெஞ்செரிச்சல்": "heartburn acidity",
        "புளித்த ஏப்பம்": "sour belching",
        "குமட்டல்": "nausea",
        "வாந்தி": "vomiting",
        "மலச்சிக்கல்": "constipation hard stools",
        "பசியின்மை": "loss of appetite",
        "அரிப்பு": "itching",
        "சிவத்தல்": "redness",
        "தடிப்பு": "rashes",
        "முகப்பரு": "papules and pustules oily skin",
        "தூக்கமின்மை": "insomnia sleep disturbances",
        "பதட்டம்": "anxiety",
        "மயக்கம்": "dizziness",
        "நெஞ்சு வலி": "chest pain",
        "சிறுநீர் எரிச்சல்": "burning urination",
        "அதிக தாகம்": "increased thirst",
        "எடை அதிகரிப்பு": "weight gain",
        "காது வலி": "ear pain",
        "நடுக்கம்": "tremors",
        "மஞ்சள் காமாலை": "jaundice",
        "நீரிழிவு": "diabetes",
        "மூல நோய்": "hemorrhoids",
        "அஜீரணம்": "indigestion",
        "மருந்து": "medicine",
        "மூலிகை": "herb",
        "வைத்தியம்": "remedy",
        "தோஷம்": "dosha",
        "வாதம்": "vata",
        "பித்தம்": "pitta",
        "கபம்": "kapha",
        "உணவு": "diet",
        "பக்கவிளைவு": "contraindications",
    },
    "hi": {
        "बुखार": "fever",
        "थकान": "fatigue",
        "शरीर में दर्द": "body aches",
        "बदन दर्द": "body aches",
        "सिरदर्द": "migraine anxiety dizziness",
        "सिर दर्द": "migraine anxiety dizziness",
        "खांसी": "cough",
        "सूखी खांसी": "dry cough",
        "जुकाम": "runny nose sneezing",
        "सर्दी": "runny nose nasal congestion",
        "नाक बंद": "nasal congestion",
        "गले में खराश": "sore throat",
        "गले में दर्द": "sore throat",
        "सांस फूलना": "breathlessness",
        "पेट दर्द": "abdominal pain",
        "गैस": "bloating belching",
        "पेट फूलना": "bloating",
        "सीने में जलन": "heartburn acidity",
        "एसिडिटी": "acidity",
        "मतली": "nausea",
        "उल्टी": "vomiting",
        "कब्ज": "constipation hard stools",
        "भूख न लगना": "loss of appetite",
        "खुजली": "itching",
        "लालिमा": "redness",
        "दाने": "rashes",
        "मुंहासे": "papules and pustules oily skin",
        "नींद न आना": "insomnia sleep disturbances",
        "अनिद्रा": "insomnia",
        "चिंता": "anxiety excessive worrying",
        "चक्कर": "dizziness",
        "सीने में दर्द": "chest pain",
        "पेशाब में जलन": "burning urination",
        "ज्यादा प्यास": "increased thirst",
        "वजन बढ़ना": "weight gain",
        "कान दर्द": "ear pain",
        "कंपन": "tremors",
        "पीलिया": "jaundice",
        "मधुमेह": "diabetes",
        "बवासीर": "hemorrhoids",
        "अपच": "indigestion",
        "दवा": "medicine",
        "जड़ी बूटी": "herb",
        "उपचार": "remedy",
        "दोष": "dosha",
        "वात": "vata",
        "पित्त": "pitta",
        "कफ": "kapha",
        "आहार": "diet",
    },
    "ml": {
        "പനി": "fever",
        "ക്ഷീണം": "fatigue",
        "ശരീരവേദന": "body aches",
        "തലവേദന": "migraine anxiety dizziness",
        "ചുമ": "cough",
        "വരണ്ട ചുമ": "dry cough",
        "ജലദോഷം": "runny nose sneezing",
        "മൂക്കടപ്പ്": "nasal congestion",
        "തൊണ്ടവേദന": "sore throat",
        "ശ്വാസംമുട്ടൽ": "breathlessness",
        "വയറുവേദന": "abdominal pain",
        "വയറു വീർക്കൽ": "bloating",
        "നെഞ്ചെരിച്ചിൽ": "heartburn acidity",
        "ഓക്കാനം": "nausea",
        "ഛർദ്ദി": "vomiting",
        "മലബന്ധം": "constipation hard stools",
        "വിശപ്പില്ലായ്മ": "loss of appetite",
        "ചൊറിച്ചിൽ": "itching",
        "ചുവപ്പ്": "redness",
        "തടിപ്പ്": "rashes",
        "മുഖക്കുരു": "papules and pustules oily skin",
        "ഉറക്കമില്ലായ്മ": "insomnia sleep disturbances",
        "ഉത്കണ്ഠ": "anxiety",
        "തലകറക്കം": "dizziness",
        "നെഞ്ചുവേദന": "chest pain",
        "മൂത്രത്തിൽ എരിച്ചിൽ": "burning urination",
        "അമിത ദാഹം": "increased thirst",
        "ഭാരം കൂടൽ": "weight gain",
        "ചെവിവേദന": "ear pain",
        "വിറയൽ": "tremors",
        "മഞ്ഞപ്പിത്തം": "jaundice",
        "പ്രമേഹം": "diabetes",
        "ദഹനക്കേട്": "indigestion",
        "മരുന്ന്": "medicine",
        "ഔഷധം": "herb",
        "ചികിത്സ": "remedy",
        "ദോഷം": "dosha",
        "വാതം": "vata",
        "പിത്തം": "pitta",
        "കഫം": "kapha",
        "ഭക്ഷണം": "diet",
    },
}

OFFLINE_HEADERS: Dict[str, Dict[str, str]] = {
    "ta": {
        "Possible Conditions": "சாத்தியமான நோய்கள்",
        "Herbs & Medicines": "மூலிகைகள் மற்றும் மருந்துகள்",
        "Remedies": "ஆயுர்வேத வைத்தியம்",
        "Dosha Type": "தோஷ வகை",
        "Contraindications": "தவிர்க்க வேண்டியவை",
        "Disclaimer": "பொறுப்புத்துறப்பு: இது கல்வி மற்றும் ஆராய்ச்சி நோக்கத்திற்கானது மட்டுமே; மருத்துவ ஆலோசனைக்கு மாற்றல்ல.",
    },
    "hi": {
        "Possible Conditions": "संभावित स्थितियां",
        "Herbs & Medicines": "जड़ी-बूटियां और औषधियां",
        "Remedies": "आयुर्वेदिक उपचार",
        "Dosha Type": "दोष प्रकार",
        "Contraindications": "सावधानियां और निषेध",
        "Disclaimer": "अस्वीकरण: यह जानकारी केवल शैक्षिक और शोध उद्देश्य के लिए है, चिकित्सीय निदान का विकल्प नहीं है।",
    },
    "ml": {
        "Possible Conditions": "സാധ്യതയുള്ള രോഗങ്ങൾ",
        "Herbs & Medicines": "ഔഷധങ്ങളും മരുന്നുകളും",
        "Remedies": "ആയുർവേദ പ്രതിവിധികൾ",
        "Dosha Type": "ദോഷ തരം",
        "Contraindications": "ഒഴിവാക്കേണ്ടവ / മുന്നറിയിപ്പുകൾ",
        "Disclaimer": "അറിയിപ്പ്: ഇത് വിദ്യാഭ്യാസ-ഗവേഷണ ആവശ്യങ്ങൾക്ക് മാത്രമുള്ളതാണ്; വൈദ്യോപദേശത്തിന് പകരമല്ല.",
    },
}


def detect_language_unicode(text: str) -> Dict[str, object]:
    """Detect English, Tamil, Hindi, or Malayalam from Unicode character ranges."""
    if not text or not text.strip():
        return {
            "code": "en",
            "name": "English",
            "native_name": "English",
            "script": "Latin",
            "counts": {"ta": 0, "hi": 0, "ml": 0, "en": 0},
        }

    counts = {"ta": 0, "hi": 0, "ml": 0, "en": 0}
    for ch in text:
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["hi"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["ml"] += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            counts["en"] += 1

    # Prefer Indic scripts whenever present so mixed English+Indic queries translate Indic terms
    indic_max_lang = max(("ta", "hi", "ml"), key=lambda k: counts[k])
    detected = indic_max_lang if counts[indic_max_lang] > 0 else "en"

    script_map = {
        "en": "Latin",
        "ta": "Tamil (தமிழ்)",
        "hi": "Devanagari (देवनागरी)",
        "ml": "Malayalam (മലയാളം)",
    }
    lang_info = SUPPORTED_LANGUAGES[detected]
    return {
        "code": detected,
        "name": lang_info["name"],
        "native_name": lang_info["native_name"],
        "script": script_map[detected],
        "counts": counts,
    }


def _offline_translate_to_english(text: str, source_lang: str) -> str:
    """Translate known Tamil/Hindi/Malayalam symptom & Ayurvedic terms offline."""
    lexicon = OFFLINE_TO_ENGLISH.get(source_lang, {})
    if not lexicon:
        return text

    translated = text
    # Replace longest phrases first to preserve multi-word matches
    for native_term, english_term in sorted(lexicon.items(), key=lambda kv: len(kv[0]), reverse=True):
        if native_term in translated:
            translated = translated.replace(native_term, f" {english_term} ")

    # Keep any ASCII words intact and collapse whitespace
    cleaned = re.sub(r"\s+", " ", translated).strip()
    return cleaned if cleaned else text


@lru_cache(maxsize=512)
def _google_translate_cached(text: str, source_lang: str, target_lang: str) -> str:
    """Call GoogleTranslator with LRU cache; raises on network failure."""
    if GoogleTranslator is None:
        raise RuntimeError("deep-translator is not installed.")
    translator = GoogleTranslator(source=source_lang, target=target_lang)
    result = translator.translate(text)
    if not result:
        raise ValueError("Empty translation returned.")
    return str(result).strip()


def translate_text(
    text: str,
    source_lang: str = "auto",
    target_lang: str = "en",
) -> Tuple[str, str]:
    """Translate text between English, Tamil, Hindi, and Malayalam.

    Returns (translated_text, method_used).
    """
    if not text or not text.strip():
        return "", "none"

    if source_lang == "auto":
        source_lang = str(detect_language_unicode(text)["code"])

    if source_lang == target_lang:
        return text.strip(), "identity"

    # Attempt online translation via deep-translator first
    if GoogleTranslator is not None:
        try:
            # Chunk long texts safely under Google Translate's 4500-char limit
            if len(text) <= 4000:
                translated = _google_translate_cached(text, source_lang, target_lang)
                return translated, "deep_translator"
            chunks = [text[i : i + 3500] for i in range(0, len(text), 3500)]
            translated_chunks = [
                _google_translate_cached(chunk, source_lang, target_lang) for chunk in chunks
            ]
            return " ".join(translated_chunks), "deep_translator"
        except Exception as exc:
            logger.warning(
                "Online translation (%s -> %s) unavailable (%s); using offline fallback.",
                source_lang,
                target_lang,
                exc,
            )

    if target_lang == "en" and source_lang in OFFLINE_TO_ENGLISH:
        return _offline_translate_to_english(text, source_lang), "offline_lexicon"

    if source_lang == "en" and target_lang in OFFLINE_HEADERS:
        localized = text
        for en_header, native_header in OFFLINE_HEADERS[target_lang].items():
            localized = localized.replace(en_header, native_header)
        return localized, "offline_header_fallback"

    return text.strip(), "fallback_original"


def detect_and_translate_to_english(
    text: str,
    selected_lang: str = "auto",
) -> Dict[str, object]:
    """Detect input language via Unicode script analysis and translate to English."""
    detection = detect_language_unicode(text)
    detected_code = str(detection["code"])

    # If the user entered non-Latin script, trust Unicode detection; otherwise respect UI selection
    effective_source = detected_code if detected_code != "en" else (
        selected_lang if selected_lang in SUPPORTED_LANGUAGES else "en"
    )
    if effective_source != "en" and detected_code == "en":
        # User selected Tamil/Hindi/Malayalam in UI but typed in English/transliteration
        effective_source = "en"

    english_text, method = translate_text(
        text,
        source_lang=effective_source,
        target_lang="en",
    )

    return {
        "original_text": text,
        "detected_language": detection,
        "english_text": english_text,
        "translation_method": method,
        "was_translated": effective_source != "en",
    }
