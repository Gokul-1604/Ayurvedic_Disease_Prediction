"""Voice interaction support (Web Speech API config & clean TTS text formatting)."""

from __future__ import annotations

import re
from typing import Dict

from config import SUPPORTED_LANGUAGES
from modules.language_service import translate_text


def get_voice_language_profiles() -> Dict[str, Dict[str, str]]:
    """Return Web Speech API recognition and synthesis language tags for all 4 languages."""
    return {
        code: {
            "code": code,
            "name": meta["name"],
            "native_name": meta["native_name"],
            "recognition_lang": meta["speech_lang"],
            "tts_lang": meta["tts_lang"],
            "fallback_tts_lang": meta["fallback_tts"],
        }
        for code, meta in SUPPORTED_LANGUAGES.items()
    }


def prepare_tts_speech_text(text: str, target_lang: str = "en") -> Dict[str, str]:
    """Sanitize text for natural speech synthesis and optionally translate to target_lang."""
    cleaned = re.sub(r"[•*|#`]+", ". ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if target_lang in SUPPORTED_LANGUAGES and target_lang != "en":
        spoken_text, method = translate_text(cleaned, source_lang="en", target_lang=target_lang)
    else:
        spoken_text, method = cleaned, "identity"

    profile = SUPPORTED_LANGUAGES.get(target_lang, SUPPORTED_LANGUAGES["en"])
    return {
        "spoken_text": spoken_text,
        "tts_lang": profile["tts_lang"],
        "fallback_tts_lang": profile["fallback_tts"],
        "translation_method": method,
    }
