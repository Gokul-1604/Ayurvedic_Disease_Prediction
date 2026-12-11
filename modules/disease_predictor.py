"""Disease prediction service using the trained TF-IDF + Stacking Ensemble."""

from __future__ import annotations

import threading
from typing import Any, Dict, List

import numpy as np

from config import MEDICAL_DISCLAIMER, TOP_K_PREDICTIONS
from modules.data_preprocessing import clean_symptom_text, expand_symptom_synonyms
from modules.knowledge_base import get_disease_ayurvedic_info
from modules.language_service import detect_and_translate_to_english, translate_text
from modules.model_trainer import train_and_save_model

_MODEL_LOCK = threading.Lock()
_CACHED_ARTIFACT: Dict[str, Any] | None = None


def get_model_artifact(force_reload: bool = False) -> Dict[str, Any]:
    """Thread-safe lazy loader for the trained TF-IDF + Stacking model."""
    global _CACHED_ARTIFACT
    with _MODEL_LOCK:
        if _CACHED_ARTIFACT is None or force_reload:
            _CACHED_ARTIFACT = train_and_save_model(force_retrain=False)
        return _CACHED_ARTIFACT


def predict_diseases(
    symptom_text: str,
    selected_lang: str = "auto",
    top_k: int = TOP_K_PREDICTIONS,
) -> Dict[str, Any]:
    """Predict top-K diseases from multilingual symptom text and attach Ayurvedic evidence."""
    raw_input = (symptom_text or "").strip()
    if len(raw_input) < 2:
        raise ValueError("Please enter your symptoms (at least 2 characters).")

    lang_result = detect_and_translate_to_english(raw_input, selected_lang=selected_lang)
    english_text = str(lang_result["english_text"])
    detected_code = str(lang_result["detected_language"]["code"])

    # Determine output language: prefer explicit UI selection if valid, else detected script
    output_lang = selected_lang if selected_lang in ("en", "ta", "hi", "ml") else detected_code

    normalized_query = expand_symptom_synonyms(english_text)
    if not normalized_query:
        normalized_query = clean_symptom_text(english_text)

    artifact = get_model_artifact()
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]
    classes = artifact["classes"]
    condition_meta = artifact.get("condition_meta", {})

    X_vec = vectorizer.transform([normalized_query])
    if X_vec.nnz == 0:
        raise ValueError(
            "No recognizable clinical symptom terms were found in your input. "
            "Try describing symptoms such as fever, cough, acidity, headache, itching, or fatigue."
        )

    # Extract matched TF-IDF tokens for transparency
    feature_names = vectorizer.get_feature_names_out()
    nonzero_cols = X_vec.nonzero()[1]
    matched_tokens = sorted(
        [(float(X_vec[0, col]), str(feature_names[col])) for col in nonzero_cols],
        reverse=True,
    )
    top_matched_features = [tok for _, tok in matched_tokens[:10]]

    probs = model.predict_proba(X_vec)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]

    # Collect base estimator probabilities for consensus transparency
    estimator_top_picks: Dict[str, str] = {}
    for est_name, est in model.named_estimators_.items():
        try:
            est_probs = est.predict_proba(X_vec)[0]
            est_idx = int(np.argmax(est_probs))
            estimator_top_picks[est_name] = str(classes[est_idx])
        except Exception:
            continue

    predictions: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, start=1):
        disease_name = str(classes[idx])
        prob = float(probs[idx])
        meta = condition_meta.get(disease_name, {})
        ayur_info = get_disease_ayurvedic_info(disease_name)

        predictions.append(
            {
                "rank": rank,
                "disease": disease_name,
                "base_condition": meta.get("base_condition", disease_name),
                "probability": round(prob, 4),
                "percentage": round(prob * 100, 2),
                "primary_dosha": meta.get("primary_dosha", ayur_info.get("dosha", {}).get("primary_dosha", "Tridoshic")),
                "body_system": meta.get("body_system", "General"),
                "chronic_acute": meta.get("chronic_acute", "Acute"),
                "record_count": meta.get("record_count", ayur_info.get("matched_records", 0)),
                "ayurvedic_info": ayur_info,
            }
        )

    # Build a localized summary sentence for TTS and quick display
    top_disease = predictions[0]["disease"] if predictions else ""
    top_pct = predictions[0]["percentage"] if predictions else 0.0
    summary_en = (
        f"Top predicted condition is {top_disease} with {top_pct:.1f}% model confidence. "
        f"Educational use only; consult a qualified doctor for diagnosis."
    )
    localized_summary, _ = (
        translate_text(summary_en, source_lang="en", target_lang=output_lang)
        if output_lang != "en"
        else (summary_en, "identity")
    )

    return {
        "input": {
            "original_text": raw_input,
            "english_text": english_text,
            "normalized_query": normalized_query,
            "detected_language": lang_result["detected_language"],
            "was_translated": lang_result["was_translated"],
            "translation_method": lang_result["translation_method"],
            "output_language": output_lang,
        },
        "nlp_features": {
            "matched_tfidf_terms": top_matched_features,
            "total_vocab_size": len(feature_names),
        },
        "base_model_consensus": estimator_top_picks,
        "predictions": predictions,
        "localized_summary": localized_summary,
        "disclaimer": MEDICAL_DISCLAIMER,
    }
