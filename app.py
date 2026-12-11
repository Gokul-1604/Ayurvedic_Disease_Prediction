"""Flask application for AI-Based Ayurvedic Disease Prediction and Clinical Evidence Assistant."""

from __future__ import annotations

import logging
from urllib.parse import unquote

from flask import Flask, jsonify, render_template, request

from config import MEDICAL_DISCLAIMER, SUPPORTED_LANGUAGES
from modules.ayurbot import generate_ayurbot_reply
from modules.disease_predictor import get_model_artifact, predict_diseases
from modules.knowledge_base import (
    get_disease_ayurvedic_info,
    get_quick_symptoms,
    list_all_base_conditions,
)
from modules.voice_service import get_voice_language_profiles, prepare_tts_speech_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)


@app.errorhandler(404)
def not_found(_err):
    return jsonify({"error": "Requested resource was not found."}), 404


@app.errorhandler(500)
def server_error(err):
    logger.exception("Unhandled server error: %s", err)
    return jsonify({"error": "An internal server error occurred. Please try again."}), 500


@app.route("/", methods=["GET"])
def index():
    """Render the main dark medical dashboard."""
    artifact = get_model_artifact()
    return render_template(
        "index.html",
        languages=SUPPORTED_LANGUAGES,
        voice_profiles=get_voice_language_profiles(),
        quick_symptoms=get_quick_symptoms(),
        dataset_summary=artifact["dataset_summary"],
        model_metrics=artifact["metrics"],
        disclaimer=MEDICAL_DISCLAIMER,
    )


@app.route("/api/health", methods=["GET"])
def api_health():
    """Health check endpoint."""
    artifact = get_model_artifact()
    return jsonify(
        {
            "status": "ok",
            "records": artifact["dataset_summary"]["total_records"],
            "base_conditions": artifact["dataset_summary"]["base_conditions"],
            "ml_classes": artifact["dataset_summary"]["ml_target_classes"],
        }
    )


@app.route("/api/meta", methods=["GET"])
def api_meta():
    """Return dataset, ML metrics, language profiles, and 77 base conditions."""
    artifact = get_model_artifact()
    return jsonify(
        {
            "languages": SUPPORTED_LANGUAGES,
            "voice_profiles": get_voice_language_profiles(),
            "quick_symptoms": get_quick_symptoms(),
            "dataset_summary": artifact["dataset_summary"],
            "model_metrics": artifact["metrics"],
            "base_conditions": list_all_base_conditions(),
            "disclaimer": MEDICAL_DISCLAIMER,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Detect language, translate to English, vectorize with TF-IDF, and predict Top 5 diseases."""
    payload = request.get_json(silent=True) or {}
    symptoms = str(payload.get("symptoms", "")).strip()
    language = str(payload.get("language", "auto")).strip().lower()

    if not symptoms:
        return jsonify({"error": "Please enter symptoms before running prediction."}), 400

    try:
        result = predict_diseases(symptom_text=symptoms, selected_lang=language)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        return jsonify({"error": "Unable to complete disease prediction right now."}), 500


@app.route("/api/disease/<path:disease_name>", methods=["GET"])
def api_disease_detail(disease_name: str):
    """Retrieve complete Ayurvedic evidence for any condition in the dataset."""
    decoded_name = unquote(disease_name).strip()
    info = get_disease_ayurvedic_info(decoded_name)
    if not info:
        return jsonify({"error": f"No Ayurvedic knowledge base entry found for '{decoded_name}'."}), 404
    return jsonify(info)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """AyurBot multilingual conversational endpoint."""
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    language = str(payload.get("language", "auto")).strip().lower()
    context_disease = str(payload.get("context_disease", "")).strip()

    if not message:
        return jsonify({"error": "Please enter a question for AyurBot."}), 400

    try:
        reply_payload = generate_ayurbot_reply(
            message=message,
            selected_lang=language,
            context_disease=context_disease,
        )
        return jsonify(reply_payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("AyurBot error: %s", exc)
        return jsonify({"error": "AyurBot could not process your question right now."}), 500


@app.route("/api/tts-prepare", methods=["POST"])
def api_tts_prepare():
    """Prepare localized speech-friendly text for Web Speech API synthesis."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    language = str(payload.get("language", "en")).strip().lower()
    if not text:
        return jsonify({"error": "No text provided for speech synthesis."}), 400
    try:
        return jsonify(prepare_tts_speech_text(text=text, target_lang=language))
    except Exception as exc:
        logger.exception("TTS preparation error: %s", exc)
        return jsonify({"error": "Unable to prepare audio text."}), 500


if __name__ == "__main__":
    # Warm up ML artifact and knowledge base before serving requests
    logger.info("Initializing Ayurvedic Disease Prediction & Clinical Evidence Assistant...")
    get_model_artifact()
    app.run(host="127.0.0.1", port=5000, debug=False)
