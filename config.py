"""Configuration settings for the AI-Based Ayurvedic Disease Prediction application."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "ayurveda_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "ayur_stacking_model.joblib"

SUPPORTED_LANGUAGES = {
    "en": {
        "name": "English",
        "native_name": "English",
        "speech_lang": "en-IN",
        "tts_lang": "en-IN",
        "fallback_tts": "en-US",
    },
    "ta": {
        "name": "Tamil",
        "native_name": "தமிழ்",
        "speech_lang": "ta-IN",
        "tts_lang": "ta-IN",
        "fallback_tts": "ta",
    },
    "hi": {
        "name": "Hindi",
        "native_name": "हिन्दी",
        "speech_lang": "hi-IN",
        "tts_lang": "hi-IN",
        "fallback_tts": "hi",
    },
    "ml": {
        "name": "Malayalam",
        "native_name": "മലയാളം",
        "speech_lang": "ml-IN",
        "tts_lang": "ml-IN",
        "fallback_tts": "ml",
    },
}

MIN_CLASS_SAMPLES_FOR_CV = 3
CV_FOLDS = 3
TOP_K_PREDICTIONS = 5
RANDOM_STATE = 42

MEDICAL_DISCLAIMER = (
    "Disease predictions, probability scores, and Ayurvedic information provided by this "
    "system are for educational and research purposes only. They are not a confirmed medical "
    "diagnosis or a substitute for professional medical advice, diagnosis, or treatment. "
    "Always consult a qualified physician or certified Ayurvedic practitioner before starting "
    "any herbal remedy or clinical regimen."
)
