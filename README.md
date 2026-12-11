# AI-Based Ayurvedic Disease Prediction and Clinical Evidence Assistant

A multilingual Flask + Scikit-Learn web application that predicts the top five candidate conditions from user-entered or spoken symptoms (English, Tamil, Hindi, Malayalam) and retrieves grounded Ayurvedic clinical evidence from the 10,000-record `ayurveda_dataset.csv` knowledge base.

## Project Structure

```
ml_project/
├── app.py                        # Flask entry point and REST API
├── config.py                     # Paths, language profiles, ML constants, disclaimer
├── requirements.txt              # Python dependencies
├── ayurveda_dataset.csv          # 10,000-record Ayurvedic knowledge base (77 base conditions)
├── models/
│   └── ayur_stacking_model.joblib # Saved TF-IDF + StackingClassifier artifact
├── modules/
│   ├── data_preprocessing.py     # Dataset loading, cleaning, base condition consolidation, synonym normalization
│   ├── model_trainer.py          # TF-IDF (1-2 grams) + StackingClassifier (ComplementNB, LogReg, SGD -> LogReg)
│   ├── disease_predictor.py      # Multilingual inference & Top-5 prediction ranking
│   ├── knowledge_base.py         # Clinical evidence, herbs, Doshas, diet, lifestyle, contraindications, citations
│   ├── language_service.py       # Unicode script detection & translation (EN, TA, HI, ML)
│   ├── ayurbot.py                # BM25-grounded multilingual Ayurvedic chat assistant
│   └── voice_service.py          # Web Speech API language tags & TTS speech preparation
├── templates/
│   └── index.html                # Dark medical dashboard UI
└── static/
    ├── css/style.css             # Dark medical theme, responsive layout, accessibility styles
    └── js/app.js                 # Prediction workflow, AyurBot drawer, Web Speech STT/TTS
```

## Installation & Running

1. **Create and activate a virtual environment (recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **(Optional) Pre-train or retrain the ML model:**
   `app.py` automatically trains and saves the model on first launch if `models/ayur_stacking_model.joblib` does not exist. You can also run training explicitly:
   ```powershell
   python -m modules.model_trainer
   ```

4. **Start the application:**
   ```powershell
   python app.py
   ```

5. **Open in your browser:**
   Navigate to `http://127.0.0.1:5000` (use Google Chrome or Microsoft Edge for full Web Speech API voice input and text-to-speech support).

## Medical Disclaimer

Disease predictions, confidence scores, and Ayurvedic information displayed by this application are for **educational and research purposes only**. They do not constitute a confirmed medical diagnosis or a substitute for professional medical advice, diagnosis, or treatment.
