"""Data loading, cleaning, and NLP preprocessing for the Ayurvedic dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config import DATASET_PATH, MIN_CLASS_SAMPLES_FOR_CV

VARIANT_SUFFIX_PATTERN = re.compile(r"\s*-\s*variant\s*\d+\s*$", re.IGNORECASE)
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]+")
WHITESPACE_PATTERN = re.compile(r"\s+")

# Maps common everyday English/clinical terms into vocabulary present in the dataset's
# Symptoms column so natural-language user queries map accurately onto TF-IDF features.
SYMPTOM_SYNONYM_MAP: Dict[str, str] = {
    "stomach ache": "abdominal pain",
    "stomach pain": "abdominal pain",
    "belly pain": "abdominal pain",
    "tummy pain": "abdominal pain",
    "gas": "bloating belching",
    "gastric": "bloating belching acidity",
    "acid reflux": "acidity heartburn sour belching",
    "indigestion": "bloating belching nausea acidity",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "weakness": "fatigue chronic low energy",
    "exhaustion": "fatigue chronic low energy",
    "body ache": "body aches",
    "body pain": "body aches",
    "joint pain": "pain radiating limb",
    "high temperature": "fever",
    "chills": "fever",
    "headache": "anxiety insomnia dizziness",
    "migraine": "anxiety insomnia dizziness",
    "sleeplessness": "insomnia sleep disturbances",
    "trouble sleeping": "insomnia sleep disturbances",
    "stress": "anxiety excessive worrying",
    "tension": "anxiety excessive worrying",
    "shortness of breath": "breathlessness",
    "difficulty breathing": "breathlessness",
    "breathing trouble": "breathlessness",
    "wheeze": "wheezing",
    "phlegm": "chest congestion cough",
    "mucus": "chest congestion post-nasal drip",
    "blocked nose": "nasal congestion runny nose",
    "stuffy nose": "nasal congestion",
    "nosebleed": "epistaxis unexplained bleeding",
    "pimples": "papules pustules oily skin",
    "acne": "papules pustules oily skin",
    "rash": "rashes itching redness",
    "skin rash": "rashes itching redness",
    "itchy skin": "itching redness",
    "white patches": "white depigmented patches",
    "vitiligo": "white depigmented patches",
    "loose motion": "altered bowel habits",
    "diarrhea": "altered bowel habits",
    "hard stool": "constipation hard stools",
    "difficulty passing stool": "constipation hard stools",
    "pee burning": "burning urination",
    "painful urination": "burning urination",
    "frequent peeing": "frequent urination polyuria",
    "high blood sugar": "increased thirst excessive urination sugar urine",
    "diabetes": "increased thirst excessive urination sugar urine polyuria",
    "swelling": "edema swelling legs",
    "water retention": "edema",
    "hair loss": "chronic low energy",
    "dizziness": "dizziness fainting",
    "vertigo": "dizziness",
    "earache": "ear pain",
    "ringing in ear": "tinnitus",
    "hearing loss": "decreased hearing",
    "fits": "seizures loss consciousness",
    "convulsions": "seizures",
    "shaking": "tremors",
    "memory loss": "memory issues",
    "forgetfulness": "memory issues",
    "period problem": "irregular periods pelvic pain",
    "menstrual pain": "irregular periods pelvic pain",
    "throat pain": "sore throat throat irritation",
    "chest pain": "chest pain palpitations",
    "heart palpitations": "palpitations",
    "weight gain": "weight gain excessive hunger",
    "obesity": "weight gain excessive hunger",
}


def clean_symptom_text(text: str) -> str:
    """Normalize symptom text for TF-IDF vectorization."""
    if not isinstance(text, str):
        return ""
    normalized = text.lower().strip()
    normalized = normalized.replace(";", " ").replace(",", " ").replace("/", " ")
    normalized = NON_ALNUM_PATTERN.sub(" ", normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def expand_symptom_synonyms(text: str) -> str:
    """Append canonical dataset symptom terms when everyday synonyms appear."""
    cleaned = clean_symptom_text(text)
    if not cleaned:
        return ""
    expansions: List[str] = []
    for phrase, canonical in SYMPTOM_SYNONYM_MAP.items():
        if re.search(rf"\b{re.escape(phrase)}\b", cleaned):
            expansions.append(canonical)
    if expansions:
        return f"{cleaned} {' '.join(expansions)}".strip()
    return cleaned


def extract_base_condition(problem_name: str) -> str:
    """Strip '- variant N' suffix to obtain the canonical base condition."""
    if not isinstance(problem_name, str):
        return ""
    return VARIANT_SUFFIX_PATTERN.sub("", problem_name).strip()


def load_and_preprocess_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the Ayurvedic CSV dataset and derive clean columns for ML & retrieval."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)

    text_columns = [
        "Problem",
        "Symptoms",
        "Remedies",
        "Medicines",
        "Source",
        "Dosha Type",
        "Body System",
        "Chronic/Acute",
        "Treatment Type",
        "Contraindications",
        "Preventive Advice",
        "Seasonal Suitability",
        "Gender/Age Relevance",
        "Classical Texts",
        "Modern Evidence",
        "Institutional Endorsements",
        "WHO Strategy Reference",
        "Authentication Notes",
    ]
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    df["Confidence"] = pd.to_numeric(df.get("Confidence", 0.0), errors="coerce").fillna(0.0)
    df["Auth_Score"] = pd.to_numeric(df.get("Auth_Score", 0.0), errors="coerce").fillna(0.0)

    # Derive canonical 77 base conditions and consolidate rare variants (<3 samples)
    # into their base condition so 3-fold stratified CV operates on real records only.
    df["Base_Condition"] = df["Problem"].apply(extract_base_condition)
    problem_counts = df["Problem"].value_counts()
    df["Target_Class"] = df["Problem"].where(
        df["Problem"].map(problem_counts) >= MIN_CLASS_SAMPLES_FOR_CV,
        df["Base_Condition"],
    )

    df["Clean_Symptoms"] = df["Symptoms"].apply(clean_symptom_text)
    df["Contraindications_Display"] = df["Contraindications"].replace(
        "",
        "No specific contraindication recorded; consult a qualified practitioner if pregnant, nursing, or on medication.",
    )
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Compute summary statistics from the loaded dataset."""
    return {
        "total_records": int(len(df)),
        "raw_problem_labels": int(df["Problem"].nunique()),
        "base_conditions": int(df["Base_Condition"].nunique()),
        "ml_target_classes": int(df["Target_Class"].nunique()),
        "unique_symptom_profiles": int(df["Symptoms"].nunique()),
        "body_systems": sorted(x for x in df["Body System"].unique() if x),
        "dosha_types": sorted(x for x in df["Dosha Type"].unique() if x),
    }
