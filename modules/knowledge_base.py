"""Ayurvedic Knowledge Base retrieval across 10,000 CSV records and 77 base conditions."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List

import pandas as pd

from config import DATASET_PATH, MEDICAL_DISCLAIMER
from modules.data_preprocessing import extract_base_condition, load_and_preprocess_dataset

DIET_KEYWORDS = (
    "diet",
    "food",
    "foods",
    "meal",
    "meals",
    "eat",
    "drink",
    "sip",
    "boiled water",
    "tea",
    "milk",
    "buttermilk",
    "chaas",
    "khichdi",
    "dal",
    "honey",
    "lemon water",
    "cumin",
    "jeera",
    "apples",
    "banana",
    "fruits",
    "ghee",
    "sugar",
    "salt",
    "processed",
    "fried",
    "cold/raw",
)

NON_DIET_KEYWORDS = (
    "topical",
    "massage",
    "abhyanga",
    "shiroabhyanga",
    "yoga",
    "pranayama",
    "meditation",
    "mindfulness",
    "steam",
    "inhalation",
    "panchakarma",
    "poultice",
    "compress",
    "sitz bath",
    "bath",
    "apply",
    "paste",
    "rose water",
)

LIFESTYLE_KEYWORDS = (
    "yoga",
    "pranayama",
    "breathing",
    "meditation",
    "mindfulness",
    "sleep",
    "rest",
    "massage",
    "abhyanga",
    "steam",
    "inhalation",
    "bath",
    "panchakarma",
    "compress",
    "poultice",
    "elevation",
    "routine",
)

QUICK_SYMPTOM_PRESETS: List[Dict[str, str]] = [
    {
        "label": "Digestive & Acidity",
        "en": "nausea; vomiting; sour belching; heartburn; acidity",
        "ta": "குமட்டல், வாந்தி, புளித்த ஏப்பம், நெஞ்செரிச்சல்",
        "hi": "मतली, उल्टी, सीने में जलन, एसिडिटी",
        "ml": "ഓക്കാനം, ഛർദ്ദി, നെഞ്ചെരിച്ചിൽ",
    },
    {
        "label": "Fever & Body Aches",
        "en": "fever; fatigue; malaise; body aches",
        "ta": "காய்ச்சல், சோர்வு, உடல் வலி",
        "hi": "बुखार, थकान, शरीर में दर्द",
        "ml": "പനി, ക്ഷീണം, ശരീരവേദന",
    },
    {
        "label": "Respiratory & Cough",
        "en": "cough; chest congestion; breathlessness; wheezing; throat irritation",
        "ta": "இருமல், மூச்சு திணறல், தொண்டை வலி",
        "hi": "खांसी, सांस फूलना, गले में दर्द",
        "ml": "ചുമ, ശ്വാസംമുട്ടൽ, തൊണ്ടവേദന",
    },
    {
        "label": "Stress & Migraine",
        "en": "anxiety; insomnia; excessive worrying; dizziness",
        "ta": "பதட்டம், தூக்கமின்மை, தலைவலி, மயக்கம்",
        "hi": "चिंता, अनिद्रा, सिरदर्द, चक्कर",
        "ml": "ഉത്കണ്ഠ, ഉറക്കമില്ലായ്മ, തലകറക്കം",
    },
    {
        "label": "Skin & Rash",
        "en": "itching; redness; rashes; scaling; pigmentation changes",
        "ta": "அரிப்பு, சிவத்தல், தடிப்பு",
        "hi": "खुजली, लालिमा, दाने",
        "ml": "ചൊറിച്ചിൽ, ചുവപ്പ്, തടിപ്പ്",
    },
    {
        "label": "Urinary & Thirst",
        "en": "burning urination; frequent urination; increased thirst; excessive urination",
        "ta": "சிறுநீர் எரிச்சல், அதிக தாகம்",
        "hi": "पेशाब में जलन, ज्यादा प्यास",
        "ml": "മൂത്രത്തിൽ എരിച്ചിൽ, അമിത ദാഹം",
    },
]


@lru_cache(maxsize=1)
def get_dataset() -> pd.DataFrame:
    """Cached dataframe loader for ayurveda_dataset.csv."""
    return load_and_preprocess_dataset(DATASET_PATH)


def _split_semicolon_items(series: pd.Series) -> List[str]:
    """Split semicolon-delimited text entries and return ranked unique items."""
    counter: Counter[str] = Counter()
    for raw in series:
        if not raw:
            continue
        for part in str(raw).split(";"):
            item = part.strip()
            if item:
                counter[item] += 1
    return [item for item, _ in counter.most_common()]


def _split_comma_items(series: pd.Series) -> List[str]:
    """Split comma-delimited herb/medicine lists and return ranked items."""
    counter: Counter[str] = Counter()
    for raw in series:
        if not raw:
            continue
        for part in str(raw).split(","):
            item = part.strip()
            if item:
                counter[item] += 1
    return [item for item, _ in counter.most_common()]


def _compute_dosha_breakdown(dosha_series: pd.Series) -> Dict[str, Any]:
    """Compute Vata, Pitta, Kapha involvement percentages and raw label counts."""
    raw_counts = Counter(x for x in dosha_series if x)
    elemental = Counter({"Vata": 0, "Pitta": 0, "Kapha": 0})
    for label, count in raw_counts.items():
        if label == "Tridoshic":
            elemental["Vata"] += count
            elemental["Pitta"] += count
            elemental["Kapha"] += count
        else:
            for d in ("Vata", "Pitta", "Kapha"):
                if d in label:
                    elemental[d] += count

    total_mentions = sum(elemental.values()) or 1
    percentages = {
        dosha: round((cnt / total_mentions) * 100, 1)
        for dosha, cnt in elemental.items()
    }
    return {
        "primary_dosha": raw_counts.most_common(1)[0][0] if raw_counts else "Tridoshic",
        "distribution": dict(raw_counts.most_common()),
        "elemental_percentages": percentages,
    }


def get_disease_ayurvedic_info(disease_name: str) -> Dict[str, Any]:
    """Retrieve complete Ayurvedic evidence for a predicted disease or base condition."""
    df = get_dataset()
    query = (disease_name or "").strip()
    if not query:
        return {}

    # Try exact Target_Class / Problem match first, then Base_Condition, then substring
    subset = df[df["Target_Class"].str.lower() == query.lower()]
    if subset.empty:
        subset = df[df["Problem"].str.lower() == query.lower()]
    if subset.empty:
        base = extract_base_condition(query)
        subset = df[df["Base_Condition"].str.lower() == base.lower()]
    if subset.empty:
        subset = df[df["Base_Condition"].str.lower().str.contains(re.escape(query.lower()), na=False)]

    if subset.empty:
        return {}

    base_condition = str(subset["Base_Condition"].mode().iloc[0])
    # Also gather full base-condition rows when a specific variant has only a few rows
    # so the user sees rich classical evidence alongside the specific variant details.
    base_subset = df[df["Base_Condition"] == base_condition]
    evidence_df = subset if len(subset) >= 5 else base_subset

    all_remedies = _split_semicolon_items(evidence_df["Remedies"])
    diet_recs: List[str] = []
    lifestyle_recs: List[str] = []
    herbal_remedies: List[str] = []

    for rem in all_remedies:
        low = rem.lower()
        is_non_diet = any(k in low for k in NON_DIET_KEYWORDS)
        is_diet = (not is_non_diet) and any(k in low for k in DIET_KEYWORDS)
        is_life = any(k in low for k in LIFESTYLE_KEYWORDS)
        if is_diet:
            diet_recs.append(rem)
        if is_life:
            lifestyle_recs.append(rem)
        if not is_diet and not is_life:
            herbal_remedies.append(rem)
        elif any(k in low for k in ("tea", "decoction", "paste", "powder", "milk", "water", "gel", "oil", "triphala", "ginger", "turmeric", "ashwagandha", "shatavari", "gokshura", "sandalwood")):
            herbal_remedies.append(rem)

    preventive_advice = _split_semicolon_items(evidence_df["Preventive Advice"])
    for adv in preventive_advice:
        if adv not in lifestyle_recs:
            lifestyle_recs.append(adv)

    contraindications = [
        item for item, _ in Counter(x for x in evidence_df["Contraindications"] if x).most_common()
    ]
    if not contraindications:
        contraindications = [
            "No specific contraindications recorded in matched entries; consult a qualified practitioner before use during pregnancy, lactation, or concurrent medication."
        ]

    medicines = _split_comma_items(evidence_df["Medicines"])
    sources = [x for x, _ in Counter(x for x in evidence_df["Source"] if x).most_common(6)]
    symptoms_list = _split_semicolon_items(subset["Symptoms"])

    return {
        "disease_name": query,
        "base_condition": base_condition,
        "matched_records": int(len(subset)),
        "base_condition_records": int(len(base_subset)),
        "details": {
            "body_systems": [x for x, _ in Counter(evidence_df["Body System"]).most_common(4)],
            "chronic_acute": [x for x, _ in Counter(evidence_df["Chronic/Acute"]).most_common()],
            "treatment_types": _split_semicolon_items(evidence_df["Treatment Type"])[:6],
            "seasonal_suitability": [x for x, _ in Counter(evidence_df["Seasonal Suitability"]).most_common()],
            "gender_age_relevance": [x for x, _ in Counter(evidence_df["Gender/Age Relevance"]).most_common()],
            "associated_symptoms": symptoms_list[:10],
            "avg_confidence": round(float(evidence_df["Confidence"].mean()), 2),
            "avg_auth_score": round(float(evidence_df["Auth_Score"].mean()), 2),
        },
        "dosha": _compute_dosha_breakdown(evidence_df["Dosha Type"]),
        "ayurvedic_herbs": medicines[:10],
        "traditional_medicines": medicines[:10],
        "herbal_remedies": (herbal_remedies or all_remedies)[:8],
        "dietary_recommendations": diet_recs[:6],
        "lifestyle_recommendations": lifestyle_recs[:6],
        "contraindications": contraindications[:6],
        "classical_references": {
            "sources": sources,
            "classical_texts": str(evidence_df["Classical Texts"].iloc[0]),
            "modern_evidence": str(evidence_df["Modern Evidence"].iloc[0]),
            "institutional_endorsements": str(evidence_df["Institutional Endorsements"].iloc[0]),
            "who_strategy_reference": str(evidence_df["WHO Strategy Reference"].iloc[0]),
            "authentication_notes": str(evidence_df["Authentication Notes"].iloc[0]),
        },
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def list_all_base_conditions() -> List[Dict[str, Any]]:
    """Return summary cards for all 77 base conditions in the dataset."""
    df = get_dataset()
    items: List[Dict[str, Any]] = []
    for base, grp in df.groupby("Base_Condition"):
        top_meds = _split_comma_items(grp["Medicines"])[:4]
        items.append(
            {
                "name": str(base),
                "record_count": int(len(grp)),
                "primary_dosha": str(grp["Dosha Type"].mode().iloc[0]),
                "body_system": str(grp["Body System"].mode().iloc[0]),
                "chronic_acute": str(grp["Chronic/Acute"].mode().iloc[0]),
                "top_herbs": top_meds,
            }
        )
    items.sort(key=lambda x: x["name"])
    return items


def get_quick_symptoms() -> List[Dict[str, str]]:
    """Return quick symptom presets mapped to real dataset symptom profiles."""
    return QUICK_SYMPTOM_PRESETS
