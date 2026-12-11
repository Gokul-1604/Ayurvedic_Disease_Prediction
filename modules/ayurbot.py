"""AyurBot: Multilingual Ayurvedic Assistant grounded in the 10,000-record dataset."""

from __future__ import annotations

import re
import threading
from collections import Counter
from typing import Any, Dict, List, Tuple

from rank_bm25 import BM25Okapi

from config import MEDICAL_DISCLAIMER, SUPPORTED_LANGUAGES
from modules.data_preprocessing import clean_symptom_text, expand_symptom_synonyms
from modules.knowledge_base import get_dataset, get_disease_ayurvedic_info
from modules.language_service import detect_and_translate_to_english, translate_text

_BOT_LOCK = threading.Lock()
_BOT_INDEX: Dict[str, Any] | None = None

DOSHA_GUIDE: Dict[str, str] = {
    "vata": (
        "Vata Dosha (Air & Ether) governs movement, nervous system activity, breathing, and circulation. "
        "When aggravated, it often manifests as dryness, anxiety, insomnia, constipation, tremors, or joint discomfort. "
        "Ayurvedic balance emphasizes warm, nourishing cooked foods, sesame oil massage (Abhyanga), regular sleep routines, and calming pranayama."
    ),
    "pitta": (
        "Pitta Dosha (Fire & Water) governs digestion, metabolism, body temperature, and transformation. "
        "Excess Pitta commonly presents as acidity, heartburn, inflammation, skin redness/rashes, or irritability. "
        "Cooling herbs (Amalaki, Shatavari, Sandalwood, Coriander), avoiding excess spice/alcohol, and mindful cooling practices help restore balance."
    ),
    "kapha": (
        "Kapha Dosha (Earth & Water) governs structure, lubrication, immunity, and stability. "
        "Excess Kapha is linked with respiratory congestion, sinus heaviness, sluggish digestion, weight gain, and lethargy. "
        "Warm spices (Ginger, Pippali, Cinnamon), light warm meals, steam inhalation, and regular activity help pacify Kapha."
    ),
}

GREETING_WORDS = {"hi", "hello", "hey", "namaste", "vanakkam", "namaskaram", "help", "start"}

# Stopwords for disease-name matching so generic words don't bias scoring
QUERY_STOPWORDS = {
    "what", "are", "the", "for", "and", "or", "is", "in", "of", "to", "a", "an",
    "tell", "me", "about", "explain", "remedy", "remedies", "ayurvedic", "treatment",
    "herbs", "herb", "medicine", "medicines", "diet", "food", "lifestyle", "dosha",
    "contraindications", "check", "should", "can", "used", "uses", "please", "give",
    "suggest", "symptoms", "symptom", "disease", "condition", "this", "my",
}

# Common topic aliases mapped to exact Base_Condition names in ayurveda_dataset.csv
CONDITION_ALIASES: Dict[str, str] = {
    "headache": "Headaches (Shira Shula)",
    "headaches": "Headaches (Shira Shula)",
    "migraine": "Migraines",
    "fever": "Fever (Jwara)",
    "cold": "Cold (Shitaka)",
    "cough": "Cough (Kasa)",
    "jaundice": "Jaundice (Kamala)",
    "diabetes": "Diabetes (Madhumeha)",
    "sugar": "Diabetes (Madhumeha)",
    "skin rash": "Allergic Dermatitis",
    "rash": "Allergic Dermatitis",
    "rashes": "Allergic Dermatitis",
    "itching": "Dermatoses",
    "acidity": "Indigestion (Ajeerna)",
    "indigestion": "Indigestion (Ajeerna)",
    "gas": "Indigestion (Ajeerna)",
    "constipation": "Constipation (Vibandha)",
    "piles": "Hemorrhoids (Arshas)",
    "hemorrhoids": "Hemorrhoids (Arshas)",
    "asthma": "Asthma (Shwasa)",
    "ulcer": "Ulcers",
    "ulcers": "Ulcers",
    "arthritis": "Arthritis (Sandhivaata)",
    "joint pain": "Arthritis (Sandhivaata)",
    "obesity": "Obesity (Sthaulya)",
    "weight gain": "Obesity (Sthaulya)",
    "acne": "Acne",
    "pimples": "Acne",
    "anemia": "Anemia",
    "insomnia": "Insomnia (Anidra)",
    "stress": "Stress / Anxiety",
    "anxiety": "Stress / Anxiety",
    "diarrhea": "Diarrhea/Dysentery (Atisara)",
    "loose motion": "Diarrhea/Dysentery (Atisara)",
}


def _tokenize(text: str) -> List[str]:
    return [tok for tok in clean_symptom_text(text).split() if len(tok) > 1]


def _build_bm25_index() -> Dict[str, Any]:
    """Build a weighted BM25 + condition-title index over all 77 base conditions."""
    df = get_dataset()
    docs: List[Dict[str, Any]] = []
    tokenized_corpus: List[List[str]] = []

    for base, grp in df.groupby("Base_Condition"):
        base_str = str(base)
        top_symptoms = "; ".join(grp["Symptoms"].value_counts().head(4).index.tolist())
        medicines = ", ".join(
            [
                m
                for m, _ in Counter(
                    x.strip() for row in grp["Medicines"] for x in row.split(",") if x.strip()
                ).most_common(12)
            ]
        )
        remedies = " ".join(grp["Remedies"].drop_duplicates().head(4).tolist())
        doshas = ", ".join(grp["Dosha Type"].value_counts().head(3).index.tolist())
        systems = ", ".join(grp["Body System"].value_counts().head(3).index.tolist())
        contras = ", ".join([c for c in grp["Contraindications"].unique() if c][:4])

        # Repeat base_condition title tokens so condition names carry higher weight than incidental symptoms
        combined_text = (
            f"{base_str} {base_str} {base_str} {systems} {doshas} {top_symptoms} {medicines} {remedies} {contras}"
        )
        docs.append(
            {
                "base_condition": base_str,
                "name_tokens": set(_tokenize(base_str)),
                "record_count": int(len(grp)),
                "medicines": medicines,
                "doshas": doshas,
                "systems": systems,
            }
        )
        tokenized_corpus.append(_tokenize(combined_text))

    bm25 = BM25Okapi(tokenized_corpus)

    # Build a frequency-ranked herb -> conditions & sample remedies lookup across all 10,000 rows
    herb_counts: Dict[str, Counter] = {}
    herb_remedies: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        cond = str(row["Base_Condition"])
        meds = [m.strip() for m in str(row["Medicines"]).split(",") if m.strip()]
        rems = [r.strip() for r in str(row["Remedies"]).split(";") if r.strip()]
        for med in meds:
            key = med.lower()
            herb_counts.setdefault(key, Counter())[cond] += 1
            for r in rems:
                short_name = key.split("(")[0].strip()
                if short_name and short_name in r.lower():
                    lst = herb_remedies.setdefault(key, [])
                    if r not in lst and len(lst) < 3:
                        lst.append(r)

    herb_index: Dict[str, Dict[str, Any]] = {}
    for key, cnt in herb_counts.items():
        herb_index[key] = {
            "total_records": int(sum(cnt.values())),
            "top_conditions": [c for c, _ in cnt.most_common(5)],
            "remedies": herb_remedies.get(key, []),
        }

    return {"bm25": bm25, "docs": docs, "herb_index": herb_index}


def _get_bot_index() -> Dict[str, Any]:
    global _BOT_INDEX
    with _BOT_LOCK:
        if _BOT_INDEX is None:
            _BOT_INDEX = _build_bm25_index()
        return _BOT_INDEX


def _match_condition_by_name(query_en: str, docs: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    """Directly match condition names and clinical aliases in the user's query."""
    low_q = clean_symptom_text(query_en)
    if not low_q:
        return []

    scored: Dict[str, float] = {}

    # 1. Exact or alias match
    for alias, target_cond in CONDITION_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low_q):
            scored[target_cond] = max(scored.get(target_cond, 0.0), 10.0 + len(alias) * 0.1)

    # 2. Direct overlap with Base_Condition title tokens
    q_tokens = {t for t in _tokenize(low_q) if t not in QUERY_STOPWORDS}
    for doc in docs:
        cond = doc["base_condition"]
        if cond.lower() in low_q:
            scored[cond] = max(scored.get(cond, 0.0), 15.0)
            continue
        overlap = q_tokens & doc["name_tokens"]
        if overlap:
            score = sum(len(tok) for tok in overlap) * 1.5
            scored[cond] = max(scored.get(cond, 0.0), score)

    return sorted(scored.items(), key=lambda kv: kv[1], reverse=True)


def _format_condition_response(query_en: str, info: Dict[str, Any]) -> str:
    """Format a concise, readable AyurBot response from retrieved evidence."""
    name = info["base_condition"]
    details = info["details"]
    dosha = info["dosha"]["primary_dosha"]
    herbs = ", ".join(info["ayurvedic_herbs"][:5]) or "Consult dataset entries"
    remedies = info["herbal_remedies"][:2]
    diet = info["dietary_recommendations"][:2]
    lifestyle = info["lifestyle_recommendations"][:1]
    contras = info["contraindications"][:2]
    sources = ", ".join(info["classical_references"]["sources"][:2])

    low_q = query_en.lower()
    sections: List[str] = [
        f"{name} ({info['base_condition_records']} records):"
    ]

    if any(k in low_q for k in ("contraindication", "side effect", "avoid", "safe", "warning", "risk")):
        sections.append(f"• Contraindications: {' | '.join(contras)}")
        sections.append(f"• Primary Dosha: {dosha} | Body System: {', '.join(details['body_systems'][:2])}")
    elif any(k in low_q for k in ("diet", "food", "eat", "drink", "nutrition")):
        sections.append(
            f"• Diet: {' | '.join(diet) if diet else 'Prefer warm, freshly cooked meals suited to your Dosha.'}"
        )
        if lifestyle:
            sections.append(f"• Lifestyle: {lifestyle[0]}")
    elif any(k in low_q for k in ("dosha", "vata", "pitta", "kapha")):
        pct = info["dosha"]["elemental_percentages"]
        sections.append(
            f"• Dosha Balance: {dosha} (Vata {pct.get('Vata', 0)}%, Pitta {pct.get('Pitta', 0)}%, Kapha {pct.get('Kapha', 0)}%)"
        )
        sections.append(f"• Key Herbs: {herbs}")
    else:
        sections.append(f"• Dosha & System: {dosha} | {', '.join(details['body_systems'][:2])}")
        sections.append(f"• Key Herbs: {herbs}")
        if remedies:
            sections.append(f"• Remedies: {remedies[0]}")
        if diet:
            sections.append(f"• Diet Tip: {diet[0]}")
        sections.append(f"• Precaution: {contras[0]}")
        if sources:
            sections.append(f"• Source: {sources}")

    return "\n".join(sections)


def generate_ayurbot_reply(
    message: str,
    selected_lang: str = "auto",
    context_disease: str = "",
) -> Dict[str, Any]:
    """Generate a grounded, multilingual AyurBot reply from the Ayurvedic knowledge base."""
    raw_msg = (message or "").strip()
    if not raw_msg:
        raise ValueError("Please enter a question for AyurBot.")

    lang_res = detect_and_translate_to_english(raw_msg, selected_lang=selected_lang)
    query_en = str(lang_res["english_text"]).strip()
    detected_code = str(lang_res["detected_language"]["code"])
    reply_lang = selected_lang if selected_lang in SUPPORTED_LANGUAGES else detected_code

    tokens = _tokenize(query_en)
    low_q = query_en.lower()
    references: List[str] = []
    matched_condition = ""

    # 1. Greeting / general capability check
    if len(tokens) <= 2 and any(w in GREETING_WORDS for w in tokens):
        reply_en = (
            "Namaste! I am AyurBot, your Ayurvedic Clinical Evidence Assistant. "
            "You can ask me about diseases, symptoms, Ayurvedic herbs (such as Ashwagandha, Triphala, Guduchi, Shatavari), "
            "Doshas (Vata, Pitta, Kapha), dietary advice, or contraindications in English, Tamil, Hindi, or Malayalam.\n\n"
            f"Disclaimer: {MEDICAL_DISCLAIMER}"
        )
    else:
        index = _get_bot_index()
        bm25: BM25Okapi = index["bm25"]
        docs: List[Dict[str, Any]] = index["docs"]
        herb_index: Dict[str, Dict[str, Any]] = index["herb_index"]

        name_matches = _match_condition_by_name(query_en, docs)
        dosha_hits = [d for d in ("vata", "pitta", "kapha") if re.search(rf"\b{d}\b", low_q)]
        herb_matches = [
            (herb, hdata)
            for herb, hdata in herb_index.items()
            if len(herb) >= 4 and re.search(rf"\b{re.escape(herb.split('(')[0].strip())}\b", low_q)
        ]

        # 2. Explicit follow-up referencing currently predicted condition
        refers_to_context = any(
            p in low_q for p in ("this condition", "this disease", "predicted", "above", "my condition")
        )
        if refers_to_context and not name_matches:
            if context_disease:
                info = get_disease_ayurvedic_info(context_disease)
                if info:
                    matched_condition = info["base_condition"]
                    reply_en = _format_condition_response(query_en, info)
                    references = [matched_condition]
                else:
                    reply_en = (
                        "Please select or predict a condition first, or ask by condition name "
                        "(for example: 'Contraindications for Migraines').\n\n"
                        f"Disclaimer: {MEDICAL_DISCLAIMER}"
                    )
            else:
                reply_en = (
                    "No condition is currently selected. Please run a symptom prediction first, "
                    "or include the disease name in your question (for example: 'Contraindications for Jaundice').\n\n"
                    f"Disclaimer: {MEDICAL_DISCLAIMER}"
                )
        # 3. Direct condition name or clinical alias match
        elif name_matches:
            matched_condition = name_matches[0][0]
            info = get_disease_ayurvedic_info(matched_condition)
            if not info:
                # Fall back to BM25 if an alias isn't present in the dataset
                search_tokens = _tokenize(expand_symptom_synonyms(query_en))
                scores = bm25.get_scores(search_tokens) if search_tokens else []
                best_idx = int(max(range(len(scores)), key=lambda i: scores[i])) if len(scores) else -1
                if best_idx >= 0 and scores[best_idx] > 0.5:
                    matched_condition = docs[best_idx]["base_condition"]
                    info = get_disease_ayurvedic_info(matched_condition)
            if info:
                reply_en = _format_condition_response(query_en, info)
                references = [cond for cond, _ in name_matches[:3]]
            else:
                reply_en = (
                    "I could not find an exact match in the Ayurvedic knowledge base. "
                    "Try asking about conditions such as Migraines, Jaundice, Fever, Cough, Diabetes, or Indigestion.\n\n"
                    f"Disclaimer: {MEDICAL_DISCLAIMER}"
                )
        # 4. Dedicated Herb / Medicine query (when no specific disease name was mentioned)
        elif herb_matches:
            herb_name, hdata = max(herb_matches, key=lambda kv: kv[1]["total_records"])
            top_conds = hdata["top_conditions"]
            sample_info = get_disease_ayurvedic_info(top_conds[0]) if top_conds else {}
            remedy_line = (
                f"\n• How Used: {hdata['remedies'][0]}"
                if hdata.get("remedies")
                else ""
            )
            reply_en = (
                f"{herb_name.title()} ({hdata['total_records']} dataset records):\n"
                f"• Most Common Uses: {', '.join(top_conds)}"
                f"{remedy_line}\n"
                f"• Dosha Context: {sample_info.get('dosha', {}).get('primary_dosha', 'Tridoshic')}\n"
                f"• Precaution: {', '.join(sample_info.get('contraindications', ['Consult a qualified practitioner.'])[:1])}"
            )
            matched_condition = top_conds[0] if top_conds else ""
            references = top_conds
        # 5. Dedicated Dosha query
        elif dosha_hits:
            parts = [DOSHA_GUIDE[d] for d in dosha_hits]
            reply_en = "\n\n".join(parts)
            references = [d.title() for d in dosha_hits]
        # 6. BM25 fallback over full knowledge base
        else:
            expanded = expand_symptom_synonyms(query_en)
            search_tokens = [t for t in _tokenize(expanded) if t not in QUERY_STOPWORDS]
            scores = bm25.get_scores(search_tokens) if search_tokens else []
            best_idx = int(max(range(len(scores)), key=lambda i: scores[i])) if len(scores) else -1
            best_score = float(scores[best_idx]) if best_idx >= 0 else 0.0

            if best_idx >= 0 and best_score > 1.0:
                matched_condition = docs[best_idx]["base_condition"]
                info = get_disease_ayurvedic_info(matched_condition)
                reply_en = _format_condition_response(query_en, info)
                top_3_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
                references = [docs[i]["base_condition"] for i in top_3_indices if scores[i] > 1.0]
            else:
                reply_en = (
                    "I could not find a direct match for that question in the Ayurvedic knowledge base. "
                    "Try mentioning a condition (Fever, Jaundice, Migraines, Diabetes, Cough), "
                    "an herb (Ashwagandha, Triphala, Turmeric), or a Dosha (Vata, Pitta, Kapha).\n\n"
                    f"Disclaimer: {MEDICAL_DISCLAIMER}"
                )

    localized_reply, reply_method = (
        translate_text(reply_en, source_lang="en", target_lang=reply_lang)
        if reply_lang != "en"
        else (reply_en, "identity")
    )

    return {
        "reply": localized_reply,
        "reply_english": reply_en,
        "language": SUPPORTED_LANGUAGES.get(reply_lang, SUPPORTED_LANGUAGES["en"]) | {"code": reply_lang},
        "detected_input_language": lang_res["detected_language"],
        "translation_method": reply_method,
        "matched_condition": matched_condition,
        "related_conditions": references,
    }
