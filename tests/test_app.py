"""Integration tests for AI-Based Ayurvedic Disease Prediction and Clinical Evidence Assistant."""

from app import app


def test_homepage_and_health():
    client = app.test_client()
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"AyurEvidence AI" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.get_json()
    assert health["status"] == "ok"
    assert health["records"] == 10000
    assert health["base_conditions"] == 77


def test_meta_returns_77_base_conditions():
    client = app.test_client()
    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.get_json()
    assert len(meta["base_conditions"]) == 77
    assert set(meta["languages"].keys()) == {"en", "ta", "hi", "ml"}


def test_multilingual_predictions_top5():
    client = app.test_client()
    cases = [
        ("en", "nausea; vomiting; sour belching; heartburn; acidity"),
        ("ta", "காய்ச்சல், சோர்வு, உடல் வலி"),
        ("hi", "पेट दर्द, गैस, सीने में जलन"),
        ("ml", "ചുമ, ശ്വാസംമുട്ടൽ, തൊണ്ടവേദന"),
    ]
    for expected_lang, text in cases:
        resp = client.post("/api/predict", json={"symptoms": text, "language": "auto"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["input"]["detected_language"]["code"] == expected_lang
        assert len(data["predictions"]) == 5
        top1 = data["predictions"][0]
        assert top1["percentage"] > 0
        info = top1["ayurvedic_info"]
        assert info["ayurvedic_herbs"]
        assert info["contraindications"]
        assert info["classical_references"]["classical_texts"]


def test_predict_validation_errors():
    client = app.test_client()
    assert client.post("/api/predict", json={"symptoms": ""}).status_code == 400
    assert client.post("/api/predict", json={"symptoms": "xyzqwert123"}).status_code == 400


def test_disease_detail_and_ayurbot():
    client = app.test_client()
    r_dis = client.get("/api/disease/Jaundice%20(Kamala)")
    assert r_dis.status_code == 200
    dis = r_dis.get_json()
    assert dis["base_condition"] == "Jaundice (Kamala)"
    assert dis["base_condition_records"] > 0

    for msg, expected_cond in [
        ("What are the remedies and diet for Migraines?", "Migraines"),
        ("Remedies for Cough and Cold", "Cough (Kasa)"),
        ("Tell me about Ashwagandha", None),
        ("Explain Pitta Dosha", ""),
        ("மஞ்சள் காமாலை வைத்தியம் என்ன?", "Jaundice (Kamala)"),
        ("बुखार और थकान के लिए आयुर्वेदिक उपचार", "Fever (Jwara)"),
    ]:
        r_chat = client.post("/api/chat", json={"message": msg, "language": "auto"})
        assert r_chat.status_code == 200
        payload = r_chat.get_json()
        assert len(payload["reply"]) > 20
        if expected_cond:
            assert payload["matched_condition"] == expected_cond
        elif expected_cond is None:
            assert len(payload["related_conditions"]) > 0


def test_tts_prepare():
    client = app.test_client()
    r_tts = client.post(
        "/api/tts-prepare",
        json={"text": "Top predicted condition is Indigestion.", "language": "ta"},
    )
    assert r_tts.status_code == 200
    payload = r_tts.get_json()
    assert payload["tts_lang"] == "ta-IN"
