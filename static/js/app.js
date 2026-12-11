/* AyurEvidence AI - Client Controller */
(() => {
  const meta = window.__APP_META__ || { languages: {}, voiceProfiles: {} };

  // DOM Elements
  const langSelect = document.getElementById("global-language");
  const symptomForm = document.getElementById("symptom-form");
  const symptomInput = document.getElementById("symptom-input");
  const predictBtn = document.getElementById("predict-btn");
  const clearBtn = document.getElementById("clear-btn");
  const voiceInputBtn = document.getElementById("voice-input-btn");
  const voiceBtnLabel = document.getElementById("voice-btn-label");
  const voiceStatus = document.getElementById("voice-status");
  const speechBadge = document.getElementById("speech-support-badge");

  const translationBox = document.getElementById("translation-box");
  const detectedLangLabel = document.getElementById("detected-lang-label");
  const translationMethodLabel = document.getElementById("translation-method-label");
  const translatedEnglishText = document.getElementById("translated-english-text");
  const matchedTokensList = document.getElementById("matched-tokens-list");

  const predictionStatusPill = document.getElementById("prediction-status-pill");
  const predictionsEmpty = document.getElementById("predictions-empty");
  const predictionsList = document.getElementById("predictions-list");
  const consensusBox = document.getElementById("consensus-box");
  const consensusGrid = document.getElementById("consensus-grid");

  const evidenceSection = document.getElementById("evidence-section");
  const evDiseaseTitle = document.getElementById("ev-disease-title");
  const evBaseBadge = document.getElementById("ev-base-badge");
  const evDoshaBadge = document.getElementById("ev-dosha-badge");
  const evRecordsBadge = document.getElementById("ev-records-badge");
  const evAuthBadge = document.getElementById("ev-auth-badge");
  const evClinicalMeta = document.getElementById("ev-clinical-meta");
  const evDetailsList = document.getElementById("ev-details-list");
  const evSymptomsTags = document.getElementById("ev-symptoms-tags");
  const evDoshaBars = document.getElementById("ev-dosha-bars");
  const evDoshaNote = document.getElementById("ev-dosha-note");
  const evHerbsTags = document.getElementById("ev-herbs-tags");
  const evRemediesList = document.getElementById("ev-remedies-list");
  const evDietList = document.getElementById("ev-diet-list");
  const evLifestyleList = document.getElementById("ev-lifestyle-list");
  const evContraList = document.getElementById("ev-contra-list");
  const evRefsList = document.getElementById("ev-refs-list");

  const ttsReadBtn = document.getElementById("tts-read-btn");
  const ttsStopBtn = document.getElementById("tts-stop-btn");

  const kbSearch = document.getElementById("kb-search");
  const kbGrid = document.getElementById("kb-grid");

  // AyurBot Elements
  const ayurbotFab = document.getElementById("ayurbot-fab");
  const openAyurbotNav = document.getElementById("open-ayurbot-nav");
  const ayurbotDrawer = document.getElementById("ayurbot-drawer");
  const ayurbotClose = document.getElementById("ayurbot-close");
  const ayurbotMessages = document.getElementById("ayurbot-messages");
  const ayurbotForm = document.getElementById("ayurbot-form");
  const chatInput = document.getElementById("chat-input");
  const chatVoiceBtn = document.getElementById("chat-voice-btn");
  const chatChips = document.querySelectorAll(".chat-chip");
  const liveAnnouncer = document.getElementById("live-announcer");

  // State
  let activeConditionName = "";
  let activeEvidenceData = null;
  let lastLocalizedSummary = "";
  let allBaseConditions = [];
  let activeRecognition = null;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  if (!SpeechRecognition) {
    speechBadge.textContent = "STT Unavailable";
    voiceInputBtn.title = "Speech recognition requires Chrome or Edge";
  }

  function announce(message) {
    liveAnnouncer.textContent = "";
    setTimeout(() => {
      liveAnnouncer.textContent = message;
    }, 50);
  }

  function getEffectiveLangCode() {
    const val = langSelect.value;
    return meta.languages[val] ? val : "en";
  }

  function applyUiLanguage(selectedVal) {
    const langCode = meta.languages[selectedVal] ? selectedVal : "en";
    const dict = (window.AYUR_I18N && window.AYUR_I18N[langCode]) || (window.AYUR_I18N && window.AYUR_I18N.en) || {};
    document.documentElement.lang = langCode;

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.dataset.i18n;
      if (dict[key]) {
        el.textContent = dict[key];
      }
    });

    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.dataset.i18nPlaceholder;
      if (dict[key]) {
        el.setAttribute("placeholder", dict[key]);
      }
    });

    if (!SpeechRecognition && dict.voice_unavailable) {
      speechBadge.textContent = dict.voice_unavailable;
    }
  }

  // Sync accessible validation state after interaction
  const linkError = (el, shown) => {
    const errorId = el.dataset.error;
    if (!errorId) return;
    const ids = (el.getAttribute("aria-describedby") || "")
      .split(/\s+/)
      .filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
    else el.removeAttribute("aria-describedby");
  };

  const syncFieldValidity = (el, forceShow = false) => {
    const valid = el.value.trim().length >= 2 && el.validity.valid;
    const showInvalid = !valid && (forceShow || el.matches(":user-invalid"));
    el.classList.toggle("user-invalid-fallback", showInvalid);
    el.classList.toggle("user-valid-fallback", valid && el.value.trim().length > 0);
    el.setAttribute("aria-invalid", showInvalid ? "true" : "false");
    linkError(el, showInvalid);
    return valid;
  };

  symptomInput.setAttribute("aria-invalid", "false");
  symptomInput.addEventListener("blur", () => syncFieldValidity(symptomInput, symptomInput.value.length > 0));
  symptomInput.addEventListener("input", () => {
    if (symptomInput.getAttribute("aria-invalid") === "true" || symptomInput.value.trim().length >= 2) {
      syncFieldValidity(symptomInput, false);
    }
  });

  // Apply UI language localization immediately when dropdown changes
  langSelect.addEventListener("change", () => {
    applyUiLanguage(langSelect.value);
    try {
      localStorage.setItem("ayur_ui_lang", langSelect.value);
    } catch (_e) {
      // ignore storage errors
    }
  });

  // Restore saved language preference if present (default to English)
  try {
    const savedLang = localStorage.getItem("ayur_ui_lang");
    if (savedLang && savedLang !== "auto" && langSelect.querySelector(`option[value="${savedLang}"]`)) {
      langSelect.value = savedLang;
    } else {
      langSelect.value = "en";
    }
  } catch (_e) {
    langSelect.value = "en";
  }
  applyUiLanguage(langSelect.value);

  clearBtn.addEventListener("click", () => {
    symptomInput.value = "";
    symptomInput.classList.remove("user-invalid-fallback", "user-valid-fallback");
    symptomInput.setAttribute("aria-invalid", "false");
    linkError(symptomInput, false);
    translationBox.hidden = true;
    voiceStatus.hidden = true;
  });

  // Web Speech API: Speech-to-Text helper
  function startVoiceCapture({ targetTextarea, triggerBtn, statusEl, onComplete }) {
    if (!SpeechRecognition) {
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.textContent = "Voice input is not supported in this browser. Please use Chrome or Edge, or type your symptoms.";
      }
      return;
    }

    if (activeRecognition) {
      activeRecognition.stop();
      return;
    }

    const langCode = getEffectiveLangCode();
    const profile = meta.voiceProfiles[langCode] || { recognition_lang: "en-IN", name: "English" };

    const recognition = new SpeechRecognition();
    recognition.lang = profile.recognition_lang;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    activeRecognition = recognition;

    triggerBtn.setAttribute("aria-pressed", "true");
    if (triggerBtn === voiceInputBtn) voiceBtnLabel.textContent = `Listening (${profile.name})...`;
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.textContent = `Listening in ${profile.name} (${profile.recognition_lang})... Speak your symptoms clearly.`;
    }

    recognition.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i += 1) {
        transcript += event.results[i][0].transcript;
      }
      targetTextarea.value = transcript.trim();
      if (targetTextarea === symptomInput) syncFieldValidity(symptomInput, false);
    };

    recognition.onerror = (event) => {
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.textContent = `Microphone notice: ${event.error}. Please check microphone permissions or type your input.`;
      }
    };

    recognition.onend = () => {
      activeRecognition = null;
      triggerBtn.setAttribute("aria-pressed", "false");
      if (triggerBtn === voiceInputBtn) voiceBtnLabel.textContent = "Voice Input";
      if (onComplete && targetTextarea.value.trim()) onComplete();
    };

    recognition.start();
  }

  voiceInputBtn.addEventListener("click", () => {
    startVoiceCapture({
      targetTextarea: symptomInput,
      triggerBtn: voiceInputBtn,
      statusEl: voiceStatus,
    });
  });

  chatVoiceBtn.addEventListener("click", () => {
    startVoiceCapture({
      targetTextarea: chatInput,
      triggerBtn: chatVoiceBtn,
      statusEl: null,
    });
  });

  // Web Speech API: Text-to-Speech with language-based voice selection
  async function speakText(rawText, preferredLang) {
    if (!("speechSynthesis" in window)) {
      announce("Text-to-speech is not supported in this browser.");
      return;
    }
    window.speechSynthesis.cancel();

    let textToSpeak = rawText;
    let targetLang = preferredLang || getEffectiveLangCode();

    try {
      const res = await fetch("/api/tts-prepare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: rawText, language: targetLang }),
      });
      if (res.ok) {
        const data = await res.json();
        textToSpeak = data.spoken_text || rawText;
        targetLang = data.tts_lang || targetLang;
      }
    } catch (_err) {
      // Proceed with local text if offline
    }

    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    const voices = window.speechSynthesis.getVoices();
    const prefix = targetLang.split("-")[0].toLowerCase();
    const matchedVoice =
      voices.find((v) => v.lang.toLowerCase() === targetLang.toLowerCase()) ||
      voices.find((v) => v.lang.toLowerCase().startsWith(prefix));

    if (matchedVoice) {
      utterance.voice = matchedVoice;
      utterance.lang = matchedVoice.lang;
    } else {
      utterance.lang = targetLang;
    }

    ttsStopBtn.hidden = false;
    utterance.onend = () => {
      ttsStopBtn.hidden = true;
    };
    utterance.onerror = () => {
      ttsStopBtn.hidden = true;
    };
    window.speechSynthesis.speak(utterance);
  }

  ttsReadBtn.addEventListener("click", () => {
    if (!activeEvidenceData) return;
    const d = activeEvidenceData;
    const summary = [
      lastLocalizedSummary || `Showing Ayurvedic clinical evidence for ${d.base_condition}.`,
      `Primary Dosha: ${d.dosha?.primary_dosha || "Tridoshic"}.`,
      `Key herbs: ${(d.ayurvedic_herbs || []).slice(0, 4).join(", ")}.`,
      `Remedy highlight: ${(d.herbal_remedies || [])[0] || ""}.`,
      `Precaution: ${(d.contraindications || [])[0] || ""}.`,
    ].join(" ");
    speakText(summary, getEffectiveLangCode());
  });

  ttsStopBtn.addEventListener("click", () => {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    ttsStopBtn.hidden = true;
  });

  // Render Helpers
  function clearAndPopulateList(ulElement, items, emptyFallback) {
    ulElement.innerHTML = "";
    const list = items && items.length ? items : [emptyFallback];
    list.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      ulElement.appendChild(li);
    });
  }

  function renderEvidencePanel(info) {
    if (!info || !info.disease_name) return;
    activeEvidenceData = info;
    activeConditionName = info.base_condition || info.disease_name;

    evidenceSection.hidden = false;
    evDiseaseTitle.textContent = info.disease_name;
    evBaseBadge.textContent = `Base: ${info.base_condition}`;
    evDoshaBadge.textContent = `Dosha: ${info.dosha?.primary_dosha || "Tridoshic"}`;
    evRecordsBadge.textContent = `${info.base_condition_records} Dataset Records`;
    evAuthBadge.textContent = `Auth Score: ${info.details?.avg_auth_score ?? "—"}`;

    evClinicalMeta.textContent = `Body System: ${(info.details?.body_systems || []).join(", ")} • Course: ${(info.details?.chronic_acute || []).join(" / ")} • Confidence: ${info.details?.avg_confidence ?? "—"}`;

    // Details definition list
    evDetailsList.innerHTML = "";
    const detailPairs = [
      ["Body Systems", (info.details?.body_systems || []).join(", ") || "—"],
      ["Clinical Course", (info.details?.chronic_acute || []).join(", ") || "—"],
      ["Treatment Modalities", (info.details?.treatment_types || []).join(", ") || "—"],
      ["Seasonal Suitability", (info.details?.seasonal_suitability || []).join(", ") || "All seasons"],
      ["Gender / Age Relevance", (info.details?.gender_age_relevance || []).join(", ") || "All"],
    ];
    detailPairs.forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      evDetailsList.append(dt, dd);
    });

    // Symptoms tags
    evSymptomsTags.innerHTML = "";
    (info.details?.associated_symptoms || []).forEach((s) => {
      const span = document.createElement("span");
      span.className = "pill-tag";
      span.textContent = s;
      evSymptomsTags.appendChild(span);
    });

    // Dosha bars
    evDoshaBars.innerHTML = "";
    const pcts = info.dosha?.elemental_percentages || { Vata: 33.3, Pitta: 33.3, Kapha: 33.3 };
    [
      { name: "Vata", cls: "dosha-fill-vata", val: pcts.Vata ?? 0 },
      { name: "Pitta", cls: "dosha-fill-pitta", val: pcts.Pitta ?? 0 },
      { name: "Kapha", cls: "dosha-fill-kapha", val: pcts.Kapha ?? 0 },
    ].forEach((d) => {
      const row = document.createElement("div");
      row.innerHTML = `
        <div class="dosha-row-head"><strong>${d.name}</strong><span>${d.val}%</span></div>
        <div class="dosha-track"><div class="${d.cls}" style="width: ${Math.min(100, d.val)}%"></div></div>
      `;
      evDoshaBars.appendChild(row);
    });
    const distEntries = Object.entries(info.dosha?.distribution || {})
      .slice(0, 4)
      .map(([k, v]) => `${k} (${v})`)
      .join(", ");
    evDoshaNote.textContent = distEntries ? `Recorded Dosha classifications: ${distEntries}` : "";

    // Herbs & Medicines
    evHerbsTags.innerHTML = "";
    (info.ayurvedic_herbs || []).forEach((herb) => {
      const span = document.createElement("span");
      span.className = "pill-tag";
      span.textContent = herb;
      evHerbsTags.appendChild(span);
    });

    clearAndPopulateList(evRemediesList, info.herbal_remedies, "Consult a qualified Ayurvedic practitioner for tailored formulations.");
    clearAndPopulateList(evDietList, info.dietary_recommendations, "Favor warm, freshly prepared, easily digestible meals suited to your Dosha.");
    clearAndPopulateList(evLifestyleList, info.lifestyle_recommendations, "Maintain regular sleep, gentle yoga, and mindful breathing routines.");
    clearAndPopulateList(evContraList, info.contraindications, "Consult a qualified physician before combining herbs with prescription medications.");

    // Classical References
    evRefsList.innerHTML = "";
    const refs = info.classical_references || {};
    const refPairs = [
      ["Primary Sources", (refs.sources || []).join(" | ") || "—"],
      ["Classical Texts", refs.classical_texts || "—"],
      ["Modern Evidence", refs.modern_evidence || "—"],
      ["Endorsements", refs.institutional_endorsements || "—"],
      ["WHO Reference", refs.who_strategy_reference || "—"],
      ["Authentication", refs.authentication_notes || "—"],
    ];
    refPairs.forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      evRefsList.append(dt, dd);
    });
  }

  function renderPredictionResults(data) {
    // Translation trace
    translationBox.hidden = false;
    const det = data.input.detected_language;
    detectedLangLabel.textContent = `${det.name} (${det.script})`;
    translationMethodLabel.textContent = data.input.was_translated
      ? `Translated (${data.input.translation_method})`
      : "Direct English";
    translatedEnglishText.textContent = data.input.english_text;

    matchedTokensList.innerHTML = "";
    (data.nlp_features?.matched_tfidf_terms || []).forEach((tok) => {
      const span = document.createElement("span");
      span.className = "token-pill";
      span.textContent = tok;
      matchedTokensList.appendChild(span);
    });

    // Top 5 cards
    predictionsEmpty.hidden = true;
    predictionsList.hidden = false;
    predictionsList.innerHTML = "";
    predictionStatusPill.textContent = `Top ${data.predictions.length} Predicted`;
    predictionStatusPill.className = "badge badge-emerald";
    lastLocalizedSummary = data.localized_summary || "";

    data.predictions.forEach((pred, idx) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `pred-card ${idx === 0 ? "active" : ""}`;
      const topRow = document.createElement("div");
      topRow.className = "pred-top";

      const rankName = document.createElement("span");
      rankName.className = "pred-rank-name";
      const rankBadge = document.createElement("span");
      rankBadge.className = "rank-badge";
      rankBadge.textContent = `#${pred.rank}`;
      const diseaseLabel = document.createElement("span");
      diseaseLabel.textContent = pred.disease;
      rankName.append(rankBadge, diseaseLabel);

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "pred-score";
      scoreSpan.textContent = `${pred.percentage.toFixed(2)}%`;
      topRow.append(rankName, scoreSpan);

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${Math.max(4, Math.min(100, pred.percentage * 2.4))}%`;
      track.appendChild(fill);

      const metaRow = document.createElement("div");
      metaRow.className = "pred-meta";
      [
        `System: ${pred.body_system}`,
        `• Dosha: ${pred.primary_dosha}`,
        `• Course: ${pred.chronic_acute}`,
      ].forEach((txt) => {
        const s = document.createElement("span");
        s.textContent = txt;
        metaRow.appendChild(s);
      });

      card.append(topRow, track, metaRow);
      card.addEventListener("click", () => {
        document.querySelectorAll(".pred-card").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
        renderEvidencePanel(pred.ayurvedic_info);
        evidenceSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      predictionsList.appendChild(card);
    });

    // Base estimator consensus
    const consensusEntries = Object.entries(data.base_model_consensus || {});
    if (consensusEntries.length) {
      consensusBox.hidden = false;
      consensusGrid.innerHTML = "";
      consensusEntries.forEach(([est, pick]) => {
        const div = document.createElement("div");
        div.className = "consensus-item";
        const label = document.createElement("span");
        label.textContent = est.replaceAll("_", " ").toUpperCase();
        const value = document.createElement("strong");
        value.textContent = pick;
        div.append(label, value);
        consensusGrid.appendChild(div);
      });
    }

    if (data.predictions.length > 0) {
      renderEvidencePanel(data.predictions[0].ayurvedic_info);
      announce(`Predicted top condition ${data.predictions[0].disease} with ${data.predictions[0].percentage}% probability.`);
    }
  }

  // Handle Symptom Form Submission
  symptomForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!syncFieldValidity(symptomInput, true)) {
      symptomInput.focus();
      return;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Analyzing...";
    voiceStatus.hidden = true;

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: symptomInput.value.trim(),
          language: langSelect.value,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        voiceStatus.hidden = false;
        voiceStatus.textContent = data.error || "Unable to process your symptoms.";
        announce(voiceStatus.textContent);
        return;
      }
      renderPredictionResults(data);
    } catch (err) {
      voiceStatus.hidden = false;
      voiceStatus.textContent = "Network or server error while predicting. Please verify Flask is running.";
    } finally {
      predictBtn.disabled = false;
      const langCode = getEffectiveLangCode();
      const label = (window.AYUR_I18N?.[langCode]?.predict_btn) || "Predict Disease";
      predictBtn.innerHTML = `<span aria-hidden="true">🔬</span> <span data-i18n="predict_btn">${label}</span>`;
    }
  });

  // Load 77 Base Conditions for Knowledge Explorer
  function renderKnowledgeGrid(items) {
    kbGrid.innerHTML = "";
    items.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kb-item";
      const nameEl = document.createElement("span");
      nameEl.className = "kb-item-name";
      nameEl.textContent = item.name;

      const meta1 = document.createElement("span");
      meta1.className = "kb-item-meta";
      meta1.textContent = `${item.body_system} • ${item.primary_dosha} • ${item.record_count} records`;

      const meta2 = document.createElement("span");
      meta2.className = "kb-item-meta";
      meta2.textContent = `Herbs: ${(item.top_herbs || []).slice(0, 3).join(", ")}`;

      btn.append(nameEl, meta1, meta2);
      btn.addEventListener("click", async () => {
        try {
          const res = await fetch(`/api/disease/${encodeURIComponent(item.name)}`);
          if (!res.ok) return;
          const info = await res.json();
          renderEvidencePanel(info);
          evidenceSection.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (_e) {
          // ignore transient fetch errors
        }
      });
      kbGrid.appendChild(btn);
    });
  }

  async function loadBaseConditions() {
    try {
      const res = await fetch("/api/meta");
      if (!res.ok) return;
      const data = await res.json();
      allBaseConditions = data.base_conditions || [];
      renderKnowledgeGrid(allBaseConditions);
    } catch (_e) {
      kbGrid.innerHTML = '<p class="card-subtitle">Unable to load conditions list.</p>';
    }
  }

  kbSearch.addEventListener("input", () => {
    const q = kbSearch.value.trim().toLowerCase();
    if (!q) {
      renderKnowledgeGrid(allBaseConditions);
      return;
    }
    const filtered = allBaseConditions.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        c.primary_dosha.toLowerCase().includes(q) ||
        c.body_system.toLowerCase().includes(q) ||
        (c.top_herbs || []).some((h) => h.toLowerCase().includes(q))
    );
    renderKnowledgeGrid(filtered);
  });

  // AyurBot Drawer Controls
  function toggleAyurBot(forceOpen) {
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : ayurbotDrawer.hidden;
    ayurbotDrawer.hidden = !willOpen;
    ayurbotFab.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      chatInput.focus();
    } else {
      ayurbotFab.focus();
    }
  }

  ayurbotFab.addEventListener("click", () => toggleAyurBot());
  openAyurbotNav.addEventListener("click", () => toggleAyurBot(true));
  ayurbotClose.addEventListener("click", () => toggleAyurBot(false));

  function appendChatMessage(text, isUser, langCode) {
    const wrapper = document.createElement("div");
    wrapper.className = `chat-msg ${isUser ? "user-msg" : "bot-msg"}`;

    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.textContent = text;
    wrapper.appendChild(bubble);

    if (!isUser) {
      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "chat-speak-btn";
      speakBtn.textContent = "🔊 Listen";
      speakBtn.addEventListener("click", () => speakText(text, langCode || getEffectiveLangCode()));
      wrapper.appendChild(speakBtn);
    }

    ayurbotMessages.appendChild(wrapper);
    ayurbotMessages.scrollTop = ayurbotMessages.scrollHeight;
  }

  // IME-safe Enter-to-submit for multilingual chat (Tamil, Hindi, Malayalam)
  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      ayurbotForm.requestSubmit();
    }
  });

  chatChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      chatInput.value = chip.dataset.prompt || "";
      ayurbotForm.requestSubmit();
    });
  });

  ayurbotForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = chatInput.value.trim();
    if (!message) return;

    appendChatMessage(message, true);
    chatInput.value = "";

    const typingNode = document.createElement("div");
    typingNode.className = "chat-msg bot-msg";
    typingNode.innerHTML = '<div class="chat-bubble">Searching Ayurvedic evidence...</div>';
    ayurbotMessages.appendChild(typingNode);
    ayurbotMessages.scrollTop = ayurbotMessages.scrollHeight;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          language: langSelect.value,
          context_disease: activeConditionName,
        }),
      });
      const data = await res.json();
      typingNode.remove();
      if (!res.ok) {
        appendChatMessage(data.error || "Unable to answer right now.", false);
        return;
      }
      appendChatMessage(data.reply, false, data.language?.code);
    } catch (_err) {
      typingNode.remove();
      appendChatMessage("Connection error while contacting AyurBot.", false);
    }
  });

  loadBaseConditions();
})();
