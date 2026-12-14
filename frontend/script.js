/* ================================================================
   PLS-CT Integrated — Unified Frontend Script
   - Memuat 48 tipe kognitif secara dinamis dari GET /cognitive-types
   - Mendukung Strategi Prompt (Adaptive, Zero-Shot, Few-Shot, CoT)
   - Mendukung Adaptasi RL real-time (fase, mastery, reward, waktu jawab)
   - Normalisasi LaTeX + marked.js + MathJax
   ================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  const loadMarked = () =>
    new Promise((resolve, reject) => {
      if (window.marked) { resolve(window.marked); return; }
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/marked/marked.min.js";
      s.onload  = () => resolve(window.marked);
      s.onerror = () => reject(new Error("Gagal memuat marked.js"));
      document.head.appendChild(s);
    });

  loadMarked().catch((err) => console.error("marked.js error:", err));

  // DOM Elements
  const sendBtn           = document.getElementById("sendBtn");
  const evalBtn           = document.getElementById("evalBtn");
  const chatBox           = document.getElementById("chatBox");
  const userAnswer        = document.getElementById("userAnswer");
  const evalResult        = document.getElementById("evalResult");
  const answerSection     = document.getElementById("answerSection");
  const historySection    = document.getElementById("historySection");
  const questionInput     = document.getElementById("question");
  const cognitiveSelect   = document.getElementById("cognitive");
  const sessionIdInput    = document.getElementById("sessionId");
  const promptStrategySel = document.getElementById("promptStrategy");
  const useRlToggle       = document.getElementById("useRlToggle");
  const refreshRlBtn      = document.getElementById("refreshRlBtn");
  const rlStatusBox       = document.getElementById("rlStatusBox");
  const downloadTxt       = document.getElementById("downloadTxt");
  const downloadJson      = document.getElementById("downloadJson");
  const followupSection   = document.getElementById("followupSection");
  const followupContainer = document.getElementById("followupContainer");
  const historyButtons    = document.getElementById("historyButtons");

  // State
  let correctAnswer   = "";
  let activeQuestion  = "";
  let activeCognitive = "1PAR";
  let wrongAttempts   = 0;
  let followupCount   = 0;
  let answerStartMs   = Date.now();

  // Populate 48 cognitive types dynamically from backend
  const loadCognitiveTypes = async () => {
    try {
      const res = await fetch("/cognitive-types");
      const data = await res.json();
      if (Array.isArray(data.cognitive_types) && data.cognitive_types.length && cognitiveSelect) {
        cognitiveSelect.innerHTML = "";
        data.cognitive_types.forEach((item) => {
          const opt = document.createElement("option");
          opt.value = item.code;
          opt.textContent = item.label;
          if (item.code === "1PAR") opt.selected = true;
          cognitiveSelect.appendChild(opt);
        });
      }
    } catch (err) {
      console.warn("Gagal memuat /cognitive-types:", err);
    }
  };
  loadCognitiveTypes();

  const normalizeLatex = (text) => {
    if (!text) return text;
    const codeStash = [];
    text = text.replace(/```[\s\S]*?```|`[^`]+`/g, (m) => {
      codeStash.push(m);
      return `CODEPH${codeStash.length - 1}PH`;
    });
    text = text.replace(/\$\$(.+?)\$\$/gs, (_, m) => `\\[${m}\\]`);
    text = text.replace(/(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)/g, (_, m) => `\\(${m}\\)`);
    text = text.replace(/(\\\[[\s\S]*?)\\\\(\s*\\\])/g, (_, a, b) => a + b);
    const latexPattern = /\[\s*(\\(?:frac|int|sum|prod|lim|sqrt|left|right|begin|end|alpha|beta|gamma|delta|theta|lambda|mu|sigma|omega|pi|infty|partial|nabla|cdot|times|leq|geq|neq|approx|in|forall|exists|mathbb|mathbf|mathrm|text|overline|hat|vec|bar)[\s\S]*?)\s*(?:\\\\)?\]/g;
    text = text.replace(latexPattern, (_, m) => `\\[${m}\\]`);
    codeStash.forEach((block, i) => {
      text = text.replace(`CODEPH${i}PH`, block);
    });
    return text;
  };

  const escapeHtml = (text) =>
    (text || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

  const renderMarkdown = (raw) => {
    if (!raw) return "";
    let text = normalizeLatex(raw);
    const mathStash = [];
    const stash = (m) => {
      const id = mathStash.length;
      mathStash.push(m);
      return `ZZZMATH${id}ZZZ`;
    };
    text = text.replace(/\\\[[\s\S]*?\\\]/g, stash);
    text = text.replace(/\\\([\s\S]*?\\\)/g, stash);
    text = window.marked ? window.marked.parse(text) : `<p>${escapeHtml(text)}</p>`;
    mathStash.forEach((math, i) => {
      text = text.replace(`ZZZMATH${i}ZZZ`, math);
    });
    return text;
  };

  const rerenderMath = (el) => {
    if (el && window.MathJax && window.MathJax.typesetPromise) {
      window.MathJax.typesetPromise([el]).catch((err) => console.error("MathJax error:", err));
    }
  };

  const getSessionId = () => (sessionIdInput && sessionIdInput.value.trim()) || "default";
  const setBusy = (btn, busy) => { if (btn) btn.disabled = busy; };

  const renderRlStatus = (rl) => {
    if (!rlStatusBox || !rl) return;
    rlStatusBox.style.display = "block";
    const cog = rl.selected_cognitive || rl.recommended_cognitive_code || rl.mastery_code || "-";
    const rec = rl.current_recommendation || "-";
    const phase = rl.phase || "-";
    const eps = rl.epsilon !== undefined ? rl.epsilon : "-";
    const rewardPart = rl.reward !== undefined ? ` · Reward: <b>${rl.reward}</b>` : "";
    const eventPart = rl.mastery_event ? ` · Event: <b>${escapeHtml(rl.mastery_event)}</b>` : "";
    rlStatusBox.innerHTML = `
      <span class="rl-pill">RL AKTIF</span>
      Kode Kognitif: <b>${escapeHtml(cog)}</b> · Rekomendasi LT: <b>${escapeHtml(rec)}</b> ·
      Fase: <b>${escapeHtml(phase)}</b> (sisa seeding: ${rl.seeding_remaining ?? 0}) ·
      ε: <b>${eps}</b>${rewardPart}${eventPart}
    `;
  };

  if (useRlToggle) {
    useRlToggle.addEventListener("change", () => {
      const on = useRlToggle.checked;
      if (refreshRlBtn) refreshRlBtn.style.display = on ? "inline-block" : "none";
      if (!on && rlStatusBox) rlStatusBox.style.display = "none";
    });
  }

  if (refreshRlBtn) {
    refreshRlBtn.addEventListener("click", async () => {
      const sid = getSessionId();
      try {
        const res = await fetch(`/rl/session/${encodeURIComponent(sid)}`);
        if (!res.ok) {
          rlStatusBox.style.display = "block";
          rlStatusBox.textContent = `Belum ada data RL untuk sesi "${sid}". Kirim pertanyaan terlebih dahulu.`;
          return;
        }
        const summary = await res.json();
        renderRlStatus(summary);
      } catch (err) {
        console.error(err);
      }
    });
  }

  const appendBubble = (role, html) => {
    if (!chatBox) return null;
    const placeholder = chatBox.querySelector(".placeholder");
    if (placeholder) placeholder.remove();
    const div = document.createElement("div");
    div.className = `bubble bubble-${role}`;
    div.innerHTML = html;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
    rerenderMath(div);
    return div;
  };

  const appendFollowupCard = (text) => {
    if (!text || !text.trim() || !followupContainer || !followupSection) return;
    followupCount++;
    followupSection.style.display = "block";
    const card = document.createElement("div");
    card.className = "followup-card";
    const badge = document.createElement("span");
    badge.className = "followup-badge";
    badge.textContent = `Pertanyaan ${followupCount}`;
    const body = document.createElement("p");
    body.className = "followup-body math-render";
    card.appendChild(badge);
    card.appendChild(body);
    followupContainer.appendChild(card);
    body.innerHTML = renderMarkdown(text);
    rerenderMath(card);
    activeQuestion = text;
    answerStartMs = Date.now();
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const clearFollowups = () => {
    followupCount = 0;
    activeQuestion = "";
    if (followupContainer) followupContainer.innerHTML = "";
    if (followupSection) followupSection.style.display = "none";
  };

  const sendQuestion = async () => {
    const message = questionInput ? questionInput.value.trim() : "";
    const cognitive = (cognitiveSelect && cognitiveSelect.value) || "1PAR";
    const promptStrategy = (promptStrategySel && promptStrategySel.value) || "adaptive";
    const useRl = Boolean(useRlToggle && useRlToggle.checked);
    const sessionId = getSessionId();

    if (!message) { alert("Tulis pertanyaan terlebih dahulu!"); return; }

    appendBubble("user", `<b>Kamu:</b> ${escapeHtml(message)}`);
    const loading = appendBubble("status", "<i>Memproses jawaban...</i>");
    setBusy(sendBtn, true);
    wrongAttempts = 0;
    activeQuestion = "";
    clearFollowups();
    if (historyButtons) historyButtons.style.display = "none";
    evalResult.className = "eval-result";
    evalResult.innerHTML = "";
    if (userAnswer) { userAnswer.disabled = false; userAnswer.value = ""; }
    if (evalBtn) evalBtn.disabled = false;

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          cognitive,
          session_id: sessionId,
          prompt_strategy: promptStrategy,
          use_rl: useRl,
        }),
      });
      const data = await res.json();
      if (loading) loading.remove();

      if (data.error) {
        appendBubble("bot", `❌ ${escapeHtml(data.error)}`);
        return;
      }

      activeCognitive = data.cognitive || cognitive;
      if (cognitiveSelect && activeCognitive) cognitiveSelect.value = activeCognitive;
      if (data.rl) renderRlStatus(data.rl);

      const strategyTag = data.prompt_strategy ? ` · ${escapeHtml(data.prompt_strategy)}` : "";
      appendBubble(
        "bot",
        `<b>Tutor (${escapeHtml(activeCognitive)}${strategyTag}):</b><br>${renderMarkdown(data.reply || "")}`
      );

      if (data.followup_question) {
        appendFollowupCard(data.followup_question);
      }

      correctAnswer = data.reply || "";
      answerStartMs = Date.now();
      if (answerSection) answerSection.style.display = "block";
      if (historySection) historySection.style.display = "block";
    } catch (err) {
      if (loading) loading.remove();
      appendBubble("bot", `❌ Gagal memproses: ${escapeHtml(String(err))}`);
    } finally {
      setBusy(sendBtn, false);
    }
  };

  if (sendBtn) sendBtn.addEventListener("click", sendQuestion);
  if (questionInput) {
    questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendQuestion(); }
    });
  }

  const evaluateAnswer = async () => {
    const answer = userAnswer ? userAnswer.value.trim() : "";
    const cognitive = activeCognitive || (cognitiveSelect && cognitiveSelect.value) || "1PAR";
    const useRl = Boolean(useRlToggle && useRlToggle.checked);
    const sessionId = getSessionId();

    if (!answer) { alert("Tulis jawabanmu dulu!"); return; }
    if (!correctAnswer) { alert("Belum ada jawaban referensi dari tutor. Kirim pertanyaan dulu."); return; }

    const elapsedSec = Math.max(1, (Date.now() - answerStartMs) / 1000);
    setBusy(evalBtn, true);
    evalResult.className = "eval-result";
    evalResult.textContent = "Menilai jawaban...";

    try {
      const res = await fetch("/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          answer,
          correct_answer: correctAnswer,
          active_question: activeQuestion,
          wrong_count: wrongAttempts,
          cognitive,
          session_id: sessionId,
          use_rl: useRl,
          t_answer_seconds: Number(elapsedSec.toFixed(1)),
        }),
      });
      const data = await res.json();
      evalResult.classList.remove("correct", "incorrect");

      if (data.rl) {
        renderRlStatus(data.rl);
        if (data.rl.recommended_cognitive_code && cognitiveSelect) {
          cognitiveSelect.value = data.rl.recommended_cognitive_code;
        }
      }

      if (data.is_correct) {
        evalResult.classList.add("correct");
        if (historyButtons) historyButtons.style.display = "block";
        clearFollowups();
        evalResult.innerHTML = `
          <p><b>✅ Jawabanmu BENAR!</b></p>
          <div class="feedback-body math-render">${renderMarkdown(data.feedback || "")}</div>
        `;
        if (userAnswer) userAnswer.disabled = true;
        if (evalBtn) evalBtn.disabled = true;
      } else {
        wrongAttempts += 1;
        evalResult.classList.add("incorrect");
        evalResult.innerHTML = `
          <p><b>❌ Jawabanmu belum tepat.</b></p>
          <span class="hint-badge">${escapeHtml(data.hint_level || "Evaluasi Awal")}</span>
          <div class="feedback-body math-render">${renderMarkdown(data.feedback || "")}</div>
        `;
        if (data.followup_question) appendFollowupCard(data.followup_question);
        if (userAnswer) { userAnswer.value = ""; userAnswer.focus(); }
      }
      rerenderMath(evalResult);
    } catch (err) {
      evalResult.className = "eval-result";
      evalResult.textContent = `❌ Gagal evaluasi: ${String(err)}`;
    } finally {
      setBusy(evalBtn, false);
    }
  };

  if (evalBtn) evalBtn.addEventListener("click", evaluateAnswer);
  if (userAnswer) {
    userAnswer.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); evaluateAnswer(); }
    });
  }

  const triggerDownload = (blob, filename) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename; a.style.display = "none";
    document.body.appendChild(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
  };

  if (downloadTxt) {
    downloadTxt.addEventListener("click", async () => {
      const res = await fetch("/history?format=txt");
      const data = await res.json();
      triggerDownload(new Blob([data.data || ""], { type: "text/plain" }), "riwayat.txt");
    });
  }
  if (downloadJson) {
    downloadJson.addEventListener("click", async () => {
      const res = await fetch("/history?format=json");
      const data = await res.json();
      triggerDownload(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), "riwayat.json");
    });
  }
});
