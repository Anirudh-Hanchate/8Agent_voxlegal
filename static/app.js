/* ============================================================
   VoxLegal — 8-Agent AI Legal Operating System
   ============================================================ */

(() => {
  "use strict";

  // ── DOM refs ──
  const statusBadge    = document.getElementById("statusBadge");
  const statusText     = document.getElementById("statusText");
  const canvasContainer= document.getElementById("canvasContainer");
  const audioCanvas    = document.getElementById("audioCanvas");
  const liveTranscript = document.getElementById("liveTranscript");
  const toneSelector   = document.getElementById("toneSelector");
  const langSelect     = document.getElementById("langSelect");
  const ttsAudio       = document.getElementById("ttsAudio");
  const conversationArea = document.getElementById("conversationArea");
  const emptyState     = document.getElementById("emptyState");
  const micPermissionBar = document.getElementById("micPermissionBar");
  const textInput      = document.getElementById("textInput");
  const sendBtn        = document.getElementById("sendBtn");
  const agentModeBtn   = document.getElementById("agentModeBtn");
  const chatModeBtn    = document.getElementById("chatModeBtn");

  // ── State ──
  let currentTone      = "empathetic";
  let currentLang      = "en-IN";
  let currentMode      = "agent";  // "agent" or "chat"
  let recognition      = null;
  let audioCtx         = null;
  let analyser         = null;
  let micStream        = null;
  let animFrameId      = null;
  let silenceTimer     = null;
  let pendingTranscript= "";
  let isSpeaking       = false;
  let isProcessing     = false;
  let hasConversation  = false;
  let isListeningEnabled = true;
  let chatHistory      = [];
  let fetchAbortController = null;
  let audioQueue       = [];
  let isAudioPlaying   = false;

  // Auto-Detect Recording
  let mediaRecorder    = null;
  let audioChunks      = [];
  let isRecording      = false;
  let autoSilenceTimer = null;

  const SILENCE_DELAY  = 2200;
  const ctx            = audioCanvas.getContext("2d");

  // ── Agent Pipeline Config ──
  const AGENT_STEPS = [
    { key: "Case Understanding", icon: "🧠", label: "Case" },
    { key: "Legal Retrieval", icon: "📚", label: "Laws" },
    { key: "Document Checklist", icon: "📋", label: "Docs" },
    { key: "Procedure Navigation", icon: "🗺️", label: "Steps" },
    { key: "Escalation Check", icon: "⚠️", label: "Risk" },
  ];

  // ── Mode Toggle ──
  agentModeBtn.addEventListener("click", () => {
    currentMode = "agent";
    agentModeBtn.classList.add("active");
    chatModeBtn.classList.remove("active");
  });

  chatModeBtn.addEventListener("click", () => {
    currentMode = "chat";
    chatModeBtn.classList.add("active");
    agentModeBtn.classList.remove("active");
  });

  // ── Tone Selector ──
  toneSelector.addEventListener("click", (e) => {
    const pill = e.target.closest(".tone-pill");
    if (!pill) return;
    toneSelector.querySelectorAll(".tone-pill").forEach(p => p.classList.remove("active"));
    pill.classList.add("active");
    currentTone = pill.dataset.tone;
  });

  // ── Language Selector ──
  langSelect.addEventListener("change", () => {
    currentLang = langSelect.value;
    if (recognition) {
      try {
        recognition.abort();
        recognition.lang = currentLang;
        if (!isProcessing && !isSpeaking) {
          recognition.start();
        }
      } catch (_) {}
    }
  });

  // ── Status Helpers ──
  function setStatus(msg, active = true) {
    statusText.textContent = msg;
    statusBadge.classList.toggle("inactive", !active);
  }

  function setLiveTranscript(text) {
    liveTranscript.textContent = text || "Speak naturally — VoxLegal is listening";
    liveTranscript.classList.toggle("has-text", !!text);
  }

  // ── Conversation Thread ──
  function removeEmptyState() {
    if (emptyState && !hasConversation) {
      emptyState.remove();
      hasConversation = true;
    }
  }

  function addUserBubble(text) {
    removeEmptyState();
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble user";
    bubble.innerHTML = `<span class="bubble-label">You</span><div class="bubble-content">${escapeHtml(text)}</div>`;
    conversationArea.appendChild(bubble);
    scrollToBottom();
  }

  function addAssistantBubble(answer, sources) {
    const typing = conversationArea.querySelector(".typing-indicator");
    if (typing) typing.remove();

    const bubble = document.createElement("div");
    bubble.className = "chat-bubble assistant";

    let sourcesHtml = "";
    if (sources && sources.length > 0) {
      const tags = sources.map(s => `<span>${escapeHtml(s.source)} p.${s.page}</span>`).join("");
      sourcesHtml = `<div class="bubble-sources">Sources: ${tags}</div>`;
    }

    bubble.innerHTML = `<span class="bubble-label">VoxLegal</span><div class="bubble-content">${escapeHtml(answer)}</div>${sourcesHtml}`;
    conversationArea.appendChild(bubble);
    scrollToBottom();
  }

  function addTypingIndicator() {
    removeEmptyState();
    const el = document.createElement("div");
    el.className = "typing-indicator";
    el.innerHTML = `<div class="dot"></div><div class="dot"></div><div class="dot"></div>`;
    conversationArea.appendChild(el);
    scrollToBottom();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      conversationArea.scrollTop = conversationArea.scrollHeight;
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // ============================================================
  // 8-AGENT RESPONSE RENDERING
  // ============================================================

  function createAgentPipeline() {
    const pipeline = document.createElement("div");
    pipeline.className = "agent-pipeline";
    pipeline.id = "agentPipeline";

    AGENT_STEPS.forEach((step, i) => {
      const el = document.createElement("div");
      el.className = "pipeline-step";
      el.id = `pipeline-${step.key.replace(/\s/g, "-")}`;
      el.textContent = `${step.icon} ${step.label}`;
      pipeline.appendChild(el);

      if (i < AGENT_STEPS.length - 1) {
        const connector = document.createElement("div");
        connector.className = "pipeline-connector";
        connector.id = `connector-${i}`;
        pipeline.appendChild(connector);
      }
    });

    return pipeline;
  }

  function updatePipelineStep(agentName, status) {
    const stepId = `pipeline-${agentName.replace(/\s/g, "-")}`;
    const stepEl = document.getElementById(stepId);
    if (stepEl) {
      stepEl.className = `pipeline-step ${status}`;
    }

    // Update connectors
    const stepIndex = AGENT_STEPS.findIndex(s => s.key === agentName);
    if (status === "done" && stepIndex > 0) {
      const connector = document.getElementById(`connector-${stepIndex - 1}`);
      if (connector) connector.className = "pipeline-connector done";
    }
  }

  function renderAgentResponse(data) {
    const container = document.createElement("div");
    container.className = "agent-response";

    // 1. Case Analysis Card
    if (data.case_analysis) {
      container.appendChild(renderCaseAnalysisCard(data.case_analysis));
    }

    // 2. Legal Analysis Card
    if (data.legal_analysis) {
      container.appendChild(renderLegalAnalysisCard(data.legal_analysis));
    }

    // 3. Document Checklist Card
    if (data.document_checklist) {
      container.appendChild(renderDocumentChecklistCard(data.document_checklist));
    }

    // 4. Procedure Guide Card
    if (data.procedure_guide) {
      container.appendChild(renderProcedureCard(data.procedure_guide));
    }

    // 5. Risk Assessment Card
    if (data.risk_assessment) {
      container.appendChild(renderRiskCard(data.risk_assessment));
    }

    // 6. Sources
    if (data.sources && data.sources.length > 0) {
      container.appendChild(renderSourcesTags(data.sources));
    }

    // 7. Disclaimer
    if (data.disclaimer) {
      const disc = document.createElement("div");
      disc.className = "disclaimer-bar";
      disc.textContent = data.disclaimer;
      container.appendChild(disc);
    }

    return container;
  }

  function renderCaseAnalysisCard(analysis) {
    const card = document.createElement("div");
    card.className = "agent-card";

    const confidencePct = Math.round((analysis.confidence || 0.5) * 100);
    const confidenceClass = confidencePct >= 70 ? "high" : confidencePct >= 50 ? "medium" : "low";

    card.innerHTML = `
      <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
        <div class="agent-card-title">
          <span class="agent-card-icon">🧠</span>
          <span class="agent-card-name">Case Analysis</span>
        </div>
        <span class="agent-card-badge analysis">Agent 1</span>
      </div>
      <div class="agent-card-body">
        <div class="case-profile-grid">
          <div class="case-field">
            <div class="case-field-label">Case Type</div>
            <div class="case-field-value">${escapeHtml(analysis.case_type_detail || analysis.case_type || 'Unknown')}</div>
          </div>
          <div class="case-field">
            <div class="case-field-label">Core Issue</div>
            <div class="case-field-value">${escapeHtml((analysis.core_issue || 'Not identified').substring(0, 80))}</div>
          </div>
          <div class="case-field">
            <div class="case-field-label">Jurisdiction</div>
            <div class="case-field-value">${escapeHtml(analysis.jurisdiction || 'India')}</div>
          </div>
          <div class="case-field">
            <div class="case-field-label">Urgency</div>
            <div class="case-field-value">${escapeHtml((analysis.urgency || 'low').toUpperCase())}</div>
          </div>
        </div>
        ${analysis.key_facts && analysis.key_facts.length > 0 ? `
          <ul class="key-facts">
            ${analysis.key_facts.map(f => `<li>${escapeHtml(f)}</li>`).join('')}
          </ul>
        ` : ''}
        <div class="confidence-meter">
          <span style="font-size: 0.72rem; color: var(--text-muted);">Confidence</span>
          <div class="confidence-bar">
            <div class="confidence-fill ${confidenceClass}" style="width: ${confidencePct}%"></div>
          </div>
          <span class="confidence-label" style="color: var(--accent-${confidenceClass === 'high' ? 'green' : confidenceClass === 'medium' ? 'amber' : 'red'})">${confidencePct}%</span>
        </div>
      </div>
    `;
    return card;
  }

  function renderLegalAnalysisCard(summary) {
    const card = document.createElement("div");
    card.className = "agent-card";
    card.innerHTML = `
      <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
        <div class="agent-card-title">
          <span class="agent-card-icon">📚</span>
          <span class="agent-card-name">Relevant Laws & Legal Analysis</span>
        </div>
        <span class="agent-card-badge legal">Agent 2</span>
      </div>
      <div class="agent-card-body">
        <div class="legal-summary">${escapeHtml(summary)}</div>
      </div>
    `;
    return card;
  }

  function renderDocumentChecklistCard(checklist) {
    const card = document.createElement("div");
    card.className = "agent-card";

    let bodyHtml = '<div class="doc-checklist">';

    if (checklist.required && checklist.required.length > 0) {
      bodyHtml += `
        <div>
          <div class="doc-section-title">📌 Required Documents</div>
          <ul class="doc-list">${checklist.required.map(d => `<li>${escapeHtml(d)}</li>`).join('')}</ul>
        </div>
      `;
    }

    if (checklist.recommended && checklist.recommended.length > 0) {
      bodyHtml += `
        <div>
          <div class="doc-section-title recommended">📎 Recommended Supporting Documents</div>
          <ul class="doc-list recommended">${checklist.recommended.map(d => `<li>${escapeHtml(d)}</li>`).join('')}</ul>
        </div>
      `;
    }

    if (checklist.tips && checklist.tips.length > 0) {
      bodyHtml += `
        <div>
          <div class="doc-section-title tips">💡 Tips</div>
          <ul class="doc-list tips">${checklist.tips.map(t => `<li>${escapeHtml(t)}</li>`).join('')}</ul>
        </div>
      `;
    }

    bodyHtml += '</div>';

    card.innerHTML = `
      <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
        <div class="agent-card-title">
          <span class="agent-card-icon">📋</span>
          <span class="agent-card-name">Document Checklist</span>
        </div>
        <span class="agent-card-badge documents">Checklist</span>
      </div>
      <div class="agent-card-body">${bodyHtml}</div>
    `;
    return card;
  }

  function renderProcedureCard(guide) {
    const card = document.createElement("div");
    card.className = "agent-card";
    card.innerHTML = `
      <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
        <div class="agent-card-title">
          <span class="agent-card-icon">🗺️</span>
          <span class="agent-card-name">Step-by-Step Procedure</span>
        </div>
        <span class="agent-card-badge procedure">Agent 4</span>
      </div>
      <div class="agent-card-body">
        <div class="procedure-content">${escapeHtml(guide)}</div>
      </div>
    `;
    return card;
  }

  function renderRiskCard(risk) {
    const card = document.createElement("div");
    card.className = "agent-card";

    const bannerClass = risk.needs_lawyer ? "danger" : risk.urgency === "high" ? "warning" : "safe";
    const bannerIcon = risk.needs_lawyer ? "🔴" : risk.urgency === "high" ? "🟡" : "🟢";
    const bannerText = risk.needs_lawyer
      ? "A licensed advocate is recommended for this matter."
      : "Based on our analysis, you can proceed with the steps above.";

    let reasonsHtml = "";
    if (risk.reasons && risk.reasons.length > 0) {
      reasonsHtml = `<ul class="risk-reasons">${risk.reasons.map(r => `<li>${escapeHtml(r)}</li>`).join('')}</ul>`;
    }

    card.innerHTML = `
      <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
        <div class="agent-card-title">
          <span class="agent-card-icon">⚠️</span>
          <span class="agent-card-name">Risk Assessment & Recommendation</span>
        </div>
        <span class="agent-card-badge risk">Agent 8</span>
      </div>
      <div class="agent-card-body">
        <div class="risk-banner ${bannerClass}">
          <span>${bannerIcon}</span>
          <span>${escapeHtml(bannerText)}</span>
        </div>
        ${reasonsHtml}
        ${risk.recommendation ? `<p style="margin-top: 10px; font-size: 0.82rem; color: var(--text-secondary);">${escapeHtml(risk.recommendation)}</p>` : ''}
      </div>
    `;
    return card;
  }

  function renderSourcesTags(sources) {
    const div = document.createElement("div");
    div.className = "agent-sources";
    sources.forEach(s => {
      const tag = document.createElement("span");
      tag.className = "agent-source-tag";
      tag.textContent = `${s.source} p.${s.page}`;
      div.appendChild(tag);
    });
    return div;
  }

  // ============================================================
  // SUBMIT LOGIC — Routes between Agent and Chat mode
  // ============================================================

  async function submitQuestion(question) {
    if (!question || isProcessing) return;

    fetchAbortController = new AbortController();
    isProcessing = true;

    addUserBubble(question);
    chatHistory.push({ role: "user", content: question });

    setLiveTranscript("");
    setStatus("Thinking…", true);

    if (currentMode === "agent") {
      await submitAgentMode(question);
    } else {
      await submitChatMode(question);
    }
  }

  // ── 8-Agent Mode ──
  async function submitAgentMode(question) {
    removeEmptyState();

    // Create pipeline progress bar
    const pipeline = createAgentPipeline();
    conversationArea.appendChild(pipeline);
    scrollToBottom();

    try {
      const response = await fetch("/api/analyze_stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          tone: currentTone,
          lang: currentLang,
          chat_history: chatHistory,
        }),
        signal: fetchAbortController.signal,
      });

      if (!response.ok) throw new Error("Stream request failed");

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let lastCompleteData = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        const lines = chunk.split("\n\n");

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const dataStr = line.slice(6);
            if (dataStr === "[DONE]") break;

            try {
              const data = JSON.parse(dataStr);

              if (data.type === "agent_start") {
                updatePipelineStep(data.agent, "active");
                setStatus(`Agent: ${data.agent}…`, true);
              } else if (data.type === "agent_result") {
                updatePipelineStep(data.agent, "done");
              } else if (data.type === "agent_error") {
                updatePipelineStep(data.agent, "error");
              } else if (data.type === "complete") {
                lastCompleteData = data.data;
              }
            } catch (e) {
              // Ignore incomplete JSON
            }
          }
        }
      }

      // Render the complete agent response
      if (lastCompleteData) {
        const agentResponse = renderAgentResponse(lastCompleteData);
        conversationArea.appendChild(agentResponse);
        scrollToBottom();

        // Build a summary for chat history
        const summary = lastCompleteData.legal_analysis || "Analysis complete.";
        chatHistory.push({ role: "assistant", content: summary });

        // Queue TTS for the legal summary (main content to speak)
        if (lastCompleteData.legal_analysis) {
          const sentences = lastCompleteData.legal_analysis.split(/(?<=[.?!।\n])/).filter(s => s.trim().length > 5);
          for (const sentence of sentences.slice(0, 5)) {
            queueSentenceAudio(sentence.trim());
          }
        }
      }

      isProcessing = false;
      if (!isAudioPlaying && audioQueue.length === 0 && !isSpeaking) {
        if (isListeningEnabled) setStatus("Listening", true);
        else setStatus("Paused", false);
      }

    } catch (error) {
      if (error.name === "AbortError") {
        console.log("Fetch aborted");
        return;
      }
      pipeline.remove();
      addAssistantBubble(`Sorry, something went wrong: ${error.message}`, []);
      isProcessing = false;
      if (isListeningEnabled) setStatus("Listening", true);
      else setStatus("Paused", false);
    }
  }

  // ── Legacy Chat Mode ──
  async function submitChatMode(question) {
    addTypingIndicator();

    try {
      const response = await fetch("/api/query_stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          tone: currentTone,
          lang: currentLang,
          chat_history: chatHistory,
        }),
        signal: fetchAbortController.signal,
      });

      if (!response.ok) throw new Error("Stream request failed");

      const typing = conversationArea.querySelector(".typing-indicator");
      if (typing) typing.remove();

      const bubble = document.createElement("div");
      bubble.className = "chat-bubble assistant";
      bubble.innerHTML = `<span class="bubble-label">VoxLegal</span><div class="bubble-content"></div>`;
      conversationArea.appendChild(bubble);

      const contentDiv = bubble.querySelector(".bubble-content");
      let fullAnswer = "";
      let sentenceBuffer = "";

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        const lines = chunk.split("\n\n");

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const dataStr = line.slice(6);
            if (dataStr === "[DONE]") {
              if (sentenceBuffer.trim().length > 0) {
                queueSentenceAudio(sentenceBuffer.trim());
                sentenceBuffer = "";
              }
              break;
            }

            try {
              const data = JSON.parse(dataStr);
              if (data.type === "token") {
                fullAnswer += data.text;
                sentenceBuffer += data.text;
                contentDiv.textContent = fullAnswer;
                scrollToBottom();

                if (/[.?!।\n]/.test(data.text)) {
                  let sentence = sentenceBuffer.trim();
                  if (sentence.length > 5) {
                    queueSentenceAudio(sentence);
                    sentenceBuffer = "";
                  }
                }
              } else if (data.type === "sources") {
                if (data.sources && data.sources.length > 0) {
                  const tags = data.sources.map(s => `<span>${escapeHtml(s.source)} p.${s.page}</span>`).join("");
                  const sourcesHtml = document.createElement("div");
                  sourcesHtml.className = "bubble-sources";
                  sourcesHtml.innerHTML = `Sources: ${tags}`;
                  bubble.appendChild(sourcesHtml);
                  scrollToBottom();
                }
              } else if (data.type === "error") {
                throw new Error(data.error);
              }
            } catch (e) {
              // Ignore
            }
          }
        }
      }

      chatHistory.push({ role: "assistant", content: fullAnswer });
      isProcessing = false;

      if (!isAudioPlaying && audioQueue.length === 0 && !isSpeaking) {
        if (isListeningEnabled) setStatus("Listening", true);
        else setStatus("Paused", false);
      }

    } catch (error) {
      if (error.name === "AbortError") return;
      const typing = conversationArea.querySelector(".typing-indicator");
      if (typing) typing.remove();
      addAssistantBubble(`Sorry, something went wrong: ${error.message}`, []);
      isProcessing = false;
      if (isListeningEnabled) setStatus("Listening", true);
      else setStatus("Paused", false);
    }
  }

  // ── Audio Visualizer ──
  function initAudioVisualizer(stream) {
    audioCtx  = new (window.AudioContext || window.webkitAudioContext)();
    analyser  = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.82;

    const source = audioCtx.createMediaStreamSource(stream);
    source.connect(analyser);

    drawVisualizer();
  }

  function drawVisualizer() {
    const bufferLength = analyser.frequencyBinCount;
    const dataArray    = new Uint8Array(bufferLength);

    const W = audioCanvas.width;
    const H = audioCanvas.height;
    const cx = W / 2;
    const cy = H / 2;
    const baseRadius = Math.min(W, H) * 0.28;

    function draw() {
      animFrameId = requestAnimationFrame(draw);
      analyser.getByteFrequencyData(dataArray);

      ctx.clearRect(0, 0, W, H);

      let sum = 0;
      for (let i = 0; i < bufferLength; i++) sum += dataArray[i];
      const avg = sum / bufferLength;
      const intensity = avg / 255;

      const glowRadius = baseRadius + 30 + intensity * 40;
      const glowGrad = ctx.createRadialGradient(cx, cy, baseRadius * 0.5, cx, cy, glowRadius);
      glowGrad.addColorStop(0, `rgba(0, 229, 255, ${0.03 + intensity * 0.08})`);
      glowGrad.addColorStop(0.6, `rgba(139, 92, 246, ${0.02 + intensity * 0.05})`);
      glowGrad.addColorStop(1, "transparent");
      ctx.beginPath();
      ctx.arc(cx, cy, glowRadius, 0, Math.PI * 2);
      ctx.fillStyle = glowGrad;
      ctx.fill();

      const useBins = Math.min(bufferLength, 80);
      const step = Math.PI * 2 / useBins;

      for (let ring = 0; ring < 3; ring++) {
        ctx.beginPath();
        const ringOffset = ring * 8;
        const ringAlpha  = 0.9 - ring * 0.3;

        for (let i = 0; i <= useBins; i++) {
          const idx   = i % useBins;
          const val   = dataArray[idx] / 255;
          const r     = baseRadius + ringOffset + val * (35 + ring * 10);
          const angle = idx * step - Math.PI / 2;
          const x     = cx + Math.cos(angle) * r;
          const y     = cy + Math.sin(angle) * r;

          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }

        ctx.closePath();
        ctx.strokeStyle = ring === 0
          ? `rgba(0, 229, 255, ${ringAlpha})`
          : ring === 1
          ? `rgba(139, 92, 246, ${ringAlpha})`
          : `rgba(244, 114, 182, ${ringAlpha * 0.6})`;
        ctx.lineWidth = 2 - ring * 0.5;
        ctx.stroke();
      }

      const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, baseRadius * 0.55);
      coreGrad.addColorStop(0, `rgba(0, 229, 255, ${0.08 + intensity * 0.12})`);
      coreGrad.addColorStop(1, "transparent");
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius * 0.55, 0, Math.PI * 2);
      ctx.fillStyle = coreGrad;
      ctx.fill();

      canvasContainer.classList.toggle("speaking", intensity > 0.08);

      if (currentLang === "auto" && isRecording && !isProcessing && !isSpeaking) {
        if (intensity > 0.1) {
          clearTimeout(autoSilenceTimer);
          autoSilenceTimer = null;
        } else if (intensity < 0.05 && !autoSilenceTimer) {
          autoSilenceTimer = setTimeout(() => {
            if (isRecording) {
              stopAutoRecordingAndSubmit();
            }
          }, SILENCE_DELAY + 500);
        }
      }
    }

    draw();
  }

  // ── Speech Recognition & MediaRecorder ──
  function startListening() {
    if (currentLang === "auto") {
      startAutoRecording();
      return;
    }

    if (!("SpeechRecognition" in window || "webkitSpeechRecognition" in window)) {
      setStatus("Speech not supported — type below", false);
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognition = new SpeechRecognition();
    recognition.continuous     = true;
    recognition.interimResults = true;
    recognition.lang           = currentLang;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      if (isListeningEnabled) {
        setStatus("Listening", true);
      }
    };

    recognition.onresult = (event) => {
      if (isSpeaking || isProcessing) {
        let hasConfidentSpeech = false;
        for (let i = event.resultIndex; i < event.results.length; i++) {
          if (event.results[i].isFinal || event.results[i][0].confidence > 0.6) {
            hasConfidentSpeech = true;
            break;
          }
        }

        if (hasConfidentSpeech) {
          if (fetchAbortController) fetchAbortController.abort();
          ttsAudio.pause();
          ttsAudio.currentTime = 0;
          audioQueue = [];
          isAudioPlaying = false;
          isSpeaking = false;
          isProcessing = false;
          setStatus("Interrupted", true);
        } else {
          return;
        }
      }

      let interimText = "";
      let finalText   = "";

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalText += transcript;
        } else {
          interimText += transcript;
        }
      }

      if (finalText) {
        pendingTranscript += " " + finalText;
        pendingTranscript = pendingTranscript.trim();
      }

      const displayText = (pendingTranscript + " " + interimText).trim();
      if (displayText) {
        setLiveTranscript(displayText);
        resetSilenceTimer();
      }
    };

    recognition.onerror = (e) => {
      if (e.error === "aborted" || e.error === "no-speech") {
        // Restart silently
      } else {
        console.warn("SpeechRecognition error:", e.error);
      }
    };

    recognition.onend = () => {
      if (!isProcessing && !isSpeaking && isListeningEnabled) {
        try { recognition.start(); } catch (_) {}
      }
    };

    recognition.start();
  }

  function pauseListening() {
    if (recognition) {
      try { recognition.abort(); } catch (_) {}
    }
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
    }
    isRecording = false;
  }

  function resumeListening() {
    if (isListeningEnabled) {
      if (currentLang === "auto") {
        startAutoRecording();
      } else if (recognition) {
        try { recognition.start(); } catch (_) {}
      }
    }
  }

  function startAutoRecording() {
    if (!micStream || isRecording || currentLang !== "auto" || !isListeningEnabled) return;

    if (recognition) {
      try { recognition.abort(); } catch (_) {}
    }

    audioChunks = [];
    try {
      mediaRecorder = new MediaRecorder(micStream, { mimeType: 'audio/webm' });
    } catch (e) {
      mediaRecorder = new MediaRecorder(micStream);
    }

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstart = () => {
      isRecording = true;
      setStatus("Listening (Auto)", true);
      setLiveTranscript("Speak naturally — Auto-Detecting Language...");
    };

    mediaRecorder.start();
  }

  async function stopAutoRecordingAndSubmit() {
    if (!mediaRecorder || mediaRecorder.state !== "recording") return;

    isProcessing = true;
    isRecording = false;
    setStatus("Thinking…", true);
    setLiveTranscript("");

    mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
      audioChunks = [];

      const formData = new FormData();
      formData.append("audio", audioBlob);

      try {
        const response = await fetch("/api/transcribe", {
          method: "POST",
          body: formData
        });
        const data = await response.json();

        if (data.error) throw new Error(data.error);

        if (data.text) {
          if (data.detected_lang && data.detected_lang !== "en-IN") {
            currentLang = data.detected_lang;
            langSelect.value = currentLang;
          }
          isProcessing = false;
          submitQuestion(data.text);
        } else {
          isProcessing = false;
          resumeListening();
        }
      } catch (err) {
        console.warn("Transcription failed:", err);
        isProcessing = false;
        resumeListening();
      }
    };

    mediaRecorder.stop();
  }

  // ── Waveform Click to Pause/Resume ──
  canvasContainer.addEventListener("click", () => {
    isListeningEnabled = !isListeningEnabled;
    canvasContainer.classList.toggle("paused", !isListeningEnabled);

    if (isListeningEnabled) {
      setStatus("Listening", true);
      resumeListening();
      setLiveTranscript("Speak naturally — VoxLegal is listening");
    } else {
      setStatus("Paused", false);
      pauseListening();
      setLiveTranscript("Microphone paused. Click waveform to resume.");
    }
  });

  // ── Silence Detection → Auto-Submit ──
  function resetSilenceTimer() {
    clearTimeout(silenceTimer);
    silenceTimer = setTimeout(() => {
      if (pendingTranscript.trim() && !isProcessing) {
        submitQuestion(pendingTranscript.trim());
        pendingTranscript = "";
      }
    }, SILENCE_DELAY);
  }

  // ── Text-to-Speech Streaming Queue ──
  async function queueSentenceAudio(text) {
    try {
      const response = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, lang: currentLang }),
      });

      if (response.ok) {
        const audioBlob = await response.blob();
        audioQueue.push(audioBlob);
        playNextAudio();
      }
    } catch (err) {
      console.warn("TTS generation failed:", err);
    }
  }

  async function playNextAudio() {
    if (isAudioPlaying || audioQueue.length === 0) return;

    isAudioPlaying = true;
    isSpeaking = true;
    setStatus("Speaking…", true);

    const blob = audioQueue.shift();
    const url = URL.createObjectURL(blob);
    ttsAudio.src = url;

    ttsAudio.onended = () => {
      URL.revokeObjectURL(url);
      isAudioPlaying = false;

      if (audioQueue.length > 0) {
        playNextAudio();
      } else {
        isSpeaking = false;
        if (!isProcessing && isListeningEnabled) {
          setStatus("Listening", true);
        } else if (!isListeningEnabled) {
          setStatus("Paused", false);
        }
      }
    };

    ttsAudio.onerror = () => {
      URL.revokeObjectURL(url);
      isAudioPlaying = false;
      isSpeaking = false;
      if (!isProcessing && isListeningEnabled) {
        setStatus("Listening", true);
      } else if (!isListeningEnabled) {
        setStatus("Paused", false);
      }
    };

    try {
      await ttsAudio.play();
    } catch (e) {
      isAudioPlaying = false;
      playNextAudio();
    }
  }

  // ── Text Input ──
  function handleTextSubmit() {
    const q = textInput.value.trim();
    if (!q) return;
    textInput.value = "";
    pendingTranscript = "";
    clearTimeout(silenceTimer);
    submitQuestion(q);
  }

  sendBtn.addEventListener("click", handleTextSubmit);
  textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleTextSubmit();
    }
  });

  // ── Load Languages from Backend ──
  async function loadLanguages() {
    try {
      const resp = await fetch("/api/languages");
      const data = await resp.json();
      langSelect.innerHTML = "";
      data.languages.forEach(lang => {
        const opt = document.createElement("option");
        opt.value = lang.code;
        opt.textContent = lang.name;
        if (lang.code === currentLang) opt.selected = true;
        langSelect.appendChild(opt);
      });
    } catch (err) {
      console.warn("Failed to load languages:", err);
    }
  }

  // ── Initialize ──
  async function init() {
    setStatus("Initializing…", false);

    await loadLanguages();

    if (!("SpeechRecognition" in window || "webkitSpeechRecognition" in window)) {
      setStatus("Voice not supported — type below", false);
      setLiveTranscript("Your browser doesn't support speech recognition. Please use Chrome or Edge.");
      return;
    }

    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      initAudioVisualizer(micStream);
      startListening();
      micPermissionBar.classList.add("hidden");
    } catch (err) {
      micPermissionBar.classList.remove("hidden");
      setStatus("Mic needed", false);
      setLiveTranscript("Microphone access is required for always-on listening");

      micPermissionBar.addEventListener("click", async () => {
        try {
          micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          initAudioVisualizer(micStream);
          startListening();
          micPermissionBar.classList.add("hidden");
        } catch (_) {
          setLiveTranscript("Microphone access denied. Please allow it in browser settings.");
        }
      });
    }

    if (!analyser) {
      drawIdleVisualizer();
    }
  }

  function drawIdleVisualizer() {
    const W = audioCanvas.width;
    const H = audioCanvas.height;
    const cx = W / 2;
    const cy = H / 2;
    const baseRadius = Math.min(W, H) * 0.28;
    let angle = 0;

    function drawIdle() {
      animFrameId = requestAnimationFrame(drawIdle);
      ctx.clearRect(0, 0, W, H);
      angle += 0.005;

      const pulse = Math.sin(angle * 4) * 0.5 + 0.5;
      const r = baseRadius + pulse * 8;

      const grad = ctx.createRadialGradient(cx, cy, r * 0.3, cx, cy, r + 30);
      grad.addColorStop(0, `rgba(0, 229, 255, ${0.04 + pulse * 0.04})`);
      grad.addColorStop(0.7, `rgba(139, 92, 246, ${0.02 + pulse * 0.02})`);
      grad.addColorStop(1, "transparent");
      ctx.beginPath();
      ctx.arc(cx, cy, r + 30, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.beginPath();
      const points = 80;
      const step = (Math.PI * 2) / points;
      for (let i = 0; i <= points; i++) {
        const a = i * step - Math.PI / 2;
        const wave = Math.sin(a * 3 + angle * 6) * (2 + pulse * 3);
        const px = cx + Math.cos(a) * (r + wave);
        const py = cy + Math.sin(a) * (r + wave);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = `rgba(0, 229, 255, ${0.35 + pulse * 0.15})`;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      for (let i = 0; i <= points; i++) {
        const a = i * step - Math.PI / 2;
        const wave = Math.sin(a * 2 - angle * 4) * (1.5 + pulse * 2);
        const px = cx + Math.cos(a) * (r - 8 + wave);
        const py = cy + Math.sin(a) * (r - 8 + wave);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = `rgba(139, 92, 246, 0.25)`;
      ctx.lineWidth = 1;
      ctx.stroke();

      const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, baseRadius * 0.5);
      coreGrad.addColorStop(0, `rgba(0, 229, 255, ${0.06 + pulse * 0.04})`);
      coreGrad.addColorStop(1, "transparent");
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius * 0.5, 0, Math.PI * 2);
      ctx.fillStyle = coreGrad;
      ctx.fill();
    }

    drawIdle();
  }

  // Boot
  init();
})();
