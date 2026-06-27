/* ============================================================
   VoxLegal Dashboard — Calls 8 Agent APIs via Gateway
   ============================================================ */

(() => {
  "use strict";

  // ── Config ──
  // In production (Render), this points to the gateway service
  // Locally, it points to localhost:8000
  const GATEWAY_URL = window.GATEWAY_URL || "http://localhost:8000";

  // ── DOM ──
  const queryInput     = document.getElementById("queryInput");
  const analyzeBtn     = document.getElementById("analyzeBtn");
  const btnText        = analyzeBtn.querySelector(".btn-text");
  const btnLoading     = document.getElementById("btnLoading");
  const pipelineSection= document.getElementById("pipelineSection");
  const pipelineEl     = document.getElementById("agentPipeline");
  const resultsSection = document.getElementById("resultsSection");
  const statusText     = document.getElementById("statusText");

  const AGENT_STEPS = [
    { key: "Case Understanding", icon: "🧠", label: "Case" },
    { key: "Legal Retrieval", icon: "📚", label: "Laws" },
    { key: "Procedure Navigation", icon: "🗺️", label: "Steps" },
    { key: "Document Checklist", icon: "📋", label: "Docs" },
    { key: "Escalation Check", icon: "⚠️", label: "Risk" },
  ];

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str || "";
    return div.innerHTML;
  }

  // ── Pipeline ──
  function buildPipeline() {
    pipelineEl.innerHTML = "";
    AGENT_STEPS.forEach((step, i) => {
      const el = document.createElement("div");
      el.className = "pipeline-step";
      el.id = `step-${step.key.replace(/\s/g, "-")}`;
      el.textContent = `${step.icon} ${step.label}`;
      pipelineEl.appendChild(el);
      if (i < AGENT_STEPS.length - 1) {
        const conn = document.createElement("div");
        conn.className = "pipeline-connector";
        conn.id = `conn-${i}`;
        pipelineEl.appendChild(conn);
      }
    });
    pipelineSection.classList.remove("hidden");
  }

  function updateStep(name, status) {
    const el = document.getElementById(`step-${name.replace(/\s/g, "-")}`);
    if (el) el.className = `pipeline-step ${status}`;
    const idx = AGENT_STEPS.findIndex(s => s.key === name);
    if (status === "done" && idx > 0) {
      const conn = document.getElementById(`conn-${idx - 1}`);
      if (conn) conn.className = "pipeline-connector done";
    }
  }

  // ── Analyze ──
  analyzeBtn.addEventListener("click", analyze);
  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.ctrlKey) analyze();
  });

  async function analyze() {
    const question = queryInput.value.trim();
    if (!question) return;

    // UI: loading state
    analyzeBtn.disabled = true;
    btnText.classList.add("hidden");
    btnLoading.classList.remove("hidden");
    resultsSection.classList.add("hidden");
    resultsSection.innerHTML = "";
    statusText.textContent = "Analyzing...";

    buildPipeline();

    try {
      const response = await fetch(`${GATEWAY_URL}/api/analyze_stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });

      if (!response.ok) throw new Error(`Server error: ${response.status}`);

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let finalData = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });
        const lines = chunk.split("\n\n");

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const dataStr = line.slice(6);
          if (dataStr === "[DONE]") break;

          try {
            const data = JSON.parse(dataStr);
            if (data.type === "agent_start") {
              updateStep(data.agent, "active");
              statusText.textContent = `Agent: ${data.agent}`;
            } else if (data.type === "agent_result") {
              updateStep(data.agent, "done");
            } else if (data.type === "complete") {
              finalData = data.data;
            }
          } catch (_) {}
        }
      }

      // Render results
      if (finalData) {
        renderResults(finalData);
        statusText.textContent = "Analysis Complete";
      }

    } catch (err) {
      resultsSection.innerHTML = `<div class="agent-card"><div class="agent-card-body" style="padding-top:16px">❌ Error: ${escapeHtml(err.message)}</div></div>`;
      resultsSection.classList.remove("hidden");
      statusText.textContent = "Error";
    } finally {
      analyzeBtn.disabled = false;
      btnText.classList.remove("hidden");
      btnLoading.classList.add("hidden");
    }
  }

  // ── Render Results ──
  function renderResults(data) {
    resultsSection.innerHTML = "";

    // Case Analysis
    if (data.case_analysis) {
      const a = data.case_analysis;
      const pct = Math.round((a.confidence || 0.5) * 100);
      const cls = pct >= 70 ? "high" : pct >= 50 ? "medium" : "low";
      const colorVar = cls === "high" ? "green" : cls === "medium" ? "amber" : "red";

      resultsSection.innerHTML += `
        <div class="agent-card">
          <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
            <div class="agent-card-title"><span class="agent-card-icon">🧠</span><span class="agent-card-name">Case Analysis</span></div>
            <span class="agent-card-badge badge-cyan">Agent 1</span>
          </div>
          <div class="agent-card-body">
            <div class="case-grid">
              <div class="case-field"><div class="case-field-label">Case Type</div><div class="case-field-value">${escapeHtml(a.case_type_detail || a.case_type)}</div></div>
              <div class="case-field"><div class="case-field-label">Core Issue</div><div class="case-field-value">${escapeHtml((a.core_issue || '').substring(0, 80))}</div></div>
              <div class="case-field"><div class="case-field-label">Jurisdiction</div><div class="case-field-value">${escapeHtml(a.jurisdiction || 'India')}</div></div>
              <div class="case-field"><div class="case-field-label">Urgency</div><div class="case-field-value">${escapeHtml((a.urgency || 'low').toUpperCase())}</div></div>
            </div>
            ${a.key_facts && a.key_facts.length ? `<ul class="doc-list" style="margin-top:10px">${a.key_facts.map(f => `<li>• ${escapeHtml(f)}</li>`).join('')}</ul>` : ''}
            <div class="confidence-meter">
              <span style="font-size:0.72rem;color:var(--text-muted)">Confidence</span>
              <div class="confidence-bar"><div class="confidence-fill ${cls}" style="width:${pct}%"></div></div>
              <span class="confidence-label" style="color:var(--accent-${colorVar})">${pct}%</span>
            </div>
          </div>
        </div>`;
    }

    // Legal Analysis
    if (data.legal_analysis) {
      resultsSection.innerHTML += `
        <div class="agent-card">
          <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
            <div class="agent-card-title"><span class="agent-card-icon">📚</span><span class="agent-card-name">Relevant Laws & Legal Analysis</span></div>
            <span class="agent-card-badge badge-purple">Agent 2</span>
          </div>
          <div class="agent-card-body"><div class="legal-content">${escapeHtml(data.legal_analysis)}</div></div>
        </div>`;
    }

    // Document Checklist
    if (data.document_checklist) {
      const c = data.document_checklist;
      let html = '';
      if (c.required && c.required.length) {
        html += `<div class="doc-section-title required">📌 Required Documents</div><ul class="doc-list">${c.required.map(d => `<li>☐ ${escapeHtml(d)}</li>`).join('')}</ul>`;
      }
      if (c.recommended && c.recommended.length) {
        html += `<div class="doc-section-title recommended">📎 Recommended</div><ul class="doc-list">${c.recommended.map(d => `<li>○ ${escapeHtml(d)}</li>`).join('')}</ul>`;
      }
      if (c.tips && c.tips.length) {
        html += `<div class="doc-section-title tips">💡 Tips</div><ul class="doc-list">${c.tips.map(t => `<li>💡 ${escapeHtml(t)}</li>`).join('')}</ul>`;
      }
      resultsSection.innerHTML += `
        <div class="agent-card">
          <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
            <div class="agent-card-title"><span class="agent-card-icon">📋</span><span class="agent-card-name">Document Checklist</span></div>
            <span class="agent-card-badge badge-amber">Checklist</span>
          </div>
          <div class="agent-card-body">${html}</div>
        </div>`;
    }

    // Procedure Guide
    if (data.procedure_guide) {
      resultsSection.innerHTML += `
        <div class="agent-card">
          <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
            <div class="agent-card-title"><span class="agent-card-icon">🗺️</span><span class="agent-card-name">Step-by-Step Procedure</span></div>
            <span class="agent-card-badge badge-green">Agent 4</span>
          </div>
          <div class="agent-card-body"><div class="procedure-content">${escapeHtml(data.procedure_guide)}</div></div>
        </div>`;
    }

    // Risk Assessment
    if (data.risk_assessment) {
      const r = data.risk_assessment;
      const bannerCls = r.needs_lawyer ? "danger" : "safe";
      const bannerIcon = r.needs_lawyer ? "🔴" : "🟢";
      const bannerText = r.needs_lawyer ? "A licensed advocate is recommended." : "You can proceed with the steps above.";

      resultsSection.innerHTML += `
        <div class="agent-card">
          <div class="agent-card-header" onclick="this.nextElementSibling.classList.toggle('collapsed')">
            <div class="agent-card-title"><span class="agent-card-icon">⚠️</span><span class="agent-card-name">Risk Assessment</span></div>
            <span class="agent-card-badge badge-red">Agent 8</span>
          </div>
          <div class="agent-card-body">
            <div class="risk-banner ${bannerCls}">${bannerIcon} ${escapeHtml(bannerText)}</div>
            ${r.reasons && r.reasons.length ? `<ul class="doc-list" style="margin-top:8px">${r.reasons.map(x => `<li>${escapeHtml(x)}</li>`).join('')}</ul>` : ''}
            ${r.recommendation ? `<p style="margin-top:10px;font-size:0.82rem;color:var(--text-secondary)">${escapeHtml(r.recommendation)}</p>` : ''}
          </div>
        </div>`;
    }

    // Sources
    if (data.sources && data.sources.length) {
      resultsSection.innerHTML += `
        <div class="source-tags">${data.sources.map(s => `<span class="source-tag">${escapeHtml(s.source)} p.${s.page}</span>`).join('')}</div>`;
    }

    // Disclaimer
    if (data.disclaimer) {
      resultsSection.innerHTML += `<div class="disclaimer-bar">${escapeHtml(data.disclaimer)}</div>`;
    }

    resultsSection.classList.remove("hidden");
  }

  // ── Auto-detect Gateway URL from Render env ──
  fetch("/config.json").then(r => r.json()).then(cfg => {
    if (cfg.GATEWAY_URL) window.GATEWAY_URL = cfg.GATEWAY_URL;
  }).catch(() => {});

})();
