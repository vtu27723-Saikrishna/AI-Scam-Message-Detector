/* ==========================================================================
   SentinelSMS — Frontend Interactivity
   Safe DOM rendering (textContent/createElement) to prevent XSS.
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // Toast helper
  // ------------------------------------------------------------------------
  function showToast(message, isError = false) {
    let toast = document.getElementById("cyberToast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "cyberToast";
      toast.className = "cyber-toast";
      document.body.appendChild(toast);
    }
    toast.replaceChildren();
    const icon = document.createElement("i");
    icon.className = isError
      ? "bi bi-exclamation-triangle-fill text-danger"
      : "bi bi-check-circle-fill text-info";
    const span = document.createElement("span");
    span.textContent = message;
    toast.appendChild(icon);
    toast.appendChild(span);
    toast.classList.add("show");
    clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(() => toast.classList.remove("show"), 3200);
  }

  function badgeClassFor(classification, contextDependent = false) {
    if (contextDependent) return "badge-info";
    if (classification === "Spam") return "badge-spam";
    if (classification === "Potential Scam") return "badge-scam";
    return "badge-safe";
  }

  function gaugeColorFor(riskScore) {
    if (riskScore >= 65) return "#ef4444";
    if (riskScore >= 35) return "#f59e0b";
    return "#10b981";
  }

  function downloadBlob(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function csvEscape(value) {
    let s = String(value ?? "");
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return `"${s.replace(/"/g, '""')}"`;
  }

  // ------------------------------------------------------------------------
  // 1. Scam Message Detection Page (/detect)
  // ------------------------------------------------------------------------
  function initDetectPage() {
    const form = document.getElementById("analyzeForm");
    if (!form) return;

    const input = document.getElementById("smsInput");
    const charCount = document.getElementById("charCount");
    const clearBtn = document.getElementById("clearInputBtn");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const errorBox = document.getElementById("detectError");
    const scannerBox = document.getElementById("scannerLoader");
    const resultsWrap = document.getElementById("resultsSection");
    const saveToggle = document.getElementById("saveHistoryToggle");

    let lastResult = null;
    let lastRawMessage = "";

    const updateCount = () => {
      const len = input.value.length;
      const max = parseInt(input.getAttribute("maxlength") || "2000", 10);
      charCount.textContent = `${len} / ${max}`;
      charCount.classList.toggle("text-danger", len >= max);
    };
    input.addEventListener("input", updateCount);
    updateCount();

    // Sample message quick-fill chips
    document.querySelectorAll("[data-sample-text]").forEach((btn) => {
      btn.addEventListener("click", () => {
        input.value = btn.getAttribute("data-sample-text") || "";
        updateCount();
        errorBox.classList.add("d-none");
        input.focus();
        showToast("Sample message loaded — click Analyze Message.");
      });
    });

    clearBtn.addEventListener("click", () => {
      input.value = "";
      updateCount();
      errorBox.classList.add("d-none");
      resultsWrap.classList.add("d-none");
      lastResult = null;
      lastRawMessage = "";
      input.focus();
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      errorBox.classList.add("d-none");

      const message = input.value.trim();
      if (!message) {
        errorBox.textContent = "Please enter an SMS message before analyzing.";
        errorBox.classList.remove("d-none");
        input.focus();
        return;
      }

      // Show animated cybersecurity scanner
      analyzeBtn.disabled = true;
      resultsWrap.classList.add("d-none");
      scannerBox.classList.remove("d-none");

      try {
        const [resp] = await Promise.all([
          fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              message,
              save_history: saveToggle ? saveToggle.checked : true,
            }),
          }),
          new Promise((resolve) => setTimeout(resolve, 650)), // Smooth visual scan feedback
        ]);

        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || "Analysis failed. Please try again.");
        }

        lastResult = data;
        lastRawMessage = message;
        renderAnalysisResult(data);
        resultsWrap.classList.remove("d-none");
        resultsWrap.scrollIntoView({ behavior: "smooth", block: "start" });
        if (data.saved_to_history) {
          showToast("Analysis complete — redacted summary saved to history.");
        } else {
          showToast("Analysis complete (not saved to history).");
        }
      } catch (err) {
        errorBox.textContent = err.message || "Unable to reach server. Please try again.";
        errorBox.classList.remove("d-none");
      } finally {
        scannerBox.classList.add("d-none");
        analyzeBtn.disabled = false;
      }
    });

    function buildPlainTextReport(res, rawMsg) {
      const lines = [
        "==================================================",
        "  SentinelSMS — AI Scam & Risk Analysis Report",
        "==================================================",
        `Generated      : ${new Date().toLocaleString()}`,
        `Classification : ${res.classification}${res.context_dependent ? " (Context-Dependent OTP)" : ""}`,
        `Risk Score     : ${res.risk_score} / 100 (${res.risk_level} Risk)`,
        `Verdict        : ${res.verdict_headline}`,
        "",
        "--- MACHINE LEARNING MODEL OUTPUT ---",
        `Model          : ${res.ml_result.model_name}`,
        `Prediction     : ${res.ml_result.label}`,
        `Spam Prob.     : ${res.ml_result.spam_probability}%`,
        `Safe Prob.     : ${res.ml_result.safe_probability}%`,
        "",
        "--- RULE-BASED RISK INDICATORS ---",
        `Rule Score     : ${res.rule_analysis.rule_risk_score} / 100`,
        `Suspicious Wds : ${res.rule_analysis.suspicious_words.length ? res.rule_analysis.suspicious_words.join(", ") : "None detected"}`,
        `URLs Detected  : ${res.rule_analysis.urls.length}`,
      ];
      res.rule_analysis.urls.forEach((u, i) => {
        lines.push(`  Link ${i + 1} (${u.risk_level} risk): ${u.defanged} [NOT OPENED]`);
      });
      lines.push("", "--- EXPLANATIONS ---");
      res.explanations.forEach((ex, i) => lines.push(`${i + 1}. ${ex}`));
      lines.push("", "--- SAFETY RECOMMENDATIONS ---");
      res.recommendations.forEach((rec, i) => lines.push(`${i + 1}. ${rec}`));
      lines.push("", "--- ANALYZED MESSAGE (REDACTED) ---");
      lines.push(res.redacted_preview || rawMsg);
      lines.push("", `DISCLAIMER: ${res.disclaimer}`);
      return lines.join("\n");
    }

    document.getElementById("copyResultBtn")?.addEventListener("click", async () => {
      if (!lastResult) return;
      const report = buildPlainTextReport(lastResult, lastRawMessage);
      try {
        await navigator.clipboard.writeText(report);
        showToast("Analysis report copied to clipboard!");
      } catch {
        showToast("Clipboard permission denied — use Download TXT instead.", true);
      }
    });

    document.getElementById("downloadTxtBtn")?.addEventListener("click", () => {
      if (!lastResult) return;
      const report = buildPlainTextReport(lastResult, lastRawMessage);
      downloadBlob(report, "sentinelsms_analysis_report.txt", "text/plain;charset=utf-8");
      showToast("TXT report downloaded.");
    });

    document.getElementById("downloadCsvBtn")?.addEventListener("click", () => {
      if (!lastResult) return;
      const r = lastResult;
      const headers = [
        "Timestamp",
        "Message (Redacted)",
        "Final Classification",
        "Context Dependent",
        "Risk Score (0-100)",
        "Risk Level",
        "ML Label",
        "ML Spam Probability (%)",
        "Rule Risk Score",
        "URLs Flagged",
        "Suspicious Words",
        "Explanations",
        "Recommendations",
      ];
      const row = [
        new Date().toISOString(),
        r.redacted_preview || lastRawMessage,
        r.classification,
        r.context_dependent ? "Yes" : "No",
        r.risk_score,
        r.risk_level,
        r.ml_result.label,
        r.ml_result.spam_probability,
        r.rule_analysis.rule_risk_score,
        r.rule_analysis.urls.length,
        r.rule_analysis.suspicious_words.join("; "),
        r.explanations.join(" | "),
        r.recommendations.join(" | "),
      ];
      const csv = headers.map(csvEscape).join(",") + "\n" + row.map(csvEscape).join(",") + "\n";
      downloadBlob(csv, "sentinelsms_analysis_report.csv", "text/csv;charset=utf-8");
      showToast("CSV report downloaded.");
    });
  }

  function renderAnalysisResult(res) {
    // Verdict badge & headline
    const verdictBadge = document.getElementById("verdictBadge");
    verdictBadge.className = `status-badge ${badgeClassFor(res.classification, res.context_dependent)}`;
    verdictBadge.textContent = res.context_dependent
      ? "Context-Dependent OTP"
      : res.classification === "Safe"
        ? "Likely Safe"
        : res.classification;

    document.getElementById("verdictHeadline").textContent = res.verdict_headline;

    const riskLevelBadge = document.getElementById("riskLevelBadge");
    const rlClass =
      res.risk_level === "High" ? "badge-spam" : res.risk_level === "Medium" ? "badge-scam" : "badge-safe";
    riskLevelBadge.className = `status-badge ${rlClass}`;
    riskLevelBadge.textContent = `${res.risk_level} Risk`;

    // Circular SVG Gauge
    const circle = document.getElementById("gaugeProgress");
    const scoreText = document.getElementById("gaugeScoreValue");
    const circumference = 2 * Math.PI * 62;
    circle.style.strokeDasharray = `${circumference}`;
    const offset = circumference - (res.risk_score / 100) * circumference;
    const color = gaugeColorFor(res.risk_score);
    circle.style.stroke = color;
    // Animate from full to target offset
    requestAnimationFrame(() => {
      circle.style.strokeDashoffset = `${offset}`;
    });
    scoreText.textContent = `${res.risk_score}`;
    scoreText.style.color = color;

    // Context-dependent notice banner
    const otpBanner = document.getElementById("otpNoticeBanner");
    if (otpBanner) {
      otpBanner.classList.toggle("d-none", !res.context_dependent);
    }

    // 1. ML Model Panel (clearly separated)
    const ml = res.ml_result;
    const mlBadge = document.getElementById("mlLabelBadge");
    mlBadge.className = `status-badge ${ml.label === "Spam" ? "badge-spam" : "badge-safe"}`;
    mlBadge.textContent = `ML: ${ml.label}`;
    document.getElementById("mlSpamProbText").textContent = `${ml.spam_probability.toFixed(1)}%`;
    document.getElementById("mlSafeProbText").textContent = `${ml.safe_probability.toFixed(1)}%`;
    document.getElementById("mlSpamProbBar").style.width = `${ml.spam_probability}%`;
    document.getElementById("mlSafeProbBar").style.width = `${ml.safe_probability}%`;

    const mlTermsWrap = document.getElementById("mlTopTerms");
    mlTermsWrap.replaceChildren();
    if (ml.top_terms && ml.top_terms.length) {
      ml.top_terms.forEach((t) => {
        const chip = document.createElement("span");
        const isSpamTerm = t.direction === "spam";
        chip.className = `badge rounded-pill font-mono ${
          isSpamTerm
            ? "bg-danger bg-opacity-25 text-danger border border-danger border-opacity-50"
            : "bg-success bg-opacity-25 text-success border border-success border-opacity-50"
        }`;
        const sign = t.contribution > 0 ? "+" : "";
        chip.textContent = `${t.term} (${sign}${t.contribution})`;
        mlTermsWrap.appendChild(chip);
      });
    } else {
      const none = document.createElement("span");
      none.className = "text-muted-cyber small";
      none.textContent = "No strong TF-IDF vocabulary weights matched for this short input.";
      mlTermsWrap.appendChild(none);
    }

    // 2. Rule-Based Panel (clearly separated)
    const ra = res.rule_analysis;
    document.getElementById("ruleScoreValue").textContent = `${ra.rule_risk_score} / 100`;
    document.getElementById("ruleScoreBar").style.width = `${ra.rule_risk_score}%`;
    document.getElementById("ruleScoreBar").style.backgroundColor = gaugeColorFor(ra.rule_risk_score);

    const catList = document.getElementById("ruleCategoriesList");
    catList.replaceChildren();
    if (ra.keyword_categories.length || ra.format_signals.length) {
      ra.keyword_categories.forEach((cat) => {
        const row = document.createElement("div");
        row.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 py-2 border-bottom border-secondary border-opacity-25";
        const left = document.createElement("span");
        left.className = "fw-semibold small";
        left.textContent = cat.label;
        const right = document.createElement("span");
        right.className = "small text-warning font-mono";
        right.textContent = cat.terms.join(", ");
        row.appendChild(left);
        row.appendChild(right);
        catList.appendChild(row);
      });
      ra.format_signals.forEach((sig) => {
        const row = document.createElement("div");
        row.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 py-2 border-bottom border-secondary border-opacity-25";
        const left = document.createElement("span");
        left.className = "fw-semibold small";
        left.textContent = sig.label;
        const right = document.createElement("span");
        right.className = `badge ${
          sig.severity === "high"
            ? "bg-danger bg-opacity-25 text-danger"
            : sig.severity === "medium"
              ? "bg-warning bg-opacity-25 text-warning"
              : "bg-info bg-opacity-25 text-info"
        }`;
        right.textContent = sig.severity.toUpperCase();
        row.appendChild(left);
        row.appendChild(right);
        catList.appendChild(row);
      });
    } else {
      const clean = document.createElement("div");
      clean.className = "small text-success py-1";
      clean.innerHTML = '<i class="bi bi-check2-circle me-1"></i>No rule-based threat keywords or formatting anomalies triggered.';
      catList.appendChild(clean);
    }

    // Highlighted Message Box (built strictly with safe DOM nodes — no raw HTML injection!)
    const hlBox = document.getElementById("highlightedMessage");
    hlBox.replaceChildren();
    res.highlight_segments.forEach((seg) => {
      if (seg.type === "normal") {
        hlBox.appendChild(document.createTextNode(seg.text));
      } else {
        const mark = document.createElement("mark");
        mark.className = `hl-token hl-${seg.type}`;
        mark.title = seg.reason || "Flagged indicator";
        mark.textContent = seg.text;
        hlBox.appendChild(mark);
      }
    });

    // Suspicious word chips
    const wordChips = document.getElementById("suspiciousWordChips");
    wordChips.replaceChildren();
    if (ra.suspicious_words.length) {
      ra.suspicious_words.forEach((w) => {
        const span = document.createElement("span");
        span.className = "badge rounded-pill bg-warning bg-opacity-10 text-warning border border-warning border-opacity-25 px-3 py-2";
        span.textContent = w;
        wordChips.appendChild(span);
      });
    } else {
      const none = document.createElement("span");
      none.className = "text-muted-cyber small";
      none.textContent = "No suspicious keywords detected.";
      wordChips.appendChild(none);
    }

    // Phishing URL Inspector (never renders clickable <a href>!)
    const urlSection = document.getElementById("urlAnalysisBox");
    urlSection.replaceChildren();
    if (ra.urls.length) {
      ra.urls.forEach((u, idx) => {
        const card = document.createElement("div");
        card.className = "url-card mb-2";
        const header = document.createElement("div");
        header.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-2";

        const code = document.createElement("code");
        code.className = "text-danger font-mono small fw-bold text-break";
        code.textContent = u.defanged;

        const badge = document.createElement("span");
        badge.className = `status-badge ${
          u.risk_level === "High" ? "badge-spam" : u.risk_level === "Medium" ? "badge-scam" : "badge-info"
        }`;
        badge.textContent = `Link #${idx + 1} • ${u.risk_level} Risk (${u.risk_score}/100)`;

        header.appendChild(code);
        header.appendChild(badge);
        card.appendChild(header);

        const ul = document.createElement("ul");
        ul.className = "mb-0 ps-3 small text-secondary-cyber";
        u.reasons.forEach((reason) => {
          const li = document.createElement("li");
          li.textContent = reason;
          ul.appendChild(li);
        });
        card.appendChild(ul);

        const note = document.createElement("div");
        note.className = "small text-muted-cyber mt-2";
        note.innerHTML = '<i class="bi bi-shield-lock me-1 text-info"></i>Static inspection only — link was NOT opened or contacted.';
        card.appendChild(note);

        urlSection.appendChild(card);
      });
    } else {
      const noUrl = document.createElement("div");
      noUrl.className = "small text-muted-cyber";
      noUrl.innerHTML = '<i class="bi bi-link-45deg me-1"></i>No embedded URLs detected in this message.';
      urlSection.appendChild(noUrl);
    }

    // Explanations
    const expList = document.getElementById("explanationsList");
    expList.replaceChildren();
    res.explanations.forEach((ex) => {
      const li = document.createElement("li");
      li.className = "mb-2 text-secondary-cyber";
      li.textContent = ex;
      expList.appendChild(li);
    });

    // Recommendations
    const recList = document.getElementById("recommendationsList");
    recList.replaceChildren();
    res.recommendations.forEach((rec) => {
      const li = document.createElement("li");
      li.className = "mb-2 text-secondary-cyber d-flex align-items-start gap-2";
      const ic = document.createElement("i");
      ic.className = "bi bi-shield-check text-info mt-1 flex-shrink-0";
      const txt = document.createElement("span");
      txt.textContent = rec;
      li.appendChild(ic);
      li.appendChild(txt);
      recList.appendChild(li);
    });

    // Privacy storage note
    const privacyEl = document.getElementById("savedStatusText");
    if (privacyEl) {
      privacyEl.textContent = res.saved_to_history
        ? `Saved to SQLite history (#${res.saved_id}) with sensitive codes redacted.`
        : "Analyzed without saving to history.";
    }
  }

  // ------------------------------------------------------------------------
  // 2. Dashboard Page (/dashboard) — Chart.js powered by real SQLite stats
  // ------------------------------------------------------------------------
  function initDashboardPage() {
    const dataEl = document.getElementById("dashboardData");
    if (!dataEl || typeof Chart === "undefined") return;

    let payload;
    try {
      payload = JSON.parse(dataEl.textContent || "{}");
    } catch {
      return;
    }

    Chart.defaults.color = "#475569";
    Chart.defaults.borderColor = "rgba(148, 163, 184, 0.22)";
    Chart.defaults.font.family = "Inter, Segoe UI, sans-serif";

    // Chart 1: Classification Doughnut
    const clsCanvas = document.getElementById("classificationChart");
    if (clsCanvas) {
      const cc = payload.classification_counts || { Safe: 0, "Potential Scam": 0, Spam: 0 };
      const hasData = cc.Safe + cc["Potential Scam"] + cc.Spam > 0;
      new Chart(clsCanvas, {
        type: "doughnut",
        data: {
          labels: hasData ? ["Safe", "Potential Scam", "Spam"] : ["No scans yet"],
          datasets: [
            {
              data: hasData ? [cc.Safe, cc["Potential Scam"], cc.Spam] : [1],
              backgroundColor: hasData
                ? ["#059669", "#d97706", "#dc2626"]
                : ["rgba(148, 163, 184, 0.35)"],
              borderColor: "#ffffff",
              borderWidth: 3,
              hoverOffset: 8,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "66%",
          plugins: {
            legend: { position: "bottom", labels: { padding: 18, usePointStyle: true } },
          },
        },
      });
    }

    // Chart 2: Risk Level Bar
    const riskCanvas = document.getElementById("riskLevelChart");
    if (riskCanvas) {
      const rc = payload.risk_level_counts || { Low: 0, Medium: 0, High: 0 };
      new Chart(riskCanvas, {
        type: "bar",
        data: {
          labels: ["Low (0–34)", "Medium (35–64)", "High (65–100)"],
          datasets: [
            {
              label: "Messages",
              data: [rc.Low || 0, rc.Medium || 0, rc.High || 0],
              backgroundColor: [
                "rgba(16, 185, 129, 0.78)",
                "rgba(245, 158, 11, 0.78)",
                "rgba(239, 68, 68, 0.78)",
              ],
              borderColor: ["#10b981", "#f59e0b", "#ef4444"],
              borderWidth: 1.5,
              borderRadius: 10,
              maxBarThickness: 58,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            y: { beginAtZero: true, ticks: { precision: 0 } },
            x: { grid: { display: false } },
          },
        },
      });
    }

    // Chart 3: Recent Risk Score Trend Line
    const trendCanvas = document.getElementById("riskTrendChart");
    if (trendCanvas) {
      const trend = payload.recent_trend || [];
      new Chart(trendCanvas, {
        type: "line",
        data: {
          labels: trend.length ? trend.map((p) => `#${p.id}`) : ["No data"],
          datasets: [
            {
              label: "Composite Risk Score",
              data: trend.length ? trend.map((p) => p.risk_score) : [0],
              borderColor: "#2563eb",
              backgroundColor: "rgba(37, 99, 235, 0.12)",
              fill: true,
              tension: 0.35,
              pointRadius: 4,
              pointHoverRadius: 6,
            },
            {
              label: "ML Spam Prob (%)",
              data: trend.length ? trend.map((p) => p.ml_spam_prob) : [0],
              borderColor: "#6366f1",
              borderDash: [5, 4],
              fill: false,
              tension: 0.35,
              pointRadius: 3,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { min: 0, max: 100 },
            x: { grid: { display: false } },
          },
          plugins: {
            legend: { position: "bottom", labels: { usePointStyle: true } },
          },
        },
      });
    }

    // Chart 4: Top Triggered Risk Categories
    const catCanvas = document.getElementById("topCategoriesChart");
    if (catCanvas) {
      const cats = payload.top_categories || [];
      new Chart(catCanvas, {
        type: "bar",
        data: {
          labels: cats.length ? cats.map((c) => c.name) : ["No threats yet"],
          datasets: [
            {
              label: "Detections",
              data: cats.length ? cats.map((c) => c.count) : [0],
              backgroundColor: "rgba(37, 99, 235, 0.78)",
              borderColor: "#1d4ed8",
              borderWidth: 1,
              borderRadius: 8,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { beginAtZero: true, ticks: { precision: 0 } },
            y: { grid: { display: false } },
          },
        },
      });
    }
  }

  // ------------------------------------------------------------------------
  // 3. History Page (/history) — View Detail, Delete, Clear All
  // ------------------------------------------------------------------------
  function initHistoryPage() {
    const tableBody = document.getElementById("historyTableBody");
    if (!tableBody) return;

    const detailModalEl = document.getElementById("detailModal");
    const detailModal = detailModalEl ? new bootstrap.Modal(detailModalEl) : null;
    const clearAllBtn = document.getElementById("confirmClearAllBtn");

    tableBody.addEventListener("click", async (e) => {
      const viewBtn = e.target.closest("[data-view-id]");
      const delBtn = e.target.closest("[data-delete-id]");

      if (viewBtn && detailModal) {
        const id = viewBtn.getAttribute("data-view-id");
        try {
          const resp = await fetch(`/api/history/${id}`);
          if (!resp.ok) throw new Error("Could not load record details.");
          const item = await resp.json();

          document.getElementById("modalRecordId").textContent = `#${item.id}`;
          document.getElementById("modalTimestamp").textContent = item.created_at;
          document.getElementById("modalMessage").textContent = item.message_preview;

          const clsBadge = document.getElementById("modalClassBadge");
          clsBadge.className = `status-badge ${badgeClassFor(item.classification, item.context_dependent)}`;
          clsBadge.textContent = item.context_dependent ? "Context-Dependent OTP" : item.classification;

          document.getElementById("modalRiskScore").textContent = `${item.risk_score}/100 (${item.risk_level})`;
          document.getElementById("modalMlInfo").textContent = `${item.ml_label} (${item.ml_spam_prob.toFixed(1)}% spam prob.)`;
          document.getElementById("modalRuleScore").textContent = `${item.rule_risk_score} / 100`;

          const wordsWrap = document.getElementById("modalWords");
          wordsWrap.replaceChildren();
          if (item.suspicious_words.length) {
            item.suspicious_words.forEach((w) => {
              const b = document.createElement("span");
              b.className = "badge bg-warning bg-opacity-25 text-warning me-1 mb-1";
              b.textContent = w;
              wordsWrap.appendChild(b);
            });
          } else {
            wordsWrap.textContent = "None detected";
          }

          const expUl = document.getElementById("modalExplanations");
          expUl.replaceChildren();
          item.explanations.forEach((ex) => {
            const li = document.createElement("li");
            li.className = "mb-1";
            li.textContent = ex;
            expUl.appendChild(li);
          });

          const recUl = document.getElementById("modalRecommendations");
          recUl.replaceChildren();
          item.recommendations.forEach((rec) => {
            const li = document.createElement("li");
            li.className = "mb-1";
            li.textContent = rec;
            recUl.appendChild(li);
          });

          detailModal.show();
        } catch (err) {
          showToast(err.message, true);
        }
      }

      if (delBtn) {
        const id = delBtn.getAttribute("data-delete-id");
        if (!window.confirm(`Delete analysis record #${id}?`)) return;
        try {
          const resp = await fetch(`/api/history/${id}`, { method: "DELETE" });
          if (!resp.ok) throw new Error("Failed to delete record.");
          delBtn.closest("tr")?.remove();
          showToast(`Record #${id} deleted.`);
          const countEl = document.getElementById("historyCountBadge");
          if (countEl) {
            const next = Math.max(0, parseInt(countEl.textContent || "0", 10) - 1);
            countEl.textContent = `${next}`;
          }
          if (!tableBody.querySelector("tr[data-row-id]")) {
            window.location.reload();
          }
        } catch (err) {
          showToast(err.message, true);
        }
      }
    });

    if (clearAllBtn) {
      clearAllBtn.addEventListener("click", async () => {
        try {
          const resp = await fetch("/api/history", { method: "DELETE" });
          if (!resp.ok) throw new Error("Failed to clear history.");
          showToast("All history cleared.");
          setTimeout(() => window.location.reload(), 450);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initDetectPage();
    initDashboardPage();
    initHistoryPage();
  });
})();
