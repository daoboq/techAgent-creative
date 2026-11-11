import { requestJson } from "./api.js";
import {
  escapeHtml,
  formatDate,
  formatDuration,
  formatScore,
  getCheckedMetrics,
  icon,
  metricLabel,
  scorePercent,
  setButtonBusy,
  showToast,
  truncate,
} from "./ui.js";

function renderScoreCards(scores = {}) {
  const entries = Object.entries(scores || {});
  if (!entries.length) {
    return `<div class="history-empty"><p>本次评估没有返回可用指标。</p></div>`;
  }

  return entries.map(([metric, score]) => {
    const percent = scorePercent(score);
    return `
      <article class="score-card" style="--score:${percent}%">
        <span class="score-ring" data-score="${formatScore(score)}"></span>
        <div>
          <strong>${escapeHtml(metricLabel(metric))}</strong>
          <span>${escapeHtml(metric)} · ${percent}%</span>
        </div>
      </article>
    `;
  }).join("");
}

function sampleAverage(scores = {}) {
  const values = Object.values(scores).map(Number).filter(Number.isFinite);
  if (!values.length) return "N/A";
  return formatScore(values.reduce((sum, value) => sum + value, 0) / values.length);
}

function renderSamples(samples = [], compact = false) {
  if (!samples.length) {
    return `<div class="history-empty"><p>没有可展示的样本结果。</p></div>`;
  }

  return samples.map((sample, index) => {
    const scoreTags = Object.entries(sample.scores || {})
      .map(([metric, score]) => `
        <span>${escapeHtml(metricLabel(metric))} ${formatScore(score)}</span>
      `)
      .join("");
    return `
      <details class="sample-item" ${!compact && index === 0 ? "open" : ""}>
        <summary>
          <span class="sample-number">${String(index + 1).padStart(2, "0")}</span>
          <span class="sample-question">${escapeHtml(sample.question || "未记录问题")}</span>
          <span class="sample-score-tag">${sampleAverage(sample.scores)}</span>
          ${icon("chevron")}
        </summary>
        <div class="sample-detail">
          <p><strong>回答：</strong>${escapeHtml(truncate(sample.answer || "未记录回答", compact ? 180 : 420))}</p>
          ${scoreTags ? `<div class="sample-metric-list">${scoreTags}</div>` : ""}
        </div>
      </details>
    `;
  }).join("");
}

function briefScores(scores = {}) {
  return Object.entries(scores || {})
    .slice(0, 3)
    .map(([metric, score]) => `
      <span>${escapeHtml(metricLabel(metric))} ${formatScore(score)}</span>
    `)
    .join("");
}

export function initEvaluation() {
  const modeButtons = [...document.querySelectorAll("[data-eval-mode]")];
  const manualPanel = document.getElementById("evaluation-manual-panel");
  const autoPanel = document.getElementById("evaluation-auto-panel");
  const modeCaption = document.getElementById("evaluation-mode-caption");
  const contentInput = document.getElementById("evaluation-content");
  const fileInput = document.getElementById("evaluation-file");
  const dropzone = document.getElementById("evaluation-dropzone");
  const subjectInput = document.getElementById("evaluation-subject");
  const gradeInput = document.getElementById("evaluation-grade");
  const limitInput = document.getElementById("evaluation-limit");
  const autoSubjectInput = document.getElementById("evaluation-auto-subject");
  const autoGradeInput = document.getElementById("evaluation-auto-grade");
  const runButton = document.getElementById("run-evaluation");
  const placeholder = document.getElementById("evaluation-placeholder");
  const resultContainer = document.getElementById("evaluation-results");
  const resultMeta = document.getElementById("evaluation-result-meta");
  const scoreContainer = document.getElementById("evaluation-scores");
  const sampleContainer = document.getElementById("evaluation-samples");
  const sampleCount = document.getElementById("evaluation-sample-count");
  const historyContainer = document.getElementById("evaluation-history");
  const refreshHistoryButton = document.getElementById("refresh-evaluation-history");
  const detailDialog = document.getElementById("detail-dialog");
  const detailTitle = document.getElementById("detail-title");
  const detailMeta = document.getElementById("detail-meta");
  const detailBody = document.getElementById("detail-body");
  const detailClose = document.getElementById("detail-close");

  if (!runButton || !historyContainer) return null;

  let mode = "manual";
  let running = false;
  let historyLoaded = false;
  let historyLoading = false;

  function updateMetricAvailability() {
    document.querySelectorAll(".metric-card[data-needs-reference]").forEach((card) => {
      const checkbox = card.querySelector("input");
      const disabled = mode === "auto";
      card.classList.toggle("is-disabled", disabled);
      checkbox.disabled = disabled;
      if (disabled) checkbox.checked = false;
    });
  }

  function setMode(nextMode) {
    mode = nextMode === "auto" ? "auto" : "manual";
    manualPanel.hidden = mode === "auto";
    autoPanel.hidden = mode !== "auto";
    modeButtons.forEach((button) => {
      const active = button.dataset.evalMode === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    modeCaption.textContent = mode === "auto"
      ? "自动样本不会使用依赖标准答案的指标"
      : "测试集可直接粘贴 JSON / JSONL 内容";
    updateMetricAvailability();
  }

  function showResultPlaceholder(title, text, busy = false) {
    resultContainer.hidden = true;
    placeholder.hidden = false;
    placeholder.innerHTML = busy
      ? `<span><span class="loader"></span></span><strong>${escapeHtml(title)}</strong><p>${escapeHtml(text)}</p>`
      : `<span>${icon("activity")}</span><strong>${escapeHtml(title)}</strong><p>${escapeHtml(text)}</p>`;
  }

  function renderResult(result) {
    const scores = result?.scores || {};
    const samples = Array.isArray(result?.samples) ? result.samples : [];
    const elapsed = result?.elapsed_seconds;
    resultMeta.textContent = [
      result?.name ? `任务 ${result.name}` : "",
      `${result?.sample_count ?? samples.length} 个样本`,
      elapsed !== undefined ? `耗时 ${formatDuration(elapsed)}` : "",
    ].filter(Boolean).join(" · ");
    scoreContainer.innerHTML = renderScoreCards(scores);
    sampleContainer.innerHTML = renderSamples(samples, false);
    sampleCount.textContent = `${samples.length} samples`;
    placeholder.hidden = true;
    resultContainer.hidden = false;
  }

  async function loadSampleFile(file) {
    if (!file) return;
    if (!/\.(json|jsonl)$/i.test(file.name)) {
      showToast("测试集仅支持 JSON 或 JSONL 文件。", "warning");
      fileInput.value = "";
      return;
    }
    try {
      contentInput.value = await file.text();
      showToast(`已载入 ${file.name}`, "success");
    } catch (error) {
      showToast(`读取文件失败：${error.message}`, "error");
    }
  }

  async function runEvaluation() {
    if (running) return;
    const metrics = getCheckedMetrics();
    if (!metrics.length) {
      showToast("请至少选择一个评估指标。", "warning");
      return;
    }

    running = true;
    setButtonBusy(runButton, true, "正在评估…");
    showResultPlaceholder("正在观察回答质量", "真实评估可能需要数分钟，请保持页面打开。", true);

    try {
      let result;
      if (mode === "manual") {
        const content = contentInput.value.trim();
        if (!content) {
          throw new Error("请上传测试集文件或粘贴 JSON / JSONL 内容。");
        }
        const formData = new FormData();
        formData.append("content", content);
        formData.append("metrics", metrics.join(","));
        formData.append("subject", subjectInput.value.trim());
        formData.append("grade", gradeInput.value.trim());
        const response = await requestJson("/api/v1/evaluation/from-content", {
          method: "POST",
          body: formData,
        });
        result = response?.data;
      } else {
        const limit = Math.max(1, Math.min(500, Number(limitInput.value) || 50));
        const params = new URLSearchParams({
          limit: String(limit),
          metrics: metrics.join(","),
          name: "frontend_auto",
          save: "true",
        });
        if (autoSubjectInput.value.trim()) params.set("subject", autoSubjectInput.value.trim());
        if (autoGradeInput.value.trim()) params.set("grade", autoGradeInput.value.trim());
        const response = await requestJson(`/api/v1/evaluation/from-auto?${params}`);
        result = response?.data;
      }

      if (!result) throw new Error("评估完成但未返回结果数据。");
      renderResult(result);
      showToast("评估已完成。", "success");
      historyLoaded = false;
      loadHistory(true);
    } catch (error) {
      showResultPlaceholder(
        "本次评估没有完成",
        error.message || "请检查测试集格式和后端服务状态。",
      );
      showToast(error.message || "评估失败。", "error");
    } finally {
      running = false;
      setButtonBusy(runButton, false);
    }
  }

  function renderHistory(records) {
    if (!records.length) {
      historyContainer.innerHTML = `
        <div class="history-empty">
          ${icon("flask")}
          <p>还没有评估记录。<br>完成一次任务后会保存在这里。</p>
        </div>
      `;
      return;
    }

    historyContainer.innerHTML = records.map((record) => `
      <button class="history-item" type="button" data-evaluation-id="${escapeHtml(record.id)}">
        <div class="history-item-head">
          <strong title="${escapeHtml(record.task_name || "未命名任务")}">${escapeHtml(record.task_name || "未命名任务")}</strong>
          <time>${formatDate(record.created_at, true)}</time>
        </div>
        <div class="history-score-row">
          ${briefScores(record.scores)}
        </div>
        <div class="history-item-foot">
          <span>${record.sample_count || 0} samples · ${formatDuration(record.elapsed_seconds)}</span>
          <span>查看详情 →</span>
        </div>
      </button>
    `).join("");
  }

  async function loadHistory(force = false) {
    if (historyLoading || (historyLoaded && !force)) return;
    historyLoading = true;
    if (!historyLoaded) {
      historyContainer.innerHTML = `
        <div class="history-placeholder"><span class="loader"></span><p>正在读取评估档案</p></div>
      `;
    }
    try {
      const response = await requestJson("/api/v1/evaluation/history?limit=50");
      const records = Array.isArray(response?.data?.records) ? response.data.records : [];
      historyLoaded = true;
      renderHistory(records);
    } catch (error) {
      historyContainer.innerHTML = `
        <div class="history-empty">
          ${icon("alert")}
          <p>${escapeHtml(error.message || "评估档案读取失败")}</p>
        </div>
      `;
    } finally {
      historyLoading = false;
    }
  }

  async function openHistoryDetail(recordId) {
    detailTitle.textContent = "正在读取评估详情…";
    detailMeta.textContent = "";
    detailBody.innerHTML = `<div class="history-placeholder"><span class="loader"></span><p>加载中</p></div>`;
    detailDialog.showModal();

    try {
      const response = await requestJson(
        `/api/v1/evaluation/history/${encodeURIComponent(recordId)}`,
      );
      const record = response?.data;
      if (!record) throw new Error("评估记录不存在。");
      detailTitle.textContent = record.task_name || "未命名评估";
      detailMeta.textContent = [
        formatDate(record.created_at, true),
        `${record.sample_count || 0} 个样本`,
        `耗时 ${formatDuration(record.elapsed_seconds)}`,
      ].join(" · ");
      detailBody.innerHTML = `
        <div class="score-grid">${renderScoreCards(record.scores || {})}</div>
        <div class="sample-results">
          <div class="subsection-heading">
            <h3>样本表现</h3>
            <span>${(record.samples || []).length} samples</span>
          </div>
          ${renderSamples(record.samples || [], true)}
        </div>
      `;
    } catch (error) {
      detailTitle.textContent = "读取失败";
      detailBody.innerHTML = `
        <div class="history-empty">
          ${icon("alert")}
          <p>${escapeHtml(error.message || "无法读取这条评估记录。")}</p>
        </div>
      `;
    }
  }

  modeButtons.forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.evalMode));
  });
  runButton.addEventListener("click", runEvaluation);
  refreshHistoryButton?.addEventListener("click", () => loadHistory(true));

  fileInput?.addEventListener("change", () => loadSampleFile(fileInput.files?.[0]));

  dropzone?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone?.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    dropzone?.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  });
  dropzone?.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) loadSampleFile(file);
  });

  historyContainer.addEventListener("click", (event) => {
    const item = event.target.closest("[data-evaluation-id]");
    if (item) openHistoryDetail(item.dataset.evaluationId);
  });

  detailClose?.addEventListener("click", () => detailDialog.close());
  detailDialog?.addEventListener("click", (event) => {
    if (event.target === detailDialog) detailDialog.close();
  });

  setMode("manual");

  return {
    show() {
      loadHistory(false);
    },
  };
}
