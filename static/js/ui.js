const METRIC_LABELS = {
  faithfulness: "忠实度",
  answer_relevancy: "答案相关性",
  context_precision: "上下文精确率",
  context_recall: "上下文召回率",
};

const STATUS_META = {
  completed: { label: "已完成", className: "status-completed" },
  processing: { label: "处理中", className: "status-processing" },
  pending: { label: "等待处理", className: "status-pending" },
  failed: { label: "处理失败", className: "status-failed" },
};

export function icon(name, className = "icon") {
  return `<svg class="${className}" aria-hidden="true"><use href="#icon-${name}"></use></svg>`;
}

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

export function truncate(value, length = 120) {
  const text = String(value ?? "");
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

export function formatCount(value) {
  const number = Number(value);
  return Number.isFinite(number) ? new Intl.NumberFormat("zh-CN").format(number) : "—";
}

export function formatFileSize(bytes) {
  const size = Number(bytes);
  if (!Number.isFinite(size) || size <= 0) return "0 KB";
  if (size < 1024 * 1024) return `${Math.max(1, Math.round(size / 1024))} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDate(value, includeTime = false) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value).slice(0, includeTime ? 16 : 10);
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    ...(includeTime ? { hour: "2-digit", minute: "2-digit" } : {}),
  }).format(date);
}

export function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return "—";
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  if (value < 60) return `${value.toFixed(1)} s`;
  const minutes = Math.floor(value / 60);
  return `${minutes} 分 ${Math.round(value % 60)} 秒`;
}

export function formatScore(score) {
  const value = Number(score);
  if (!Number.isFinite(value)) return "N/A";
  return value.toFixed(3);
}

export function scorePercent(score) {
  const value = Number(score);
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value * 100)));
}

export function metricLabel(metric) {
  return METRIC_LABELS[metric] || metric;
}

export function statusMeta(status) {
  return STATUS_META[status] || {
    label: status || "未知",
    className: "status-pending",
  };
}

export function setButtonBusy(button, busy, busyLabel = "处理中…") {
  if (!button) return;
  if (busy) {
    if (!button.dataset.originalHtml) button.dataset.originalHtml = button.innerHTML;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.innerHTML = `<span class="loader" aria-hidden="true"></span><span>${escapeHtml(busyLabel)}</span>`;
    return;
  }

  button.disabled = false;
  button.removeAttribute("aria-busy");
  if (button.dataset.originalHtml) {
    button.innerHTML = button.dataset.originalHtml;
    delete button.dataset.originalHtml;
  }
}

export function showToast(message, type = "info", duration = 3200) {
  const region = document.getElementById("toast-region");
  if (!region) return;

  const iconName = type === "success"
    ? "check"
    : type === "error"
      ? "alert"
      : type === "warning"
        ? "clock"
        : "spark";
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `${icon(iconName)}<span>${escapeHtml(message)}</span>`;
  region.appendChild(toast);

  window.setTimeout(() => {
    toast.classList.add("is-leaving");
    window.setTimeout(() => toast.remove(), 190);
  }, duration);
}

export function confirmAction({
  title = "确认操作",
  message = "此操作无法撤销，是否继续？",
  confirmLabel = "确认",
} = {}) {
  const dialog = document.getElementById("confirm-dialog");
  const titleNode = document.getElementById("confirm-title");
  const messageNode = document.getElementById("confirm-message");
  const actionButton = document.getElementById("confirm-action");
  if (!dialog || !titleNode || !messageNode || !actionButton) return Promise.resolve(false);

  titleNode.textContent = title;
  messageNode.textContent = message;
  actionButton.textContent = confirmLabel;
  dialog.returnValue = "";
  dialog.showModal();

  return new Promise((resolve) => {
    dialog.addEventListener(
      "close",
      () => resolve(dialog.returnValue === "confirm"),
      { once: true },
    );
  });
}

export function getCheckedMetrics(container = document) {
  return [...container.querySelectorAll(".metric-card input:checked:not(:disabled)")]
    .map((input) => input.value);
}
