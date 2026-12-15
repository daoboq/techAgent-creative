import { requestJson } from "./api.js";
import {
  confirmAction,
  escapeHtml,
  formatCount,
  formatDate,
  formatFileSize,
  icon,
  setButtonBusy,
  showToast,
  statusMeta,
} from "./ui.js";

export function initDocuments() {
  const uploadForm = document.getElementById("upload-form");
  const fileInput = document.getElementById("document-file");
  const dropzone = document.getElementById("document-dropzone");
  const selectedFile = document.getElementById("selected-file");
  const selectedFileName = document.getElementById("selected-file-name");
  const selectedFileSize = document.getElementById("selected-file-size");
  const clearFileButton = document.getElementById("clear-file");
  const uploadButton = document.getElementById("upload-button");
  const subjectSelect = document.getElementById("document-subject");
  const gradeSelect = document.getElementById("document-grade");
  const chapterInput = document.getElementById("document-chapter");
  const strategySelect = document.getElementById("document-strategy");
  const refreshButton = document.getElementById("refresh-documents");
  const tableBody = document.getElementById("document-table-body");
  const summary = document.getElementById("document-list-summary");
  const badge = document.getElementById("document-status-badge");

  if (!uploadForm || !fileInput || !tableBody) return null;

  let documents = [];
  let loaded = false;
  let loading = false;

  function setStats() {
    const total = documents.length;
    const chunks = documents.reduce((sum, item) => sum + (Number(item.chunk_count) || 0), 0);
    const completed = documents.filter((item) => item.status === "completed").length;
    const processing = documents.filter((item) => ["pending", "processing"].includes(item.status)).length;
    document.getElementById("stat-documents").textContent = formatCount(total);
    document.getElementById("stat-chunks").textContent = formatCount(chunks);
    document.getElementById("stat-completed").textContent = formatCount(completed);
    document.getElementById("stat-processing").textContent = formatCount(processing);
    if (summary) {
      summary.textContent = total
        ? `${total} 份资料，共 ${formatCount(chunks)} 个知识切片`
        : "知识库中还没有资料";
    }
    if (badge) badge.textContent = total ? `${completed}/${total} ready` : "Empty";
  }

  function renderDocuments() {
    setStats();
    if (!documents.length) {
      tableBody.innerHTML = `
        <tr class="empty-row">
          <td colspan="6">
            <div class="table-empty">
              ${icon("book")}
              <strong>知识库等待第一份资料</strong>
              <p>上传教材或教辅后，切片与处理状态会显示在这里。</p>
            </div>
          </td>
        </tr>
      `;
      return;
    }

    tableBody.innerHTML = documents.map((doc) => {
      const status = statusMeta(doc.status);
      return `
        <tr>
          <td data-label="资料">
            <div class="document-title">
              <span class="document-title-icon">${icon("file")}</span>
              <div>
                <strong title="${escapeHtml(doc.title)}">${escapeHtml(doc.title || "未命名资料")}</strong>
                <small>${escapeHtml(doc.doc_type || "document")}</small>
              </div>
            </div>
          </td>
          <td data-label="归属">
            <div class="table-meta">
              <span>${escapeHtml(doc.subject || "未分类")}</span>
              <small>${escapeHtml(doc.grade || "不限年级")}</small>
            </div>
          </td>
          <td data-label="切片"><span class="chunk-count">${formatCount(doc.chunk_count || 0)}</span></td>
          <td data-label="状态">
            <span class="status-badge ${status.className}" title="${escapeHtml(doc.error_message || "")}">
              ${escapeHtml(status.label)}
            </span>
          </td>
          <td data-label="时间">${formatDate(doc.created_at)}</td>
          <td>
            <button class="row-action" type="button" data-delete-id="${escapeHtml(doc.id)}" aria-label="删除 ${escapeHtml(doc.title)}">
              ${icon("trash")}
            </button>
          </td>
        </tr>
      `;
    }).join("");
  }

  async function loadDocuments(force = false) {
    if (loading || (loaded && !force)) return;
    loading = true;
    if (badge) badge.textContent = "Syncing";
    if (!loaded) {
      tableBody.innerHTML = `
        <tr class="loading-row"><td colspan="6"><span class="loader"></span><span>正在读取资料库</span></td></tr>
      `;
    }
    try {
      const result = await requestJson("/api/v1/documents/list");
      documents = Array.isArray(result?.data) ? result.data : [];
      loaded = true;
      renderDocuments();
      if (force) showToast("资料库已刷新。", "success");
    } catch (error) {
      tableBody.innerHTML = `
        <tr class="error-row">
          <td colspan="6">
            <div class="table-empty">
              ${icon("alert")}
              <strong>暂时无法读取资料库</strong>
              <p>${escapeHtml(error.message || "请稍后重试")}</p>
            </div>
          </td>
        </tr>
      `;
      if (badge) badge.textContent = "Offline";
      if (summary) summary.textContent = "资料库连接失败";
    } finally {
      loading = false;
    }
  }

  function updateSelectedFile(file) {
    if (!file) {
      selectedFile.hidden = true;
      fileInput.value = "";
      return;
    }
    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = `${formatFileSize(file.size)} · 准备上传`;
    selectedFile.hidden = false;
    if (file.name.toLowerCase().endsWith(".json")) {
      strategySelect.value = "mineru";
    }
  }

  function setInputFile(files) {
    if (!files?.length) return;
    const transfer = new DataTransfer();
    transfer.items.add(files[0]);
    fileInput.files = transfer.files;
    updateSelectedFile(files[0]);
  }

  async function uploadDocument(event) {
    event.preventDefault();
    const file = fileInput.files?.[0];
    if (!file) {
      showToast("请先选择一份资料。", "warning");
      return;
    }

    const data = new FormData();
    data.append("file", file);
    data.append("subject", subjectSelect.value);
    data.append("grade", gradeSelect.value);
    data.append("chapter", chapterInput.value.trim());
    data.append("strategy", strategySelect.value);

    setButtonBusy(uploadButton, true, "正在上传文件，建立索引需耗时几分钟");
    try {
      const result = await requestJson("/api/v1/documents/upload", {
        method: "POST",
        body: data,
      });
      const chunkCount = result?.data?.chunk_count;
      showToast(
        Number.isFinite(Number(chunkCount))
          ? `资料上传成功，已生成 ${chunkCount} 个知识切片。`
          : "资料上传并处理成功。",
        "success",
      );
      uploadForm.reset();
      strategySelect.value = "mineru";
      updateSelectedFile(null);
      loaded = false;
      await loadDocuments(true);
    } catch (error) {
      showToast(error.message || "资料上传失败。", "error");
    } finally {
      setButtonBusy(uploadButton, false);
    }
  }

  async function deleteDocument(id, title) {
    const confirmed = await confirmAction({
      title: "删除这份资料？",
      message: `“${title || "未命名资料"}”及其向量数据将被永久删除，无法撤销。`,
      confirmLabel: "确认删除",
    });
    if (!confirmed) return;

    try {
      await requestJson(`/api/v1/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
      documents = documents.filter((item) => item.id !== id);
      renderDocuments();
      showToast("资料及其向量数据已删除。", "success");
    } catch (error) {
      showToast(error.message || "删除失败。", "error");
    }
  }

  fileInput.addEventListener("change", () => updateSelectedFile(fileInput.files?.[0]));
  uploadForm.addEventListener("submit", uploadDocument);
  refreshButton?.addEventListener("click", () => loadDocuments(true));
  clearFileButton?.addEventListener("click", () => updateSelectedFile(null));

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
    setInputFile(event.dataTransfer?.files);
  });

  tableBody.addEventListener("click", (event) => {
    const button = event.target.closest("[data-delete-id]");
    if (!button) return;
    const documentItem = documents.find((item) => item.id === button.dataset.deleteId);
    deleteDocument(button.dataset.deleteId, documentItem?.title);
  });

  return {
    show(force = false) {
      loadDocuments(force);
    },
  };
}
