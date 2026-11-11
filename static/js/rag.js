import { requestJson, streamQuestion } from "./api.js";
import {
  escapeHtml,
  icon,
  scorePercent,
  showToast,
} from "./ui.js";

const SESSION_USER_KEY = "k12_session_uid";
const SESSION_CHAT_KEY = "k12_session_id";

function createId(prefix) {
  const random = globalThis.crypto?.randomUUID?.()
    || `${Date.now()}_${Math.random().toString(16).slice(2)}`;
  return `${prefix}_${random}`;
}

function getOrCreateStorageId(key, prefix) {
  let value = sessionStorage.getItem(key);
  if (!value) {
    value = createId(prefix);
    sessionStorage.setItem(key, value);
  }
  return value;
}

const COMPLEXITY_LABELS = {
  simple: "简单",
  medium: "一般",
  complex: "复杂",
};

export function initRag() {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");
  const sendButton = document.getElementById("send-button");
  const chatThread = document.getElementById("chat-thread");
  const streamStatus = document.getElementById("stream-status");
  const subjectSelect = document.getElementById("qa-subject");
  const gradeSelect = document.getElementById("qa-grade");
  const newConversationButton = document.getElementById("new-conversation");
  const evidencePanel = document.getElementById("evidence-panel");
  const evidenceBody = document.getElementById("evidence-body");
  const evidenceCount = document.getElementById("evidence-count");
  const evidenceClose = document.getElementById("evidence-close");

  if (!form || !input || !chatThread) return;

  const welcomeMarkup = chatThread.innerHTML;
  const userId = getOrCreateStorageId(SESSION_USER_KEY, "ui");
  let sessionId = getOrCreateStorageId(SESSION_CHAT_KEY, "chat");
  let messages = [];
  let streaming = false;
  let activeAssistantIndex = -1;
  let evidenceMessageIndex = -1;

  function autosizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
  }

  function scrollToLatest() {
    requestAnimationFrame(() => {
      chatThread.scrollTop = chatThread.scrollHeight;
    });
  }

  function openEvidencePanel() {
    evidencePanel?.classList.add("is-open");
  }

  function closeEvidencePanel() {
    evidencePanel?.classList.remove("is-open");
  }

  function renderEvidence(references = [], messageIndex = -1) {
    evidenceMessageIndex = messageIndex;
    if (evidenceCount) evidenceCount.textContent = `${references.length} sources`;
    if (!evidenceBody) return;

    if (!references.length) {
      evidenceBody.innerHTML = `
        <div class="evidence-empty">
          <span class="evidence-empty-icon">${icon("book")}</span>
          <strong>本轮回答没有引用资料</strong>
          <p>这可能是闲聊或知识库中暂时没有足够可靠的依据。</p>
        </div>
      `;
      return;
    }

    evidenceBody.innerHTML = `
      <div class="reference-list">
        ${references.map((reference, index) => {
          const percent = scorePercent(reference.score);
          const page = Number(reference.page) > 0 ? `第 ${reference.page} 页` : "";
          const subject = [reference.subject, reference.grade].filter(Boolean).join(" · ");
          return `
            <article class="reference-card">
              <div class="reference-top">
                <strong title="${escapeHtml(reference.source_file || "未知来源")}">
                  ${escapeHtml(reference.source_file || "未知来源")}
                </strong>
                <span class="reference-index">[${escapeHtml(reference.index || index + 1)}]</span>
              </div>
              <div class="reference-meta">
                ${reference.chapter ? `<span>${escapeHtml(reference.chapter)}</span>` : ""}
                ${page ? `<span>${page}</span>` : ""}
                ${subject ? `<span>${escapeHtml(subject)}</span>` : ""}
              </div>
              <p class="reference-text">${escapeHtml(reference.text || "暂无片段预览")}</p>
              <div class="match-meter">
                <div class="match-meter-track"><span style="width:${percent}%"></span></div>
                <small>${percent}% match</small>
              </div>
            </article>
          `;
        }).join("")}
      </div>
    `;
  }

  function messageMeta(message, index) {
    if (message.streaming) return "";
    const pieces = [];
    if (message.latency_ms) {
      pieces.push(`<span>${icon("clock")}${escapeHtml(message.latency_ms)} ms</span>`);
    }
    if (message.complexity) {
      pieces.push(`<span>${icon("activity")}${escapeHtml(COMPLEXITY_LABELS[message.complexity] || message.complexity)}</span>`);
    }
    if (message.references?.length) {
      pieces.push(`
        <button class="meta-button" type="button" data-open-evidence="${index}">
          ${icon("book")}${message.references.length} 篇出处
        </button>
      `);
    }
    if (message.record_id) {
      const feedback = message.feedback || 0;
      pieces.push(`
        <span class="feedback-group" aria-label="回答反馈">
          <button type="button" data-message-index="${index}" data-feedback="1"
            class="${feedback === 1 ? "is-selected" : ""}" aria-label="回答有帮助">赞</button>
          <button type="button" data-message-index="${index}" data-feedback="-1"
            class="${feedback === -1 ? "is-selected" : ""}" aria-label="回答需改进">踩</button>
        </span>
      `);
    }
    return pieces.length ? `<div class="message-meta">${pieces.join("")}</div>` : "";
  }

  function messageMarkup(message, index) {
    if (message.role === "user") {
      return `
        <article class="message user" data-message-index="${index}">
          <span class="message-avatar" aria-hidden="true">我</span>
          <div class="message-content">
            <div class="message-bubble">${escapeHtml(message.content)}</div>
          </div>
        </article>
      `;
    }

    const isWaiting = message.streaming && !message.content;
    const bubbleClass = [
      "message-bubble",
      message.streaming && message.content ? "streaming-caret" : "",
      message.error ? "is-error" : "",
    ].filter(Boolean).join(" ");
    return `
      <article class="message assistant" data-message-index="${index}">
        <span class="message-avatar" aria-hidden="true">${icon("spark")}</span>
        <div class="message-content">
          <div class="${bubbleClass}">
            ${isWaiting
              ? `<span class="typing-indicator" aria-label="正在思考"><i></i><i></i><i></i></span>`
              : escapeHtml(message.content)}
          </div>
          ${messageMeta(message, index)}
        </div>
      </article>
    `;
  }

  function renderMessages() {
    if (!messages.length) {
      chatThread.innerHTML = welcomeMarkup;
      return;
    }
    chatThread.innerHTML = messages.map(messageMarkup).join("");
    scrollToLatest();
  }

  function setStreamingState(isBusy) {
    streaming = isBusy;
    sendButton.disabled = isBusy;
    input.readOnly = isBusy;
    subjectSelect.disabled = isBusy;
    gradeSelect.disabled = isBusy;
    form.setAttribute("aria-busy", String(isBusy));
  }

  function updateStreamingBubble(token) {
    if (activeAssistantIndex < 0) return;
    const message = messages[activeAssistantIndex];
    message.content += token;
    const bubble = chatThread.querySelector(
      `.message[data-message-index="${activeAssistantIndex}"] .message-bubble`,
    );
    if (bubble) {
      bubble.textContent = message.content;
      bubble.classList.add("streaming-caret");
      bubble.classList.remove("is-error");
    }
    scrollToLatest();
  }

  function resetConversation() {
    if (streaming) return;
    messages = [];
    activeAssistantIndex = -1;
    evidenceMessageIndex = -1;
    sessionId = createId("chat");
    sessionStorage.setItem(SESSION_CHAT_KEY, sessionId);
    renderMessages();
    renderEvidence([], -1);
    closeEvidencePanel();
    streamStatus.textContent = "";
    input.value = "";
    autosizeInput();
    input.focus();
  }

  async function submitQuestion(question) {
    const query = String(question ?? input.value).trim();
    if (!query || streaming) return;
    if (query.length > 2000) {
      showToast("问题不能超过 2000 个字符。", "warning");
      return;
    }

    input.value = "";
    autosizeInput();
    messages.push({ role: "user", content: query });
    messages.push({
      role: "assistant",
      content: "",
      references: [],
      streaming: true,
      feedback: 0,
    });
    activeAssistantIndex = messages.length - 1;
    renderMessages();
    setStreamingState(true);
    streamStatus.textContent = "正在理解问题…";

    try {
      const final = await streamQuestion(
        {
          query,
          subject: subjectSelect.value || null,
          grade: gradeSelect.value || null,
          user_id: userId,
          session_id: sessionId,
        },
        {
          onStatus(data) {
            const labels = {
              classifying: "正在理解问题…",
              generating: "正在组织回答…",
              error: "生成过程出现异常",
            };
            streamStatus.textContent = labels[data.status] || data.message || "";
            if (data.status === "error") {
              showToast(data.message || "回答生成过程出现异常。", "warning");
            }
          },
          onToken(token) {
            updateStreamingBubble(token);
          },
        },
      );

      const assistant = messages[activeAssistantIndex];
      assistant.content = final.answer || assistant.content;
      assistant.references = Array.isArray(final.references) ? final.references : [];
      assistant.latency_ms = final.latency_ms || 0;
      assistant.complexity = final.complexity || "";
      assistant.record_id = final.record_id || "";
      assistant.streaming = false;
      streamStatus.textContent = assistant.references.length
        ? `${assistant.references.length} 条知识依据`
        : "回答已完成";
      renderMessages();
      renderEvidence(assistant.references, activeAssistantIndex);
      if (window.matchMedia("(max-width: 1020px)").matches && assistant.references.length) {
        showToast("回答已完成，可打开知识出处查看依据。", "success");
      }
    } catch (error) {
      const assistant = messages[activeAssistantIndex];
      assistant.streaming = false;
      assistant.error = true;
      assistant.content = error.message || "暂时无法完成回答，请稍后重试。";
      streamStatus.textContent = "本次回答未完成";
      showToast(assistant.content, "error");
      renderMessages();
    } finally {
      activeAssistantIndex = -1;
      setStreamingState(false);
      input.focus();
    }
  }

  async function submitFeedback(index, feedback) {
    const message = messages[index];
    if (!message?.record_id || streaming) return;
    try {
      await requestJson(
        `/api/v1/rag/feedback?record_id=${encodeURIComponent(message.record_id)}&feedback=${feedback}`,
        { method: "POST" },
      );
      message.feedback = message.feedback === feedback ? 0 : feedback;
      renderMessages();
      showToast(feedback === 1 ? "已记录你的正向反馈。" : "已记录反馈，我们会继续改进。", "success");
    } catch (error) {
      showToast(error.message || "反馈提交失败。", "error");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion();
  });

  input.addEventListener("input", autosizeInput);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  newConversationButton?.addEventListener("click", resetConversation);
  evidenceClose?.addEventListener("click", closeEvidencePanel);

  chatThread.addEventListener("click", (event) => {
    const prompt = event.target.closest("[data-question]");
    if (prompt) {
      submitQuestion(prompt.dataset.question);
      return;
    }

    const evidenceButton = event.target.closest("[data-open-evidence]");
    if (evidenceButton) {
      const index = Number(evidenceButton.dataset.openEvidence);
      const message = messages[index];
      if (message) {
        renderEvidence(message.references, index);
        openEvidencePanel();
      }
      return;
    }

    const feedbackButton = event.target.closest("[data-feedback]");
    if (feedbackButton) {
      submitFeedback(
        Number(feedbackButton.dataset.messageIndex),
        Number(feedbackButton.dataset.feedback),
      );
    }
  });

  return {
    focus() {
      if (!streaming) input.focus();
    },
    isConversationEmpty() {
      return messages.length === 0;
    },
    sessionId() {
      return sessionId;
    },
  };
}
