export const API_BASE = "";

export class ApiError extends Error {
  constructor(message, status = 0, payload = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

async function readResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return response.json();
  }
  const text = await response.text();
  return text ? { message: text } : null;
}

export async function requestJson(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (error) {
    throw new ApiError(`无法连接后端服务：${error.message}`, 0);
  }

  const payload = await readResponse(response).catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail || payload?.message || `请求失败（HTTP ${response.status}）`;
    throw new ApiError(detail, response.status, payload);
  }
  if (payload && typeof payload.code === "number" && payload.code !== 0) {
    throw new ApiError(payload.message || "请求未成功完成", response.status, payload);
  }
  return payload;
}

export function checkHealth(timeoutMs = 3500) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  return fetch(`${API_BASE}/health`, { signal: controller.signal })
    .then(async (response) => {
      if (!response.ok) return { status: "unhealthy" };
      return response.json();
    })
    .finally(() => window.clearTimeout(timeout));
}

function parseSseBlock(block) {
  let eventName = "message";
  const dataLines = [];

  for (const rawLine of block.split(/\r?\n/)) {
    if (rawLine.startsWith("event:")) {
      eventName = rawLine.slice(6).trim();
    } else if (rawLine.startsWith("data:")) {
      dataLines.push(rawLine.slice(5).trimStart());
    }
  }

  const rawData = dataLines.join("\n");
  if (!rawData) return null;
  try {
    return { event: eventName, data: JSON.parse(rawData) };
  } catch {
    return null;
  }
}

export function streamQuestion(payload, handlers = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let processedLength = 0;
    let pendingText = "";
    let doneData = null;
    let eventError = null;

    const consumeEvents = (flush = false) => {
      pendingText += xhr.responseText.slice(processedLength);
      processedLength = xhr.responseText.length;

      const blocks = pendingText.split(/\r?\n\r?\n/);
      pendingText = blocks.pop() || "";
      if (flush && pendingText.trim()) {
        blocks.push(pendingText);
        pendingText = "";
      }

      for (const block of blocks) {
        const event = parseSseBlock(block);
        if (!event) continue;
        const { event: eventName, data } = event;

        if (eventName === "token" && data.token) {
          handlers.onToken?.(data.token, data);
        } else if (eventName === "status") {
          handlers.onStatus?.(data);
        } else if (eventName === "error") {
          eventError = new ApiError(data.message || "回答生成失败");
          handlers.onStatus?.(data);
        } else if (eventName === "done") {
          doneData = data;
          handlers.onDone?.(data);
        }
      }
    };

    xhr.open("POST", `${API_BASE}/api/v1/rag/ask-stream`);
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.onprogress = () => consumeEvents(false);
    xhr.onerror = () => reject(new ApiError("网络连接中断，请确认后端服务正在运行。"));
    xhr.onabort = () => reject(new ApiError("请求已取消。"));
    xhr.onloadend = () => {
      if (xhr.status === 0) return;
      consumeEvents(true);
      if (doneData) {
        resolve(doneData);
        return;
      }
      if (eventError) {
        reject(eventError);
        return;
      }
      reject(new ApiError(
        xhr.status >= 200 && xhr.status < 300
          ? "流式回答意外结束，请重试。"
          : `问答请求失败（HTTP ${xhr.status}）`,
        xhr.status,
      ));
    };

    xhr.send(JSON.stringify(payload));
  });
}
