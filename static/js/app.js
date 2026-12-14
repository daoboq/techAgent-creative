import { checkHealth } from "./api.js";
import { initDocuments } from "./documents.js";
import { initEvaluation } from "./evaluation.js";
import { initRag } from "./rag.js";

const VIEWS = {
  qa: {
    title: "智能问答",
    kicker: "Knowledge conversation",
  },
  documents: {
    title: "文档管理",
    kicker: "Knowledge library",
  },
  evaluation: {
    title: "效果评估",
    kicker: "Quality observatory",
  },
};

const navButtons = [...document.querySelectorAll(".nav-link[data-view]")];
const viewPanels = [...document.querySelectorAll("[data-view-panel]")];
const topbarTitle = document.getElementById("topbar-title");
const topbarKicker = document.getElementById("topbar-kicker");
const menuButton = document.getElementById("menu-button");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");
const serviceState = document.getElementById("service-state");

const rag = initRag();
const documents = initDocuments();
const evaluation = initEvaluation();

let activeView = "";

function setSidebarOpen(open) {
  document.body.classList.toggle("is-nav-open", open);
  menuButton?.setAttribute("aria-expanded", String(open));
}

function normalizeView(value) {
  return Object.hasOwn(VIEWS, value) ? value : "qa";
}

function showView(viewName, { updateHash = true } = {}) {
  const view = normalizeView(viewName);
  if (view === activeView) {
    if (view === "documents") documents?.show();
    if (view === "evaluation") evaluation?.show();
    return;
  }

  activeView = view;
  navButtons.forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("is-active", active);
    if (active) {
      button.setAttribute("aria-current", "page");
    } else {
      button.removeAttribute("aria-current");
    }
  });

  viewPanels.forEach((panel) => {
    const active = panel.dataset.viewPanel === view;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
    if (active) {
      panel.classList.remove("reveal");
      void panel.offsetWidth;
      panel.classList.add("reveal");
    }
  });

  topbarTitle.textContent = VIEWS[view].title;
  topbarKicker.textContent = VIEWS[view].kicker;
  document.title = `${VIEWS[view].title} · TechAgent Creative`;

  if (updateHash && location.hash !== `#${view}`) {
    history.replaceState(null, "", `#${view}`);
  }

  if (view === "documents") documents?.show();
  if (view === "evaluation") evaluation?.show();
  setSidebarOpen(false);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

navButtons.forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

menuButton?.addEventListener("click", () => {
  setSidebarOpen(!document.body.classList.contains("is-nav-open"));
});

sidebarBackdrop?.addEventListener("click", () => setSidebarOpen(false));

window.addEventListener("hashchange", () => {
  showView(location.hash.slice(1), { updateHash: false });
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  setSidebarOpen(false);
  document.getElementById("evidence-panel")?.classList.remove("is-open");
});

async function detectService() {
  if (!serviceState) return;
  const label = serviceState.querySelector(".service-label");
  serviceState.classList.remove("is-online", "is-offline");
  label.textContent = "服务检测中";
  try {
    const health = await checkHealth();
    if (health?.status === "healthy") {
      serviceState.classList.add("is-online");
      label.textContent = "知识库在线";
    } else {
      serviceState.classList.add("is-offline");
      label.textContent = "服务待配置";
    }
  } catch {
    serviceState.classList.add("is-offline");
    label.textContent = "服务未连接";
  }
}

showView(location.hash.slice(1) || "qa", { updateHash: true });
detectService();
