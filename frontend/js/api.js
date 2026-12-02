"""Shared API client and UI helpers for Pavement Distress AI Dashboard."""

(function (global) {
  const DEFAULT_API_BASE = (() => {
    const saved = localStorage.getItem("pavement_api_base");
    if (saved) return saved.replace(/\/+$/, "");
    // Same-origin works both when served by FastAPI (:8000) and Nginx proxy (:3000)
    if (window.location.protocol.startsWith("http")) {
      return window.location.origin;
    }
    return "http://localhost:8000";
  })();

  function getApiBase() {
    const saved = localStorage.getItem("pavement_api_base");
    return (saved ? saved.replace(/\/+$/, "") : DEFAULT_API_BASE) || "";
  }

  function setApiBase(url) {
    if (!url || !url.trim()) {
      localStorage.removeItem("pavement_api_base");
    } else {
      localStorage.setItem("pavement_api_base", url.trim().replace(/\/+$/, ""));
    }
  }

  function resolveUrl(pathOrUrl) {
    if (!pathOrUrl) return null;
    if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
    const base = getApiBase();
    return `${base}${pathOrUrl.startsWith("/") ? "" : "/"}${pathOrUrl}`;
  }

  async function apiRequest(path, options = {}) {
    const url = resolveUrl(path);
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await resp.json()
      : await resp.text();

    if (!resp.ok) {
      const code = (data && data.error_code) || `HTTP_${resp.status}`;
      const msg =
        (data && (data.message || data.detail)) ||
        (typeof data === "string" ? data : "Lỗi kết nối máy chủ API.");
      const err = new Error(`[${code}] ${msg}`);
      err.errorCode = code;
      err.status = resp.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const colors = {
      info: "bg-slate-800 text-white border-slate-700",
      success: "bg-emerald-700 text-white border-emerald-600",
      warning: "bg-amber-600 text-white border-amber-500",
      error: "bg-red-700 text-white border-red-600",
    };
    const el = document.createElement("div");
    el.className = `px-4 py-3 rounded-lg shadow-lg border text-sm font-medium transition-opacity duration-300 ${
      colors[type] || colors.info
    }`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.classList.add("opacity-0");
      setTimeout(() => el.remove(), 300);
    }, 4200);
  }

  global.PavementAPI = {
    getApiBase,
    setApiBase,
    resolveUrl,
    apiRequest,
    showToast,
  };
})(window);
