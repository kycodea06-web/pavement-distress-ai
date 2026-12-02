"""Admin page controller (/admin): Rule Engine config, AI models, latency logs, GIS segments."""

(function () {
  const { apiRequest, showToast } = window.PavementAPI;

  let currentRulesConfig = null;

  async function loadModels() {
    const grid = document.getElementById("models-grid");
    try {
      const data = await apiRequest("/api/v1/admin/models");
      grid.innerHTML = (data.models || [])
        .map((m) => {
          const readyBadge = m.weights_ready
            ? '<span class="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-100 text-emerald-800">Weights Ready</span>'
            : '<span class="px-2 py-0.5 rounded-full text-[11px] font-bold bg-red-100 text-red-800">Weights Missing</span>';
          return `
          <div class="bg-white rounded-xl shadow-sm border border-slate-200 p-5 space-y-3">
            <div class="flex items-start justify-between gap-2">
              <div>
                <span class="text-xs font-bold uppercase text-blue-600">${m.stage}</span>
                <h3 class="text-base font-bold text-slate-900">${m.model_name}</h3>
                <p class="text-xs text-slate-500">${m.backbone || "—"}</p>
              </div>
              ${readyBadge}
            </div>
            <div class="grid grid-cols-2 gap-2 text-xs bg-slate-50 p-3 rounded-lg border border-slate-100">
              <div><span class="text-slate-500">File ONNX:</span> <strong>${m.weights_file}</strong></div>
              <div><span class="text-slate-500">Dung lượng:</span> <strong>${m.weights_size_mb ?? "—"} MB</strong></div>
              <div><span class="text-slate-500">Input size:</span> <strong>${JSON.stringify(m.input_size)}</strong></div>
              <div><span class="text-slate-500">Phiên bản:</span> <strong>${m.version}</strong></div>
            </div>
            <div class="text-xs text-slate-600">
              <strong>Ngưỡng suy luận:</strong> <code>${JSON.stringify(m.thresholds)}</code>
            </div>
          </div>`;
        })
        .join("");
    } catch (err) {
      grid.innerHTML = `<div class="bg-red-50 border border-red-200 rounded-xl p-4 text-sm text-red-700">${err.message}</div>`;
    }
  }

  function populateProfileInputs(profileName) {
    if (!currentRulesConfig || !currentRulesConfig.road_profiles) return;
    const p = currentRulesConfig.road_profiles[profileName];
    if (!p) return;
    document.getElementById("prof-high-d40").value = p.high.d40_area_m2_min;
    document.getElementById("prof-high-d20").value = p.high.d20_area_m2_min;
    document.getElementById("prof-high-w").value = p.high.crack_width_mm_min;
    document.getElementById("prof-cond-d20").value = p.conditional.d20_area_m2_min;
    document.getElementById("prof-cond-w").value = p.conditional.crack_width_mm_min;
    document.getElementById("prof-cond-l").value = p.conditional.crack_length_m_min;
  }

  function syncFormFromConfig(cfg, rawYaml) {
    currentRulesConfig = cfg;
    const g = cfg.confidence_gates || {};
    document.getElementById("gate-tau-det-low").value = g.tau_det_low ?? 0.38;
    document.getElementById("gate-tau-det-high").value = g.tau_det_high ?? 0.55;
    document.getElementById("gate-tau-seg").value = g.tau_seg ?? 0.3;
    document.getElementById("gate-min-pixels").value = g.min_valid_pixels ?? 10;
    document.getElementById("gate-min-spatial").value = g.min_spatial_confidence ?? 0.4;
    document.getElementById("gate-min-decision").value = g.min_decision_confidence ?? 0.3;

    const profSelect = document.getElementById("admin-profile-select");
    populateProfileInputs(profSelect.value);
    document.getElementById("raw-yaml-editor").value = rawYaml || "";
  }

  async function loadRules() {
    try {
      const data = await apiRequest("/api/v1/admin/rules");
      syncFormFromConfig(data.config, data.raw_yaml);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function saveRules() {
    const useRawYaml = document.getElementById("use-raw-yaml-toggle").checked;
    try {
      let body;
      if (useRawYaml) {
        body = { raw_yaml: document.getElementById("raw-yaml-editor").value };
      } else {
        const updated = JSON.parse(JSON.stringify(currentRulesConfig));
        updated.confidence_gates.tau_det_low = parseFloat(document.getElementById("gate-tau-det-low").value);
        updated.confidence_gates.tau_det_high = parseFloat(document.getElementById("gate-tau-det-high").value);
        updated.confidence_gates.tau_seg = parseFloat(document.getElementById("gate-tau-seg").value);
        updated.confidence_gates.min_valid_pixels = parseInt(document.getElementById("gate-min-pixels").value, 10);
        updated.confidence_gates.min_spatial_confidence = parseFloat(document.getElementById("gate-min-spatial").value);
        updated.confidence_gates.min_decision_confidence = parseFloat(document.getElementById("gate-min-decision").value);

        const profName = document.getElementById("admin-profile-select").value;
        updated.road_profiles[profName].high.d40_area_m2_min = parseFloat(document.getElementById("prof-high-d40").value);
        updated.road_profiles[profName].high.d20_area_m2_min = parseFloat(document.getElementById("prof-high-d20").value);
        updated.road_profiles[profName].high.crack_width_mm_min = parseFloat(document.getElementById("prof-high-w").value);
        updated.road_profiles[profName].conditional.d20_area_m2_min = parseFloat(document.getElementById("prof-cond-d20").value);
        updated.road_profiles[profName].conditional.crack_width_mm_min = parseFloat(document.getElementById("prof-cond-w").value);
        updated.road_profiles[profName].conditional.crack_length_m_min = parseFloat(document.getElementById("prof-cond-l").value);
        body = { config: updated };
      }

      const res = await apiRequest("/api/v1/admin/rules", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      syncFormFromConfig(res.config, res.raw_yaml);
      showToast("Đã cập nhật configs/rules_config.yaml thành công!", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function loadLogs() {
    const tbody = document.getElementById("logs-table-body");
    try {
      const data = await apiRequest("/api/v1/admin/logs?limit=50");
      const logs = data.logs || [];
      if (!logs.length) {
        tbody.innerHTML = '<tr><td colspan="9" class="px-4 py-6 text-center text-slate-400">Chưa có nhật ký chạy pipeline.</td></tr>';
        return;
      }
      tbody.innerHTML = logs
        .map(
          (l) => `
        <tr class="hover:bg-slate-50">
          <td class="px-4 py-2.5 text-slate-600 whitespace-nowrap">${new Date(l.timestamp).toLocaleString("vi-VN")}</td>
          <td class="px-4 py-2.5 font-mono">${String(l.job_id).slice(0, 8)}...</td>
          <td class="px-4 py-2.5">${l.valid_frames}/${l.total_frames}</td>
          <td class="px-4 py-2.5">${l.stage1_latency_ms}</td>
          <td class="px-4 py-2.5">${l.ipm_latency_ms}</td>
          <td class="px-4 py-2.5">${l.stage2_latency_ms}</td>
          <td class="px-4 py-2.5">${l.db_gis_latency_ms}</td>
          <td class="px-4 py-2.5 font-bold text-slate-900">${l.total_latency_ms}</td>
          <td class="px-4 py-2.5">${
            l.error_code
              ? `<span class="text-red-700 font-bold">${l.error_code}</span>`
              : `<span class="text-emerald-700 font-semibold">${l.unique_distresses_count} hư hỏng</span>`
          }</td>
        </tr>`
        )
        .join("");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function loadSegments() {
    const tbody = document.getElementById("segments-table-body");
    try {
      const data = await apiRequest("/api/v1/admin/segments");
      const items = data.items || [];
      if (!items.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="px-4 py-6 text-center text-slate-400">Chưa có đoạn tuyến GIS nào (chạy scripts/seed_gis.py).</td></tr>';
        return;
      }
      tbody.innerHTML = items
        .map(
          (s) => `
        <tr class="hover:bg-slate-50">
          <td class="px-4 py-2.5 font-bold text-blue-700">${s.route_code}</td>
          <td class="px-4 py-2.5">Km ${s.km_start} – Km ${s.km_end}</td>
          <td class="px-4 py-2.5">${s.road_surface_type}</td>
          <td class="px-4 py-2.5">${s.managing_unit || "—"}</td>
        </tr>`
        )
        .join("");
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="4" class="px-4 py-4 text-center text-red-600">${err.message}</td></tr>`;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    loadModels();
    loadRules();
    loadLogs();
    loadSegments();

    document.getElementById("admin-profile-select").addEventListener("change", (e) => {
      populateProfileInputs(e.target.value);
    });
    document.getElementById("btn-save-rules").addEventListener("click", saveRules);
    document.getElementById("btn-refresh-logs").addEventListener("click", loadLogs);
  });
})();
