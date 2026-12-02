"""Main Dashboard controller for Screens 1–4 (Upload, Processing, GIS Map, Evidence Modal)."""

(function () {
  const { apiRequest, resolveUrl, showToast } = window.PavementAPI;

  const RISK_COLORS = {
    LOW: "#16a34a",
    CONDITIONAL: "#eab308",
    HIGH: "#dc2626",
    UNKNOWN: "#6b7280",
  };

  const RISK_BADGE_CLASSES = {
    LOW: "bg-green-100 text-green-800 border border-green-300",
    CONDITIONAL: "bg-yellow-100 text-yellow-800 border border-yellow-300",
    HIGH: "bg-red-100 text-red-800 border border-red-300",
    UNKNOWN: "bg-gray-100 text-gray-700 border border-gray-300",
  };

  const DAMAGE_LABELS = {
    D00: "D00 – Nứt dọc",
    D10: "D10 – Nứt ngang",
    D20: "D20 – Nứt lưới/Mai rùa",
    D40: "D40 – Ổ gà",
  };

  const IPM_PRESETS = {
    dashcam_15: {
      K: [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
      tilt_angle_deg: 15.0,
      camera_height_m: 1.4,
      pixels_per_meter: 180.0,
    },
    dashcam_20: {
      K: [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
      tilt_angle_deg: 20.0,
      camera_height_m: 1.6,
      pixels_per_meter: 180.0,
    },
    smartphone_12: {
      K: [[1050.0, 0.0, 960.0], [0.0, 1050.0, 540.0], [0.0, 0.0, 1.0]],
      tilt_angle_deg: 12.0,
      camera_height_m: 1.25,
      pixels_per_meter: 200.0,
    },
  };

  let state = {
    videoFile: null,
    gpsFile: null,
    activeJobId: null,
    pollTimer: null,
    map: null,
    segmentsLayer: null,
    distressesLayer: null,
    totalRouteLengthKm: 0,
    currentDistresses: [],
    currentGeoJson: null,
    selectedDistressId: null,
  };

  // =========================================================================
  // Navigation & Health Check
  // =========================================================================
  function switchScreen(screenId) {
    document.querySelectorAll(".screen-section").forEach((sec) => {
      sec.classList.toggle("hidden", sec.id !== screenId);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.screenBtn === screenId;
      btn.classList.toggle("bg-blue-600", active);
      btn.classList.toggle("text-white", active);
      btn.classList.toggle("text-slate-300", !active);
    });

    if (screenId === "screen-3") {
      initMapIfNeeded();
      setTimeout(() => {
        if (state.map) state.map.invalidateSize();
      }, 120);
      loadMapAndDistresses();
    }
  }

  async function checkBackendHealth() {
    const dot = document.getElementById("health-dot");
    const label = document.getElementById("health-label");
    try {
      const data = await apiRequest("/health");
      const dbOk = data.database === "connected";
      dot.className = `w-2.5 h-2.5 rounded-full ${dbOk ? "bg-emerald-400" : "bg-amber-400"}`;
      label.textContent = dbOk ? "API & PostGIS Sẵn sàng" : `API OK (${data.database})`;
    } catch (_err) {
      dot.className = "w-2.5 h-2.5 rounded-full bg-red-500";
      label.textContent = "Mất kết nối API";
    }
  }

  // =========================================================================
  // Screen 1: Drag & Drop + Session Creation + Async Video Submit
  // =========================================================================
  function setupDropzone(zoneId, inputId, labelId, onFileSelected) {
    const zone = document.getElementById(zoneId);
    const input = document.getElementById(inputId);
    const label = document.getElementById(labelId);

    const handleFile = (file) => {
      if (!file) return;
      onFileSelected(file);
      const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
      label.textContent = `Đã chọn: ${file.name} (${sizeMb} MB)`;
      label.classList.remove("hidden");
    };

    zone.addEventListener("click", () => input.click());
    input.addEventListener("change", (e) => handleFile(e.target.files[0]));

    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drop-active");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drop-active"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drop-active");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    });
  }

  async function handleAnalyzeSubmit(e) {
    e.preventDefault();
    const errBox = document.getElementById("upload-error-box");
    errBox.classList.add("hidden");

    if (!state.videoFile || !state.gpsFile) {
      errBox.textContent = "Vui lòng chọn đầy đủ cả tệp Video (MP4/MOV) và tệp tọa độ GPS (CSV/JSON).";
      errBox.classList.remove("hidden");
      return;
    }

    const btn = document.getElementById("btn-analyze");
    btn.disabled = true;
    btn.textContent = "Đang khởi tạo phiên & tải tệp lên...";

    try {
      const routeCode = document.getElementById("route-code-input").value.trim() || "QL32";
      const surfaceType = document.getElementById("surface-type-select").value;
      const roadProfile = document.getElementById("road-profile-select").value;
      const sampleFps = document.getElementById("sample-fps-input").value;
      const presetKey = document.getElementById("ipm-preset-select").value;
      const pxScale = parseFloat(document.getElementById("px-mm-scale-input").value) || 2.0;
      const privacyBlur = document.getElementById("privacy-blur-toggle").checked;

      // 1. Create inspection session with IPM calibration matrix
      const sessionPayload = {
        device_info: `WebUpload (${routeCode} | ${surfaceType} | ${presetKey})`,
        fps: 60,
        ipm_matrix: IPM_PRESETS[presetKey] || IPM_PRESETS.dashcam_15,
        pixel_to_mm_scale: pxScale,
      };
      const sessionData = await apiRequest("/api/v1/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sessionPayload),
      });

      // 2. Upload video + GPS to start async Cascade pipeline
      const formData = new FormData();
      formData.append("video", state.videoFile);
      formData.append("gps_file", state.gpsFile);
      formData.append("session_id", sessionData.session_id);
      formData.append("sample_fps", sampleFps);
      formData.append("road_profile", roadProfile);
      formData.append("privacy_blur", String(privacyBlur));

      const jobResp = await apiRequest("/api/v1/analyze/video", {
        method: "POST",
        body: formData,
      });

      state.activeJobId = jobResp.job_id;
      document.getElementById("job-id-label").textContent = jobResp.job_id;
      document.getElementById("job-session-label").textContent = jobResp.session_id;
      document.getElementById("job-error-banner").classList.add("hidden");
      document.getElementById("btn-goto-map").classList.add("hidden");

      showToast("Đã khởi tạo phân tích tuyến đường!", "success");
      switchScreen("screen-2");
      startJobPolling(jobResp.job_id);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "PHÂN TÍCH TUYẾN ĐƯỜNG";
    }
  }

  // =========================================================================
  // Screen 2: Live Polling GET /api/v1/jobs/{job_id} every 1.5s
  // =========================================================================
  function renderStepIcon(status) {
    if (status === "done") return '<span class="w-6 h-6 rounded-full bg-emerald-100 text-emerald-700 flex items-center justify-center font-bold text-xs">&#10003;</span>';
    if (status === "in_progress") return '<span class="w-6 h-6 rounded-full bg-blue-100 text-blue-700 flex items-center justify-center font-bold text-xs animate-pulse">&#9679;</span>';
    if (status === "failed") return '<span class="w-6 h-6 rounded-full bg-red-100 text-red-700 flex items-center justify-center font-bold text-xs">&#10005;</span>';
    return '<span class="w-6 h-6 rounded-full bg-slate-100 text-slate-400 flex items-center justify-center font-bold text-xs">&#9675;</span>';
  }

  function renderJobState(job) {
    document.getElementById("job-status-badge").textContent = job.status;
    document.getElementById("job-current-step").textContent = job.current_step;
    document.getElementById("job-progress-pct").textContent = `${job.progress_pct}%`;
    document.getElementById("job-progress-bar").style.width = `${job.progress_pct}%`;

    document.getElementById("stat-total-frames").textContent = job.total_frames ?? 0;
    document.getElementById("stat-valid-frames").textContent = job.valid_frames ?? 0;
    document.getElementById("stat-detections").textContent = job.detections_count ?? 0;
    document.getElementById("stat-unique").textContent = job.unique_distresses_count ?? 0;
    document.getElementById("stat-unknown").textContent = job.unknown_flagged_count ?? 0;

    const stepsContainer = document.getElementById("job-steps-list");
    stepsContainer.innerHTML = (job.steps || [])
      .map(
        (s) => `
      <div class="flex items-center gap-3 p-3 rounded-lg border ${
        s.status === "done"
          ? "border-emerald-200 bg-emerald-50/50"
          : s.status === "in_progress"
          ? "border-blue-300 bg-blue-50/60"
          : "border-slate-200 bg-white"
      }">
        ${renderStepIcon(s.status)}
        <span class="text-sm font-medium text-slate-800">${s.label}</span>
      </div>`
      )
      .join("");

    if (job.status === "FAILED") {
      const errBanner = document.getElementById("job-error-banner");
      errBanner.textContent = `[${job.error_code || "FAILED"}] ${job.error_message || "Pipeline thất bại."}`;
      errBanner.classList.remove("hidden");
    }

    if (job.status === "DONE") {
      document.getElementById("btn-goto-map").classList.remove("hidden");
    }
  }

  function startJobPolling(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);

    const pollOnce = async () => {
      try {
        const job = await apiRequest(`/api/v1/jobs/${jobId}`);
        renderJobState(job);
        if (job.status === "DONE" || job.status === "FAILED") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          if (job.status === "DONE") {
            showToast("Phân tích hoàn tất! Đã cập nhật dữ liệu GIS & PMS.", "success");
          } else {
            showToast(`Pipeline lỗi: ${job.error_code || "FAILED"}`, "error");
          }
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        showToast(err.message, "error");
      }
    };

    pollOnce();
    state.pollTimer = setInterval(pollOnce, 1500);
  }

  // =========================================================================
  // Screen 3: Leaflet GIS Map, Filters, KPIs & CSV/GeoJSON Export
  // =========================================================================
  function initMapIfNeeded() {
    if (state.map) return;
    state.map = L.map("gis-map").setView([21.0645, 105.698], 12);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(state.map);
    state.segmentsLayer = L.layerGroup().addTo(state.map);
    state.distressesLayer = L.layerGroup().addTo(state.map);
  }

  function buildFilterQuery() {
    const params = new URLSearchParams();
    const route = document.getElementById("filter-route").value.trim();
    const dmg = document.getElementById("filter-damage").value;
    const risk = document.getElementById("filter-risk").value;
    const status = document.getElementById("filter-status").value;
    if (route) params.set("route_code", route);
    if (dmg) params.set("damage_type", dmg);
    if (risk) params.set("risk_level", risk);
    if (status) params.set("status", status);
    const qs = params.toString();
    return qs ? `?${qs}` : "";
  }

  async function loadMapAndDistresses() {
    const qs = buildFilterQuery();
    const routeVal = document.getElementById("filter-route").value.trim();
    const segQs = routeVal ? `?route_code=${encodeURIComponent(routeVal)}` : "";

    try {
      const [segmentsData, geojsonData, listData] = await Promise.all([
        apiRequest(`/api/v1/map/segments${segQs}`),
        apiRequest(`/api/v1/map/geojson${qs}`),
        apiRequest(`/api/v1/distresses${qs}`),
      ]);

      state.totalRouteLengthKm = segmentsData.total_length_km || 0;
      state.currentGeoJson = geojsonData;
      state.currentDistresses = listData.items || [];

      renderMapLayers(segmentsData, geojsonData);
      renderDistressTable(state.currentDistresses);
      renderKPIs(state.currentDistresses, state.totalRouteLengthKm);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderMapLayers(segmentsData, geojsonData) {
    if (!state.map) return;
    state.segmentsLayer.clearLayers();
    state.distressesLayer.clearLayers();

    const bounds = [];

    // Draw GIS road_segments polylines
    if (segmentsData && segmentsData.features && segmentsData.features.length > 0) {
      const segGeoLayer = L.geoJSON(segmentsData, {
        style: (feat) => ({
          color: feat.properties.road_surface_type === "CONCRETE" ? "#0284c7" : "#2563eb",
          weight: 5,
          opacity: 0.65,
        }),
        onEachFeature: (feat, layer) => {
          const p = feat.properties;
          layer.bindPopup(
            `<strong>${p.route_code}</strong> (Km ${p.km_start} – Km ${p.km_end})<br/>
             Mặt đường: ${p.road_surface_type}<br/>
             Đơn vị: ${p.managing_unit || "—"}`
          );
        },
      }).addTo(state.segmentsLayer);
      if (segGeoLayer.getBounds().isValid()) {
        bounds.push(segGeoLayer.getBounds());
      }
    }

    // Draw distress markers color-coded by 4 risk levels
    if (geojsonData && geojsonData.features && geojsonData.features.length > 0) {
      const ptsLayer = L.geoJSON(geojsonData, {
        pointToLayer: (feat, latlng) => {
          const risk = (feat.properties && feat.properties.risk_level) || "UNKNOWN";
          const color = RISK_COLORS[risk] || RISK_COLORS.UNKNOWN;
          return L.circleMarker(latlng, {
            radius: risk === "HIGH" ? 9 : 7,
            fillColor: color,
            color: "#ffffff",
            weight: 2,
            opacity: 1,
            fillOpacity: 0.92,
          });
        },
        onEachFeature: (feat, layer) => {
          const p = feat.properties;
          layer.on("click", () => openEvidenceModal(p.distress_id));
          layer.bindTooltip(
            `${p.damage_type} | ${p.risk_level || "UNKNOWN"} | Km ${p.chainage_km ?? "—"}`
          );
        },
      }).addTo(state.distressesLayer);
      if (ptsLayer.getBounds().isValid()) {
        bounds.push(ptsLayer.getBounds());
      }
    }

    if (bounds.length > 0) {
      const combined = bounds.reduce((acc, b) => acc.extend(b));
      if (combined.isValid()) {
        state.map.fitBounds(combined, { padding: [30, 30], maxZoom: 15 });
      }
    }
  }

  function renderKPIs(items, totalKm) {
    const total = items.length;
    const density = totalKm > 0 ? (total / totalKm).toFixed(2) : "—";
    const highCount = items.filter((x) => x.risk_level === "HIGH").length;
    const d40Count = items.filter((x) => x.damage_type === "D40").length;
    const d40Pct = total > 0 ? Math.round((d40Count / total) * 100) : 0;
    const unknownCount = items.filter((x) => x.risk_level === "UNKNOWN").length;

    document.getElementById("kpi-total").textContent = total;
    document.getElementById("kpi-density").textContent = density;
    document.getElementById("kpi-high-d40").textContent = `${highCount} / ${d40Pct}%`;
    document.getElementById("kpi-unknown").textContent = unknownCount;
  }

  function renderDistressTable(items) {
    const body = document.getElementById("distress-table-body");
    document.getElementById("table-count-badge").textContent = `${items.length} bản ghi`;

    if (!items.length) {
      body.innerHTML = '<div class="p-6 text-center text-sm text-slate-400">Không tìm thấy hồ sơ hư hỏng phù hợp bộ lọc.</div>';
      return;
    }

    body.innerHTML = items
      .map((item) => {
        const risk = item.risk_level || "UNKNOWN";
        const badgeCls = RISK_BADGE_CLASSES[risk] || RISK_BADGE_CLASSES.UNKNOWN;
        return `
        <button
          type="button"
          data-distress-id="${item.distress_id}"
          class="distress-row w-full text-left px-4 py-3 hover:bg-blue-50/60 transition flex items-start justify-between gap-3"
        >
          <div class="space-y-0.5 min-w-0">
            <div class="flex items-center gap-2">
              <span class="font-bold text-sm text-slate-900">${DAMAGE_LABELS[item.damage_type] || item.damage_type}</span>
              <span class="px-2 py-0.5 rounded-full text-[11px] font-bold ${badgeCls}">${risk}</span>
            </div>
            <p class="text-xs text-slate-500 truncate">
              ${item.route_code || "Ngoài tuyến"} &bull; Km ${item.chainage_km ?? "—"} &bull; Trạng thái: ${item.status}
            </p>
            <p class="text-xs text-slate-600">
              Dài: <strong>${item.length_m ?? "—"} m</strong> &bull;
              Rộng: <strong>${item.width_mm ?? "—"} mm</strong> &bull;
              DT: <strong>${item.area_m2 ?? "—"} m²</strong>
            </p>
          </div>
          <span class="text-xs font-semibold text-blue-600 shrink-0 mt-1">Chi tiết &rarr;</span>
        </button>`;
      })
      .join("");

    body.querySelectorAll(".distress-row").forEach((btn) => {
      btn.addEventListener("click", () => openEvidenceModal(btn.dataset.distressId));
    });
  }

  function exportCsv() {
    if (!state.currentDistresses.length) {
      showToast("Không có dữ liệu để xuất CSV.", "warning");
      return;
    }
    const headers = [
      "distress_id",
      "route_code",
      "chainage_km",
      "damage_type",
      "risk_level",
      "recommended_action",
      "status",
      "length_m",
      "width_mm",
      "area_m2",
      "latitude",
      "longitude",
      "managing_unit",
    ];
    const rows = state.currentDistresses.map((it) =>
      headers
        .map((h) => {
          const val = it[h] ?? "";
          return `"${String(val).replace(/"/g, '""')}"`;
        })
        .join(",")
    );
    const csvContent = "\uFEFF" + [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pavement_distresses_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportGeoJson() {
    if (!state.currentGeoJson) {
      showToast("Không có dữ liệu GeoJSON.", "warning");
      return;
    }
    const blob = new Blob([JSON.stringify(state.currentGeoJson, null, 2)], {
      type: "application/geo+json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pavement_distresses_${new Date().toISOString().slice(0, 10)}.geojson`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // Screen 4: Evidence Modal & Human-in-the-loop Verification
  // =========================================================================
  function setEvidenceImage(imgId, emptyId, url) {
    const img = document.getElementById(imgId);
    const empty = document.getElementById(emptyId);
    const resolved = resolveUrl(url);
    if (resolved) {
      img.src = resolved;
      img.classList.remove("hidden");
      empty.classList.add("hidden");
    } else {
      img.src = "";
      img.classList.add("hidden");
      empty.classList.remove("hidden");
    }
  }

  function updateMaskOverlay() {
    const checked = document.getElementById("ev-overlay-toggle").checked;
    const baseImg = document.getElementById("ev-img-mask-base");
    if (checked && baseImg.getAttribute("src")) {
      baseImg.classList.remove("hidden");
    } else {
      baseImg.classList.add("hidden");
    }
  }

  async function openEvidenceModal(distressId) {
    state.selectedDistressId = distressId;
    try {
      const detail = await apiRequest(`/api/v1/distresses/${distressId}`);

      document.getElementById("ev-id").textContent = detail.distress_id;
      document.getElementById("ev-route").textContent = detail.route_code || "Ngoài tuyến quản lý";
      document.getElementById("ev-chainage").textContent =
        detail.chainage_km !== null && detail.chainage_km !== undefined
          ? `Km ${detail.chainage_km}`
          : "—";

      // Block 1: 3 images
      setEvidenceImage("ev-img-roi", "ev-img-roi-empty", detail.roi_image_url);
      setEvidenceImage("ev-img-ipm", "ev-img-ipm-empty", detail.ipm_image_url);
      setEvidenceImage("ev-img-mask", "ev-img-mask-empty", detail.mask_image_url);

      const baseMask = document.getElementById("ev-img-mask-base");
      const ipmResolved = resolveUrl(detail.ipm_image_url);
      if (ipmResolved) {
        baseMask.src = ipmResolved;
      } else {
        baseMask.removeAttribute("src");
      }
      updateMaskOverlay();

      const firstDet = (detail.frame_detections || [])[0];
      const bboxLabelText = firstDet
        ? `${firstDet.stage1_label} (${Math.round(firstDet.stage1_confidence * 100)}%)`
        : detail.damage_type;
      document.getElementById("ev-bbox-tag").textContent = bboxLabelText;
      const bboxOverlay = document.getElementById("ev-bbox-overlay");
      const bboxOverlayLabel = document.getElementById("ev-bbox-overlay-label");
      if (detail.roi_image_url) {
        bboxOverlayLabel.textContent = bboxLabelText;
        bboxOverlay.classList.remove("hidden");
      } else {
        bboxOverlay.classList.add("hidden");
      }

      // Block 2: Quantitative metrics
      document.getElementById("ev-damage-type").textContent =
        DAMAGE_LABELS[detail.damage_type] || detail.damage_type;
      document.getElementById("ev-status").textContent = detail.status;
      document.getElementById("ev-length").textContent = detail.length_m ?? "—";
      document.getElementById("ev-width").textContent = detail.width_mm ?? "—";
      document.getElementById("ev-area").textContent = detail.area_m2 ?? "—";
      document.getElementById("ev-pixels").textContent = detail.mask_pixel_count ?? "—";
      document.getElementById("ev-coords").textContent = `${detail.latitude.toFixed(6)}, ${detail.longitude.toFixed(6)}`;
      document.getElementById("ev-unit").textContent = detail.managing_unit || "Chưa gán đơn vị quản lý";
      document.getElementById("ev-det-count").textContent = detail.detections_count;

      // Block 3: Risk & Confidences
      const risk = detail.risk_level || "UNKNOWN";
      const riskBadge = document.getElementById("ev-risk-badge");
      riskBadge.textContent = risk;
      riskBadge.className = `px-3 py-1 rounded-full text-xs font-bold ${
        RISK_BADGE_CLASSES[risk] || RISK_BADGE_CLASSES.UNKNOWN
      }`;
      document.getElementById("ev-action-badge").textContent =
        detail.recommended_action || "MANUAL_REVIEW";
      document.getElementById("ev-rule").textContent = detail.triggered_rule || "—";

      const confs = detail.confidences || {};
      const setBar = (txtId, barId, val) => {
        const pct = val !== null && val !== undefined ? Math.round(val * 100) : 0;
        document.getElementById(txtId).textContent =
          val !== null && val !== undefined ? `${(val * 100).toFixed(1)}%` : "—";
        document.getElementById(barId).style.width = `${pct}%`;
      };
      setBar("ev-conf-det", "ev-bar-det", confs.detection_confidence);
      setBar("ev-conf-seg", "ev-bar-seg", confs.segmentation_confidence);
      setBar("ev-conf-spat", "ev-bar-spat", confs.spatial_confidence);
      document.getElementById("ev-conf-dec").textContent =
        confs.decision_confidence !== null && confs.decision_confidence !== undefined
          ? `${(confs.decision_confidence * 100).toFixed(1)}%`
          : "—";

      document.getElementById("evidence-modal").classList.remove("hidden");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleVerifyAction(action) {
    if (!state.selectedDistressId) return;
    const officer = document.getElementById("verify-officer").value.trim() || "PATROL_OFFICER";
    const notes = document.getElementById("verify-notes").value.trim() || null;

    try {
      const res = await apiRequest(`/api/v1/distresses/${state.selectedDistressId}/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, verified_by: officer, notes }),
      });
      showToast(`Đã cập nhật xác minh: ${res.risk_level} (${res.status})`, "success");
      await openEvidenceModal(state.selectedDistressId);
      await loadMapAndDistresses();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // =========================================================================
  // Bootstrap
  // =========================================================================
  document.addEventListener("DOMContentLoaded", () => {
    checkBackendHealth();

    document.querySelectorAll("[data-screen-btn]").forEach((btn) => {
      btn.addEventListener("click", () => switchScreen(btn.dataset.screenBtn));
    });

    setupDropzone("video-dropzone", "video-input", "video-file-label", (f) => {
      state.videoFile = f;
    });
    setupDropzone("gps-dropzone", "gps-input", "gps-file-label", (f) => {
      state.gpsFile = f;
    });

    document.getElementById("analyze-form").addEventListener("submit", handleAnalyzeSubmit);
    document.getElementById("btn-goto-map").addEventListener("click", () => switchScreen("screen-3"));
    document.getElementById("btn-apply-filter").addEventListener("click", loadMapAndDistresses);
    document.getElementById("btn-export-csv").addEventListener("click", exportCsv);
    document.getElementById("btn-export-geojson").addEventListener("click", exportGeoJson);

    document.getElementById("ev-overlay-toggle").addEventListener("change", updateMaskOverlay);
    document.getElementById("btn-close-modal").addEventListener("click", () => {
      document.getElementById("evidence-modal").classList.add("hidden");
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        document.getElementById("evidence-modal").classList.add("hidden");
      }
    });

    document.querySelectorAll(".verify-btn").forEach((btn) => {
      btn.addEventListener("click", () => handleVerifyAction(btn.dataset.verifyAction));
    });
  });
})();
