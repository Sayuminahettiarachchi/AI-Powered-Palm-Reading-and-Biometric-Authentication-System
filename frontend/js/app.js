/* ==========================================================================
   Palm Reader AI: Mystic & Academic Edition — Frontend Controller (app.js)
   ========================================================================== */

let state = {
  language: "bilingual", // 'bilingual' | 'en' | 'si'
  leftBlob: null,
  rightBlob: null,
  leftFilename: "left_palm.jpg",
  rightFilename: "right_palm.jpg",
  sessionId: null,
  analysisResult: null,
  activeAnalysisHand: "left",
  activeAnnotationStyle: "mystic", // 'mystic' | 'academic'
  activeDipHand: "left",
  cameraStream: null,
  cameraTargetSide: "left", // 'left' | 'right' | 'bio_probe'
  capturedFrameBlob: null,
  flashEnabled: false,
  chatHistory: [],
  bioProbeBlob: null,
  bioProbeFilename: "",
  bioProbeSource: null, // 'camera' | 'file_upload'
  bioAuthChallenge: null,
  bioEnrollBlobs: [null, null, null],
  activeEnrollSlot: 0,
  authenticatedUser: null,
  authToken: null,
};

function getAuthHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.authToken) {
    headers["X-Auth-Token"] = state.authToken;
  }
  return headers;
}

function handleUnauthorizedResponse() {
  logoutBiometricSession();
  const fbBox = document.getElementById("authLoginFeedbackBox");
  if (fbBox) {
    fbBox.style.display = "block";
    fbBox.className = "bio-outcome-banner failed";
    fbBox.innerHTML = `
      <strong style="font-size:0.82rem;color:#fda4af;">🔒 Palm Biometric Login Required</strong>
      <p style="font-size:0.72rem;color:#fecdd3;margin-top:4px;">
        Your session is not authenticated. Please scan or upload your Left Palm to unlock the app.
      </p>
    `;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  updateClock();
  setInterval(updateClock, 30000);
  // Invalidate any stale server-side cookie when loading the login gate
  try {
    await fetch("/api/biometric/logout", { method: "POST", credentials: "same-origin" });
  } catch (e) {}
  await fetchConfigStatus();
  await initBiometricSuite();
});

function updateClock() {
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  const el = document.getElementById("clockDisplay");
  if (el) el.textContent = `${hh}:${mm}`;
}

function setLayoutMode(mode) {
  const shell = document.getElementById("appShell");
  const btnPhone = document.getElementById("btnPhoneMode");
  const btnWide = document.getElementById("btnWideMode");
  if (mode === "wide") {
    shell.classList.add("wide-mode");
    btnWide.classList.add("active");
    btnPhone.classList.remove("active");
  } else {
    shell.classList.remove("wide-mode");
    btnPhone.classList.add("active");
    btnWide.classList.remove("active");
  }
}

function cycleLanguage() {
  const order = ["bilingual", "en", "si"];
  const idx = (order.indexOf(state.language) + 1) % order.length;
  state.language = order[idx];
  const labels = {
    bilingual: "🌐 EN + සිංහල",
    en: "🌐 English Only",
    si: "🌐 සිංහල පමණක්",
  };
  document.getElementById("btnLangToggle").textContent = labels[state.language];
  if (state.analysisResult) {
    renderAnalysisTab();
    renderDipTab();
    renderReportTab();
  }
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-screen").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-tab-btn").forEach((el) => el.classList.remove("active"));
  const targetScreen = document.getElementById(`tab-${tabName}`);
  const targetNav = document.getElementById(`nav-${tabName}`);
  if (targetScreen) targetScreen.classList.add("active");
  if (targetNav) targetNav.classList.add("active");
}

/* ==========================================================================
   Configuration & API Key Modal (DeepSeek / Gemini / OpenAI)
   ========================================================================== */
function toggleApiModalProviderFields() {
  const p = document.getElementById("selectLlmProvider")?.value || "deepseek";
  const grpDsk = document.getElementById("grpDeepseekFields");
  const grpGem = document.getElementById("grpGeminiFields");
  const grpOai = document.getElementById("grpOpenaiFields");
  if (grpDsk) grpDsk.style.display = p === "deepseek" ? "block" : "none";
  if (grpGem) grpGem.style.display = p === "gemini" ? "block" : "none";
  if (grpOai) grpOai.style.display = p === "openai" ? "block" : "none";
}

async function fetchConfigStatus() {
  try {
    const res = await fetch("/api/config");
    const data = await res.json();
    const cfg = data.config || {};
    const badge = document.getElementById("apiKeyStatusBadge");
    if (cfg.provider === "deepseek" && cfg.deepseek_configured) {
      if (badge) badge.textContent = `DeepSeek (${cfg.deepseek_key_masked})`;
    } else if (cfg.provider === "openai" && cfg.openai_configured) {
      if (badge) badge.textContent = `OpenAI (${cfg.openai_key_masked})`;
    } else if (cfg.gemini_configured) {
      if (badge) badge.textContent = `Gemini (${cfg.gemini_key_masked})`;
    } else {
      if (badge) badge.textContent = "Configure AI API Key";
    }
    const selProv = document.getElementById("selectLlmProvider");
    if (selProv && cfg.provider) selProv.value = cfg.provider;
    if (document.getElementById("selectGeminiModel") && cfg.gemini_model) {
      document.getElementById("selectGeminiModel").value = cfg.gemini_model;
    }
    if (document.getElementById("selectDeepseekModel") && cfg.deepseek_model) {
      document.getElementById("selectDeepseekModel").value = cfg.deepseek_model;
    }
    toggleApiModalProviderFields();
  } catch (err) {
    console.error("Config fetch error:", err);
  }
}

function openApiModal() {
  toggleApiModalProviderFields();
  document.getElementById("apiModalBackdrop").classList.add("active");
}

function closeApiModal() {
  document.getElementById("apiModalBackdrop").classList.remove("active");
}

async function saveApiConfiguration() {
  const provider = document.getElementById("selectLlmProvider").value;
  const geminiKey = document.getElementById("inputGeminiKey")?.value.trim() || "";
  const geminiModel = document.getElementById("selectGeminiModel")?.value || "gemini-3.8-flash";
  const openaiKey = document.getElementById("inputOpenaiKey")?.value.trim() || "";
  const deepseekKey = document.getElementById("inputDeepseekKey")?.value.trim() || "";
  const deepseekModel = document.getElementById("selectDeepseekModel")?.value || "deepseek-chat";

  try {
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider,
        gemini_api_key: geminiKey || null,
        gemini_model: geminiModel,
        openai_api_key: openaiKey || null,
        deepseek_api_key: deepseekKey || null,
        deepseek_model: deepseekModel,
      }),
    });
    const data = await res.json();
    await fetchConfigStatus();
    closeApiModal();
    if (state.sessionId) {
      await regenerateReportWithCurrentKey();
    }
  } catch (err) {
    alert("Failed to update API configuration: " + err.message);
  }
}

/* ==========================================================================
   Task 01: Dual-Palm File Upload, Sample Loader & Quality Validation
   ========================================================================== */
function triggerFileSelect(side) {
  const inputId = side === "left" ? "fileInputLeft" : "fileInputRight";
  document.getElementById(inputId).click();
}

async function handleFileInputChange(side, inputEl) {
  if (!inputEl.files || !inputEl.files[0]) return;
  const file = inputEl.files[0];
  await setPalmImageAndValidate(side, file, file.name);
}

async function loadSamplePair(pairId, autoRun = false) {
  const map = {
    pair1: {
      left: "/assets/sample_palms/pair1_left.jpg",
      right: "/assets/sample_palms/pair1_right.jpg",
    },
    pair2: {
      left: "/assets/sample_palms/pair2_left.jpg",
      right: "/assets/sample_palms/pair2_right.jpg",
    },
    pair3: {
      left: "/assets/sample_palms/pair3_left.jpg",
      right: "/assets/sample_palms/pair3_right.jpg",
    },
    low_quality: {
      left: "/assets/sample_palms/low_quality_blurry.jpg",
      right: "/assets/sample_palms/pair1_right.jpg",
    },
  };
  const pair = map[pairId] || map.pair1;

  try {
    const [resL, resR] = await Promise.all([fetch(pair.left), fetch(pair.right)]);
    const [blobL, blobR] = await Promise.all([resL.blob(), resR.blob()]);
    await Promise.all([
      setPalmImageAndValidate("left", blobL, `${pairId}_left.jpg`),
      setPalmImageAndValidate("right", blobR, `${pairId}_right.jpg`),
    ]);
    if (autoRun && pairId !== "low_quality") {
      await runFullDualPalmAnalysis();
    }
  } catch (err) {
    console.error("Failed to load sample pair:", err);
  }
}

async function setPalmImageAndValidate(side, blob, filename) {
  const isLeft = side === "left";
  if (isLeft) {
    state.leftBlob = blob;
    state.leftFilename = filename;
  } else {
    state.rightBlob = blob;
    state.rightFilename = filename;
  }

  // Show local image preview immediately
  const imgEl = document.getElementById(isLeft ? "imgPreviewLeft" : "imgPreviewRight");
  const placeholderEl = document.getElementById(isLeft ? "placeholderLeft" : "placeholderRight");
  const cardEl = document.getElementById(isLeft ? "cardLeftPalm" : "cardRightPalm");
  const badgeEl = document.getElementById(isLeft ? "badgeLeftStatus" : "badgeRightStatus");
  const feedbackEl = document.getElementById(isLeft ? "feedbackLeft" : "feedbackRight");

  const objUrl = URL.createObjectURL(blob);
  imgEl.src = objUrl;
  imgEl.style.display = "block";
  placeholderEl.style.display = "none";

  badgeEl.textContent = "Checking...";
  badgeEl.className = "status-dot-badge";

  // Call backend Task 01 Validator
  const formData = new FormData();
  formData.append("hand_side", side);
  formData.append("file", blob, filename);

  try {
    const res = await fetch("/api/validate-single", {
      method: "POST",
      headers: getAuthHeaders(),
      credentials: "same-origin",
      body: formData,
    });
    if (res.status === 401) {
      handleUnauthorizedResponse();
      return;
    }
    const data = await res.json();
    const val = data.validation || {};
    const m = val.metrics || {};

    if (data.valid) {
      cardEl.classList.remove("validated-error");
      cardEl.classList.add("validated-ok");
      badgeEl.textContent = `✓ Score ${m.quality_score || 92}%`;
      badgeEl.className = "status-dot-badge ok";
      feedbackEl.className = "validation-feedback-box ok";
      feedbackEl.innerHTML = `
        <strong>✓ Validated (${m.resolution || ""})</strong><br/>
        Sharpness: ${m.effective_sharpness || "-"} (${m.blur_status || "Sharp"}) • Light: ${m.lighting_status || "Optimal"}
      `;
      if (data.preview && data.preview.annotated_mystic_b64) {
        imgEl.src = data.preview.annotated_mystic_b64;
      }
    } else {
      cardEl.classList.remove("validated-ok");
      cardEl.classList.add("validated-error");
      badgeEl.textContent = "✕ Rejected";
      badgeEl.className = "status-dot-badge err";
      feedbackEl.className = "validation-feedback-box err";
      const msg = state.language === "si" ? val.message_si : val.message_en;
      const act = state.language === "si" ? val.action_si : val.action_en;
      feedbackEl.innerHTML = `
        <strong>⚠️ Quality Check Failed:</strong><br/>
        ${msg || "Unsuitable image quality."}<br/>
        <em style="color:#fde68a;">Action: ${act || "Please upload a clearer photo."}</em>
      `;
    }
  } catch (err) {
    badgeEl.textContent = "Error";
    badgeEl.className = "status-dot-badge err";
  }
}

/* ==========================================================================
   Live Camera Viewfinder (Robust WebRTC + Front/Rear Fallback + Mirroring)
   ========================================================================== */
async function openCameraModal(side) {
  state.cameraTargetSide = side;
  state.capturedFrameBlob = null;

  const modal = document.getElementById("cameraModal");
  const video = document.getElementById("cameraVideo");
  const capturedImg = document.getElementById("cameraCapturedImg");
  const shutterBar = document.getElementById("cameraShutterBar");
  const confirmBar = document.getElementById("cameraConfirmBar");
  const spinner = document.getElementById("cameraConnectingSpinner");
  const instructEl = document.getElementById("cameraInstructionText");
  const handSvg = document.getElementById("cameraHandOutlineSvg");

  updateCameraHandUI();

  capturedImg.style.display = "none";
  video.style.display = "block";
  shutterBar.style.display = "flex";
  confirmBar.style.display = "none";
  if (handSvg) handSvg.style.opacity = "0";

  if (spinner) {
    spinner.style.display = "flex";
    spinner.innerHTML = `
      <div class="pulse-cam-ring"></div>
      <div style="font-weight:600;margin-top:10px;font-size:0.95rem;">📷 Connecting camera...</div>
      <div style="font-size:0.75rem;color:#cbd5e1;margin-top:5px;max-width:280px;line-height:1.4;">
        Please click <strong>"Allow"</strong> if your browser prompts for camera permission
      </div>
    `;
  }
  if (instructEl) {
    instructEl.textContent = "Connecting camera... (Please click Allow in browser)";
  }
  modal.classList.add("active");

  // Stop any prior stream cleanly
  if (state.cameraStream) {
    try {
      state.cameraStream.getTracks().forEach((t) => t.stop());
    } catch (e) {}
    state.cameraStream = null;
  }

  // Multi-tier resilient constraints (works on laptop webcams & mobile cameras)
  const constraintTiers = [
    { video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
    { video: { facingMode: { ideal: "user" } }, audio: false },
    { video: { facingMode: { ideal: "environment" } }, audio: false },
    { video: true, audio: false }
  ];

  let stream = null;
  let lastError = null;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    lastError = {
      name: "UnsupportedContext",
      message: "Browser camera API (getUserMedia) requires localhost or HTTPS in a standard browser.",
    };
  } else {
    for (const c of constraintTiers) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(c);
        if (stream) break;
      } catch (err) {
        lastError = err;
        console.warn("Trial camera constraint failed:", c, err);
        if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
          break;
        }
      }
    }
  }

  if (stream) {
    state.cameraStream = stream;
    video.srcObject = stream;
    video.autoplay = true;
    video.playsInline = true;
    video.muted = true;

    // Apply mirror state if previously set
    if (state.cameraMirrored) {
      video.classList.add("mirrored");
    } else {
      video.classList.remove("mirrored");
    }

    const onStreamReady = async () => {
      try {
        await video.play();
      } catch (e) {
        console.warn("video.play() err:", e);
      }
      if (spinner) spinner.style.display = "none";
      if (handSvg) handSvg.style.opacity = "1";
      updateCameraHandUI();
    };

    video.onloadeddata = onStreamReady;
    video.onloadedmetadata = onStreamReady;

    // Direct invocation
    try {
      await video.play();
      if (spinner) spinner.style.display = "none";
      if (handSvg) handSvg.style.opacity = "1";
      updateCameraHandUI();
    } catch (e) {
      // Handled by onloadeddata
    }
  } else {
    const errName = (lastError && lastError.name) || "UnknownError";
    let errTitle = "Camera Permission Required";
    let errDesc =
      "Please grant camera permission in Chrome/Edge (not an embedded preview) or choose a photo from your device.";
    let errPill = "Camera access unavailable — tap Gallery or check browser permission";

    if (errName === "NotFoundError" || errName === "DevicesNotFoundError") {
      errTitle = "No Active Camera Detected";
      errDesc =
        "No webcam was detected by the browser. Make sure your laptop camera switch / Fn camera key is ON (or plug in a webcam), then tap Retry — or choose a palm photo from your device.";
      errPill = "No camera detected — turn on webcam or tap Gallery";
    } else if (errName === "NotReadableError" || errName === "TrackStartError") {
      errTitle = "Camera Is Busy";
      errDesc =
        "Your webcam is currently being used by another app (Zoom, Teams, Camera app, etc.). Close that app and tap Retry.";
      errPill = "Camera in use by another app — close it & Retry";
    } else if (errName === "NotAllowedError" || errName === "PermissionDeniedError") {
      errTitle = "Camera Permission Blocked";
      errDesc =
        "Camera access was blocked. Click the lock/info icon next to localhost:8000 to Allow Camera, or open http://localhost:8000 in Google Chrome / Microsoft Edge.";
      errPill = "Permission blocked — allow in Chrome/Edge or tap Gallery";
    } else if (errName === "UnsupportedContext" || errName === "SecurityError") {
      errTitle = "Browser Camera Unavailable";
      errDesc =
        "Live camera requires http://localhost:8000 or HTTPS in a standard browser (Chrome / Edge).";
      errPill = "Open http://localhost:8000 in Chrome/Edge or tap Gallery";
    }

    if (spinner) {
      spinner.innerHTML = `
        <div style="font-size:2rem;margin-bottom:8px;">⚠️</div>
        <div style="font-weight:700;color:#fda4af;font-size:0.98rem;">${errTitle}</div>
        <div style="font-size:0.76rem;color:#cbd5e1;max-width:300px;margin:8px auto 16px;line-height:1.45;">
          ${errDesc}
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center;">
          <button class="chip-btn" onclick="openCameraModal('${side}')" style="border-color:#a78bfa;color:#ddd6fe;padding:8px 14px;">
            🔄 Retry Camera
          </button>
          <button class="chip-btn" onclick="triggerGalleryFromCamera()" style="border-color:#38bdf8;color:#38bdf8;padding:8px 14px;">
            🖼️ Choose Photo from Device
          </button>
        </div>
      `;
    }
    if (instructEl) {
      instructEl.textContent = errPill;
    }
  }
}

function updateCameraHandUI() {
  const side = state.cameraTargetSide || "left";
  const titleEl = document.getElementById("cameraHeaderTitle");
  const instructEl = document.getElementById("cameraInstructionText");
  const svg = document.getElementById("cameraHandOutlineSvg");

  if (side === "bio_probe") {
    if (titleEl) titleEl.textContent = "Biometric Left-Palm Login Scan";
    if (instructEl) instructEl.textContent = "Align your LEFT palm inside the guide & tap ✋ to scan";
    if (svg) svg.classList.remove("right-hand");
  } else if (side.startsWith("enroll_slot_")) {
    const num = parseInt(side.replace("enroll_slot_", ""), 10) + 1;
    if (titleEl) titleEl.textContent = `Register Left Palm (Photo #${num} of 3)`;
    if (instructEl) instructEl.textContent = `Align your LEFT palm for Sample #${num} & tap ✋ to capture`;
    if (svg) svg.classList.remove("right-hand");
  } else if (side === "right") {
    if (titleEl) titleEl.textContent = "Hand Analysis (Right Palm)";
    if (instructEl) instructEl.textContent = "Align your RIGHT palm inside the hand guide";
    if (svg) svg.classList.add("right-hand");
  } else {
    if (titleEl) titleEl.textContent = "Hand Analysis (Left Palm)";
    if (instructEl) instructEl.textContent = "Align your LEFT palm inside the hand guide";
    if (svg) svg.classList.remove("right-hand");
  }
}

function toggleCameraMirror() {
  state.cameraMirrored = !state.cameraMirrored;
  const video = document.getElementById("cameraVideo");
  const btn = document.getElementById("btnMirrorCam");
  if (video) {
    if (state.cameraMirrored) {
      video.classList.add("mirrored");
      if (btn) btn.style.background = "rgba(139, 92, 246, 0.35)";
    } else {
      video.classList.remove("mirrored");
      if (btn) btn.style.background = "";
    }
  }
}

function toggleCameraHandSide() {
  if (state.cameraTargetSide === "left") {
    state.cameraTargetSide = "right";
  } else if (state.cameraTargetSide === "right") {
    state.cameraTargetSide = "left";
  }
  updateCameraHandUI();
}

async function toggleCameraFlash() {
  if (!state.cameraStream) return;
  const track = state.cameraStream.getVideoTracks()[0];
  if (!track) return;
  try {
    state.flashEnabled = !state.flashEnabled;
    await track.applyConstraints({ advanced: [{ torch: state.flashEnabled }] });
    document.getElementById("flashBtnIcon").style.background = state.flashEnabled
      ? "rgba(245, 158, 11, 0.85)"
      : "rgba(51, 65, 85, 0.72)";
  } catch (e) {
    alert("Torch/Flash control is only supported on mobile rear cameras.");
  }
}

function triggerGalleryFromCamera() {
  const side = state.cameraTargetSide;
  closeCameraModal();
  if (side === "bio_probe") {
    document.getElementById("bioProbeFileInput").click();
  } else if (side && side.startsWith("enroll_slot_")) {
    const slotIdx = parseInt(side.replace("enroll_slot_", ""), 10);
    triggerEnrollSlotFile(slotIdx);
  } else {
    triggerFileSelect(side);
  }
}

function captureCameraFrame() {
  const video = document.getElementById("cameraVideo");
  const canvas = document.getElementById("cameraCaptureCanvas");
  const capturedImg = document.getElementById("cameraCapturedImg");

  if (!video.videoWidth) {
    alert("No live video stream active. Please wait for camera or use the Gallery button.");
    return;
  }

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");

  // Mirror horizontally if user has mirror mode on
  if (state.cameraMirrored) {
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      state.capturedFrameBlob = blob;
      capturedImg.src = URL.createObjectURL(blob);
      capturedImg.style.display = "block";
      video.style.display = "none";
      document.getElementById("cameraShutterBar").style.display = "none";
      document.getElementById("cameraConfirmBar").style.display = "flex";
      document.getElementById("cameraInstructionText").textContent =
        "Tap ✓ to confirm or ✕ to retake";
    },
    "image/jpeg",
    0.92
  );
}

function retakeCameraFrame() {
  state.capturedFrameBlob = null;
  document.getElementById("cameraCapturedImg").style.display = "none";
  document.getElementById("cameraVideo").style.display = "block";
  document.getElementById("cameraConfirmBar").style.display = "none";
  document.getElementById("cameraShutterBar").style.display = "flex";
  updateCameraHandUI();
}

async function acceptCameraFrame() {
  if (!state.capturedFrameBlob) return;
  const side = state.cameraTargetSide;
  const blob = state.capturedFrameBlob;
  closeCameraModal();

  if (side === "bio_probe") {
    await setBiometricProbeUI(blob, "camera_probe_left.jpg", "camera");
    return;
  }
  if (side && side.startsWith("enroll_slot_")) {
    const slotIdx = parseInt(side.replace("enroll_slot_", ""), 10);
    setEnrollSlotBlob(slotIdx, blob);
    return;
  }
  await setPalmImageAndValidate(side, blob, `camera_${side}_palm.jpg`);
}

function closeCameraModal() {
  if (state.cameraStream) {
    try {
      state.cameraStream.getTracks().forEach((t) => t.stop());
    } catch (e) {}
    state.cameraStream = null;
  }
  const modal = document.getElementById("cameraModal");
  if (modal) modal.classList.remove("active");
}

/* ==========================================================================
   End-to-End Dual-Palm Pipeline Execution (Tasks 01, 02, 03, 04)
   ========================================================================== */
let _scanProgressTimers = [];

function clearScanProgressTimers() {
  _scanProgressTimers.forEach((t) => clearInterval(t));
  _scanProgressTimers = [];
}

async function runFullDualPalmAnalysis() {
  if (!state.leftBlob || !state.rightBlob) {
    alert("Please upload or capture BOTH your Left Palm and Right Palm images first.");
    return;
  }

  // Launch Animated Scanning Progress Modal
  const overlay = document.getElementById("scanningOverlay");
  const scanImg = document.getElementById("scanningPreviewImg");
  if (scanImg) scanImg.src = URL.createObjectURL(state.leftBlob);
  overlay.classList.add("active");

  clearScanProgressTimers();
  animateScanProgressBars([
    { barId: "barPalmShape", pctId: "pctPalmShape", target: 92 },
    { barId: "barFinger", pctId: "pctFinger", target: 88 },
    { barId: "barPalmPrint", pctId: "pctPalmPrint", target: 95 },
  ]);

  const formData = new FormData();
  formData.append("left_palm", state.leftBlob, state.leftFilename);
  formData.append("right_palm", state.rightBlob, state.rightFilename);
  formData.append("language", state.language);

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 45000);

  try {
    const res = await fetch("/api/analyze-dual", {
      method: "POST",
      headers: getAuthHeaders(),
      credentials: "same-origin",
      body: formData,
      signal: controller.signal,
    });
    if (res.status === 401) {
      handleUnauthorizedResponse();
      return;
    }
    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }
    const data = await res.json();

    if (!data.success) {
      const lMsg = data.left_validation?.valid ? "" : `Left Palm: ${data.left_validation?.message_en || ""}\n`;
      const rMsg = data.right_validation?.valid ? "" : `Right Palm: ${data.right_validation?.message_en || ""}`;
      alert(`Validation Blocked Unsuitable Input:\n\n${lMsg}${rMsg}\n\nPlease replace the flagged palm image and try again.`);
      return;
    }

    state.sessionId = data.session_id;
    state.analysisResult = data;
    state.analysisResult._aiLoading = Boolean(data.llm_configured);

    // Update previews on Scanner Tab with glowing neon lines
    if (data.left_features?.annotated_mystic_b64) {
      document.getElementById("imgPreviewLeft").src = data.left_features.annotated_mystic_b64;
    }
    if (data.right_features?.annotated_mystic_b64) {
      document.getElementById("imgPreviewRight").src = data.right_features.annotated_mystic_b64;
    }

    renderAnalysisTab();
    renderDipTab();
    renderReportTab();

    // Switch immediately to Tab 2 (Hand Analysis Neon Lines) — Mystic Dashboard is already ready on Tab 4!
    switchTab("analysis");

    // Non-blocking background Deep AI Narrative enhancement if an API key is configured
    if (data.llm_configured) {
      fetchDeepAiReportInBackground(data.session_id);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      alert("Scan timed out after 45 seconds. Please check that both palm photos are clear JPG/PNG files and try again.");
    } else {
      alert("Analysis error: " + err.message);
    }
  } finally {
    clearTimeout(timeoutId);
    clearScanProgressTimers();
    overlay.classList.remove("active");
  }
}

async function fetchDeepAiReportInBackground(sessionId) {
  if (!sessionId || state.sessionId !== sessionId) return;
  if (state.analysisResult) {
    state.analysisResult._aiLoading = true;
    renderReportTab();
  }
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 35000);
  try {
    const res = await fetch("/api/generate-report", {
      method: "POST",
      headers: getAuthHeaders({ "Content-Type": "application/json" }),
      credentials: "same-origin",
      body: JSON.stringify({ session_id: sessionId, language: state.language }),
      signal: controller.signal,
    });
    if (state.sessionId !== sessionId || !state.analysisResult) return;
    if (res.status === 401) return;
    const data = await res.json();
    state.analysisResult._aiLoading = false;
    if (data.success && data.report) {
      state.analysisResult.report = data.report;
      state.analysisResult.llm_error = null;
    } else {
      state.analysisResult.llm_error = data.error || "External AI narrative unavailable.";
    }
    renderReportTab();
  } catch (err) {
    if (state.sessionId === sessionId && state.analysisResult) {
      state.analysisResult._aiLoading = false;
      state.analysisResult.llm_error =
        err.name === "AbortError"
          ? "External AI provider timed out. Your YOLOv11 Mystic Dashboard above is ready!"
          : `External AI error: ${err.message}`;
      renderReportTab();
    }
  } finally {
    clearTimeout(timeoutId);
  }
}

function animateScanProgressBars(items) {
  items.forEach((item) => {
    const bar = document.getElementById(item.barId);
    const pct = document.getElementById(item.pctId);
    if (!bar || !pct) return;
    let current = 0;
    bar.style.width = "0%";
    pct.textContent = "0%";
    const timer = setInterval(() => {
      current += Math.floor(Math.random() * 14) + 6;
      if (current >= item.target) {
        current = item.target;
        clearInterval(timer);
      }
      bar.style.width = `${current}%`;
      pct.textContent = `${current}%`;
    }, 180);
    _scanProgressTimers.push(timer);
  });
}

/* ==========================================================================
   Tab 2 Renderer: YOLOv11-Pose Neon Line Visualization & Feature Cards (Task 03)
   ========================================================================== */
function switchAnalysisHand(side) {
  state.activeAnalysisHand = side;
  document.getElementById("btnViewLeftHand").classList.toggle("active", side === "left");
  document.getElementById("btnViewRightHand").classList.toggle("active", side === "right");
  renderAnalysisTab();
}

function switchAnnotationStyle(style) {
  state.activeAnnotationStyle = style;
  document.getElementById("btnModeMystic").classList.toggle("active", style === "mystic");
  document.getElementById("btnModeAcademic").classList.toggle("active", style === "academic");
  renderAnalysisTab();
}

function renderAnalysisTab() {
  if (!state.analysisResult) return;
  const feat =
    state.activeAnalysisHand === "left"
      ? state.analysisResult.left_features
      : state.analysisResult.right_features;
  if (!feat) return;

  const imgEl = document.getElementById("annotatedPalmImage");
  imgEl.src =
    state.activeAnnotationStyle === "academic"
      ? feat.annotated_academic_b64
      : feat.annotated_mystic_b64;

  const ps = feat.palm_shape || {};
  const unc = feat.uncertainty_summary || {};
  const shapeBox = document.getElementById("palmShapeSummaryText");
  shapeBox.innerHTML = `
    <strong>Hand Classification:</strong> ${ps.hand_type_en || ""} (${ps.hand_type_si || ""})<br/>
    <strong>Palm Aspect Ratio:</strong> ${ps.aspect_ratio} • <strong>Contour Solidity:</strong> ${ps.contour_solidity} • <strong>Crease Network Density:</strong> ${ps.crease_network_density_pct}%<br/>
    <strong>Traditional Archetype Traits:</strong> ${ps.traditional_traits_en}<br/>
    <span style="color:#fde68a;"><strong>Detection Certainty Status:</strong> ${unc.statement_en}</span>
  `;

  const container = document.getElementById("featureCardsContainer");
  container.innerHTML = "";

  ["heart", "head", "life", "fate"].forEach((key) => {
    const line = feat.lines[key];
    if (!line) return;
    const card = document.createElement("div");
    card.className = "line-detail-card";
    card.style.borderLeftColor = line.color_hex;

    const statusClass = line.detection_status || "detected";
    card.innerHTML = `
      <div class="line-detail-top">
        <strong style="font-size:0.9rem;color:${line.color_hex};">${line.name_en} • ${line.name_si}</strong>
        <span class="certainty-tag ${statusClass}">
          ${line.status_badge_en} (${line.confidence_pct}%)
        </span>
      </div>
      <div style="font-size:0.74rem;color:#cbd5e1;margin-bottom:6px;">
        <strong>Visual Observation:</strong> ${line.observation_summary_en}
      </div>
      <div class="metrics-mini-grid">
        <div class="metric-pill"><span>Length Span</span><strong>${line.normalized_length_pct}% (${line.length_descriptor_en})</strong></div>
        <div class="metric-pill"><span>Curvature / Arch</span><strong>${line.arch_index} (${line.curvature_descriptor_en})</strong></div>
        <div class="metric-pill"><span>Crease Depth</span><strong>${line.depth_descriptor_en}</strong></div>
      </div>
      <div style="font-size:0.72rem;color:#c4b5fd;margin-top:4px;">
        <strong>Traditional Palmistry Meaning:</strong> ${line.traditional_domain_en} (${line.traditional_domain_si})
      </div>
    `;
    container.appendChild(card);
  });
}

/* ==========================================================================
   Tab 3 Renderer: 6-Stage OpenCV Digital Image Processing Lab (Task 02)
   ========================================================================== */
function switchDipHand(side) {
  state.activeDipHand = side;
  document.getElementById("btnDipLeft").classList.toggle("active", side === "left");
  document.getElementById("btnDipRight").classList.toggle("active", side === "right");
  renderDipTab();
}

function renderDipTab() {
  if (!state.analysisResult) return;
  const dip =
    state.activeDipHand === "left"
      ? state.analysisResult.left_dip
      : state.analysisResult.right_dip;
  if (!dip) return;

  const m = dip.metrics || {};
  document.getElementById("dipMetricsGrid").innerHTML = `
    <div class="metric-pill"><span>CLAHE Contrast Gain</span><strong style="color:#28f582;">+${m.contrast_gain_pct}%</strong></div>
    <div class="metric-pill"><span>Shannon Entropy</span><strong>${m.original_entropy_bits} → ${m.enhanced_entropy_bits} bits</strong></div>
    <div class="metric-pill"><span>Canny Hysteresis</span><strong>${m.canny_thresholds}</strong></div>
    <div class="metric-pill"><span>Edge Density</span><strong>${m.edge_density_pct}%</strong></div>
    <div class="metric-pill"><span>Crease Density</span><strong>${m.crease_density_pct}%</strong></div>
    <div class="metric-pill"><span>Canvas Size</span><strong>${m.processed_dimensions}</strong></div>
  `;

  const grid = document.getElementById("dipStagesGrid");
  grid.innerHTML = "";
  (dip.stages || []).forEach((st) => {
    const card = document.createElement("div");
    card.className = "dip-stage-card";
    card.innerHTML = `
      <img class="dip-stage-img" src="${st.image_b64}" alt="${st.title_en}" />
      <div class="dip-stage-body">
        <div class="dip-step-badge">Stage ${st.step}</div>
        <div class="dip-stage-title">${st.title_en}</div>
        <code class="dip-stage-code">${st.technique}</code>
        <p class="dip-stage-desc">${state.language === "si" ? st.description_si : st.description_en}</p>
      </div>
    `;
    grid.appendChild(card);
  });
}

/* ==========================================================================
   Tab 4 Renderer: Specialized Palmistry RAG Comparative Report (Task 04)
   ========================================================================== */
async function regenerateReportWithCurrentKey() {
  if (!state.sessionId) {
    alert("Please analyze both palms first on the Scanner tab.");
    return;
  }
  const container = document.getElementById("reportContentContainer");
  container.innerHTML = `
    <div class="report-section-card">
      <h3>⏳ Generating Specialized Palmistry RAG Report...</h3>
      <p>Querying Curated Palmistry Knowledge Base ([KB-*]) and invoking the configured LLM...</p>
    </div>
  `;
  try {
    const res = await fetch("/api/generate-report", {
      method: "POST",
      headers: getAuthHeaders({ "Content-Type": "application/json" }),
      credentials: "same-origin",
      body: JSON.stringify({
        session_id: state.sessionId,
        language: state.language,
      }),
    });
    if (res.status === 401) {
      handleUnauthorizedResponse();
      return;
    }
    const data = await res.json();
    if (data.success && data.report) {
      state.analysisResult.report = data.report;
      state.analysisResult.llm_error = null;
      renderReportTab();
    } else {
      state.analysisResult.llm_error = data.error || "Failed to generate report.";
      renderReportTab();
      if ((data.error || "").includes("API_KEY_REQUIRED")) {
        openApiModal();
      }
    }
  } catch (err) {
    alert("Report error: " + err.message);
  }
}

function _pickLangText(enText, siText) {
  if (state.language === "si") return siText || enText || "";
  if (state.language === "en") return enText || siText || "";
  if (enText && siText && enText !== siText) {
    return `${enText}<div style="margin-top:5px;color:#e2e8f0;font-family:'Noto Sans Sinhala','Inter',sans-serif;">🇱🇰 ${siText}</div>`;
  }
  return enText || siText || "";
}

function renderReportTab() {
  if (!state.analysisResult) return;
  const container = document.getElementById("reportContentContainer");
  const mystic = state.analysisResult.mystic_reading;
  const report = state.analysisResult.report;
  const llmErr = state.analysisResult.llm_error;

  let htmlParts = [];

  if (mystic) {
    const arch = mystic.archetype || {};
    const scores = mystic.life_scores || [];
    const signs = mystic.special_signs || [];
    const evo = mystic.dual_palm_evolution || {};
    const career = mystic.career_guidance || {};
    const love = mystic.love_and_marriage || {};
    const timeline = mystic.life_timeline || [];
    const lucky = mystic.lucky_profile || {};
    const lineReadings = mystic.line_readings || [];
    const rules = mystic.triggered_rules || [];

    const strengthsList =
      state.language === "si"
        ? arch.strengths_si || arch.strengths_en || []
        : arch.strengths_en || [];

    // 1. Hero Personality Archetype Card
    htmlParts.push(`
      <div class="mystic-archetype-card">
        <div class="archetype-top-row">
          <div class="archetype-emblem">${arch.icon || "✨"}</div>
          <div>
            <div class="archetype-eyebrow">✨ Palm Reader AI • ${mystic.hand_element || ""} Hand Archetype</div>
            <div class="archetype-title">${state.language === "si" ? arch.title_si : arch.title_en}</div>
            <div class="archetype-tagline">${state.language === "si" ? arch.tagline_si : arch.tagline_en}</div>
          </div>
        </div>
        <div style="font-size:0.78rem;color:#e2e8f0;line-height:1.55;">
          ${_pickLangText(arch.summary_en, arch.summary_si)}
        </div>
        <div class="strength-chips-row">
          ${strengthsList.map((st) => `<span class="strength-chip">✦ ${st}</span>`).join("")}
        </div>
        <div class="watchout-tip">
          <strong>💡 Guiding Tip:</strong> ${_pickLangText(arch.watchout_en, arch.watchout_si)}
        </div>
      </div>
    `);

    // 2. 5-Category Animated Score Rings
    const radius = 26;
    const circumference = (2 * Math.PI * radius).toFixed(1);
    htmlParts.push(`
      <div class="report-section-card">
        <h3>✨ Life-Domain Resonance Scores (ජීවන ක්ෂේත්‍ර 5)</h3>
        <div class="score-rings-grid">
          ${scores
            .map((sc) => {
              const offset = (circumference * (1 - sc.score / 100)).toFixed(1);
              return `
                <div class="score-ring-card">
                  <div class="ring-svg-wrap">
                    <svg viewBox="0 0 64 64">
                      <circle cx="32" cy="32" r="${radius}" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="5.5" />
                      <circle cx="32" cy="32" r="${radius}" fill="none" stroke="${sc.color}" stroke-width="5.5"
                        stroke-linecap="round" stroke-dasharray="${circumference}" stroke-dashoffset="${offset}"
                        style="filter: drop-shadow(0 0 5px ${sc.color});" />
                    </svg>
                    <div class="ring-center-val">
                      <small>${sc.icon}</small>
                      <span>${sc.score}%</span>
                    </div>
                  </div>
                  <div class="score-ring-label">${state.language === "si" ? sc.label_si : sc.label_en}</div>
                  ${state.language === "bilingual" ? `<div class="score-ring-sub">${sc.label_si}</div>` : ""}
                </div>
              `;
            })
            .join("")}
        </div>
      </div>
    `);

    // 3. Special Palm Markings & Intersections
    if (signs.length > 0) {
      htmlParts.push(`
        <div class="report-section-card">
          <h3>🌟 Special Palm Markings Detected (විශේෂ හස්ත සලකුණු)</h3>
          <div class="special-signs-grid">
            ${signs
              .map(
                (sg) => `
              <div class="special-sign-card">
                <span class="special-sign-badge">${sg.badge}</span>
                <div class="special-sign-title">${state.language === "si" ? sg.title_si : sg.title_en}</div>
                <div class="special-sign-desc">${_pickLangText(sg.desc_en, sg.desc_si)}</div>
              </div>
            `
              )
              .join("")}
          </div>
        </div>
      `);
    }

    // 4. Love & Marriage Harmony Card
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(255,130,125,0.38);">
        <h3>💞 Love &amp; Marriage Insights (ආදරය සහ විවාහ ජීවිතය)</h3>
        <div style="font-size:0.82rem;font-weight:700;color:#fda4af;margin-bottom:4px;">
          ${state.language === "si" ? love.style_si : love.style_en}
        </div>
        <div style="font-size:0.71rem;color:#67e8f9;margin-bottom:8px;">
          📍 Heart Line Mount: ${state.language === "si" ? love.mount_si : love.mount_en}
        </div>
        <div class="report-text-block">${_pickLangText(love.desc_en, love.desc_si)}</div>
        <div style="margin-top:8px;font-size:0.72rem;color:#fde68a;">
          <strong>💫 Harmonious Hand Compatibility:</strong> ${love.compatible_elements_en || ""}
        </div>
      </div>
    `);

    // 5. Career Suggestions & Wealth Card
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(195,130,255,0.38);">
        <h3>💼 Career Fields &amp; Wealth Path (වෘත්තීය යෝජනා සහ ධනය)</h3>
        <div class="report-text-block" style="margin-bottom:8px;">
          ${_pickLangText(career.headline_en, career.headline_si)}
        </div>
        <div style="font-size:0.72rem;font-weight:700;color:#c4b5fd;margin-bottom:4px;">
          🎯 Suggested Career Fields (සුදුසු රැකියා ක්ෂේත්‍ර):
        </div>
        <div class="career-fields-grid">
          ${(career.suggested_fields || [])
            .map(
              (f) => `
            <div class="career-field-pill">
              <strong>${state.language === "si" ? f.si : f.en}</strong>
              ${state.language === "bilingual" ? `<small>${f.si}</small>` : ""}
            </div>
          `
            )
            .join("")}
        </div>
        <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.08);">
          <div style="font-size:0.74rem;font-weight:700;color:#fde68a;margin-bottom:4px;">💰 Wealth &amp; Prosperity (ධන සම්පත්තිය)</div>
          <div class="report-text-block">${_pickLangText(career.wealth_en, career.wealth_si)}</div>
        </div>
      </div>
    `);

    // 6. 3-Phase Symbolic Life Timeline
    htmlParts.push(`
      <div class="report-section-card">
        <h3>🔮 3-Phase Life Journey Timeline (කාල වකවානු විග්‍රහය)</h3>
        <div class="mystic-timeline">
          ${timeline
            .map(
              (ph) => `
            <div class="timeline-node">
              <div class="timeline-dot"></div>
              <div class="timeline-age-tag">${ph.icon} Phase ${ph.phase} • ${state.language === "si" ? ph.age_si : ph.age_en}</div>
              <div class="timeline-title">${state.language === "si" ? ph.title_si : ph.title_en}</div>
              <div class="timeline-desc">${_pickLangText(ph.desc_en, ph.desc_si)}</div>
            </div>
          `
            )
            .join("")}
        </div>
      </div>
    `);

    // 7. Traditional Symbolic Lucky Profile
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(40,245,130,0.32);">
        <h3>🍀 Traditional Symbolic Lucky Profile (වාසනාවන්ත සංකේත)</h3>
        <div class="lucky-profile-grid">
          <div class="lucky-tile">
            <div class="lucky-tile-label">Lucky Numbers (වාසනාවන්ත අංක)</div>
            <div class="lucky-num-row">
              ${(lucky.numbers || []).map((n) => `<span class="lucky-num-badge">${n}</span>`).join("")}
            </div>
          </div>
          <div class="lucky-tile">
            <div class="lucky-tile-label">Favorable Days (සුභ දින)</div>
            <div style="font-size:0.74rem;color:#e2e8f0;font-weight:600;">${lucky.day_en || ""}</div>
          </div>
          <div class="lucky-tile" style="grid-column:1 / -1;">
            <div class="lucky-tile-label">Lucky Colors (වාසනාවන්ත වර්ණ)</div>
            <div class="lucky-color-row">
              ${(lucky.colors || [])
                .map(
                  (c) => `
                <span class="lucky-color-pill">
                  <span class="lucky-swatch-dot" style="background:${c.hex};"></span>
                  ${state.language === "si" ? c.name_si : `${c.name_en} (${c.name_si})`}
                </span>
              `
                )
                .join("")}
            </div>
          </div>
          <div class="lucky-tile" style="grid-column:1 / -1;">
            <div class="lucky-tile-label">Ruling Element &amp; Planetary Symbol (ධාතුව හා ග්‍රහ සංකේතය)</div>
            <div style="font-size:0.74rem;color:#c4b5fd;font-weight:600;">
              ${lucky.element_en || ""} • ${lucky.planet_en || ""}
            </div>
          </div>
        </div>
      </div>
    `);

    // 8. Dual-Palm Harmony & Major Line-by-Line YOLO Breakdown
    htmlParts.push(`
      <div class="report-section-card">
        <h3>⚖️ Left vs. Right Palm Evolution (වම් සහ දකුණු අත්ල සැසඳීම)</h3>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.76rem;font-weight:700;color:#67e8f9;">
          <span>${state.language === "si" ? evo.title_si : evo.title_en}</span>
          <span>${evo.harmony_pct || 85}% Harmony</span>
        </div>
        <div class="harmony-bar-track">
          <div class="harmony-bar-fill" style="width:${evo.harmony_pct || 85}%;"></div>
        </div>
        <div class="report-text-block" style="margin-bottom:10px;">
          ${_pickLangText(evo.desc_en, evo.desc_si)}
        </div>
        ${lineReadings
          .map(
            (lr) => `
          <div class="line-detail-card" style="border-left-color:${lr.color_hex};margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
              <strong style="font-size:0.84rem;color:${lr.color_hex};">${lr.name_en} • ${lr.name_si}</strong>
              <span style="font-size:0.66rem;color:#94a3b8;">L: ${lr.left_length_pct}% | R: ${lr.right_length_pct}%</span>
            </div>
            <div style="font-size:0.74rem;color:#cbd5e1;line-height:1.5;">
              ${_pickLangText(lr.story_en, lr.story_si)}
            </div>
          </div>
        `
          )
          .join("")}

        <details class="rule-trace-details">
          <summary>📜 View Reading Basis (${rules.length} Traditional Palm Indicators)</summary>
          <div class="rule-trace-list">
            ${rules.map((r) => `<span class="rule-code-pill">${r.code}: ${r.basis}</span>`).join("")}
          </div>
        </details>
      </div>
    `);
  }

  // Optional Deep AI Narrative Section (shown below Dashboard when API key is configured)
  if (report) {
    const s = report.sections || {};
    const mLines = s.major_lines_interpretation || {};
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(56,189,248,0.5);">
        <h3>✨ Extended Personal Palm Narrative</h3>
        <div class="report-text-block" style="margin-bottom:10px;">${s.executive_summary || ""}</div>
        <div class="report-text-block">
          <strong>❤️ Heart Line:</strong>\n${mLines.heart_line || ""}\n\n
          <strong>🧠 Head Line:</strong>\n${mLines.head_line || ""}\n\n
          <strong>🌿 Life Line:</strong>\n${mLines.life_line || ""}\n\n
          <strong>🧭 Fate Line:</strong>\n${mLines.fate_line || ""}\n\n
          <strong>🎭 Personality &amp; Destiny Synthesis:</strong>\n${s.personality_themes || ""}\n\n
          <strong>💼 Career &amp; Finance:</strong>\n${s.career_and_professional_themes || ""}\n${s.financial_and_prosperity_themes || ""}\n\n
          <strong>🔮 Future Insights &amp; Comparison:</strong>\n${s.future_oriented_narratives || ""}\n${s.left_vs_right_comparison_and_uncertainty || ""}
        </div>
      </div>
    `);
  } else if (state.analysisResult._aiLoading) {
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(56,189,248,0.45);background:rgba(16,24,52,0.82);">
        <h3>✨ Preparing Extended Personal Narrative...</h3>
        <p style="font-size:0.75rem;">
          Your full Palm Reading Dashboard above is ready! Preparing an additional personalized story in the background...
        </p>
      </div>
    `);
  } else {
    htmlParts.push(`
      <div class="report-section-card" style="border-color:rgba(139,92,246,0.45);background:rgba(24,20,52,0.82);">
        <h3>✨ Extended Personal Story (Optional)</h3>
        <p style="margin-bottom:10px;font-size:0.75rem;">
          Your complete Palm Reading Dashboard above is ready! You can also generate an extended personalized story anytime.
        </p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="chip-btn" onclick="fetchDeepAiReportInBackground(state.sessionId)" style="border-color:#38bdf8;color:#bae6fd;padding:7px 14px;">
            ✨ Generate Extended Story
          </button>
          <button class="chip-btn" onclick="openApiModal()" style="border-color:#a78bfa;color:#e9d5ff;padding:7px 14px;">
            🔑 AI Settings
          </button>
        </div>
      </div>
    `);
  }

  // Academic & Cultural Framing Disclaimer
  const discEn = mystic?.disclaimer_en || state.analysisResult.disclaimer_en || "";
  const discSi = mystic?.disclaimer_si || state.analysisResult.disclaimer_si || "";
  htmlParts.push(`
    <div class="mystic-disclaimer-card">
      <strong>⚖️ Academic &amp; Cultural Notice:</strong>
      ${_pickLangText(discEn, discSi)}
    </div>
  `);

  container.innerHTML = htmlParts.join("");
}

/* ==========================================================================
   Tab 5: Context-Aware AI Chatbot (Task 05)
   ========================================================================== */
function askPresetQuestion(qText) {
  const input = document.getElementById("chatInputField");
  input.value = qText;
  sendChatMessage();
}

function formatChatMarkdown(rawText) {
  const escaped = String(rawText || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return escaped
    .replace(/\*\*(.+?)\*\*/g, "<strong style=\"color:#f8fafc;\">$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/(^|\n)###\s+(.+)/g, "$1<strong style=\"color:#d8b4fe;font-size:0.86rem;\">$2</strong>")
    .replace(/(^|\n)[\*\-]\s+/g, "$1• ")
    .replace(/\n/g, "<br/>");
}

async function sendChatMessage() {
  const input = document.getElementById("chatInputField");
  const msg = input.value.trim();
  if (!msg) return;

  if (!state.sessionId) {
    alert("Please analyze your Left and Right palms first on the Scanner tab so the Chatbot has your palm reading context!");
    switchTab("scanner");
    return;
  }

  input.value = "";
  appendChatBubble("user", msg);

  const thinkingId = "thinking-" + Date.now();
  appendChatBubble("assistant", "✨ Reading your palm insights...", thinkingId);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: getAuthHeaders({ "Content-Type": "application/json" }),
      credentials: "same-origin",
      body: JSON.stringify({
        session_id: state.sessionId,
        message: msg,
        language: state.language,
        history: state.chatHistory,
      }),
    });
    if (res.status === 401) {
      handleUnauthorizedResponse();
      return;
    }
    const data = await res.json();
    const bubble = document.getElementById(thinkingId);

    if (data.success) {
      if (bubble) {
        bubble.innerHTML = formatChatMarkdown(data.reply);
      }
      const list = document.getElementById("chatMessagesList");
      if (list) list.scrollTop = list.scrollHeight;
      state.chatHistory.push({ role: "user", content: msg });
      state.chatHistory.push({ role: "assistant", content: data.reply });
    } else {
      if (bubble) {
        bubble.innerHTML = `⚠️ <strong>Unable to answer right now. Please try again.</strong>`;
      }
    }
  } catch (err) {
    const bubble = document.getElementById(thinkingId);
    if (bubble) bubble.textContent = "Connection interrupted. Please try sending your question again.";
  }
}

function appendChatBubble(role, text, id = null) {
  const list = document.getElementById("chatMessagesList");
  const div = document.createElement("div");
  div.className = `chat-bubble ${role}`;
  if (id) div.id = id;
  div.textContent = text;
  list.appendChild(div);
  list.scrollTop = list.scrollHeight;
}

/* ==========================================================================
   Professional Palm ID Login & Register Gate + Discreet "🔬 Lab" Inspector
   ========================================================================== */
function updatePalmLoginButtonState(isScanning = false) {
  const btn = document.getElementById("btnPalmLoginSubmit");
  const label = document.getElementById("btnPalmLoginLabel");
  const clearBtn = document.getElementById("btnClearBioProbe");
  const ready = Boolean(state.bioProbeBlob && state.bioProbeSource && state.bioAuthChallenge);

  if (clearBtn) {
    clearBtn.style.display = state.bioProbeBlob && !isScanning ? "inline-flex" : "none";
  }
  if (!btn) return;
  if (isScanning) {
    btn.disabled = true;
    if (label) label.textContent = "⏳ Verifying Palm Lines...";
    return;
  }
  btn.disabled = !ready;
  if (label) {
    label.textContent = ready
      ? "🔓 Scan Palm Lines & Login"
      : "🤚 Scan or Upload Left Palm First";
  }
}

function resetBiometricProbeUI() {
  state.bioProbeBlob = null;
  state.bioProbeFilename = "";
  state.bioProbeSource = null;
  state.bioAuthChallenge = null;
  const imgEl = document.getElementById("bioProbePreviewImg");
  if (imgEl) {
    imgEl.removeAttribute("src");
    imgEl.style.display = "none";
  }
  const inputEl = document.getElementById("bioProbeFileInput");
  if (inputEl) inputEl.value = "";
  const pill = document.getElementById("bioScannerPill");
  if (pill) pill.textContent = "🤚 Tap to Scan Left Palm";
  updatePalmLoginButtonState(false);
}

async function setBiometricProbeUI(blob, filename, source) {
  if (!blob || (source !== "camera" && source !== "file_upload")) {
    resetBiometricProbeUI();
    return;
  }
  state.bioProbeBlob = blob;
  state.bioProbeFilename = filename || "probe_left.jpg";
  state.bioProbeSource = source;
  state.bioAuthChallenge = null;

  const imgEl = document.getElementById("bioProbePreviewImg");
  if (imgEl) {
    imgEl.src = URL.createObjectURL(blob);
    imgEl.style.display = "block";
  }
  const pill = document.getElementById("bioScannerPill");
  if (pill) pill.textContent = "⏳ Preparing Palm Line Check...";
  const fb = document.getElementById("authLoginFeedbackBox");
  if (fb) fb.style.display = "none";
  updatePalmLoginButtonState(false);

  try {
    const res = await fetch(`/api/biometric/challenge?source=${encodeURIComponent(source)}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const data = await res.json();
    if (!res.ok || !data.challenge) {
      throw new Error("Could not initialize palm verification challenge.");
    }
    state.bioAuthChallenge = data.challenge;
    if (pill) {
      pill.textContent =
        source === "camera"
          ? "✓ Camera Palm Ready — Tap Login"
          : "✓ Palm Photo Ready — Tap Login";
    }
    updatePalmLoginButtonState(false);
  } catch (err) {
    resetBiometricProbeUI();
    if (fb) {
      fb.style.display = "block";
      fb.className = "bio-outcome-banner failed";
      fb.innerHTML = `Failed to prepare biometric scan: ${err.message}`;
    }
  }
}

async function initBiometricSuite() {
  try {
    resetBiometricProbeUI();
    await refreshBiometricStatus();
    await loadBiometricEvaluation();
  } catch (err) {
    console.error("Biometric init error:", err);
  }
}

function showAuthPage(page) {
  const loginEl = document.getElementById("authPageLogin");
  const regEl = document.getElementById("authPageRegister");
  const btnL = document.getElementById("btnTopTabLogin");
  const btnR = document.getElementById("btnTopTabRegister");
  if (page === "register") {
    loginEl.style.display = "none";
    regEl.style.display = "block";
    if (btnL) btnL.classList.remove("active");
    if (btnR) btnR.classList.add("active");
  } else {
    regEl.style.display = "none";
    loginEl.style.display = "block";
    if (btnR) btnR.classList.remove("active");
    if (btnL) btnL.classList.add("active");
  }
}

function unlockMainAppWithUser(userId, displayName, scorePct) {
  state.authenticatedUser = { user_id: userId, display_name: displayName };
  document.getElementById("authGateContainer").style.display = "none";
  document.getElementById("mainUnlockedApp").style.display = "block";
  document.getElementById("mainBottomNav").style.display = "grid";
  document.getElementById("btnHeaderLogout").style.display = "inline-flex";
  document.getElementById("headerUserSubtitle").textContent = `👤 ${displayName}`;
  document.getElementById("welcomeUserNameText").textContent = `Welcome, ${displayName}`;
  document.getElementById("welcomeUserScoreText").textContent = `✓ Palm ID Verified (${scorePct}% Line Match)`;
  switchTab("scanner");
}

async function logoutBiometricSession() {
  try {
    await fetch("/api/biometric/logout", {
      method: "POST",
      headers: getAuthHeaders(),
      credentials: "same-origin",
    });
  } catch (err) {
    console.error("Logout error:", err);
  }
  state.authenticatedUser = null;
  state.authToken = null;
  state.sessionId = null;
  state.analysisResult = null;
  resetBiometricProbeUI();
  document.getElementById("mainUnlockedApp").style.display = "none";
  document.getElementById("mainBottomNav").style.display = "none";
  document.getElementById("btnHeaderLogout").style.display = "none";
  document.getElementById("headerUserSubtitle").textContent = "Biometric Palm ID Security";
  document.getElementById("authGateContainer").style.display = "block";
  const fb = document.getElementById("authLoginFeedbackBox");
  if (fb) fb.style.display = "none";
  const sel = document.getElementById("bioVerifyUserId");
  if (sel) sel.value = "AUTO";
  showAuthPage("login");
}

function openRubricLabModal() {
  document.getElementById("rubricLabModalBackdrop").classList.add("active");
  refreshBiometricStatus();
  loadBiometricEvaluation();
}

function closeRubricLabModal() {
  document.getElementById("rubricLabModalBackdrop").classList.remove("active");
}

function switchBioSubTab(sub) {
  ["verify", "eval", "audit"].forEach((k) => {
    const panel = document.getElementById(
      `bioPanel${k.charAt(0).toUpperCase() + k.slice(1)}`
    );
    const btn = document.getElementById(
      `btnBioSub${k.charAt(0).toUpperCase() + k.slice(1)}`
    );
    if (panel) panel.style.display = k === sub ? "block" : "none";
    if (btn) btn.classList.toggle("active", k === sub);
  });
  if (sub === "audit") refreshBiometricStatus();
  if (sub === "eval") loadBiometricEvaluation();
}

async function refreshBiometricStatus() {
  try {
    const res = await fetch("/api/biometric/status");
    const data = await res.json();
    const users = data.enrolled_users || [];
    const logs = data.audit_logs || [];

    // Populate Recognition Mode dropdown on Login Page (Method B: AUTO + 1:1 users)
    const sel = document.getElementById("bioVerifyUserId");
    if (sel) {
      const currentVal = sel.value || "AUTO";
      const autoOpt = `<option value="AUTO">✨ Smart Auto-Identify (අත්ලෙන් ස්වයංක්‍රීයව හඳුනාගන්න)</option>`;
      const userOpts = users
        .map((u) => {
          const isLegacy = u.template_version && u.template_version !== "v2_yolo_compcode";
          const suffix = isLegacy ? " [Old format — Re-register]" : "";
          return `<option value="${u.user_id}">👤 ${u.display_name} (${u.user_id})${suffix}</option>`;
        })
        .join("");
      sel.innerHTML = autoOpt + userOpts;
      if (currentVal === "AUTO" || users.some((u) => u.user_id === currentVal)) {
        sel.value = currentVal;
      }
    }

    // Render Enrolled Users Table inside Lab Modal
    const uWrap = document.getElementById("bioUsersTableWrap");
    if (uWrap) {
      uWrap.innerHTML = `
        <table class="bio-table">
          <thead>
            <tr>
              <th>User ID</th>
              <th>Name</th>
              <th>Photos</th>
              <th>Consistency</th>
              <th>Template SHA-256</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            ${users
              .map(
                (u) => `
              <tr>
                <td><strong>${u.user_id}</strong></td>
                <td>${u.display_name}</td>
                <td>${u.num_samples} (${u.hand_side})</td>
                <td style="color:#28f582;">${(u.intra_class_similarity * 100).toFixed(1)}%</td>
                <td><code>${(u.template_hash || "").slice(0, 10)}...</code></td>
                <td>
                  <button class="chip-btn" style="padding:3px 8px;font-size:0.65rem;border-color:#fb7185;color:#fda4af;" onclick="deleteEnrolledUserTemplate('${u.user_id}')">
                    🗑️ Delete
                  </button>
                </td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    // Render Minimal Authentication Audit Logs Table inside Lab Modal
    const lWrap = document.getElementById("bioAuditLogsWrap");
    if (lWrap) {
      if (logs.length === 0) {
        lWrap.innerHTML = `<p style="font-size:0.74rem;color:var(--text-muted);">No verification attempts recorded yet.</p>`;
      } else {
        lWrap.innerHTML = `
          <table class="bio-table">
            <thead>
              <tr>
                <th>Attempt ID</th>
                <th>User ID</th>
                <th>Fused / A / B</th>
                <th>Thresh</th>
                <th>Outcome</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody>
              ${logs
                .map((l) => {
                  const color =
                    l.outcome === "Authentication Successful"
                      ? "#28f582"
                      : l.outcome === "Invalid Image"
                      ? "#f59e0b"
                      : "#fb7185";
                  return `
                    <tr>
                      <td><code>${l.attempt_id}</code></td>
                      <td><strong>${l.user_id}</strong></td>
                      <td>${(l.score_fused * 100).toFixed(1)}% <span style="color:var(--text-muted);">(${(l.score_approach_a * 100).toFixed(0)}/${(l.score_approach_b * 100).toFixed(0)})</span></td>
                      <td>${(l.threshold * 100).toFixed(0)}%</td>
                      <td style="color:${color};font-weight:700;">${l.outcome}</td>
                      <td>${l.duration_ms}ms</td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        `;
      }
    }
  } catch (err) {
    console.error("Status error:", err);
  }
}

function openCameraForBiometricProbe() {
  openCameraModal("bio_probe");
}

async function handleBioProbeFile(inputEl) {
  if (!inputEl.files || !inputEl.files[0]) return;
  const f = inputEl.files[0];
  await setBiometricProbeUI(f, f.name, "file_upload");
}

async function executeBiometricVerify() {
  const fbBox = document.getElementById("authLoginFeedbackBox");
  if (!state.bioProbeBlob || !state.bioProbeSource || !state.bioAuthChallenge) {
    resetBiometricProbeUI();
    if (fbBox) {
      fbBox.style.display = "block";
      fbBox.className = "bio-outcome-banner invalid";
      fbBox.innerHTML = `
        <strong style="font-size:0.82rem;color:#fde68a;">🤚 Left Palm Scan Required</strong>
        <p style="font-size:0.72rem;color:#fef3c7;margin-top:4px;">
          Please tap <strong>Scan with Camera</strong> or <strong>Choose Palm Photo</strong> to capture your Left Palm before logging in.<br/>
          (පළමුව කැමරාවෙන් හෝ ඡායාරූපයක් තෝරා ඔබේ වම් අත්ල ලබා දෙන්න.)
        </p>
      `;
    }
    return;
  }
  const userId = document.getElementById("bioVerifyUserId")?.value || "AUTO";
  const mode = document.getElementById("bioMatchingMode")?.value || "fused";
  const thresh = document.getElementById("bioThresholdSlider")?.value || 75;
  const captureSource = state.bioProbeSource;
  const challengeNonce = state.bioAuthChallenge;
  const probeBlob = state.bioProbeBlob;
  const probeFilename = state.bioProbeFilename || "verified_left.jpg";

  // Consume single-use challenge immediately so the same scan cannot be re-submitted without a fresh capture
  state.bioAuthChallenge = null;
  updatePalmLoginButtonState(true);

  if (fbBox) {
    fbBox.style.display = "block";
    fbBox.className = "bio-outcome-banner";
    fbBox.innerHTML = `<div style="font-size:0.78rem;color:#67e8f9;">⏳ Detecting palm lines (Heart, Head, Life) &amp; matching biometric template...</div>`;
  }

  const labBox = document.getElementById("bioVerifyResultContainer");

  const fd = new FormData();
  fd.append("claimed_user_id", userId);
  fd.append("threshold_pct", thresh);
  fd.append("matching_mode", mode);
  fd.append("capture_source", captureSource);
  fd.append("auth_challenge", challengeNonce);
  fd.append("probe_palm", probeBlob, probeFilename);

  try {
    const res = await fetch("/api/biometric/verify", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      body: fd,
    });
    const data = await res.json();
    await refreshBiometricStatus();

    if (!data.success) {
      resetBiometricProbeUI();
      const errHtml = `
        <div class="bio-outcome-banner failed" style="margin-bottom:0;">
          <h3 style="font-size:0.88rem;color:#fda4af;">❌ ${data.outcome || "Verification Failed"}</h3>
          <p style="font-size:0.74rem;margin-top:4px;">${data.error || ""}</p>
        </div>
      `;
      if (fbBox) fbBox.innerHTML = errHtml;
      if (labBox) labBox.innerHTML = errHtml;
      return;
    }

    if (data.outcome === "Invalid Image") {
      resetBiometricProbeUI();
      const val = data.validation || {};
      const invHtml = `
        <div class="bio-outcome-banner invalid" style="margin-bottom:0;">
          <h3 style="font-size:0.88rem;color:#fde68a;">⚠️ Palm Lines Not Verified (Invalid Image)</h3>
          <p style="font-size:0.73rem;margin-top:4px;color:#fef3c7;">
            ${val.message_en || "Image failed palm-line or quality check."}<br/>
            ${val.message_si ? `${val.message_si}<br/>` : ""}
            <strong>Tip:</strong> ${val.action_en || "Please take a clear, well-lit photo of your Left Palm."}
          </p>
        </div>
      `;
      if (fbBox) fbBox.innerHTML = invHtml;
      if (labBox) labBox.innerHTML = invHtml;
      return;
    }

    const isOk = data.authenticated === true && Boolean(data.auth_token);
    const sc = data.scores || {};
    const vis = data.visualizations || {};
    const align = data.alignment_info || {};

    // Populate the Technical Inspector Modal ("🔬 Lab") with full 100-Mark Rubric Details
    if (labBox) {
      labBox.innerHTML = `
        <div class="bio-outcome-banner ${isOk ? "success" : "failed"}">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
            <h3 style="font-size:0.92rem;color:${isOk ? "#28f582" : "#fda4af"};">
              ${isOk ? "✅ AUTHENTICATION SUCCESSFUL" : "❌ AUTHENTICATION FAILED (IMPOSTOR)"}
            </h3>
            <span class="status-dot-badge ${isOk ? "ok" : "err"}">
              Score: ${data.active_score_pct}% (Threshold: ${data.threshold_pct}%)
            </span>
          </div>
          <p style="font-size:0.73rem;color:#e2e8f0;margin-top:5px;">
            <strong>Matched Profile:</strong> ${data.user_id} (${data.display_name}) • <strong>Attempt:</strong> <code>${data.attempt_id}</code> • <strong>Time:</strong> ${data.duration_ms}ms
          </p>
          <div class="metrics-mini-grid" style="margin-top:8px;">
            <div class="metric-pill"><span>Fused Score (A+B)</span><strong style="color:#28f582;">${sc.fused_similarity_pct}%</strong></div>
            <div class="metric-pill"><span>Method A (Crease/Edge)</span><strong style="color:#2dd2fa;">${sc.approach_a_crease_edge_pct}%</strong></div>
            <div class="metric-pill"><span>Method B (Gabor+LBP)</span><strong style="color:#c382ff;">${sc.approach_b_gabor_lbp_pct}%</strong></div>
            <div class="metric-pill"><span>Euclidean Distance</span><strong>${sc.euclidean_distance}</strong></div>
            <div class="metric-pill"><span>Orientation Angle</span><strong>${align.rotation_correction_deg}°</strong></div>
            <div class="metric-pill"><span>ROI Dimensions</span><strong>${align.roi_dimensions}</strong></div>
          </div>
        </div>

        <div class="report-section-card">
          <h3>🔬 Palm ROI &amp; Dual-Feature Extraction Stages</h3>
          <div class="dip-stages-grid">
            <div class="dip-stage-card">
              <img class="dip-stage-img" src="${vis.alignment_roi_b64 || ""}" alt="Palm ROI Alignment" />
              <div class="dip-stage-body">
                <div class="dip-step-badge">Stage 1 • Localization</div>
                <div class="dip-stage-title">Hand Contour &amp; ROI Box</div>
                <p class="dip-stage-desc">Segmented hand contour, moment centroid &amp; ${align.rotation_correction_deg}° orientation correction.</p>
              </div>
            </div>
            <div class="dip-stage-card">
              <img class="dip-stage-img" src="${vis.cropped_roi_clahe_b64 || ""}" alt="256x256 CLAHE ROI" />
              <div class="dip-stage-body">
                <div class="dip-step-badge">Stage 2 • Preprocessing</div>
                <div class="dip-stage-title">256×256 CLAHE Normalized ROI</div>
                <p class="dip-stage-desc">Grayscale conversion, Bilateral denoising &amp; CLAHE contrast enhancement.</p>
              </div>
            </div>
            <div class="dip-stage-card">
              <img class="dip-stage-img" src="${vis.approach_a_crease_edge_b64 || ""}" alt="Method A Crease Edge" />
              <div class="dip-stage-body">
                <div class="dip-step-badge">Method A (${sc.approach_a_crease_edge_pct}%)</div>
                <div class="dip-stage-title">Black-Hat Creases &amp; Canny Edges</div>
                <p class="dip-stage-desc">Morphological Black-Hat valley extraction + 8×8 directional Sobel/Canny gradient grid.</p>
              </div>
            </div>
            <div class="dip-stage-card">
              <img class="dip-stage-img" src="${vis.approach_b_gabor_lbp_b64 || ""}" alt="Method B Gabor LBP" />
              <div class="dip-stage-body">
                <div class="dip-step-badge">Method B (${sc.approach_b_gabor_lbp_pct}%)</div>
                <div class="dip-stage-title">2D Gabor Filter Bank + LBP</div>
                <p class="dip-stage-desc">4-orientation Competitive Gabor energy response + Local Binary Patterns (LBP) + GLCM.</p>
              </div>
            </div>
          </div>
        </div>
      `;
    }

    if (isOk) {
      state.authToken = data.auth_token;
      // Clear login probe immediately so a fresh palm scan is required on next login
      resetBiometricProbeUI();
      // Pre-load verified Left Palm into the Scanner and unlock the main mobile app!
      await setPalmImageAndValidate("left", probeBlob, probeFilename);
      unlockMainAppWithUser(data.user_id, data.display_name, data.active_score_pct);
    } else {
      resetBiometricProbeUI();
      if (fbBox) {
        fbBox.className = "bio-outcome-banner failed";
        fbBox.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-size:0.84rem;color:#fda4af;">❌ Palm Lines Do Not Match (${data.active_score_pct}% &lt; ${data.threshold_pct}%)</strong>
            <button class="chip-btn" onclick="openRubricLabModal()" style="font-size:0.65rem;padding:3px 8px;">🔬 Lab Details</button>
          </div>
          <div style="font-size:0.72rem;color:#fecdd3;margin-top:4px;">
            Access denied for claimed profile <strong>${data.display_name}</strong>. Please scan your registered Left Palm or register a new Palm ID.<br/>
            (අත්ලේ රේඛා නොගැලපේ. ලොග් වීම ප්‍රතික්ෂේප විය.)
          </div>
        `;
      }
    }
  } catch (err) {
    resetBiometricProbeUI();
    if (fbBox) {
      fbBox.className = "bio-outcome-banner failed";
      fbBox.innerHTML = `Error: ${err.message}`;
    }
  }
}

/* ==========================================================================
   3-Photo Biometric Registration Handlers (Camera + File Upload for 3 Samples)
   ========================================================================== */
function openCameraForEnrollSlot(slotIdx) {
  state.activeEnrollSlot = slotIdx;
  openCameraModal(`enroll_slot_${slotIdx}`);
}

function openEnrollSlotPicker(slotIdx) {
  // If slot already has a photo, give choice to retake or view; default to opening camera
  openCameraForEnrollSlot(slotIdx);
}

function triggerEnrollSlotFile(slotIdx) {
  state.activeEnrollSlot = slotIdx;
  const input = document.getElementById("enrollSlotFileInput");
  if (input) {
    input.value = "";
    input.click();
  }
}

function handleEnrollSlotFileChange(inputEl) {
  if (!inputEl.files || !inputEl.files[0]) return;
  const f = inputEl.files[0];
  setEnrollSlotBlob(state.activeEnrollSlot, f);
}

function setEnrollSlotBlob(idx, blob) {
  state.bioEnrollBlobs[idx] = blob;
  const img = document.getElementById(`enrollImg${idx}`);
  const box = document.getElementById(`enrollSlot${idx}`);
  const placeholder = document.getElementById(`enrollPlaceholder${idx}`);
  const badge = document.getElementById(`enrollBadge${idx}`);

  if (img && box) {
    img.src = URL.createObjectURL(blob);
    img.style.display = "block";
    box.classList.add("filled");
  }
  if (placeholder) placeholder.style.display = "none";
  if (badge) badge.style.display = "block";
}

function clearEnrollSlot(idx, event) {
  if (event) event.stopPropagation();
  delete state.bioEnrollBlobs[idx];
  const img = document.getElementById(`enrollImg${idx}`);
  const box = document.getElementById(`enrollSlot${idx}`);
  const placeholder = document.getElementById(`enrollPlaceholder${idx}`);
  const badge = document.getElementById(`enrollBadge${idx}`);

  if (img && box) {
    img.removeAttribute("src");
    img.style.display = "none";
    box.classList.remove("filled");
  }
  if (placeholder) placeholder.style.display = "flex";
  if (badge) badge.style.display = "none";
}

async function autoFillThreeEnrollmentSamples() {
  try {
    const res = await fetch("/assets/sample_palms/pair3_left.jpg");
    const baseBlob = await res.blob();
    for (let i = 0; i < 3; i++) {
      setEnrollSlotBlob(i, baseBlob);
    }
    const nameInput = document.getElementById("enrollUserName");
    if (nameInput && !nameInput.value.trim()) {
      nameInput.value = "Ishan Madhusanka";
    }
  } catch (err) {
    console.error("Demo fill error:", err);
  }
}

async function submitBiometricEnrollment() {
  const name = document.getElementById("enrollUserName").value.trim();
  const consent = document.getElementById("enrollConsentCheck").checked;

  if (!name) {
    alert("Please enter your Name (ඔබේ නම) to register.");
    return;
  }
  if (!consent) {
    alert("Please check the consent box to save your palm template.");
    return;
  }
  const validBlobs = state.bioEnrollBlobs.filter(Boolean);
  if (validBlobs.length < 3) {
    alert("Please add all 3 photos of your Left Palm (or tap '⚡ Demo Fill 3 Photos').");
    return;
  }

  const resBox = document.getElementById("bioEnrollResultBox");
  resBox.innerHTML = `
    <div class="bio-outcome-banner">
      <div style="font-size:0.78rem;color:#67e8f9;">⏳ Learning palm lines from your 3 photos...</div>
    </div>
  `;

  const fd = new FormData();
  fd.append("user_id", "AUTO");
  fd.append("display_name", name);
  fd.append("hand_side", "left");
  fd.append("consent_given", "true");
  validBlobs.forEach((b, i) => fd.append("samples", b, `sample_${i + 1}.jpg`));

  try {
    const res = await fetch("/api/biometric/enroll", {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!data.success) {
      resBox.innerHTML = `
        <div class="bio-outcome-banner failed">
          <strong style="font-size:0.82rem;color:#fda4af;">❌ Registration Failed</strong>
          <p style="font-size:0.73rem;margin-top:4px;">${data.error}</p>
        </div>
      `;
      return;
    }

    await refreshBiometricStatus();
    // Reset dropdown to Smart Auto-Identify and clear probe so the user performs a fresh palm scan to log in
    const sel = document.getElementById("bioVerifyUserId");
    if (sel) sel.value = "AUTO";
    resetBiometricProbeUI();

    resBox.innerHTML = `
      <div class="bio-outcome-banner success">
        <strong style="font-size:0.86rem;color:#28f582;">✅ Palm Registered Successfully!</strong>
        <p style="font-size:0.73rem;margin-top:4px;color:#e2e8f0;">
          <strong>Name:</strong> ${data.display_name} (ID: <code>${data.user_id}</code>)<br/>
          <strong>3-Photo Line Consistency:</strong> ${data.intra_class_consistency}%
        </p>
        <button class="primary-cta-btn" style="margin-top:8px;margin-bottom:0;padding:10px;" onclick="showAuthPage('login')">
          🔓 Go to Palm Login &amp; Scan Your Palm →
        </button>
      </div>
    `;
  } catch (err) {
    resBox.innerHTML = `<div class="bio-outcome-banner failed">Error: ${err.message}</div>`;
  }
}

async function loadBiometricEvaluation() {
  const container = document.getElementById("bioEvalTableContainer");
  if (!container) return;
  const thresh = document.getElementById("bioThresholdSlider")?.value || 75;
  container.innerHTML = `<p style="font-size:0.75rem;color:var(--text-muted);">Running Genuine vs Impostor trials at ${thresh}% threshold...</p>`;

  try {
    const res = await fetch(`/api/biometric/evaluate?threshold_pct=${thresh}`);
    const data = await res.json();
    const ab = data.ablation_comparison || {};
    const labels = {
      approach_a: "Method A (Black-Hat Crease + Sobel/Canny Grid)",
      approach_b: "Method B (2D Gabor Bank + LBP + GLCM Texture)",
      fused: "Fused Biometric Template (Method A + B)",
    };

    container.innerHTML = `
      <div class="bio-table-wrap">
        <table class="bio-table">
          <thead>
            <tr>
              <th>Feature Extraction Method</th>
              <th>Trials (Gen/Imp)</th>
              <th>Confusion Matrix</th>
              <th>FAR</th>
              <th>FRR</th>
              <th>Accuracy</th>
              <th>Latency</th>
            </tr>
          </thead>
          <tbody>
            ${["approach_a", "approach_b", "fused"]
              .map((k) => {
                const m = ab[k];
                if (!m) return "";
                const cm = m.confusion_matrix || {};
                return `
                  <tr>
                    <td><strong>${labels[k]}</strong></td>
                    <td>${m.total_trials} (${m.genuine_trials}G / ${m.impostor_trials}I)</td>
                    <td><code>TP:${cm.TP} TN:${cm.TN} FP:${cm.FP} FN:${cm.FN}</code></td>
                    <td style="color:${m.FAR_pct === 0 ? "#28f582" : "#fde68a"};font-weight:700;">${m.FAR_pct}%</td>
                    <td style="color:${m.FRR_pct === 0 ? "#28f582" : "#fde68a"};font-weight:700;">${m.FRR_pct}%</td>
                    <td style="color:#2dd2fa;font-weight:800;">${m.accuracy_pct}%</td>
                    <td>${m.mean_latency_ms}ms</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      <p style="font-size:0.7rem;color:var(--text-muted);margin-top:8px;">
        <strong>Protocol Note:</strong> ${data.protocol_note} (Evaluated at Threshold = ${data.threshold_pct}%).
      </p>
    `;
  } catch (err) {
    container.innerHTML = `<p style="color:#fda4af;">Benchmark error: ${err.message}</p>`;
  }
}

async function deleteEnrolledUserTemplate(userId) {
  if (!confirm(`Withdraw consent and permanently delete biometric template for ${userId}?`)) return;
  await fetch(`/api/biometric/user/${encodeURIComponent(userId)}`, { method: "DELETE" });
  await refreshBiometricStatus();
}
