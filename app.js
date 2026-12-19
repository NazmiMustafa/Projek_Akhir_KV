/**
 * VisionTrack — Client-Side AI Engine (TensorFlow.js + COCO-SSD)
 * ----------------------------------------------------------------
 * Mendukung 3 mode input: Live Webcam, Upload Video, dan Upload Gambar.
 * Terintegrasi dengan MultiObjectTracker (tracker.js) untuk IoU + Centroid Tracking,
 * Motion Trail, Virtual Line Crossing Counter (IN/OUT), Export CSV, dan Simpan PNG.
 */
(() => {
  'use strict';

  const dom = {
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingStatusText: document.getElementById('loadingStatusText'),
    loadingProgressBar: document.getElementById('loadingProgressBar'),
    modelStatusBadge: document.getElementById('modelStatusBadge'),
    backendBadge: document.getElementById('backendBadge'),

    modeTabs: document.querySelectorAll('.seg-btn'),
    webcamControls: document.getElementById('webcamControls'),
    videoControls: document.getElementById('videoControls'),
    imageControls: document.getElementById('imageControls'),

    btnToggleCamera: document.getElementById('btnToggleCamera'),
    btnSwitchCamera: document.getElementById('btnSwitchCamera'),
    videoFileInput: document.getElementById('videoFileInput'),
    imageFileInput: document.getElementById('imageFileInput'),

    stagePlaceholder: document.getElementById('stagePlaceholder'),
    placeholderTitle: document.getElementById('placeholderTitle'),
    placeholderDesc: document.getElementById('placeholderDesc'),
    mediaStage: document.getElementById('mediaStage'),
    videoEl: document.getElementById('videoElement'),
    imageEl: document.getElementById('imageElement'),
    canvas: document.getElementById('overlayCanvas'),

    streamInfoText: document.getElementById('streamInfoText'),
    resolutionInfoText: document.getElementById('resolutionInfoText'),

    statFps: document.getElementById('statFps'),
    statCurrentObjects: document.getElementById('statCurrentObjects'),
    statInCount: document.getElementById('statInCount'),
    statOutCount: document.getElementById('statOutCount'),

    confidenceSlider: document.getElementById('confidenceSlider'),
    confidenceValue: document.getElementById('confidenceValue'),
    modelBaseSelect: document.getElementById('modelBaseSelect'),
    classFilterSelect: document.getElementById('classFilterSelect'),
    toggleMotionTrail: document.getElementById('toggleMotionTrail'),
    toggleVirtualLine: document.getElementById('toggleVirtualLine'),
    btnResetAll: document.getElementById('btnResetAll'),
    btnScreenshot: document.getElementById('btnScreenshot'),
    btnExportCsv: document.getElementById('btnExportCsv'),

    logCountBadge: document.getElementById('logCountBadge'),
    logTableBody: document.getElementById('logTableBody'),
    emptyLogRow: document.getElementById('emptyLogRow'),
  };

  const ctx = dom.canvas.getContext('2d');
  const inferCanvas = document.createElement('canvas');
  const inferCtx = inferCanvas.getContext('2d', { willReadFrequently: false });

  const CLASS_COLORS = {
    person: '#2563EB',      // Cobalt Blue
    car: '#059669',         // Emerald
    motorcycle: '#D97706',  // Amber
    bicycle: '#0284C7',     // Sky Blue
    bus: '#E11D48',         // Rose
    truck: '#7C3AED',       // Violet
    cat: '#DB2777',         // Pink
    dog: '#0D9488',         // Teal
    keyboard: '#4F46E5',    // Indigo
    mouse: '#6366F1',       // Soft Indigo
    remote: '#0891B2',      // Cyan
    book: '#B45309',        // Warm Amber
    scissors: '#DC2626',    // Red
    laptop: '#1D4ED8',      // Royal Blue
    'cell phone': '#0369A1',
  };
  const DEFAULT_COLOR = '#2563EB';

  const isMobileDevice = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

  const state = {
    model: null,
    modelBase: isMobileDevice ? 'lite_mobilenet_v2' : 'mobilenet_v2',
    isModelReady: false,
    mode: 'webcam', // webcam | video | image
    facingMode: 'environment',
    stream: null,
    videoObjectUrl: null,
    imageObjectUrl: null,
    rafId: null,
    isInferencing: false,

    confidenceThreshold: 0.5,
    classFilter: 'all',
    showMotionTrail: true,
    showVirtualLine: false,

    fpsSamples: [],
    lastFrameTime: 0,

    tracker: new MultiObjectTracker({
      iouThreshold: 0.25,
      maxCentroidDistance: 110,
      maxMissedFrames: 15,
      maxTrailLength: 25,
      lineRatio: 0.5,
    }),

    latestTracks: [],
    latestStaticDetections: [],
    loggedTrackIds: new Set(),
    logs: [],
  };

  function getClassColor(className) {
    return CLASS_COLORS[className] || DEFAULT_COLOR;
  }

  // =========================================================
  // Inisialisasi Model TensorFlow.js & COCO-SSD
  // =========================================================
  async function loadModelBase(base) {
    state.isModelReady = false;
    state.modelBase = base;
    dom.modelStatusBadge.className = 'status-pill';
    dom.modelStatusBadge.innerHTML =
      '<span class="pill-dot"></span><span>Memuat Model...</span>';

    if (state.model && typeof state.model.dispose === 'function') {
      state.model.dispose();
      state.model = null;
    }

    const label = base === 'mobilenet_v2' ? 'MobileNet v2 (Akurat)' : 'Lite MobileNet v2 (Cepat)';
    dom.loadingStatusText.textContent = `Mengunduh model COCO-SSD ${label}...`;
    state.model = await cocoSsd.load({ base });
    state.isModelReady = true;

    dom.modelStatusBadge.className = 'status-pill is-ready';
    dom.modelStatusBadge.innerHTML =
      '<span class="pill-dot"></span><span>Model Siap</span>';
  }

  async function initModel() {
    try {
      if (dom.modelBaseSelect) {
        dom.modelBaseSelect.value = state.modelBase;
      }

      dom.loadingStatusText.textContent = 'Menyiapkan backend WebGL / CPU TensorFlow.js...';
      dom.loadingProgressBar.style.width = '45%';

      await tf.ready();
      if (tf.getBackend() !== 'webgl') {
        try {
          await tf.setBackend('webgl');
        } catch (e) {
          console.warn('WebGL backend tidak tersedia, memakai fallback:', tf.getBackend());
        }
      }
      const backend = tf.getBackend() || 'cpu';
      dom.backendBadge.textContent = `TF.js: ${backend.toUpperCase()}`;

      dom.loadingProgressBar.style.width = '75%';
      await loadModelBase(state.modelBase);

      dom.loadingProgressBar.style.width = '100%';
      dom.loadingStatusText.textContent = 'Model AI siap digunakan!';

      setTimeout(() => {
        dom.loadingOverlay.classList.add('is-fading');
        setTimeout(() => dom.loadingOverlay.classList.add('is-hidden'), 260);
      }, 300);
    } catch (err) {
      console.error('Gagal memuat model COCO-SSD:', err);
      dom.loadingStatusText.textContent =
        'Gagal memuat model AI. Pastikan koneksi internet aktif untuk mengunduh CDN.';
      dom.loadingProgressBar.classList.add('is-error');
      dom.modelStatusBadge.className = 'status-pill is-error';
      dom.modelStatusBadge.innerHTML =
        '<span class="pill-dot"></span><span>Gagal Memuat</span>';
    }
  }

  // =========================================================
  // Manajemen Resource & Mode
  // =========================================================
  function stopDetectionLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.isInferencing = false;
  }

  function stopWebcam() {
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
    dom.videoEl.srcObject = null;
    updateCameraButtonUI(false);
  }

  function cleanupVideoUrl() {
    dom.videoEl.pause();
    dom.videoEl.removeAttribute('src');
    dom.videoEl.controls = false;
    dom.videoEl.load();
    if (state.videoObjectUrl) {
      URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = null;
    }
  }

  function cleanupImageUrl() {
    dom.imageEl.removeAttribute('src');
    if (state.imageObjectUrl) {
      URL.revokeObjectURL(state.imageObjectUrl);
      state.imageObjectUrl = null;
    }
  }

  function clearCanvas() {
    ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
  }

  function showPlaceholder(show) {
    dom.stagePlaceholder.classList.toggle('is-hidden', !show);
    dom.mediaStage.classList.toggle('is-hidden', show);
  }

  function cleanupAllMedia() {
    stopDetectionLoop();
    stopWebcam();
    cleanupVideoUrl();
    cleanupImageUrl();
    clearCanvas();

    dom.videoEl.classList.add('is-hidden');
    dom.imageEl.classList.add('is-hidden');
    showPlaceholder(true);

    state.latestTracks = [];
    state.latestStaticDetections = [];
    state.fpsSamples = [];
    dom.statFps.textContent = '0';
    dom.statCurrentObjects.textContent = '0';
    dom.resolutionInfoText.textContent = 'Resolusi: —';
  }

  function switchMode(newMode) {
    if (state.mode === newMode) return;
    cleanupAllMedia();
    state.mode = newMode;
    state.tracker.reset();
    state.loggedTrackIds.clear();

    dom.modeTabs.forEach((tab) => {
      const isSelected = tab.dataset.mode === newMode;
      tab.classList.toggle('is-active', isSelected);
      tab.setAttribute('aria-selected', String(isSelected));
    });

    dom.webcamControls.classList.toggle('is-hidden', newMode !== 'webcam');
    dom.videoControls.classList.toggle('is-hidden', newMode !== 'video');
    dom.imageControls.classList.toggle('is-hidden', newMode !== 'image');

    if (newMode === 'webcam') {
      dom.streamInfoText.textContent = 'Live Webcam';
      dom.placeholderTitle.textContent = 'Kamera belum dijalankan';
      dom.placeholderDesc.innerHTML =
        'Tekan tombol <strong>Mulai Kamera</strong> di panel kanan untuk memulai deteksi real-time.';
      dom.statInCount.textContent = String(state.tracker.inCount);
      dom.statOutCount.textContent = String(state.tracker.outCount);
    } else if (newMode === 'video') {
      dom.streamInfoText.textContent = 'Upload Video';
      dom.placeholderTitle.textContent = 'Belum ada video dipilih';
      dom.placeholderDesc.innerHTML =
        'Pilih file <strong>.mp4, .webm,</strong> atau <strong>.mov</strong> untuk menjalankan deteksi &amp; tracking.';
      dom.statInCount.textContent = String(state.tracker.inCount);
      dom.statOutCount.textContent = String(state.tracker.outCount);
    } else {
      dom.streamInfoText.textContent = 'Upload Gambar';
      dom.placeholderTitle.textContent = 'Belum ada gambar dipilih';
      dom.placeholderDesc.innerHTML =
        'Pilih file <strong>.jpg, .png,</strong> atau <strong>.webp</strong> untuk deteksi objek instan.';
      dom.statInCount.textContent = '—';
      dom.statOutCount.textContent = '—';
    }
  }

  // =========================================================
  // Mode 1: Live Webcam
  // =========================================================
  function updateCameraButtonUI(isActive) {
    if (isActive) {
      dom.btnToggleCamera.textContent = 'Stop Kamera';
      dom.btnToggleCamera.classList.remove('btn-primary');
      dom.btnToggleCamera.classList.add('btn-danger');
    } else {
      dom.btnToggleCamera.textContent = 'Mulai Kamera';
      dom.btnToggleCamera.classList.remove('btn-danger');
      dom.btnToggleCamera.classList.add('btn-primary');
    }
  }

  async function startWebcam() {
    if (!state.isModelReady) {
      alert('Model AI masih dimuat, harap tunggu sebentar.');
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert('Browser Anda tidak mendukung akses kamera (getUserMedia). Gunakan localhost atau HTTPS.');
      return;
    }

    try {
      stopDetectionLoop();
      stopWebcam();

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: state.facingMode,
          width: { ideal: isMobileDevice ? 640 : 1280 },
          height: { ideal: isMobileDevice ? 480 : 720 },
        },
        audio: false,
      });

      state.stream = stream;
      state.tracker.reset();
      state.loggedTrackIds.clear();
      updateCounterDisplay();

      dom.videoEl.srcObject = stream;
      dom.videoEl.controls = false;
      dom.videoEl.classList.remove('is-hidden');
      dom.imageEl.classList.add('is-hidden');

      await dom.videoEl.play();
      syncCanvasSize(dom.videoEl.videoWidth, dom.videoEl.videoHeight);
      showPlaceholder(false);
      updateCameraButtonUI(true);

      state.lastFrameTime = performance.now();
      runVideoDetectionLoop();
    } catch (err) {
      console.error('Error mengakses webcam:', err);
      alert('Gagal mengakses kamera. Pastikan izin kamera diberikan dan tidak dipakai aplikasi lain.');
      stopWebcam();
    }
  }

  function toggleWebcam() {
    if (state.stream) {
      stopDetectionLoop();
      stopWebcam();
      clearCanvas();
      showPlaceholder(true);
      dom.statFps.textContent = '0';
      dom.statCurrentObjects.textContent = '0';
    } else {
      startWebcam();
    }
  }

  function switchCameraFacing() {
    state.facingMode = state.facingMode === 'environment' ? 'user' : 'environment';
    if (state.stream && state.mode === 'webcam') {
      startWebcam();
    }
  }

  // =========================================================
  // Mode 2: Upload Video
  // =========================================================
  function handleVideoUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    if (!state.isModelReady) {
      alert('Model AI masih dimuat, harap tunggu sebentar.');
      return;
    }

    stopDetectionLoop();
    cleanupVideoUrl();

    const objectUrl = URL.createObjectURL(file);
    state.videoObjectUrl = objectUrl;
    state.tracker.reset();
    state.loggedTrackIds.clear();
    updateCounterDisplay();

    dom.videoEl.src = objectUrl;
    dom.videoEl.controls = true;
    dom.videoEl.classList.remove('is-hidden');
    dom.imageEl.classList.add('is-hidden');

    dom.videoEl.onloadedmetadata = () => {
      syncCanvasSize(dom.videoEl.videoWidth, dom.videoEl.videoHeight);
      showPlaceholder(false);
      dom.streamInfoText.textContent = `Video: ${file.name}`;
      dom.videoEl.play().catch(() => {});
    };

    dom.videoEl.onplay = () => {
      if (state.mode === 'video') {
        state.lastFrameTime = performance.now();
        runVideoDetectionLoop();
      }
    };

    dom.videoEl.onpause = () => {
      stopDetectionLoop();
    };

    dom.videoEl.onended = () => {
      stopDetectionLoop();
    };

    dom.videoFileInput.value = '';
  }

  // =========================================================
  // Mode 3: Upload Gambar
  // =========================================================
  function handleImageUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    if (!state.isModelReady) {
      alert('Model AI masih dimuat, harap tunggu sebentar.');
      return;
    }

    stopDetectionLoop();
    cleanupImageUrl();

    const objectUrl = URL.createObjectURL(file);
    state.imageObjectUrl = objectUrl;

    dom.imageEl.classList.remove('is-hidden');
    dom.videoEl.classList.add('is-hidden');

    dom.imageEl.onload = async () => {
      syncCanvasSize(dom.imageEl.naturalWidth, dom.imageEl.naturalHeight);
      showPlaceholder(false);
      dom.streamInfoText.textContent = `Gambar: ${file.name}`;
      await detectStaticImage();
    };

    dom.imageEl.src = objectUrl;
    dom.imageFileInput.value = '';
  }

  async function detectStaticImage() {
    if (!state.model || dom.imageEl.classList.contains('is-hidden')) return;

    const t0 = performance.now();
    const predictions = await state.model.detect(dom.imageEl, 20, state.confidenceThreshold);
    const filtered = filterPredictions(predictions);

    state.latestStaticDetections = filtered;
    clearCanvas();
    drawStaticDetections(filtered);

    const elapsed = performance.now() - t0;
    dom.statFps.textContent = elapsed > 0 ? String(Math.round(1000 / elapsed)) : '—';
    dom.statCurrentObjects.textContent = String(filtered.length);

    filtered.forEach((det) => {
      appendLog('Gambar', '—', det.class, det.score, 'Deteksi');
    });
  }

  // =========================================================
  // Loop Inferensi Real-Time (Webcam & Video)
  // =========================================================
  function runVideoDetectionLoop() {
    if (state.rafId !== null) return;

    const loop = async () => {
      if (state.mode === 'image') {
        stopDetectionLoop();
        return;
      }

      const video = dom.videoEl;
      const isPlaying = !video.paused && !video.ended && video.readyState >= 2;

      if (!isPlaying) {
        state.rafId = requestAnimationFrame(loop);
        return;
      }

      if (
        dom.canvas.width !== video.videoWidth ||
        dom.canvas.height !== video.videoHeight
      ) {
        syncCanvasSize(video.videoWidth, video.videoHeight);
      }

      if (!state.isInferencing && state.model) {
        state.isInferencing = true;
        try {
          const vw = video.videoWidth;
          const vh = video.videoHeight;
          const maxInferW = isMobileDevice ? 320 : 480;
          const inferW = Math.min(vw, maxInferW);
          const inferH = Math.max(1, Math.round((vh / vw) * inferW));

          if (inferCanvas.width !== inferW || inferCanvas.height !== inferH) {
            inferCanvas.width = inferW;
            inferCanvas.height = inferH;
          }
          inferCtx.drawImage(video, 0, 0, inferW, inferH);

          const rawPredictions = await state.model.detect(
            inferCanvas,
            20,
            state.confidenceThreshold
          );
          const sx = vw / inferW;
          const sy = vh / inferH;
          const predictions = rawPredictions.map((p) => ({
            ...p,
            bbox: [p.bbox[0] * sx, p.bbox[1] * sy, p.bbox[2] * sx, p.bbox[3] * sy],
          }));
          const filtered = filterPredictions(predictions);

          const { tracks, crossingEvents } = state.tracker.update(
            filtered,
            dom.canvas.width,
            dom.canvas.height
          );
          state.latestTracks = tracks;

          renderTrackingFrame(tracks);
          updateMetricsAndLogs(tracks, crossingEvents);
        } catch (err) {
          console.error('Error inferensi frame:', err);
        } finally {
          state.isInferencing = false;
        }
      }

      if (state.mode !== 'image' && (state.stream || (!video.paused && !video.ended))) {
        state.rafId = requestAnimationFrame(loop);
      } else {
        state.rafId = null;
      }
    };

    state.rafId = requestAnimationFrame(loop);
  }

  function syncCanvasSize(width, height) {
    if (!width || !height) return;
    dom.canvas.width = width;
    dom.canvas.height = height;
    dom.resolutionInfoText.textContent = `Resolusi: ${width} × ${height}`;
  }

  function filterPredictions(predictions) {
    return predictions.filter((p) => {
      if (p.score < state.confidenceThreshold) return false;
      if (state.classFilter !== 'all' && p.class !== state.classFilter) return false;
      return true;
    });
  }

  // =========================================================
  // Rendering Canvas Overlay
  // =========================================================
  function renderTrackingFrame(tracks) {
    clearCanvas();
    if (state.showVirtualLine) {
      drawVirtualLine();
    }
    tracks.forEach((track) => drawTrackObject(track));
  }

  function getCanvasScale() {
    return Math.max(1, Math.min(3, dom.canvas.width / 640));
  }

  function drawDetectionLabel(x, y, label, color) {
    const scale = getCanvasScale();
    const fontSize = Math.round(15 * scale);
    const padX = Math.round(8 * scale);
    const pillH = Math.round(fontSize * 1.45);

    ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", sans-serif`;
    const textWidth = ctx.measureText(label).width;
    const pillW = textWidth + padX * 2;
    const pillX = Math.max(0, Math.min(x, dom.canvas.width - pillW));
    const pillY = y >= pillH ? y - pillH : y;

    ctx.fillStyle = color;
    ctx.fillRect(pillX, pillY, pillW, pillH);

    ctx.fillStyle = '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, pillX + padX, pillY + pillH / 2);
  }

  function drawVirtualLine() {
    const w = dom.canvas.width;
    const h = dom.canvas.height;
    const lineY = Math.round(h * state.tracker.lineRatio);
    const scale = getCanvasScale();
    const fontSize = Math.round(15 * scale);

    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([12, 8]);
    ctx.lineWidth = Math.max(2.5, Math.round(2.5 * scale));
    ctx.strokeStyle = '#2563EB';
    ctx.moveTo(0, lineY);
    ctx.lineTo(w, lineY);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", sans-serif`;
    ctx.fillStyle = '#059669';
    ctx.fillText('IN (Atas → Bawah)', 14, Math.max(fontSize + 8, lineY - 12));

    ctx.fillStyle = '#E11D48';
    ctx.fillText('OUT (Bawah → Atas)', 14, Math.min(h - 12, lineY + fontSize + 10));
    ctx.restore();
  }

  function drawTrackObject(track) {
    const [x, y, w, h] = track.bbox;
    const color = getClassColor(track.class);
    const scale = getCanvasScale();
    const strokeW = Math.max(2.5, Math.round(2.5 * scale));

    ctx.save();

    if (state.showMotionTrail && track.trail.length > 1) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = strokeW;
      ctx.globalAlpha = 0.8;
      ctx.moveTo(track.trail[0].x, track.trail[0].y);
      for (let i = 1; i < track.trail.length; i++) {
        ctx.lineTo(track.trail[i].x, track.trail[i].y);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = strokeW;
    ctx.strokeRect(x, y, w, h);

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(track.centroid.x, track.centroid.y, Math.max(4, Math.round(4 * scale)), 0, Math.PI * 2);
    ctx.fill();

    const label = `#${track.id} ${track.class} ${Math.round(track.score * 100)}%`;
    drawDetectionLabel(x, y, label, color);

    ctx.restore();
  }

  function drawStaticDetections(detections) {
    const scale = getCanvasScale();
    const strokeW = Math.max(2.5, Math.round(2.5 * scale));

    detections.forEach((det) => {
      const [x, y, w, h] = det.bbox;
      const color = getClassColor(det.class);

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = strokeW;
      ctx.strokeRect(x, y, w, h);

      const label = `${det.class} ${Math.round(det.score * 100)}%`;
      drawDetectionLabel(x, y, label, color);
      ctx.restore();
    });
  }

  // =========================================================
  // Metrik, Log, Export CSV & Simpan PNG
  // =========================================================
  function updateMetricsAndLogs(tracks, crossingEvents) {
    const now = performance.now();
    const dt = now - state.lastFrameTime;
    state.lastFrameTime = now;
    if (dt > 0) {
      const instFps = 1000 / dt;
      state.fpsSamples.push(instFps);
      if (state.fpsSamples.length > 10) state.fpsSamples.shift();
      const avgFps = state.fpsSamples.reduce((a, b) => a + b, 0) / state.fpsSamples.length;
      dom.statFps.textContent = String(Math.round(avgFps));
    }

    dom.statCurrentObjects.textContent = String(tracks.length);
    updateCounterDisplay();

    const modeLabel = state.mode === 'webcam' ? 'Webcam' : 'Video';

    tracks.forEach((track) => {
      if (!state.loggedTrackIds.has(track.id)) {
        state.loggedTrackIds.add(track.id);
        appendLog(modeLabel, `#${track.id}`, track.class, track.score, 'Tracking');
      }
    });

    crossingEvents.forEach((evt) => {
      appendLog(modeLabel, `#${evt.id}`, evt.class, evt.score, evt.direction);
    });
  }

  function updateCounterDisplay() {
    if (state.mode === 'image') {
      dom.statInCount.textContent = '—';
      dom.statOutCount.textContent = '—';
    } else {
      dom.statInCount.textContent = String(state.tracker.inCount);
      dom.statOutCount.textContent = String(state.tracker.outCount);
    }
  }

  function appendLog(mode, id, className, score, event) {
    const now = new Date();
    const timestamp = now.toLocaleTimeString('id-ID', { hour12: false });
    const confidencePct = Math.round(score * 100);

    const entry = {
      timestamp,
      mode,
      id,
      className,
      confidence: confidencePct,
      event,
    };
    state.logs.unshift(entry);
    dom.logCountBadge.textContent = `${state.logs.length} entri`;

    if (dom.emptyLogRow) {
      dom.emptyLogRow.remove();
      dom.emptyLogRow = null;
    }

    const row = document.createElement('tr');
    let pillClass = 'event-static';
    if (event === 'IN') pillClass = 'event-in';
    else if (event === 'OUT') pillClass = 'event-out';
    else if (event === 'Tracking') pillClass = 'event-track';

    row.innerHTML = `
      <td class="mono-muted">${entry.timestamp}</td>
      <td>${entry.mode}</td>
      <td class="mono-muted">${entry.id}</td>
      <td style="text-transform: capitalize; font-weight: 500;">${entry.className}</td>
      <td class="mono-muted">${entry.confidence}%</td>
      <td><span class="event-pill ${pillClass}">${entry.event}</span></td>
    `;

    dom.logTableBody.prepend(row);
    while (dom.logTableBody.children.length > 100) {
      dom.logTableBody.removeChild(dom.logTableBody.lastChild);
    }
  }

  function exportCsv() {
    if (state.logs.length === 0) {
      alert('Belum ada data log untuk diekspor.');
      return;
    }

    const header = ['Waktu', 'Mode', 'Tracking ID', 'Kelas Objek', 'Confidence (%)', 'Event'];
    const rows = state.logs.map((item) => [
      item.timestamp,
      item.mode,
      item.id,
      item.className,
      item.confidence,
      item.event,
    ]);

    const csvContent =
      '\uFEFF' +
      [header, ...rows]
        .map((r) => r.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(','))
        .join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `visiontrack_log_${Date.now()}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function saveScreenshotPng() {
    if (dom.mediaStage.classList.contains('is-hidden')) {
      alert('Belum ada media aktif untuk disimpan sebagai PNG.');
      return;
    }

    const offscreen = document.createElement('canvas');
    offscreen.width = dom.canvas.width;
    offscreen.height = dom.canvas.height;
    const offCtx = offscreen.getContext('2d');

    const mediaSource = state.mode === 'image' ? dom.imageEl : dom.videoEl;
    offCtx.drawImage(mediaSource, 0, 0, offscreen.width, offscreen.height);
    offCtx.drawImage(dom.canvas, 0, 0, offscreen.width, offscreen.height);

    const dataUrl = offscreen.toDataURL('image/png');
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = `visiontrack_capture_${Date.now()}.png`;
    link.click();
  }

  function resetAll() {
    state.tracker.reset();
    state.loggedTrackIds.clear();
    state.latestTracks = [];
    state.logs = [];
    dom.logCountBadge.textContent = '0 entri';
    dom.statCurrentObjects.textContent = '0';
    updateCounterDisplay();

    dom.logTableBody.innerHTML = `
      <tr id="emptyLogRow">
        <td colspan="6" class="empty-row">
          Belum ada data deteksi. Jalankan kamera, unggah video, atau unggah gambar untuk memulai.
        </td>
      </tr>
    `;
    dom.emptyLogRow = document.getElementById('emptyLogRow');

    if (state.mode === 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
      detectStaticImage();
    } else {
      clearCanvas();
      if (state.mode !== 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
        drawVirtualLine();
      }
    }
  }

  // =========================================================
  // Event Listeners
  // =========================================================
  function bindEvents() {
    dom.modeTabs.forEach((tab) => {
      tab.addEventListener('click', () => switchMode(tab.dataset.mode));
    });

    dom.btnToggleCamera.addEventListener('click', toggleWebcam);
    dom.btnSwitchCamera.addEventListener('click', switchCameraFacing);
    dom.videoFileInput.addEventListener('change', handleVideoUpload);
    dom.imageFileInput.addEventListener('change', handleImageUpload);

    dom.confidenceSlider.addEventListener('input', (e) => {
      state.confidenceThreshold = parseFloat(e.target.value);
      dom.confidenceValue.textContent = state.confidenceThreshold.toFixed(2);
      if (state.mode === 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
        detectStaticImage();
      }
    });

    dom.classFilterSelect.addEventListener('change', (e) => {
      state.classFilter = e.target.value;
      if (state.mode === 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
        detectStaticImage();
      }
    });

    dom.modelBaseSelect.addEventListener('change', async (e) => {
      const nextBase = e.target.value;
      try {
        await loadModelBase(nextBase);
        if (state.mode === 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
          detectStaticImage();
        }
      } catch (err) {
        console.error('Gagal mengganti model:', err);
        alert('Gagal memuat mode model yang dipilih. Periksa koneksi internet Anda.');
      }
    });

    dom.toggleMotionTrail.addEventListener('change', (e) => {
      state.showMotionTrail = e.target.checked;
      if (state.mode !== 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
        renderTrackingFrame(state.latestTracks);
      }
    });

    dom.toggleVirtualLine.addEventListener('change', (e) => {
      state.showVirtualLine = e.target.checked;
      if (state.mode !== 'image' && !dom.mediaStage.classList.contains('is-hidden')) {
        renderTrackingFrame(state.latestTracks);
      }
    });

    dom.btnResetAll.addEventListener('click', resetAll);
    dom.btnExportCsv.addEventListener('click', exportCsv);
    dom.btnScreenshot.addEventListener('click', saveScreenshotPng);
  }

  bindEvents();
  initModel();
})();
