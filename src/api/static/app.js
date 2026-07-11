/* Archery Scoring AI — frontend logic */
(() => {
  'use strict';

  // ---------- DOM ----------
  const $ = (sel) => document.querySelector(sel);
  const dropzone    = $('#dropzone');
  const fileInput   = $('#fileInput');
  const webcamBtn   = $('#webcamBtn');
  const webcamPanel = $('#webcamPanel');
  const video       = $('#video');
  const canvas      = $('#canvas');
  const snapBtn     = $('#snapBtn');
  const camStopBtn  = $('#camStopBtn');
  const scoreBtn    = $('#scoreBtn');
  const errorBox    = $('#errorBox');
  const emptyState  = $('#emptyState');
  const result      = $('#result');
  const loading     = $('#loading');
  const totalScore  = $('#totalScore');
  const bulletCount = $('#bulletCount');
  const backendDev  = $('#backendDevice');
  const elapsedMs   = $('#elapsedMs');
  const annotated   = $('#annotatedImg');
  const bulletList  = $('#bulletList');
  const bulletScoresContainer = $('#bulletScoresContainer');
  const statusDot   = $('#statusDot');
  const statusText  = $('#statusText');
  const debugCalib  = $('#debugCalib');
  const debugCalibHint = $('#debugCalibHint');

  // ---------- State ----------
  let currentFile = null;
  let stream = null;
  let lastBullets = [];
  let overlayCanvas = null;

  // ---------- Utilities ----------
  const show = (el) => el.classList.remove('hidden');
  const hide = (el) => el.classList.add('hidden');

  const setError = (msg) => {
    if (!msg) { hide(errorBox); errorBox.textContent = ''; return; }
    errorBox.textContent = msg;
    show(errorBox);
  };

  const ringColor = (ring) => {
    const map = {
      10: '#facc15', 9: '#facc15',
      8:  '#ef4444', 7: '#ef4444',
      6:  '#3b82f6', 5: '#3b82f6',
      4:  '#444444', 3: '#444444',
      2:  '#e5e7eb', 1: '#e5e7eb',
      0:  '#6b7280',
    };
    return map[Math.max(0, Math.min(10, Math.round(ring ?? 0)))] ?? '#6b7280';
  };

  // ---------- Health check ----------
  const checkHealth = async () => {
    try {
      const r = await fetch('/health');
      const j = await r.json();
      if (j.status === 'ok') {
        statusDot.classList.add('ok'); statusDot.classList.remove('err');
        statusText.textContent = `model ready · ${j.device}`;
        backendDev.textContent = j.device;
      } else {
        statusDot.classList.add('err'); statusDot.classList.remove('ok');
        statusText.textContent = 'model not loaded';
      }
    } catch (e) {
      statusDot.classList.add('err'); statusDot.classList.remove('ok');
      statusText.textContent = 'server unreachable';
    }
  };
  checkHealth();
  setInterval(checkHealth, 15000);

  // ---------- File / dropzone ----------
  const setFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) { setError('Please drop an image file (jpg or png).'); return; }
    if (file.size > 20 * 1024 * 1024)   { setError('File too large (max 20 MB).'); return; }
    setError(null);
    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      dropzone.innerHTML = `
        <img src="${e.target.result}" class="dropzone-thumb" alt="preview" />
        <div class="dz-title">${file.name}</div>
        <div class="dz-sub">${(file.size / 1024).toFixed(1)} KB · click or drop to replace</div>
      `;
      dropzone.classList.add('has-file');
    };
    reader.readAsDataURL(file);
    scoreBtn.disabled = false;
  };

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', (e) => { if (e.target.files && e.target.files.length) setFile(e.target.files[0]); });

  // ---------- Webcam ----------
  webcamBtn.addEventListener('click', async () => {
    setError(null);
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      video.srcObject = stream;
      show(webcamPanel);
      snapBtn.disabled = false;
    } catch (e) { setError(`Could not start webcam: ${e.message}`); }
  });
  camStopBtn.addEventListener('click', stopWebcam);

  function stopWebcam() {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    video.srcObject = null;
    hide(webcamPanel);
    snapBtn.disabled = true;
  }

  snapBtn.addEventListener('click', () => {
    if (!stream) return;
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) { setError('Webcam not ready yet.'); return; }
    canvas.width = w; canvas.height = h;
    canvas.getContext('2d').drawImage(video, 0, 0, w, h);
    canvas.toBlob((blob) => {
      if (!blob) { setError('Could not capture frame.'); return; }
      setFile(new File([blob], `webcam_${Date.now()}.jpg`, { type: 'image/jpeg' }));
    }, 'image/jpeg', 0.92);
    stopWebcam();
  });



  // ---------- Debug calibration toggle ----------
  debugCalib.addEventListener('change', () => {
    if (debugCalib.checked) { show(debugCalibHint); } else { hide(debugCalibHint); }
  });

  // ---------- Score ----------
  scoreBtn.addEventListener('click', doScore);

  async function doScore() {
    if (!currentFile) { setError('No image selected.'); return; }
    setError(null);
    scoreBtn.disabled = true;
    hide(emptyState); hide(result); hide(bulletScoresContainer); show(loading);

    const t0 = performance.now();
    const fd = new FormData();
    fd.append('file', currentFile);
    fd.append('debug_calib', debugCalib.checked ? 'true' : 'false');

    try {
      const r = await fetch('/score', { method: 'POST', body: fd });
      if (!r.ok) { const txt = await r.text(); throw new Error(`HTTP ${r.status}: ${txt.slice(0, 200)}`); }
      renderResult(await r.json(), performance.now() - t0);
    } catch (e) {
      setError(e.message);
      show(emptyState);
    } finally {
      hide(loading);
      scoreBtn.disabled = false;
    }
  }

  // ---------- Hover highlight overlay ----------
  // A transparent canvas sits on top of the annotated image.
  // When a chip is hovered, a glowing ring + label is drawn at the hole's position.
  function ensureOverlay() {
    const frame = annotated.parentElement;
    if (overlayCanvas && frame.contains(overlayCanvas)) return overlayCanvas;
    overlayCanvas = document.createElement('canvas');
    overlayCanvas.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;border-radius:10px;';
    frame.style.position = 'relative';
    frame.appendChild(overlayCanvas);
    return overlayCanvas;
  }

  function clearOverlay() {
    if (!overlayCanvas) return;
    overlayCanvas.getContext('2d').clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  function highlightHole(b) {
    const oc = ensureOverlay();
    oc.width  = annotated.offsetWidth;
    oc.height = annotated.offsetHeight;
    const scaleX = annotated.offsetWidth  / (annotated.naturalWidth  || annotated.offsetWidth);
    const scaleY = annotated.offsetHeight / (annotated.naturalHeight || annotated.offsetHeight);

    const ctx = oc.getContext('2d');
    ctx.clearRect(0, 0, oc.width, oc.height);

    const cx = b.x * scaleX;
    const cy = b.y * scaleY;
    const color = ringColor(b.ring ?? 0);

    // Outer glow ring
    ctx.beginPath();
    ctx.arc(cx, cy, 22, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.shadowColor = color;
    ctx.shadowBlur = 20;
    ctx.stroke();

    // Bright inner filled dot
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 14;
    ctx.fill();

    // "#N" label next to hole
    ctx.shadowBlur = 0;
    const label = `#${b.bullet_id}`;
    ctx.font = 'bold 13px ui-sans-serif, system-ui, sans-serif';
    const tw = ctx.measureText(label).width;
    const lx = Math.min(cx + 28, oc.width - tw - 10);
    const ly = Math.max(cy - 14, 18);
    ctx.fillStyle = 'rgba(0,0,0,0.72)';
    ctx.fillRect(lx - 5, ly - 14, tw + 10, 20);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(label, lx, ly);
  }

  // ---------- Render results ----------
  function renderResult(j, ms) {
    totalScore.textContent  = (j.total_score ?? 0).toFixed(2);
    bulletCount.textContent = j.bullets_detected ?? 0;
    elapsedMs.textContent   = `${Math.round(ms)} ms`;

    if (j.annotated_image_url) {
      annotated.src = j.annotated_image_url + '?t=' + Date.now();
    }

    lastBullets = j.bullets || [];
    bulletList.innerHTML = '';

    if (lastBullets.length === 0) {
      bulletList.innerHTML = '<div class="bullet-chip miss"><span class="bullet-no">no bullets detected</span></div>';
    } else {
      lastBullets.forEach((b) => {
        const chip = document.createElement('div');
        chip.className = 'bullet-chip' + (b.score <= 0 ? ' miss' : '');
        chip.title = `Hole #${b.bullet_id} · Ring ${b.ring ?? '?'} · pixel (${b.x}, ${b.y})${b.confidence != null ? ' · conf ' + b.confidence.toFixed(2) : ''}`;

        const lowConf = b.confidence != null && b.confidence < 0.5;
        chip.innerHTML = `
          <span class="swatch" style="background:${ringColor(b.ring ?? 0)}"></span>
          <span class="bullet-no">#${b.bullet_id}</span>
          <span class="ring-label">R${b.ring ?? '?'}</span>
          <b>${(b.score ?? 0).toFixed(2)}</b>
          ${lowConf ? '<span class="low-conf" title="Low confidence — verify manually">⚠</span>' : ''}
        `;

        // Hover → glow on the image at the matching hole
        chip.addEventListener('mouseenter', () => { chip.classList.add('active'); highlightHole(b); });
        chip.addEventListener('mouseleave', () => { chip.classList.remove('active'); clearOverlay(); });
        // Click → scroll image into view, hold highlight for 1.8 s
        chip.addEventListener('click', () => {
          annotated.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          highlightHole(b);
          setTimeout(clearOverlay, 1800);
        });

        bulletList.appendChild(chip);
      });
    }

    show(result);
    show(bulletScoresContainer);
  }
})();
