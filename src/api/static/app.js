/* Archery Scoring AI — frontend logic */
(() => {
  'use strict';

  // ---------- DOM ----------
  const $ = (sel) => document.querySelector(sel);
  const dropzone   = $('#dropzone');
  const fileInput  = $('#fileInput');
  const webcamBtn  = $('#webcamBtn');
  const webcamPanel= $('#webcamPanel');
  const video      = $('#video');
  const canvas     = $('#canvas');
  const snapBtn    = $('#snapBtn');
  const camStopBtn = $('#camStopBtn');
  const confInput  = $('#confInput');
  const confValue  = $('#confValue');
  const scoreBtn   = $('#scoreBtn');
  const errorBox   = $('#errorBox');
  const emptyState = $('#emptyState');
  const result     = $('#result');
  const loading    = $('#loading');
  const totalScore = $('#totalScore');
  const bulletCount = $('#bulletCount');
  const backendDev = $('#backendDevice');
  const elapsedMs  = $('#elapsedMs');
  const annotated  = $('#annotatedImg');
  const bulletList  = $('#bulletList');
  const statusDot  = $('#statusDot');
  const statusText = $('#statusText');

  // ---------- State ----------
  let currentFile = null;
  let stream = null;

  // ---------- Utilities ----------
  const show = (el) => el.classList.remove('hidden');
  const hide = (el) => el.classList.add('hidden');

  const setError = (msg) => {
    if (!msg) { hide(errorBox); errorBox.textContent = ''; return; }
    errorBox.textContent = msg;
    show(errorBox);
  };

  const scoreColor = (s) => {
    if (s <= 0) return '#a0a0a0';
    const ring = Math.max(1, Math.min(10, Math.round(s)));
    return {
      10: '#facc15', 9: '#facc15',
      8: '#ef4444', 7: '#ef4444',
      6: '#3b82f6', 5: '#3b82f6',
      4: '#1a1a1a', 3: '#1a1a1a',
      2: '#e5e7eb', 1: '#e5e7eb',
    }[ring];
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

  // ---------- File / dropzone handling ----------
  const setFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please drop an image file (jpg or png).');
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setError('File too large (max 20 MB).');
      return;
    }
    setError(null);
    currentFile = file;

    // Show a tiny preview inside the dropzone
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
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      setFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length) setFile(e.target.files[0]);
  });

  // ---------- Webcam handling ----------
  webcamBtn.addEventListener('click', async () => {
    setError(null);
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      video.srcObject = stream;
      show(webcamPanel);
      snapBtn.disabled = false;
    } catch (e) {
      setError(`Could not start webcam: ${e.message}`);
    }
  });
  camStopBtn.addEventListener('click', stopWebcam);

  function stopWebcam() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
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
      const file = new File([blob], `webcam_${Date.now()}.jpg`, { type: 'image/jpeg' });
      setFile(file);
    }, 'image/jpeg', 0.92);
    stopWebcam();
  });

  // ---------- Confidence slider ----------
  confInput.addEventListener('input', () => {
    confValue.textContent = parseFloat(confInput.value).toFixed(2);
  });

  // ---------- Score ----------
  scoreBtn.addEventListener('click', score);

  async function score() {
    if (!currentFile) { setError('No image selected.'); return; }
    setError(null);
    scoreBtn.disabled = true;
    hide(emptyState); hide(result); show(loading);

    const t0 = performance.now();
    const fd = new FormData();
    fd.append('file', currentFile);
    fd.append('conf', confInput.value);

    try {
      const r = await fetch('/score', { method: 'POST', body: fd });
      if (!r.ok) {
        const txt = await r.text();
        throw new Error(`HTTP ${r.status}: ${txt.slice(0, 200)}`);
      }
      const j = await r.json();
      renderResult(j, performance.now() - t0);
    } catch (e) {
      setError(e.message);
      show(emptyState);
    } finally {
      hide(loading);
      scoreBtn.disabled = false;
    }
  }

  function renderResult(j, ms) {
    totalScore.textContent = (j.total_score ?? 0).toFixed(2);
    bulletCount.textContent  = j.bullets_detected ?? 0;
    elapsedMs.textContent   = `${Math.round(ms)} ms`;

    // Annotated image (cache-bust so re-scoring always reloads)
    if (j.annotated_image_url) {
      annotated.src = j.annotated_image_url + '?t=' + Date.now();
    }

    // Per-bullet chips
    bulletList.innerHTML = '';
    const bullets = j.bullets || [];
    if (bullets.length === 0) {
      bulletList.innerHTML = '<div class="bullet-chip miss"><span class="bullet-no">no bullets detected</span></div>';
    } else {
      bullets.forEach((a) => {
        const chip = document.createElement('div');
        chip.className = 'bullet-chip' + (a.score <= 0 ? ' miss' : '');
        chip.innerHTML = `
          <span class="swatch" style="background:${scoreColor(a.score)}"></span>
          <span class="bullet-no">#${a.bullet_id + 1}</span>
          <b>${(a.score ?? 0).toFixed(2)}</b>
          <span style="color:var(--text-dim);font-size:11px">(${a.x},${a.y})</span>
        `;
        bulletList.appendChild(chip);
      });
    }

    show(result);
  }
})();
