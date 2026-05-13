<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Digit Recognition · Deep Learning</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;700;800&display=swap" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:       #0a0a0f;
    --surface:  #12121a;
    --border:   #1e1e2e;
    --accent:   #00d4aa;
    --accent2:  #7c6aff;
    --text:     #e8e8f0;
    --muted:    #6b6b82;
    --danger:   #ff6b6b;
    --mono:     'DM Mono', monospace;
    --display:  'Syne', sans-serif;
  }

  html, body { height: 100%; background: var(--bg); color: var(--text); font-family: var(--mono); }

  /* ── Grid noise texture ── */
  body::before {
    content: '';
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background-image:
      linear-gradient(rgba(0,212,170,.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,212,170,.03) 1px, transparent 1px);
    background-size: 40px 40px;
  }

  .container {
    position: relative; z-index: 1;
    max-width: 960px; margin: 0 auto; padding: 2rem 1.5rem;
    min-height: 100vh; display: flex; flex-direction: column;
  }

  /* ── Header ── */
  header { margin-bottom: 2.5rem; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 10px; letter-spacing: .12em; text-transform: uppercase;
    color: var(--accent); border: 1px solid rgba(0,212,170,.25);
    border-radius: 20px; padding: 4px 12px; margin-bottom: 1rem;
  }
  .badge::before { content: ''; width: 6px; height: 6px; border-radius: 50%; background: var(--accent); animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.4;transform:scale(.8)} }

  h1 {
    font-family: var(--display); font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 800; line-height: 1.05; letter-spacing: -.02em;
    background: linear-gradient(135deg, #fff 0%, var(--accent) 60%, var(--accent2) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .subtitle { font-size: 13px; color: var(--muted); margin-top: .5rem; }

  /* ── Main layout ── */
  .main-grid {
    display: grid;
    grid-template-columns: 280px 1fr;
    gap: 1.5rem;
    flex: 1;
  }
  @media (max-width: 680px) {
    .main-grid { grid-template-columns: 1fr; }
  }

  /* ── Panel ── */
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
  }
  .panel-header {
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    font-size: 10px; letter-spacing: .1em; text-transform: uppercase;
    color: var(--muted); display: flex; align-items: center; gap: 8px;
  }
  .panel-body { padding: 18px; }

  /* ── Canvas ── */
  #drawCanvas {
    display: block;
    background: #050508;
    border: 1px solid var(--border);
    border-radius: 10px;
    cursor: crosshair;
    touch-action: none;
    width: 244px; height: 244px;
  }

  .brush-row {
    display: flex; align-items: center; gap: 10px;
    margin-top: 12px; font-size: 11px; color: var(--muted);
  }
  input[type=range] {
    flex: 1; accent-color: var(--accent); cursor: pointer;
  }
  #brushSize { color: var(--accent); font-weight: 500; min-width: 24px; }

  .btn-row { display: flex; gap: 8px; margin-top: 14px; }
  button {
    flex: 1; padding: 9px 0; border: 1px solid var(--border);
    border-radius: 8px; background: transparent; color: var(--text);
    font-family: var(--mono); font-size: 12px; cursor: pointer;
    transition: all .15s;
  }
  button:hover { border-color: var(--muted); background: rgba(255,255,255,.04); }
  .btn-predict {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    background: rgba(0,212,170,.08) !important;
  }
  .btn-predict:hover { background: rgba(0,212,170,.15) !important; }
  .btn-predict:active { transform: scale(.98); }

  /* ── Result Panel ── */
  .digit-display {
    font-family: var(--display); font-size: 96px; font-weight: 800;
    line-height: 1; text-align: center; padding: 1.5rem 0;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    min-height: 160px; display: flex; align-items: center; justify-content: center;
    transition: all .3s;
  }
  .digit-placeholder {
    font-family: var(--mono); font-size: 14px; font-weight: 400;
    color: var(--muted); -webkit-text-fill-color: var(--muted);
    text-align: center;
  }

  .conf-label {
    font-size: 11px; color: var(--muted); letter-spacing: .06em;
    text-transform: uppercase; margin-bottom: 6px;
    display: flex; justify-content: space-between;
  }
  .conf-bar {
    height: 3px; background: var(--border); border-radius: 2px;
    margin-bottom: 16px; overflow: hidden;
  }
  .conf-fill {
    height: 100%; border-radius: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    transition: width .5s cubic-bezier(.16,1,.3,1);
  }

  /* ── Probability grid ── */
  .prob-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;
    margin-top: 1rem;
  }
  .prob-cell {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 6px; text-align: center;
    transition: border-color .3s;
  }
  .prob-cell.active { border-color: var(--accent); }
  .prob-cell .pc-digit {
    font-family: var(--display); font-size: 22px; font-weight: 700;
    color: var(--text); display: block; margin-bottom: 3px;
    transition: color .3s;
  }
  .prob-cell.active .pc-digit { color: var(--accent); }
  .prob-cell .pc-val {
    font-size: 10px; color: var(--muted);
  }
  .prob-cell.active .pc-val { color: var(--accent); }

  /* ── Stats strip ── */
  .stats-strip {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 1px; background: var(--border); border-radius: 12px;
    overflow: hidden; margin-top: 1.5rem;
  }
  .stat-cell {
    background: var(--surface); padding: 14px;
    text-align: center;
  }
  .stat-val { font-family: var(--display); font-size: 22px; font-weight: 700; color: var(--text); }
  .stat-label { font-size: 10px; color: var(--muted); letter-spacing: .06em; text-transform: uppercase; margin-top: 2px; }

  /* ── Loading state ── */
  .loading { text-align: center; padding: 2rem 0; color: var(--muted); font-size: 13px; }
  .spinner {
    width: 24px; height: 24px; border: 2px solid var(--border);
    border-top-color: var(--accent); border-radius: 50%;
    animation: spin .7s linear infinite; margin: 0 auto 12px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── Error ── */
  .error-msg {
    background: rgba(255,107,107,.08); border: 1px solid rgba(255,107,107,.3);
    border-radius: 8px; padding: 12px 16px; font-size: 12px;
    color: var(--danger); margin-top: 12px; display: none;
  }

  footer {
    margin-top: 2rem; text-align: center;
    font-size: 11px; color: var(--muted); letter-spacing: .06em;
  }
  footer a { color: var(--accent); text-decoration: none; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="badge">Deep Learning · MNIST CNN</div>
    <h1>Digit<br>Recognition</h1>
    <p class="subtitle">Draw any digit (0–9) and the CNN predicts it in real time.</p>
  </header>

  <div class="main-grid">

    <!-- Left: Draw Panel -->
    <div>
      <div class="panel">
        <div class="panel-header">✏ draw pad</div>
        <div class="panel-body">
          <canvas id="drawCanvas" width="244" height="244"></canvas>
          <div class="brush-row">
            <span>Brush</span>
            <input type="range" id="brushRange" min="8" max="30" value="16" oninput="updateBrush(this.value)">
            <span id="brushSize">16px</span>
          </div>
          <div class="btn-row">
            <button onclick="clearCanvas()">⟳ Clear</button>
            <button class="btn-predict" onclick="predict()">▶ Predict</button>
          </div>
        </div>
      </div>

      <div class="stats-strip" style="margin-top:1rem;">
        <div class="stat-cell">
          <div class="stat-val" id="totalPreds">0</div>
          <div class="stat-label">predictions</div>
        </div>
        <div class="stat-cell">
          <div class="stat-val" id="avgConf">—</div>
          <div class="stat-label">avg confidence</div>
        </div>
        <div class="stat-cell">
          <div class="stat-val" id="lastTime">—</div>
          <div class="stat-label">last ms</div>
        </div>
      </div>
    </div>

    <!-- Right: Result Panel -->
    <div class="panel">
      <div class="panel-header">◈ prediction output</div>
      <div class="panel-body">
        <div class="digit-display" id="digitDisplay">
          <span class="digit-placeholder">draw &amp; predict</span>
        </div>

        <div id="confSection" style="display:none;">
          <div class="conf-label">
            <span>Confidence</span>
            <span id="confValue">0%</span>
          </div>
          <div class="conf-bar"><div class="conf-fill" id="confBar" style="width:0%"></div></div>
        </div>

        <div id="loadingState" class="loading" style="display:none;">
          <div class="spinner"></div>
          Analyzing digit...
        </div>

        <div class="error-msg" id="errorMsg"></div>

        <div id="probGrid" class="prob-grid">
          <!-- 10 cells rendered by JS -->
        </div>
      </div>
    </div>
  </div>

  <footer>
    Built with TensorFlow · Keras · Flask ·
    <a href="https://github.com/topics/handwritten-digit-recognition" target="_blank">GitHub Projects ↗</a>
  </footer>
</div>

<script>
const canvas  = document.getElementById('drawCanvas');
const ctx     = canvas.getContext('2d');
let drawing   = false;
let brushSize = 16;
let totalPreds = 0;
let totalConf  = 0;

// Init canvas
ctx.fillStyle = '#050508';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = '#ffffff';
ctx.lineWidth   = brushSize;
ctx.lineCap     = 'round';
ctx.lineJoin    = 'round';

// Init prob grid
const probGrid = document.getElementById('probGrid');
for (let i = 0; i < 10; i++) {
  probGrid.innerHTML += `
    <div class="prob-cell" id="cell-${i}">
      <span class="pc-digit">${i}</span>
      <span class="pc-val" id="pv-${i}">—</span>
    </div>`;
}

function updateBrush(val) {
  brushSize = +val;
  ctx.lineWidth = brushSize;
  document.getElementById('brushSize').textContent = val + 'px';
}

function getPos(e) {
  const r = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / r.width;
  const scaleY = canvas.height / r.height;
  if (e.touches) return {
    x: (e.touches[0].clientX - r.left) * scaleX,
    y: (e.touches[0].clientY - r.top)  * scaleY
  };
  return {
    x: (e.clientX - r.left) * scaleX,
    y: (e.clientY - r.top)  * scaleY
  };
}

canvas.addEventListener('mousedown',  e => { drawing=true; ctx.beginPath(); const p=getPos(e); ctx.moveTo(p.x,p.y); });
canvas.addEventListener('mousemove',  e => { if(!drawing) return; const p=getPos(e); ctx.lineTo(p.x,p.y); ctx.stroke(); ctx.beginPath(); ctx.moveTo(p.x,p.y); });
canvas.addEventListener('mouseup',    () => drawing=false);
canvas.addEventListener('mouseleave', () => drawing=false);
canvas.addEventListener('touchstart', e => { e.preventDefault(); drawing=true; ctx.beginPath(); const p=getPos(e); ctx.moveTo(p.x,p.y); });
canvas.addEventListener('touchmove',  e => { e.preventDefault(); if(!drawing) return; const p=getPos(e); ctx.lineTo(p.x,p.y); ctx.stroke(); ctx.beginPath(); ctx.moveTo(p.x,p.y); });
canvas.addEventListener('touchend',   () => drawing=false);

function clearCanvas() {
  ctx.fillStyle = '#050508';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('digitDisplay').innerHTML = '<span class="digit-placeholder">draw &amp; predict</span>';
  document.getElementById('confSection').style.display = 'none';
  document.getElementById('errorMsg').style.display = 'none';
  for (let i = 0; i < 10; i++) {
    document.getElementById(`cell-${i}`).classList.remove('active');
    document.getElementById(`pv-${i}`).textContent = '—';
  }
}

async function predict() {
  const imageData = canvas.toDataURL('image/png');
  const display   = document.getElementById('digitDisplay');
  const loading   = document.getElementById('loadingState');
  const errMsg    = document.getElementById('errorMsg');
  const confSec   = document.getElementById('confSection');

  display.innerHTML = '';
  loading.style.display = 'block';
  errMsg.style.display  = 'none';
  confSec.style.display = 'none';

  const t0 = performance.now();

  try {
    const res = await fetch('/predict', {
      method:  'POST',
      headers: {'Content-Type': 'application/json'},
      body:    JSON.stringify({ image: imageData })
    });
    const data = await res.json();
    const ms   = Math.round(performance.now() - t0);

    loading.style.display = 'none';

    if (data.error) {
      errMsg.textContent    = '⚠ ' + data.error;
      errMsg.style.display  = 'block';
      display.innerHTML     = '<span class="digit-placeholder">error</span>';
      return;
    }

    // Show predicted digit
    display.innerHTML = data.digit;

    // Confidence bar
    confSec.style.display = 'block';
    document.getElementById('confValue').textContent = data.confidence.toFixed(1) + '%';
    document.getElementById('confBar').style.width   = data.confidence + '%';

    // Probability grid
    if (data.all_probs) {
      for (let i = 0; i < 10; i++) {
        const cell = document.getElementById(`cell-${i}`);
        const pv   = document.getElementById(`pv-${i}`);
        const prob = data.all_probs[i];
        cell.classList.toggle('active', i === data.digit);
        pv.textContent = prob >= 1 ? prob.toFixed(0) + '%' : prob.toFixed(1) + '%';
      }
    }

    // Stats
    totalPreds++;
    totalConf += data.confidence;
    document.getElementById('totalPreds').textContent = totalPreds;
    document.getElementById('avgConf').textContent    = (totalConf / totalPreds).toFixed(0) + '%';
    document.getElementById('lastTime').textContent   = ms + 'ms';

  } catch (err) {
    loading.style.display = 'none';
    errMsg.textContent    = '⚠ ' + err.message;
    errMsg.style.display  = 'block';
    display.innerHTML     = '<span class="digit-placeholder">error</span>';
  }
}

// Allow Enter key to predict
document.addEventListener('keydown', e => { if (e.key === 'Enter') predict(); });
</script>
</body>
</html>
