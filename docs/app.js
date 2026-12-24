const MODELS = [
  { id: 'M1_control',  title: 'M1 control',   blurb: 'Smooth random functions only (tanh, relu, gelu).' },
  { id: 'M2_periodic', title: 'M2 + periodic', blurb: 'Prior also contains sin, sawtooth and triangle waves.' },
  { id: 'M3_steps',    title: 'M3 + steps',    blurb: 'Prior also contains thresholds, staircases and |x| (tree-like).' },
  { id: 'M4_missing',  title: 'M4 + missing',  blurb: 'Prior has empty cells; model gets "was missing" columns.' },
];
const A = [79, 124, 255], B = [255, 107, 74], MID = [28, 32, 51];
const lerp = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const pColor = p => (p < 0.5 ? lerp(A, MID, p * 2) : lerp(MID, B, (p - 0.5) * 2)).map(Math.round);

const state = { pts: [], mode: 'A', job: 0, attn: true };
const panels = [];
const mulberry = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

// ---------- presets (all in [0,1]^2)
const PRESETS = {
  moons: r => Array.from({ length: 70 }, (_, i) => { const c = i % 2, t = r() * Math.PI;
    const X = c ? 1 - Math.cos(t) : Math.cos(t), Y = c ? 0.5 - Math.sin(t) : Math.sin(t);
    return { x: (X + 1) / 3 + 0.03 * (r() - .5) * 2, y: (Y + 0.5) / 1.5 + 0.03 * (r() - .5) * 2, c }; }),
  circles: r => Array.from({ length: 70 }, (_, i) => { const c = i % 2, a = r() * 6.283, rad = (c ? 0.17 : 0.36) + 0.02 * (r() - .5) * 4;
    return { x: 0.5 + rad * Math.cos(a), y: 0.5 + rad * Math.sin(a), c }; }),
  xor: r => Array.from({ length: 60 }, () => { const x = r(), y = r(); return { x, y, c: (x > .5) !== (y > .5) ? 1 : 0 }; }),
  checkerboard: r => Array.from({ length: 80 }, () => { const x = r(), y = r(); return { x, y, c: (Math.floor(x * 4) + Math.floor(y * 4)) % 2 }; }),
  stripes: r => Array.from({ length: 70 }, () => { const x = r(), y = r(); return { x, y, c: Math.floor(x * 6) % 2 }; }),
  spiral: r => Array.from({ length: 80 }, (_, i) => { const c = i % 2, t = Math.sqrt(r()) * 3 * Math.PI, a = t + Math.PI * c, rad = t / (3 * Math.PI) * 0.42;
    return { x: 0.5 + rad * Math.cos(a) + 0.01 * r(), y: 0.5 + rad * Math.sin(a) + 0.01 * r(), c }; }),
};
const sel = document.getElementById('preset');
for (const k of Object.keys(PRESETS)) sel.add(new Option(k, k));
sel.onchange = () => { if (!sel.value) return; state.pts = PRESETS[sel.value](mulberry(Date.now() & 0xffff)).map(p => ({ ...p, mx: false, my: false })); sel.value = ''; refresh(); };
document.getElementById('clear').onclick = () => { state.pts = []; refresh(); };
document.getElementById('attn').onchange = e => { state.attn = e.target.checked; redraw(); };
document.querySelectorAll('input[name=mode]').forEach(el => el.onchange = () => { state.mode = el.value; });

// ---------- panels + workers
const grid = document.getElementById('grid');
for (const m of MODELS) {
  const card = document.createElement('div'); card.className = 'card';
  card.innerHTML = `<h3>${m.title}</h3><p>${m.blurb}</p><canvas width="440" height="440"></canvas><div class="ms">loading model…</div>`;
  grid.appendChild(card);
  const canvas = card.querySelector('canvas'), msEl = card.querySelector('.ms');
  const worker = new Worker('worker.js', { type: 'module' });
  const panel = { m, canvas, ctx: canvas.getContext('2d'), msEl, worker, heat: null, res: 0, hover: null, attn: null, ready: false, attnJob: 0, lastAttn: 0 };
  panels.push(panel);
  worker.postMessage({ type: 'init', id: m.id });
  worker.onmessage = ev => {
    const d = ev.data;
    if (d.type === 'ready') { panel.ready = true; msEl.textContent = 'ready'; refresh(); }
    if (d.type === 'grid' && d.job === state.job) { panel.heat = d.p; panel.res = d.res; msEl.textContent = `${d.res}x${d.res} map in ${Math.round(d.ms)} ms`; draw(panel); if (d.res < FINE) request(panel, FINE, state.job); }
    if (d.type === 'attn' && d.job === panel.attnJob) { panel.attn = d.attn; draw(panel); }
  };
  canvas.addEventListener('click', e => onClick(e, panel));
  canvas.addEventListener('mousemove', e => onMove(e, panel));
  canvas.addEventListener('mouseleave', () => { panel.hover = null; panel.attn = null; draw(panel); });
}
const COARSE = 16, FINE = 36;

function pos(e, panel) {
  const r = panel.canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: 1 - (e.clientY - r.top) / r.height, r };
}
function nearest(x, y, r) {
  let best = -1, bd = (12 / r.width) ** 2;
  state.pts.forEach((p, i) => { const d = (p.x - x) ** 2 + (p.y - y) ** 2; if (d < bd) { bd = d; best = i; } });
  return best;
}
function onClick(e, panel) {
  const { x, y, r } = pos(e, panel), mode = state.mode;
  if (mode === 'A' || mode === 'B') state.pts.push({ x, y, c: mode === 'B' ? 1 : 0, mx: false, my: false });
  else { const i = nearest(x, y, r); if (i < 0) return; if (mode === 'erase') state.pts.splice(i, 1); else if (mode === 'hidex') state.pts[i].mx = !state.pts[i].mx; else state.pts[i].my = !state.pts[i].my; }
  refresh();
}
function onMove(e, panel) {
  if (!state.attn) return;
  const { x, y } = pos(e, panel);
  panel.hover = { x, y };
  const now = performance.now();
  if (now - panel.lastAttn > 90 && inputs()) {
    panel.lastAttn = now; panel.attnJob++;
    const { Xtr, ytr } = inputs();
    panel.worker.postMessage({ type: 'attn', job: panel.attnJob, Xtr, ytr, q: [x, y] });
  }
  draw(panel);
}

// ---------- inference requests
function inputs() {
  const pts = state.pts;
  if (pts.length < 4 || !pts.some(p => p.c === 0) || !pts.some(p => p.c === 1)) return null;
  const Xtr = new Float32Array(pts.length * 2), ytr = new Float32Array(pts.length);
  pts.forEach((p, i) => { Xtr[2 * i] = p.mx ? NaN : p.x; Xtr[2 * i + 1] = p.my ? NaN : p.y; ytr[i] = p.c; });
  return { Xtr, ytr };
}
function request(panel, res, job) {
  const inp = inputs(); if (!inp || !panel.ready) return;
  panel.worker.postMessage({ type: 'grid', job, res, Xtr: inp.Xtr, ytr: inp.ytr });
}
let timer = null;
function refresh() {
  state.job++;
  if (!inputs()) panels.forEach(p => { p.heat = null; p.attn = null; });
  panels.forEach(draw);
  clearTimeout(timer);
  timer = setTimeout(() => panels.forEach(p => request(p, COARSE, state.job)), 60);
}
function redraw() { panels.forEach(draw); }

// ---------- drawing
const off = document.createElement('canvas');
function draw(panel) {
  const { ctx, canvas } = panel, W = canvas.width, Hh = canvas.height;
  ctx.clearRect(0, 0, W, Hh);
  ctx.fillStyle = '#10142a'; ctx.fillRect(0, 0, W, Hh);
  if (panel.heat) {
    const n = panel.res; off.width = off.height = n;
    const id = off.getContext('2d').createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const c = pColor(panel.heat[i]); id.data.set([c[0], c[1], c[2], 255], i * 4); }
    off.getContext('2d').putImageData(id, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, W, Hh);
  } else {
    ctx.fillStyle = '#6a739c'; ctx.font = '15px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('add dots of both classes', W / 2, Hh / 2);
  }
  const sx = x => x * W, sy = y => (1 - y) * Hh;
  const hasAttn = state.attn && panel.hover && panel.attn;
  let amax = 0; if (hasAttn) panel.attn.forEach(a => { amax = Math.max(amax, a); });
  state.pts.forEach((p, i) => {
    const col = p.c ? B : A, cs = `rgb(${col[0]},${col[1]},${col[2]})`;
    // missing coordinates: dashed line through the known coordinate, marker at the mean-fill position
    if (p.mx || p.my) {
      ctx.save(); ctx.strokeStyle = cs; ctx.globalAlpha = .55; ctx.setLineDash([5, 5]); ctx.beginPath();
      if (p.mx && !p.my) { ctx.moveTo(0, sy(p.y)); ctx.lineTo(W, sy(p.y)); }
      else if (p.my && !p.mx) { ctx.moveTo(sx(p.x), 0); ctx.lineTo(sx(p.x), Hh); }
      ctx.stroke(); ctx.restore();
    }
    if (hasAttn && amax > 0) {
      const w = panel.attn[i] / amax;
      ctx.save(); ctx.strokeStyle = '#fff'; ctx.globalAlpha = 0.15 + 0.85 * w; ctx.lineWidth = 1 + 3 * w;
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 8 + 16 * w, 0, 6.283); ctx.stroke();
      if (w > 0.25) { ctx.globalAlpha = 0.5 * w; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(sx(panel.hover.x), sy(panel.hover.y)); ctx.lineTo(sx(p.x), sy(p.y)); ctx.stroke(); }
      ctx.restore();
    }
    ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 6, 0, 6.283);
    if (p.mx || p.my) { ctx.fillStyle = '#10142a'; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = cs; ctx.stroke(); }
    else { ctx.fillStyle = cs; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff'; ctx.stroke(); }
  });
  if (state.attn && panel.hover) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(sx(panel.hover.x), sy(panel.hover.y), 4, 0, 6.283); ctx.stroke(); }
}
panels.forEach(draw);
