// One worker per zoo model: loads weights once, answers decision-map and attention requests.
import { loadModel, predict, p1 } from './nano.js';

let model = null;

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.type === 'init') {
    model = await loadModel(`weights/${m.id}.bin`, `weights/${m.id}.json`);
    self.postMessage({ type: 'ready', id: m.id });
    return;
  }
  if (!model) return;
  if (m.type === 'grid') {                 // m.res x m.res test points spanning [0,1]^2
    const { res } = m, Xte = new Float32Array(res * res * 2);
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
      const k = (j * res + i) * 2;
      Xte[k] = (i + 0.5) / res; Xte[k + 1] = 1 - (j + 0.5) / res;
    }
    const t0 = performance.now();
    const { logits } = predict(model, m.Xtr, m.ytr, Xte, 2);
    const p = new Float32Array(res * res);
    for (let i = 0; i < p.length; i++) p[i] = p1(logits, i);
    self.postMessage({ type: 'grid', job: m.job, res, p, ms: performance.now() - t0 }, [p.buffer]);
  } else if (m.type === 'attn') {          // attention of one query location over the context points
    const { logits, attn } = predict(model, m.Xtr, m.ytr, Float32Array.from(m.q), 2, { explainRow: 0 });
    self.postMessage({ type: 'attn', job: m.job, attn, p: p1(logits, 0) });
  }
};
