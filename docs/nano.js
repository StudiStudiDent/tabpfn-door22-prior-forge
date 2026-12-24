// Hand-written nanoTabPFN forward pass (no dependencies). Mirrors vendor/nanoTabPFN/model.py:
//   per-column train-stat normalisation -> Linear(1,E) cell embeddings (+ target column)
//   3x [ attention between features (per row) -> LN, attention between datapoints (keys = train rows) -> LN, GELU MLP -> LN ]
//   decoder on the target cell of each test row.
// Inputs may contain NaN: cells are mean-filled from train rows, optionally with 0/1 indicator columns.

export const E = 96, H = 4, HD = E / H, MLP = 192;

export async function loadModel(binUrl, manifestUrl) {
  const [buf, manifest] = await Promise.all([
    fetch(binUrl).then(r => r.arrayBuffer()),
    fetch(manifestUrl).then(r => r.json()),
  ]);
  return buildModel(buf, manifest);
}

export function buildModel(buf, manifest) {
  const all = new Float32Array(buf);
  const w = {};
  for (const t of manifest.tensors) w[t.name] = all.subarray(t.offset, t.offset + t.length);
  return { w, indicators: manifest.indicators, id: manifest.id, layers: manifest.layers };
}

function linear(x, n, inD, W, b, outD, out, wOff = 0) {
  for (let r = 0; r < n; r++) {
    const xo = r * inD, oo = r * outD;
    for (let o = 0; o < outD; o++) {
      let s = b[o];
      const wo = wOff + o * inD;
      for (let i = 0; i < inD; i++) s += W[wo + i] * x[xo + i];
      out[oo + o] = s;
    }
  }
}

function erf(x) { // Numerical Recipes erfc Chebyshev fit, |err| < 1.2e-7
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}
const gelu = v => 0.5 * v * (1 + erf(v * Math.SQRT1_2));

function layerNorm(x, n, g, b) {
  for (let r = 0; r < n; r++) {
    const o = r * E;
    let m = 0; for (let i = 0; i < E; i++) m += x[o + i]; m /= E;
    let v = 0; for (let i = 0; i < E; i++) { const d = x[o + i] - m; v += d * d; } v /= E;
    const inv = 1 / Math.sqrt(v + 1e-5);
    for (let i = 0; i < E; i++) x[o + i] = (x[o + i] - m) * inv * g[i] + b[i];
  }
}

/** Fill NaN with the mean of the first nTrain rows; optionally append 0/1 missing indicators. X: Float32Array (rows*F). */
export function imputeAndIndicate(X, rows, F, nTrain, indicators) {
  const C = indicators ? 2 * F : F;
  const out = new Float32Array(rows * C);
  for (let f = 0; f < F; f++) {
    let s = 0, c = 0;
    for (let r = 0; r < nTrain; r++) { const v = X[r * F + f]; if (!Number.isNaN(v)) { s += v; c++; } }
    const mean = c ? s / c : 0;
    for (let r = 0; r < rows; r++) {
      const v = X[r * F + f], miss = Number.isNaN(v);
      out[r * C + f] = miss ? mean : v;
      if (indicators) out[r * C + F + f] = miss ? 1 : 0;
    }
  }
  return { X: out, C };
}

/**
 * @param model   from buildModel
 * @param Xtr     Float32Array (nTrain*F), NaN allowed       @param ytr Float32Array (nTrain) of 0/1
 * @param Xte     Float32Array (nTest*F), NaN allowed
 * @param opts    { explainRow: index of test row whose last-layer target-column attention is returned }
 * @returns { logits: Float32Array(nTest*2), attn?: Float32Array(nTrain) }
 */
export function predict(model, Xtr, ytr, Xte, F, opts = {}) {
  const w = model.w, nTrain = ytr.length, nTest = Xte.length / F, R = nTrain + nTest;
  const Xall = new Float32Array(R * F); Xall.set(Xtr, 0); Xall.set(Xte, nTrain * F);
  const { X, C } = imputeAndIndicate(Xall, R, F, nTrain, model.indicators);
  const T = C + 1;                                    // feature columns + target column
  const S = new Float32Array(R * T * E);

  // feature encoder: per-column train mean/std (unbiased), clip, Linear(1,E)
  const Wf = w['feature_encoder.linear_layer.weight'], bf = w['feature_encoder.linear_layer.bias'];
  for (let c = 0; c < C; c++) {
    let m = 0; for (let r = 0; r < nTrain; r++) m += X[r * C + c]; m /= nTrain;
    let v = 0; for (let r = 0; r < nTrain; r++) { const d = X[r * C + c] - m; v += d * d; }
    const sd = Math.sqrt(v / Math.max(nTrain - 1, 1)) + 1e-20;
    for (let r = 0; r < R; r++) {
      const z = Math.min(100, Math.max(-100, (X[r * C + c] - m) / sd)), o = (r * T + c) * E;
      for (let e = 0; e < E; e++) S[o + e] = z * Wf[e] + bf[e];
    }
  }
  // target encoder: train labels padded with their mean
  const Wt = w['target_encoder.linear_layer.weight'], bt = w['target_encoder.linear_layer.bias'];
  let ym = 0; for (let r = 0; r < nTrain; r++) ym += ytr[r]; ym /= nTrain;
  for (let r = 0; r < R; r++) {
    const yv = r < nTrain ? ytr[r] : ym, o = (r * T + C) * E;
    for (let e = 0; e < E; e++) S[o + e] = yv * Wt[e] + bt[e];
  }

  const qkv = new Float32Array(R * T * 3 * E), att = new Float32Array(R * T * E);
  const proj = new Float32Array(R * T * E), hid = new Float32Array(R * T * MLP);
  let attn;
  const scale = 1 / Math.sqrt(HD);

  for (let l = 0; l < model.layers; l++) {
    const p = `transformer_blocks.${l}.`;
    // ---- attention between features: each row is a sequence of T cells
    const fi = w[p + 'self_attention_between_features.in_proj_weight'], fib = w[p + 'self_attention_between_features.in_proj_bias'];
    linear(S, R * T, E, fi, fib, 3 * E, qkv);
    const sc = new Float32Array(T);
    for (let r = 0; r < R; r++) for (let h = 0; h < H; h++) for (let a = 0; a < T; a++) {
      const qo = (r * T + a) * 3 * E + h * HD;
      let mx = -1e30;
      for (let b = 0; b < T; b++) {
        const ko = (r * T + b) * 3 * E + E + h * HD;
        let s = 0; for (let i = 0; i < HD; i++) s += qkv[qo + i] * qkv[ko + i];
        sc[b] = s * scale; if (sc[b] > mx) mx = sc[b];
      }
      let z = 0; for (let b = 0; b < T; b++) { sc[b] = Math.exp(sc[b] - mx); z += sc[b]; }
      const oo = (r * T + a) * E + h * HD;
      for (let i = 0; i < HD; i++) att[oo + i] = 0;
      for (let b = 0; b < T; b++) {
        const vo = (r * T + b) * 3 * E + 2 * E + h * HD, pw = sc[b] / z;
        for (let i = 0; i < HD; i++) att[oo + i] += pw * qkv[vo + i];
      }
    }
    linear(att, R * T, E, w[p + 'self_attention_between_features.out_proj.weight'], w[p + 'self_attention_between_features.out_proj.bias'], E, proj);
    for (let i = 0; i < S.length; i++) S[i] += proj[i];
    layerNorm(S, R * T, w[p + 'norm1.weight'], w[p + 'norm1.bias']);

    // ---- attention between datapoints: per column, every row queries the TRAIN rows only
    const di = w[p + 'self_attention_between_datapoints.in_proj_weight'], dib = w[p + 'self_attention_between_datapoints.in_proj_bias'];
    linear(S, R * T, E, di, dib, 3 * E, qkv);
    const sd2 = new Float32Array(nTrain), last = l === model.layers - 1;
    if (last && opts.explainRow !== undefined) attn = new Float32Array(nTrain);
    for (let c = 0; c < T; c++) for (let h = 0; h < H; h++) for (let r = 0; r < R; r++) {
      const qo = (r * T + c) * 3 * E + h * HD;
      let mx = -1e30;
      for (let j = 0; j < nTrain; j++) {
        const ko = (j * T + c) * 3 * E + E + h * HD;
        let s = 0; for (let i = 0; i < HD; i++) s += qkv[qo + i] * qkv[ko + i];
        sd2[j] = s * scale; if (sd2[j] > mx) mx = sd2[j];
      }
      let z = 0; for (let j = 0; j < nTrain; j++) { sd2[j] = Math.exp(sd2[j] - mx); z += sd2[j]; }
      const oo = (r * T + c) * E + h * HD;
      for (let i = 0; i < HD; i++) att[oo + i] = 0;
      for (let j = 0; j < nTrain; j++) {
        const vo = (j * T + c) * 3 * E + 2 * E + h * HD, pw = sd2[j] / z;
        for (let i = 0; i < HD; i++) att[oo + i] += pw * qkv[vo + i];
        if (attn && c === C && r === nTrain + opts.explainRow) attn[j] += pw / H;
      }
    }
    linear(att, R * T, E, w[p + 'self_attention_between_datapoints.out_proj.weight'], w[p + 'self_attention_between_datapoints.out_proj.bias'], E, proj);
    for (let i = 0; i < S.length; i++) S[i] += proj[i];
    layerNorm(S, R * T, w[p + 'norm2.weight'], w[p + 'norm2.bias']);

    // ---- MLP
    linear(S, R * T, E, w[p + 'linear1.weight'], w[p + 'linear1.bias'], MLP, hid);
    for (let i = 0; i < hid.length; i++) hid[i] = gelu(hid[i]);
    linear(hid, R * T, MLP, w[p + 'linear2.weight'], w[p + 'linear2.bias'], E, proj);
    for (let i = 0; i < S.length; i++) S[i] += proj[i];
    layerNorm(S, R * T, w[p + 'norm3.weight'], w[p + 'norm3.bias']);
  }

  // ---- decoder on the target cell of the test rows
  const tgt = new Float32Array(nTest * E);
  for (let r = 0; r < nTest; r++) tgt.set(S.subarray(((nTrain + r) * T + C) * E, ((nTrain + r) * T + C) * E + E), r * E);
  const dh = new Float32Array(nTest * MLP), logits = new Float32Array(nTest * 2);
  linear(tgt, nTest, E, w['decoder.linear1.weight'], w['decoder.linear1.bias'], MLP, dh);
  for (let i = 0; i < dh.length; i++) dh[i] = gelu(dh[i]);
  linear(dh, nTest, MLP, w['decoder.linear2.weight'], w['decoder.linear2.bias'], 2, logits);
  return { logits, attn };
}

export const p1 = (logits, i) => 1 / (1 + Math.exp(logits[2 * i] - logits[2 * i + 1]));
