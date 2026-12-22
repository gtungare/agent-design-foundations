// The tiny Mistral-from-scratch model, in plain JavaScript, so it runs in the browser.
// A line-by-line port of the PyTorch code in part7_mistral_from_scratch/ (same names, same maths).
// Paper: Jiang et al., "Mistral 7B", arXiv:2310.06825 (2023).

// ---------- reading model.safetensors ----------
// Layout: 8 bytes (header length, little-endian) + JSON header + raw float32 numbers.
export function readSafetensors(buffer) {
  const view = new DataView(buffer);
  const headerLen = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLen)));
  const base = 8 + headerLen;
  const tensors = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (info.dtype !== "F32") throw new Error(`${name}: expected F32, got ${info.dtype}`);
    const [start, end] = info.data_offsets;
    tensors[name] = { shape: info.shape, data: new Float32Array(buffer.slice(base + start, base + end)) };
  }
  return tensors;
}

// ---------- building blocks ----------
// linear: y = W x, with W stored as (out, in) rows like nn.Linear
function linear(W, x) {
  const [out, inn] = W.shape, w = W.data, y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let s = 0;
    const row = o * inn;
    for (let i = 0; i < inn; i++) s += w[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function rmsnorm(x, weight, eps) {           // Step 1
  let ms = 0;
  for (let i = 0; i < x.length; i++) ms += x[i] * x[i];
  const scale = 1 / Math.sqrt(ms / x.length + eps);
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] * scale * weight.data[i];
  return y;
}

function rope(vec, nHeads, headDim, pos, theta) {   // Step 2: rotate neighbouring pairs
  for (let h = 0; h < nHeads; h++) {
    for (let p = 0; p < headDim / 2; p++) {
      const angle = pos / Math.pow(theta, (2 * p) / headDim);   // position x speed of this pair
      const c = Math.cos(angle), s = Math.sin(angle);
      const i = h * headDim + 2 * p;
      const a = vec[i], b = vec[i + 1];
      vec[i] = a * c - b * s;
      vec[i + 1] = a * s + b * c;
    }
  }
}

const silu = (x) => x / (1 + Math.exp(-x));

// ---------- the rolling buffer cache (Step 8) ----------
export class RollingCache {
  constructor(size, kvDim, rolling) {
    this.size = size;
    this.rolling = rolling;
    this.k = Array(size).fill(null);
    this.v = Array(size).fill(null);
    this.pos = new Int32Array(size).fill(-1);
  }
  past() {                                   // cached entries, oldest first
    const idx = [];
    for (let s = 0; s < this.size; s++) if (this.pos[s] >= 0) idx.push(s);
    idx.sort((a, b) => this.pos[a] - this.pos[b]);
    return idx.map((s) => ({ k: this.k[s], v: this.v[s], pos: this.pos[s] }));
  }
  store(k, v, pos) {
    if (!this.rolling && pos >= this.size) throw new Error("cache is full");
    const slot = pos % this.size;            // slot = position mod W: overwrite the oldest
    this.k[slot] = k; this.v[slot] = v; this.pos[slot] = pos;
  }
}

// ---------- the model ----------
export class Model {
  constructor(config, tensors) {
    this.c = config;
    this.t = tensors;
    this.repeats = config.n_heads / config.n_kv_heads;   // GQA: query heads per KV head
  }

  makeCache(maxLen) {
    const c = this.c, rolling = c.window_size !== null;
    const size = rolling ? c.window_size : maxLen;
    return Array.from({ length: c.n_layers }, () => new RollingCache(size, c.n_kv_heads * c.head_dim, rolling));
  }

  // Run tokens at positions start.. through the model; return the scores for the LAST token.
  // With cache: earlier tokens come from the cache. Without: only these tokens are seen.
  forward(ids, start, cache = null) {
    const c = this.c, t = this.t, hd = c.head_dim, W = c.window_size;
    const emb = t["tok_embeddings.weight"];
    let hs = ids.map((id) => emb.data.slice(id * c.dim, (id + 1) * c.dim));   // embedding lookup

    for (let L = 0; L < c.n_layers; L++) {
      const p = `layers.${L}.`;
      // --- attention (Steps 3, 4) ---
      const normed = hs.map((h) => rmsnorm(h, t[p + "attention_norm.weight"], c.norm_eps));
      const qs = [], ks = [], vs = [];
      normed.forEach((x, i) => {
        const q = linear(t[p + "attention.wq.weight"], x), k = linear(t[p + "attention.wk.weight"], x);
        rope(q, c.n_heads, hd, start + i, c.rope_theta);
        rope(k, c.n_kv_heads, hd, start + i, c.rope_theta);
        qs.push(q); ks.push(k); vs.push(linear(t[p + "attention.wv.weight"], x));
      });
      let keys = ids.map((_, i) => ({ k: ks[i], v: vs[i], pos: start + i }));
      if (cache) {
        keys = cache[L].past().concat(keys);
        ids.forEach((_, i) => cache[L].store(ks[i], vs[i], start + i));
      }
      hs = hs.map((h, i) => {
        const qPos = start + i, out = new Float32Array(c.n_heads * hd);
        for (let head = 0; head < c.n_heads; head++) {
          const kvHead = Math.floor(head / this.repeats);          // GQA
          const scores = [], vals = [];
          for (const e of keys) {
            const back = qPos - e.pos;
            if (back < 0 || (W !== null && back >= W)) continue;    // causal + sliding window
            let s = 0;
            for (let d = 0; d < hd; d++) s += qs[i][head * hd + d] * e.k[kvHead * hd + d];
            scores.push(s / Math.sqrt(hd)); vals.push(e.v);
          }
          const m = Math.max(...scores);
          const w = scores.map((s) => Math.exp(s - m));
          const sum = w.reduce((a, b) => a + b, 0);
          for (let j = 0; j < w.length; j++)
            for (let d = 0; d < hd; d++) out[head * hd + d] += (w[j] / sum) * vals[j][kvHead * hd + d];
        }
        const o = linear(t[p + "attention.wo.weight"], out);
        const r = new Float32Array(c.dim);
        for (let d = 0; d < c.dim; d++) r[d] = h[d] + o[d];          // add back (residual)
        return r;
      });
      // --- feed-forward (Step 5): w2( silu(w1 x) * w3 x ) ---
      hs = hs.map((h) => {
        const x = rmsnorm(h, t[p + "ffn_norm.weight"], c.norm_eps);
        const g = linear(t[p + "feed_forward.w1.weight"], x), u = linear(t[p + "feed_forward.w3.weight"], x);
        for (let j = 0; j < g.length; j++) g[j] = silu(g[j]) * u[j];
        const f = linear(t[p + "feed_forward.w2.weight"], g);
        const r = new Float32Array(c.dim);
        for (let d = 0; d < c.dim; d++) r[d] = h[d] + f[d];
        return r;
      });
    }
    const last = rmsnorm(hs[hs.length - 1], t["norm.weight"], c.norm_eps);
    return linear(t["output.weight"], last);                       // a score for every byte
  }
}

// ---------- writing text (Steps 7, 8) ----------
export function makeRng(seed) {              // small seeded random number generator (mulberry32)
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(logits, temperature, rng) {
  if (temperature === 0) {                   // greedy: the top score
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  let m = -Infinity;
  for (const l of logits) m = Math.max(m, l / temperature);
  const p = Array.from(logits, (l) => Math.exp(l / temperature - m));
  let r = rng() * p.reduce((a, b) => a + b, 0);
  for (let i = 0; i < p.length; i++) if ((r -= p[i]) <= 0) return i;
  return p.length - 1;
}

// useCache=true: pre-fill the prompt in chunks of W, then one token at a time (paper, Section 2).
// useCache=false: re-run the whole text at every step (slow, for comparison).
export function generate(model, prompt, maxNew, { useCache = true, temperature = 0, seed = 1, onStep = null } = {}) {
  const rng = makeRng(seed), tokens = prompt.slice(), out = [];
  let logits;
  if (useCache) {
    const cache = model.makeCache(prompt.length + maxNew);
    const chunk = model.c.window_size || prompt.length;
    for (let s = 0; s < prompt.length; s += chunk) logits = model.forward(prompt.slice(s, s + chunk), s, cache);
    for (let n = 0; n < maxNew; n++) {
      const next = pick(logits, temperature, rng);
      out.push(next);
      logits = model.forward([next], tokens.length, cache);
      tokens.push(next);
      if (onStep) onStep(n + 1);
    }
  } else {
    for (let n = 0; n < maxNew; n++) {
      logits = model.forward(tokens, 0, null);
      const next = pick(logits, temperature, rng);
      out.push(next); tokens.push(next);
      if (onStep) onStep(n + 1);
    }
  }
  return out;
}

export const encode = (text) => Array.from(new TextEncoder().encode(text));
export const decode = (ids) => new TextDecoder().decode(new Uint8Array(ids));
