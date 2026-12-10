// SeismoDetect — traitement du signal et classification, portage exact de entrainement/features.py
// (même prétraitement, mêmes 16 caractéristiques, même forêt aléatoire exportée en JSON).
(function (root) {
  'use strict';

  function sosfilt(sos, x) {
    let y = Float64Array.from(x);
    for (const [b0, b1, b2, , a1, a2] of sos) {
      const out = new Float64Array(y.length);
      let z1 = 0, z2 = 0;
      for (let n = 0; n < y.length; n++) {
        const xn = y[n], yn = b0 * xn + z1;
        z1 = b1 * xn - a1 * yn + z2;
        z2 = b2 * xn - a2 * yn;
        out[n] = yn;
      }
      y = out;
    }
    return y;
  }

  function polyfit1(x) {
    const n = x.length; let st = 0, sx = 0, stt = 0, stx = 0;
    for (let i = 0; i < n; i++) { st += i; sx += x[i]; stt += i * i; stx += i * x[i]; }
    const a = (n * stx - st * sx) / (n * stt - st * st), b = (sx - a * st) / n;
    return [a, b];
  }
  const mean = a => { let s = 0; for (const v of a) s += v; return s / a.length; };
  const std = a => { const m = mean(a); let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / a.length); };
  const median = a => { const s = Float64Array.from(a).sort(); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

  function preprocess(x, sos) {
    const n = x.length, [a, b] = polyfit1(x);
    let y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = x[i] - (a * i + b);
    const m = Math.max(1, Math.floor(0.05 * n));
    for (let i = 0; i < m; i++) { const r = 0.5 * (1 - Math.cos(Math.PI * i / m)); y[i] *= r; y[n - 1 - i] *= r; }
    y = sosfilt(sos, y);
    y = sosfilt(sos, y.slice().reverse()).reverse();
    const s = std(y);
    if (s > 0) for (let i = 0; i < n; i++) y[i] /= s;
    return y;
  }

  function staLta(y, fs, sta, lta) {
    const ns = Math.floor(sta * fs), nl = Math.floor(lta * fs), c = new Float64Array(y.length + 1), r = new Float64Array(y.length);
    for (let i = 0; i < y.length; i++) c[i + 1] = c[i] + y[i] * y[i];
    for (let i = nl; i < y.length; i++) {
      const s = (c[i + 1] - c[i + 1 - ns]) / ns, l = (c[i + 1] - c[i + 1 - nl]) / nl;
      r[i] = l > 0 ? s / l : 0;
    }
    return r;
  }

  // Transformée de Fourier réelle (taille quelconque : DFT directe, n = 1200 → instantané)
  function rfftPower(x) {
    const n = x.length, half = Math.floor(n / 2) + 1, p = new Float64Array(half);
    const cos = new Float64Array(n), sin = new Float64Array(n);
    for (let k = 0; k < n; k++) { cos[k] = Math.cos(2 * Math.PI * k / n); sin[k] = Math.sin(2 * Math.PI * k / n); }
    for (let k = 0; k < half; k++) {
      let re = 0, im = 0;
      for (let t = 0, idx = 0; t < n; t++, idx = (idx + k) % n) { re += x[t] * cos[idx]; im -= x[t] * sin[idx]; }
      p[k] = re * re + im * im;
    }
    return p;
  }
  function hanning(n) { const w = new Float64Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)); return w; }

  function features(y, cfg) {
    const { fs, lta } = cfg, n = y.length;
    const r = staLta(y, fs, cfg.sta, lta), valid = r.slice(Math.floor(lta * fs));
    const a = y.map(Math.abs), mu = mean(y), sd = std(y) + 1e-12;
    let k4 = 0, k3 = 0, sq = 0, amax = 0;
    for (const v of y) { const z = (v - mu) / sd; k4 += z ** 4; k3 += z ** 3; sq += v * v; }
    for (const v of a) if (v > amax) amax = v;
    const kurt = k4 / n, skew = Math.abs(k3 / n), rms = Math.sqrt(sq / n) + 1e-12;
    const k5 = Math.floor(5 * fs), c = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) c[i + 1] = c[i] + y[i] * y[i];
    const seg = []; for (let i = 0; i + k5 <= n; i++) seg.push((c[i + k5] - c[i]) / k5);
    const eRatio = Math.max(...seg) / (median(seg) + 1e-12);
    const k1 = Math.floor(fs), ca = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) ca[i + 1] = ca[i] + a[i];
    const env = []; for (let i = 0; i + k1 <= n; i++) env.push((ca[i + k1] - ca[i]) / k1);
    let imax = 0; for (let i = 1; i < env.length; i++) if (env[i] > env[imax]) imax = i;
    const base = median(env), thr = base + 0.1 * (env[imax] - base);
    let last = -1; for (let i = 0; i <= imax; i++) if (env[i] <= thr) last = i;
    const rise = (imax - (last >= 0 ? last : 0)) / fs;
    let zc = 0; for (let i = 1; i < n; i++) if ((y[i] < 0 || Object.is(y[i], -0)) !== (y[i - 1] < 0 || Object.is(y[i - 1], -0))) zc++;
    const zcr = zc / (n - 1) * fs;
    const w = hanning(n), yw = y.map((v, i) => v * w[i]), spec = rfftPower(yw), f = spec.map((_, k) => k * fs / n);
    const band = (lo, hi) => { let s = 0; for (let k = 0; k < spec.length; k++) if (f[k] >= lo && f[k] < hi) s += spec[k]; return s; };
    let tot = 0; for (const v of spec) tot += v;
    let cen = 0; for (let k = 0; k < spec.length; k++) cen += f[k] * spec[k] / (tot + 1e-12);
    let bw = 0; for (let k = 0; k < spec.length; k++) bw += (f[k] - cen) ** 2 * spec[k] / (tot + 1e-12);
    let dk = 0; for (let k = 1; k < spec.length; k++) if (spec[k] > spec[dk]) dk = k;
    const e1 = band(0.5, 1), e2 = band(1, 2), e3 = band(2, 5), et = e1 + e2 + e3 + 1e-12;
    let lg = 0, ar = 0, cnt = 0;
    for (let k = 0; k < spec.length; k++) if (f[k] >= 0.5 && f[k] < 5) { const v = spec[k] + 1e-20; lg += Math.log(v); ar += v; cnt++; }
    const flat = Math.exp(lg / cnt) / (ar / cnt);
    let vmax = -Infinity, vsum = 0, above = 0;
    for (const v of valid) { if (v > vmax) vmax = v; vsum += v; if (v > 3) above++; }
    return { vec: [vmax, vsum / valid.length, above / fs, kurt, skew, amax / rms, eRatio, rise, zcr, cen, Math.sqrt(bw), f[dk], e1 / et, e2 / et, e3 / et, flat], ratio: r };
  }

  // Forêt aléatoire exportée : chaque arbre = tableaux (gauche, droite, variable, seuil, proba « séisme »)
  function forestProba(model, v) {
    let s = 0;
    for (const t of model.trees) {
      let i = 0;
      while (t.l[i] !== -1) i = v[t.f[i]] <= t.t[i] ? t.l[i] : t.r[i];
      s += t.v[i];
    }
    return s / model.trees.length;
  }

  function analyse(raw, model) {
    const y = preprocess(raw, model.sos), ft = features(y, model.config);
    return { filtered: y, ratio: ft.ratio, features: ft.vec, proba: forestProba(model, ft.vec) };
  }

  const api = { sosfilt, preprocess, staLta, features, forestProba, analyse };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Seismo = api;
})(typeof window !== 'undefined' ? window : globalThis);
