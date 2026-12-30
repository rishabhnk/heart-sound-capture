/* Heart sound DSP for the feasibility prototype.
   Pure functions, no DOM: usable in the browser (window.DSP) and in Node (require).
   Pipeline: decimate to ~2 kHz -> 25-400 Hz band-pass (PCG) -> RMS envelope (100 Hz)
   -> autocorrelation (cycle length, periodicity) -> peak picking -> S1/S2 labelling
   -> rhythm statistics -> signal-quality heuristics. Thresholds are first guesses. */
(function (root) {
  'use strict';
  const TAU = 2 * Math.PI;

  // ---------- filters (RBJ biquads, 4th-order Butterworth as two sections) ----------
  function biquad(type, f0, fs, Q) {
    const w = TAU * f0 / fs, c = Math.cos(w), s = Math.sin(w), a = s / (2 * Q), a0 = 1 + a;
    let b0, b1;
    if (type === 'lp') { b0 = (1 - c) / 2; b1 = 1 - c; } else { b0 = (1 + c) / 2; b1 = -(1 + c); }
    return { b0: b0 / a0, b1: b1 / a0, b2: b0 / a0, a1: -2 * c / a0, a2: (1 - a) / a0 };
  }
  const butter4 = (type, f0, fs) => [0.5411961, 1.306563].map(q => biquad(type, f0, fs, q));
  const bandpass = (lo, hi, fs) => butter4('hp', lo, fs).concat(butter4('lp', hi, fs));

  function runSection(k, x) {
    const y = new Float32Array(x.length);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) {
      const xi = x[i], yi = k.b0 * xi + k.b1 * x1 + k.b2 * x2 - k.a1 * y1 - k.a2 * y2;
      x2 = x1; x1 = xi; y2 = y1; y1 = yi; y[i] = yi;
    }
    return y;
  }

  // zero-phase filtering with odd-reflection padding (keeps S1/S2 timing exact)
  function filtfilt(sections, x, fs) {
    const n = x.length, p = Math.min(n - 1, Math.round(0.3 * fs));
    let y = new Float32Array(n + 2 * p);
    for (let i = 0; i < p; i++) y[i] = 2 * x[0] - x[p - i];
    y.set(x, p);
    for (let i = 0; i < p; i++) y[p + n + i] = 2 * x[n - 1] - x[n - 2 - i];
    for (const k of sections) y = runSection(k, y);
    y.reverse();
    for (const k of sections) y = runSection(k, y);
    y.reverse();
    return y.slice(p, p + n);
  }

  // streaming (causal) filter for the live display
  function makeStream(sections) {
    const st = sections.map(k => ({ k, x1: 0, x2: 0, y1: 0, y2: 0 }));
    return function (v) {
      for (const s of st) {
        const k = s.k, y = k.b0 * v + k.b1 * s.x1 + k.b2 * s.x2 - k.a1 * s.y1 - k.a2 * s.y2;
        s.x2 = s.x1; s.x1 = v; s.y2 = s.y1; s.y1 = y; v = y;
      }
      return v;
    };
  }

  function decimate(x, fs, target) {
    const k = Math.max(1, Math.round(fs / target));
    if (k === 1) return { x: Float32Array.from(x), fs };
    const y = filtfilt(butter4('lp', 0.4 * fs / k, fs), x, fs);
    const out = new Float32Array(Math.floor(y.length / k));
    for (let i = 0; i < out.length; i++) out[i] = y[i * k];
    return { x: out, fs: fs / k };
  }

  // ---------- small helpers ----------
  function percentile(arr, p) {
    if (!arr.length) return 0;
    const s = Float32Array.from(arr).sort();
    return s[Math.min(s.length - 1, Math.max(0, Math.floor(p * (s.length - 1))))];
  }
  const median = a => percentile(a, 0.5);
  function rms(x, a, b) {
    a = Math.max(0, a | 0); b = Math.min(x.length, b | 0);
    let s = 0; for (let i = a; i < b; i++) s += x[i] * x[i];
    return b > a ? Math.sqrt(s / (b - a)) : 0;
  }
  function mean(a) { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : 0; }
  function std(a) { const m = mean(a); let s = 0; for (const v of a) s += (v - m) ** 2; return a.length > 1 ? Math.sqrt(s / (a.length - 1)) : 0; }

  function movingMedian(x, w) {
    const n = x.length, h = Math.floor(w / 2), out = new Float32Array(n), buf = [];
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - h), b = Math.min(n, i + h + 1);
      buf.length = 0; for (let j = a; j < b; j++) buf.push(x[j]);
      buf.sort((p, q) => p - q); out[i] = buf[buf.length >> 1];
    }
    return out;
  }

  // centred moving RMS, then sampled at `rate` Hz
  function envelope(x, fs, win, rate) {
    const n = x.length, h = Math.max(1, Math.round(win * fs / 2));
    const cs = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) cs[i + 1] = cs[i] + x[i] * x[i];
    const m = Math.floor(n / fs * rate), env = new Float32Array(m);
    for (let j = 0; j < m; j++) {
      const c = Math.min(n - 1, Math.round(j * fs / rate)), a = Math.max(0, c - h), b = Math.min(n, c + h + 1);
      env[j] = Math.sqrt((cs[b] - cs[a]) / (b - a));
    }
    return env;
  }

  // Label the whole sequence of envelope peaks at once (dynamic programming), instead of pair by pair.
  // Each peak is S1, S2 or left out. Keeping a peak earns a reward that grows with its loudness; each step
  // between kept sounds pays a penalty for timing that does not fit: S1->S2 must match a steady systole
  // (tight), S2->S1 a diastole that may vary (loose, so AF still works); S1->S1 or S2->S2 means a sound
  // was missed and pays extra. Small blips that would break the timing are simply left out.
  function labelSequence(peaks, sys, dia, T, em) {
    // pass 1 assumes only physiological limits for diastole (the autocorrelation cycle can be wrong in AF);
    // pass 2 uses the diastole and cycle lengths that pass 1 found
    labelPass(peaks, sys, null, null, em);
    const st = seqStats(peaks);
    if (st.dia) labelPass(peaks, sys, st.dia, st.cyc || st.dia + sys, em);
  }
  function seqStats(peaks) {
    const m = peaks.filter(p => p.label === 'S1' || p.label === 'S2'), d = [], c = [];
    for (let k = 0; k + 1 < m.length; k++) if (m[k].label === 'S2' && m[k + 1].label === 'S1') d.push(m[k + 1].t - m[k].t);
    const s1 = m.filter(p => p.label === 'S1');
    for (let k = 1; k < s1.length; k++) { const v = s1[k].t - s1[k - 1].t; if (v <= 2.2) c.push(v); }
    return { dia: d.length >= 3 ? median(d) : null, cyc: c.length >= 3 ? median(c) : null };
  }
  function labelPass(peaks, sys, dia, cyc, em) {
    const n = peaks.length; if (!n) return;
    const med = median(peaks.map(p => p.amp)) || 1e-12, LOOK = 5;
    const rew = p => 1.5 + Math.log(Math.max(1e-3, p.amp / med));
    // sound character: S2 is higher pitched and shorter than S1 (weights fitted on CirCor training patients)
    const emis = (p, s) => em && p.pz !== undefined ? (s === 'S2' ? 0.5 : -0.5) * (em.p * p.pz - em.w * p.wz) : 0;
    const sq = (d, mu, sd) => 0.5 * ((d - mu) / sd) ** 2;
    const out = (d, lo, hi, sd) => d < lo ? sq(d, lo, sd) : d > hi ? sq(d, hi, sd) : 0;
    const trans = (a, b, d) =>
      a === 'S1' && b === 'S2' ? sq(d, sys, 0.045) :
      a === 'S2' && b === 'S1' ? (dia ? sq(d, dia, 0.3 * dia + 0.05) : out(d, 0.15, 2.0, 0.05)) :
      3 + (cyc ? sq(d, cyc, 0.35 * cyc) : out(d, 0.4, 2.4, 0.1));
    const L = ['S1', 'S2'], best = [], from = [];
    for (let k = 0; k < n; k++) {
      best[k] = {}; from[k] = {};
      for (const s of L) {
        let b = rew(peaks[k]) + emis(peaks[k], s), arg = null;
        for (let j = k - 1; j >= Math.max(0, k - LOOK); j--)
          for (const q of L) {
            const v = best[j][q] + rew(peaks[k]) + emis(peaks[k], s) - trans(q, s, peaks[k].t - peaks[j].t);
            if (v > b) { b = v; arg = [j, q]; }
          }
        best[k][s] = b; from[k][s] = arg;
      }
    }
    let k = -1, s = null, bv = -Infinity;
    for (let j = 0; j < n; j++) for (const q of L) if (best[j][q] > bv) { bv = best[j][q]; k = j; s = q; }
    for (const p of peaks) p.label = '?';
    while (k >= 0 && s) { peaks[k].label = s; const f = from[k][s]; if (!f) break; [k, s] = f; }
    // a left-out peak between an S1 and its S2 is an extra sound in systole (often a loud murmur)
    let last = null;
    for (let j = 0; j < n; j++) {
      if (peaks[j].label === 'S1' || peaks[j].label === 'S2') { last = peaks[j].label; continue; }
      if (last === 'S1') { const nx = peaks.slice(j + 1).find(p => p.label !== '?'); if (nx && nx.label === 'S2') peaks[j].label = 'x'; }
    }
  }

  // Features comparing the S1-labelled and S2-labelled sounds. Each is positive when the labels look right
  // in textbook terms, except the timing ones, which the model weighs with heart rate.
  const ORIENT_W = null;
  const EMIS = null;
  function orientFeatures(peaks, pcg, fd, env, rate, T) {
    const g1 = peaks.filter(p => p.label === 'S1'), g2 = peaks.filter(p => p.label === 'S2');
    if (g1.length < 3 || g2.length < 3) return null;
    const h = Math.round(0.04 * fd);
    const zcr = p => { const c = Math.round(p.t * fd); let z = 0, n = 0; for (let i = Math.max(1, c - h); i < Math.min(pcg.length, c + h); i++) { if ((pcg[i] >= 0) !== (pcg[i - 1] >= 0)) z++; n++; } return z / Math.max(1, n); };
    const width = p => { const c = Math.round(p.t * rate), m = env[c] * 0.5; let a = c, b = c; while (a > 0 && env[a] > m && c - a < 0.15 * rate) a--; while (b < env.length - 1 && env[b] > m && b - c < 0.15 * rate) b++; return (b - a) / rate; };
    const avg = (g, f) => g.reduce((s, p) => s + f(p), 0) / g.length;
    const L = Math.log;
    const pitch = L(avg(g2, zcr) / Math.max(1e-6, avg(g1, zcr)));
    const len = L(avg(g1, width) / Math.max(1e-3, avg(g2, width)));
    const loud = L(avg(g1, p => p.amp) / Math.max(1e-12, avg(g2, p => p.amp)));
    const m = peaks.filter(p => p.label === 'S1' || p.label === 'S2'), a12 = [], a21 = [];
    for (let k = 0; k + 1 < m.length; k++) { const d = m[k + 1].t - m[k].t; if (d > 1.2) continue; if (m[k].label === 'S1' && m[k + 1].label === 'S2') a12.push(d); if (m[k].label === 'S2' && m[k + 1].label === 'S1') a21.push(d); }
    if (a12.length < 2 || a21.length < 2) return null;
    const sd = x => std(Float32Array.from(x)) + 0.005;
    const ratio = L(mean(Float32Array.from(a12)) / mean(Float32Array.from(a21)));
    const steady = L(sd(a21) / sd(a12));
    const hrN = T ? 60 / T / 100 - 1 : 0;
    return [pitch, len, loud, ratio, steady, hrN, ratio * hrN];
  }

  // ---------- neural segmentation (trained on CirCor; see ml/train.py) ----------
  // A small temporal convolutional network labels each 20 ms frame as S1, systole, S2 or diastole from
  // five log-envelopes (25-400 Hz and four sub-bands). A Viterbi pass enforces the S1-sys-S2-dia cycle.
  let SEG = null;
  // ---------- murmur / abnormal-heart model (mirrors ml/beats.py) ----------
  let MUR = null;
  function setMurModel(w) { MUR = w; }
  const MUR_N = 64, MUR_HOP = 16, MUR_CH = 12, MUR_REG = [6, 12, 6, 16], MUR_NB = 40;
  function pctLinear(a, q) { const b = Float64Array.from(a).sort(), n = b.length; if (!n) return 0; const pos = q * (n - 1), i = Math.floor(pos), f = pos - i; return i + 1 < n ? b[i] + (b[i + 1] - b[i]) * f : b[i]; }
  function murBands(dx, fd, edge) {
    const y = filtfilt(butter4('hp', 25, fd), dx, fd), N = MUR_N, H = MUR_HOP;
    const nF = Math.floor((y.length - N) / H) + 1; if (nF < 1) return null;
    const w = new Float64Array(N), cs = [], sn = [];
    for (let j = 0; j < N; j++) w[j] = 0.5 - 0.5 * Math.cos(2 * Math.PI * j / N);
    for (let k = 0; k <= 2 * MUR_CH; k++) { cs.push(new Float64Array(N)); sn.push(new Float64Array(N)); for (let j = 0; j < N; j++) { cs[k][j] = Math.cos(2 * Math.PI * k * j / N); sn[k][j] = Math.sin(2 * Math.PI * k * j / N); } }
    const B = [], seg = new Float64Array(N), P = new Float64Array(2 * MUR_CH + 1);
    for (let i = 0; i < nF; i++) {
      for (let j = 0; j < N; j++) seg[j] = y[i * H + j] * w[j];
      for (let k = 1; k <= 2 * MUR_CH; k++) { let re = 0, im = 0; const c = cs[k], s2 = sn[k]; for (let j = 0; j < N; j++) { re += seg[j] * c[j]; im -= seg[j] * s2[j]; } P[k] = re * re + im * im; }
      const row = new Float64Array(MUR_CH);
      for (let c = 0; c < MUR_CH; c++) row[c] = Math.log10((P[2 * c + 1] + P[2 * c + 2]) / 2 + 1e-10);
      B.push(row);
    }
    const dur = y.length / fd, keep = [];
    for (let i = 0; i < nF; i++) { const tc = (i * H + N / 2) / fd; if (tc >= edge && tc <= dur - edge) keep.push(i); }
    const use = keep.length ? keep : B.map((_, i) => i);
    // log power above the recording's quiet floor (10th percentile) in each band
    for (let c = 0; c < MUR_CH; c++) { const m = pctLinear(use.map(i => B[i][c]), 0.1); for (const r of B) r[c] -= m; }
    return B;
  }
  function murBeats(B, fd, peaks) {
    const ps = peaks.filter(p => p.label === 'S1' || p.label === 'S2').slice().sort((a, b) => a.t - b.t), out = [], nF = B.length, N = MUR_N, H = MUR_HOP;
    const jr = x => Math.floor(x + 0.5), cl = (v, a, b) => Math.max(a, Math.min(b, v));
    for (let i = 0; i + 2 < ps.length; i++) {
      const [p1, p2, p3] = [ps[i], ps[i + 1], ps[i + 2]];
      if (p1.label !== 'S1' || p2.label !== 'S2' || p3.label !== 'S1') continue;
      const t1 = p1.t, t2 = p2.t, t3 = p3.t, sy = t2 - t1, dy = t3 - t2;
      if (!(sy >= 0.16 && sy <= 0.6 && dy >= 0.12 && dy <= 1.6)) continue;
      const bounds = [[t1 - 0.04, t1 + 0.08], [t1 + 0.08, t2 - 0.04], [t2 - 0.04, t2 + 0.08], [t2 + 0.08, t3 - 0.04]];
      const G = []; for (let c = 0; c < MUR_CH; c++) G.push(new Float32Array(MUR_NB));
      let col = 0;
      bounds.forEach(([s, e], r) => {
        const n = MUR_REG[r];
        for (let j = 0; j < n; j++, col++) {
          const lo = s + (e - s) * j / n, hi = s + (e - s) * (j + 1) / n;
          const i0 = cl(Math.ceil((lo * fd - N / 2) / H), 0, nF - 1), i1 = cl(Math.ceil((hi * fd - N / 2) / H), 0, nF);
          if (i1 <= i0) { const k = cl(jr(((lo + hi) / 2 * fd - N / 2) / H), 0, nF - 1); for (let c = 0; c < MUR_CH; c++) G[c][col] = B[k][c]; }
          else for (let c = 0; c < MUR_CH; c++) { let sm = 0; for (let k = i0; k < i1; k++) sm += B[k][c]; G[c][col] = sm / (i1 - i0); }
        }
      });
      out.push({ G, t1, t2, t3 });
    }
    return out;
  }
  function murPooled(G) {
    const W = MUR, h = conv(conv(G, W['c1.weight'], W['c1.bias'], 1, true), W['c2.weight'], W['c2.bias'], 2, true);
    const CH = h.length, f = [];
    let a = 0;
    for (const n of MUR_REG) { for (let c = 0; c < CH; c++) { let s = 0; for (let t = a; t < a + n; t++) s += h[c][t]; f.push(s / n); } a += n; }
    return f;
  }
  function murScore(G) {
    // systolic score: the beat measured against its own diastole (each band's diastole average subtracted)
    const d0 = MUR_NB - MUR_REG[3], R = G.map(row => { let m = 0; for (let t = d0; t < MUR_NB; t++) m += row[t]; m /= MUR_NB - d0; return row.map(v => v - m); });
    const fr = murPooled(R), f = murPooled(G), CH = f.length / 4;
    // systolic murmur score: S1 and systole parts only (first 2*CH features); abnormal: all parts
    const W = MUR; let ls = W['sys.bias'][0], la = W['abn.bias'][0];
    for (let j = 0; j < 2 * CH; j++) ls += W['sys.weight'][0][j] * fr[j];
    for (let j = 0; j < f.length; j++) la += W['abn.weight'][0][j] * f[j];
    return { logit: [ls, la] };
  }
  function murmurModel(dx, fd, peaks, edge, hitMoved, Bpre) {
    if (!MUR) return null;
    const B = Bpre || murBands(dx, fd, edge); if (!B) return null;
    const all = murBeats(B, fd, peaks), beats = hitMoved ? all.filter(b => !hitMoved(b.t1, b.t3)) : all, meta = MUR._meta || {}, th = meta.thresholds || { murmur: 0.5, abnormal: 0.5 };
    if (beats.length < (meta.minBeats || 3)) return { n: beats.length, pMur: null, pAbn: null, beats: [] };
    let lm = 0, la = 0;
    const sig = z => 1 / (1 + Math.exp(-z)), out = [];
    for (const b of beats) {
      const r = murScore(b.G); lm += r.logit[0]; la += r.logit[1];
      out.push({ t1: b.t1, t2: b.t2, t3: b.t3, pm: sig(r.logit[0]), pa: sig(r.logit[1]) });
    }
    const pMur = sig(lm / beats.length), pAbn = sig(la / beats.length);
    return { n: beats.length, nMoved: all.length - beats.length, pMur, pAbn, thMur: th.murmur, thAbn: th.abnormal, flagMur: pMur >= th.murmur, flagAbn: pAbn >= th.abnormal, beats: out };
  }
  // ---------- picture AI: a second opinion on murmurs (ml/melcnn; picnet.json) ----------
  // A small image network on a log-mel spectrogram (24 bands, 25-800 Hz, 8 ms steps), 4 s windows. Needs no S1/S2 marks.
  let PIC = null;
  function setPicModel(w) {
    if (!w) { PIC = null; return; }
    PIC = { head: w.head, bias: w.bias, mix: w.mix, conv: w.conv.map(c => { const r = atob8(c.w), W = new Float32Array(r.length), k = r.length / c.out; for (let i = 0; i < r.length; i++) W[i] = r[i] * c.s[Math.floor(i / k)]; return { ni: c.in, no: c.out, W, b: c.b }; }) };
  }
  function atob8(t) { const A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/', m = new Uint8Array(128); for (let i = 0; i < 64; i++) m[A.charCodeAt(i)] = i; let n = t.length * 3 / 4; if (t.endsWith('==')) n -= 2; else if (t.endsWith('=')) n--; const o = new Int8Array(n); for (let i = 0, j = 0; i < t.length; i += 4) { const v = m[t.charCodeAt(i)] << 18 | m[t.charCodeAt(i + 1)] << 12 | m[t.charCodeAt(i + 2)] << 6 | m[t.charCodeAt(i + 3)]; o[j++] = v >> 16; if (j < n) o[j++] = v >> 8; if (j < n) o[j++] = v; } return o; }
  function picMel(x) {      // x at 4 kHz; 24 rows, each scaled to its own mean and spread
    const W = 128, H = 32, NF = 512, NB = 24, nF = Math.floor((x.length - W) / H) + 1, mel = f => 2595 * Math.log10(1 + f / 700), inv = v => 700 * (10 ** (v / 2595) - 1), e = [];
    for (let i = 0; i < NB + 2; i++) e.push(inv(mel(25) + (mel(800) - mel(25)) * i / (NB + 1)));
    const K1 = Math.ceil(800 / 4000 * NF), bk = [], cs = [], sn = [];
    for (let i = 0; i < NB; i++) { const r = new Float64Array(K1 + 1); for (let k = 0; k <= K1; k++) { const f = k * 4000 / NF; r[k] = Math.max(0, Math.min((f - e[i]) / (e[i + 1] - e[i]), (e[i + 2] - f) / (e[i + 2] - e[i + 1]))); } bk.push(r); }
    for (let k = 0; k <= K1; k++) { const c = new Float64Array(W), q = new Float64Array(W); for (let j = 0; j < W; j++) { const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * j / (W - 1)); c[j] = w * Math.cos(2 * Math.PI * k * j / NF); q[j] = w * Math.sin(2 * Math.PI * k * j / NF); } cs.push(c); sn.push(q); }
    const M = Array.from({ length: NB }, () => new Float32Array(nF)), P = new Float64Array(K1 + 1);
    for (let t = 0; t < nF; t++) {
      for (let k = 0; k <= K1; k++) { const c = cs[k], q = sn[k]; let re = 0, im = 0; for (let j = 0, o = t * H; j < W; j++, o++) { re += x[o] * c[j]; im += x[o] * q[j]; } P[k] = re * re + im * im; }
      for (let i = 0; i < NB; i++) { let v = 1e-10; const r = bk[i]; for (let k = 0; k <= K1; k++) v += r[k] * P[k]; M[i][t] = Math.log(v); }
    }
    for (const r of M) { let m = 0, v = 0; for (const q of r) m += q; m /= nF; for (const q of r) v += (q - m) ** 2; const sd = Math.sqrt(v / nF) + 1e-5; for (let t = 0; t < nF; t++) r[t] = (r[t] - m) / sd; }
    return M;
  }
  function picConv(X, F, T, c) {      // 3 x 3, zero padding, ReLU. X: channels, each F rows of T
    const Y = [];
    for (let o = 0; o < c.no; o++) {
      const y = new Float32Array(F * T).fill(c.b[o]);
      for (let i = 0; i < c.ni; i++) { const x = X[i]; for (let d = 0; d < 3; d++) {
        const w = (o * c.ni + i) * 9 + d * 3, a = c.W[w], b = c.W[w + 1], e = c.W[w + 2];
        for (let f = Math.max(0, 1 - d); f < Math.min(F, F + 1 - d); f++) { const p = (f + d - 1) * T, q = f * T; y[q] += b * x[p] + e * x[p + 1]; for (let t = 1; t < T - 1; t++) y[q + t] += a * x[p + t - 1] + b * x[p + t] + e * x[p + t + 1]; y[q + T - 1] += a * x[p + T - 2] + b * x[p + T - 1]; } } }
      for (let t = 0; t < y.length; t++) if (y[t] < 0) y[t] = 0; Y.push(y);
    }
    return Y;
  }
  // score of each 4 s window (2 s steps); windows where the phone moved are left out when others remain. hit(t0, t1): moved then?
  function picScore(x, fs, hit) {
    if (!PIC) return null; const x4 = fs === 4000 ? x : decimate(x, fs, 4000).x; if (x4.length < 8000) return null;
    let M = picMel(x4), T = M[0].length, F = 24; if (T < 500) { M = M.map(r => Float32Array.from({ length: 500 }, (_, i) => r[i % T])); T = 500; }
    let X = [new Float32Array(F * T)]; M.forEach((r, f) => X[0].set(r, f * T));
    for (let l = 0; l < 6; l++) { X = picConv(X, F, T, PIC.conv[l]); if (l % 2) { const F2 = F >> 1, T2 = T >> 1; X = X.map(x => { const y = new Float32Array(F2 * T2); for (let f = 0; f < F2; f++) for (let t = 0; t < T2; t++) { const p = 2 * f * T + 2 * t, q = p + T; y[f * T2 + t] = Math.max(x[p], x[p + 1], x[q], x[q + 1]); } return y; }); F = F2; T = T2; } }
    const n = X.length, all = [];
    for (let i = 0; i + 62 <= T; i += 31) { let s = PIC.bias; for (let c = 0; c < n; c++) { let m = 0, mx = -Infinity; for (let t = i; t < i + 62; t++) { let v = 0; for (let f = 0; f < F; f++) v += X[c][f * T + t]; v /= F; m += v; if (v > mx) mx = v; } s += PIC.head[c] * m / 62 + PIC.head[n + c] * mx; } all.push([i * 0.064, (i + 62) * 0.064, s]); }
    const ok = hit ? all.filter(w => !hit(w[0], w[1])) : all, use = ok.length ? ok : all; return use.reduce((a, w) => a + w[2], 0) / use.length;
  }
  // one murmur score from both AIs, on the log-odds scale (ml/melcnn/mix.py). Changes ai in place; without the picture AI the beat score stands.
  function picJoin(ai, x, fs, hit) {
    if (!PIC || !PIC.mix || !ai || ai.pMur === null || ai.pic !== undefined) return ai; const q = picScore(x, fs, hit); if (q === null) return ai;
    const lo = p => { p = Math.max(1e-6, Math.min(1 - 1e-6, p)); return Math.log(p / (1 - p)); }, m = PIC.mix;
    ai.pBeat = ai.pMur; ai.pic = q; ai.mul = m.beat; ai.off = m.pic * q + m.add; ai.pMur = 1 / (1 + Math.exp(-(m.beat * lo(ai.pBeat) + ai.off))); ai.flagMur = ai.pMur >= ai.thMur; return ai;
  }
  // ---------- AF rhythm screen (ml/af_train.py; afnet.json) ----------
  let AF = null;
  function setAfModel(w) { AF = w; }
  // beats the phone can time reliably: S1, S2, next S1, with plausible systole and diastole (as murBeats)
  function afBeats(peaks) {
    const ps = peaks.filter(p => p.label === 'S1' || p.label === 'S2').slice().sort((a, b) => a.t - b.t), out = [];
    for (let i = 0; i + 2 < ps.length; i++) {
      const [p1, p2, p3] = [ps[i], ps[i + 1], ps[i + 2]];
      if (p1.label !== 'S1' || p2.label !== 'S2' || p3.label !== 'S1') continue;
      const sy = p2.t - p1.t, dy = p3.t - p2.t;
      if (sy >= 0.16 && sy <= 0.6 && dy >= 0.12 && dy <= 1.6) out.push([p1.t, p2.t, p3.t]);
    }
    return out;
  }
  // artifact guard, no model: drop a beat whose S1-to-S2 time doesn't fit the others (allowing systole to
  // shorten after a short preceding cycle, as in AF). Mirrors clean_intervals in ml/af_train.py.
  function afClean(times, tol = 0.06) {
    const med = v => pctLinear(v, 0.5), n = times.length, close = (a, b) => Math.abs(a - b) < 1e-6;
    if (!n) return { rr: [], adj: [], kept: 0, total: 0, ok: [] };
    const t1 = times.map(b => b[0]), t3 = times.map(b => b[2]), sysT = times.map(b => b[1] - b[0]);
    const prev = new Array(n).fill(NaN);
    for (let k = 1; k < n; k++) if (close(t1[k], t3[k - 1])) prev[k] = t3[k - 1] - t1[k - 1];
    let ok = new Array(n).fill(true);
    if (n >= 4) {
      const h = prev.map(v => !isNaN(v)), nh = h.filter(Boolean).length;
      let b = 0;
      const hx = prev.filter((v, k) => h[k]), hy = sysT.filter((v, k) => h[k]);
      if (nh >= 4 && Math.max(...hx) - Math.min(...hx) > 0.05) {
        let x = hx, y = hy;
        for (let it = 0; it < 2; it++) {
          const xm = mean(x), ym = mean(y); let vx = 0, cxy = 0;
          for (let j = 0; j < x.length; j++) { vx += (x[j] - xm) ** 2; cxy += (x[j] - xm) * (y[j] - ym); }
          b = Math.max(0, Math.min(0.25, vx > 0 ? cxy / vx : 0));
          const r = y.map((v, j) => v - b * x[j]), mr = med(r), keep = r.map(v => Math.abs(v - mr) <= tol);
          if (keep.filter(Boolean).length < 4) break;
          x = x.filter((v, j) => keep[j]); y = y.filter((v, j) => keep[j]);
        }
      }
      const off = nh >= 4 ? med(hy.map((v, j) => v - b * hx[j])) : med(sysT), ms = med(sysT);
      ok = sysT.map((s, k) => Math.abs(h[k] ? s - b * prev[k] - off : s - ms) <= tol);
    }
    const rr = [], adj = []; let last = null;
    for (let k = 0; k < n; k++) {
      if (!ok[k]) { last = null; continue; }
      adj.push(last !== null && close(t1[k], last)); rr.push(t3[k] - t1[k]); last = t3[k];
    }
    return { rr, adj, kept: ok.filter(Boolean).length, total: n, ok };
  }
  // ---- rhythm word (ml/rhythm): only gaps between beats that can be trusted count ----
  // Sound: a gap counts when its S1-to-S2 timing fits the other beats (afClean), the beat looks like the others, nothing moved, and
  // the beat after it fits too, because one wrong S1 spoils the gap on both sides. Gaps are never dropped for being long or short:
  // that would hide real early beats. Fewer than 8 trusted gaps, or under half of them, gives no answer.
  const RHY_MIN = 8, RHY_SHARE = 0.5;
  function rhythmOf(g, adj, total) {
    const n = g.length, out = { n, total, left: Math.max(0, total - n), gaps: g, cv: null, rmssd: null, word: 'unknown' };
    if (total < RHY_MIN) return out;
    if (n < RHY_MIN || n < RHY_SHARE * total) { out.word = 'unclear'; return out; }
    out.cv = std0(g) / mean(g); const d = []; for (let k = 1; k < n; k++) if (adj[k]) d.push((g[k] - g[k - 1]) ** 2);
    out.rmssd = d.length ? Math.sqrt(mean(d)) * 1000 : null; out.word = out.cv < 0.08 ? 'regular' : out.cv < 0.15 ? 'variable' : 'irregular'; return out;
  }
  const std0 = v => { const m = mean(v); let s = 0; for (const q of v) s += (q - m) ** 2; return Math.sqrt(s / v.length); };
  function rhythmSound(peaks, hitMoved, shape) {
    const s1 = peaks.filter(p => p.label === 'S1').map(p => p.t); let total = 0;
    for (let k = 1; k < s1.length; k++) { const d = s1[k] - s1[k - 1]; if (d >= 0.3 && d <= 2.2 && !(hitMoved && hitMoved(s1[k - 1], s1[k]))) total++; }
    const T = afBeats(peaks).filter(b => !(hitMoved && hitMoved(b[0], b[2]))); if (!T.length) return rhythmOf([], [], total);
    const odd = new Set(); if (shape && shape.length >= 3) { const cs = shapeCorr(shape); shape.forEach((b, k) => { if (cs[k] < 0.3) odd.add(b.t1); }); }
    const fit = afClean(T).ok, ok = T.map((b, k) => fit[k] && !odd.has(b[0])), by = new Map(T.map((b, k) => [b[0], ok[k]])), g = [], adj = []; let last = null;
    T.forEach((b, k) => { if (!ok[k] || by.get(b[2]) === false) { last = null; return; } adj.push(last !== null && Math.abs(b[0] - last) < 1e-6); g.push(b[2] - b[0]); last = b[2]; });
    return rhythmOf(g, adj, total);
  }
  // Motion: the beats have no S1 and S2, so each beat's certainty (does it move the chest like the others, motBeats) decides
  function rhythmMotion(m) {
    const { beats, w } = motBeats(m), g = [], adj = []; let total = 0, ch = false;
    for (let k = 1; k < beats.length; k++) {
      const d = beats[k] - beats[k - 1]; if (d < 0.25 || d >= 2.2 || m.art.some(([x, y]) => beats[k] > x && beats[k - 1] < y)) { ch = false; continue; }
      total++; if (Math.min(w[k], w[k - 1]) < 0.5) { ch = false; continue; } g.push(d); adj.push(ch); ch = true;
    }
    return rhythmOf(g, adj, total);
  }
  // irregularity measures of the kept S1-to-S1 intervals. Mirrors features() in ml/af_train.py.
  function afFeatures(rr, adj, minN) {
    const n = rr.length; if (n < minN) return null;
    const m = mean(rr), med = pctLinear(rr, 0.5), d = [];
    for (let k = 1; k < n; k++) if (adj[k]) d.push(rr[k] - rr[k - 1]);
    if (d.length < minN - 2) return null;
    const rmssd = Math.sqrt(mean(d.map(v => v * v))) / m, masd = pctLinear(d.map(Math.abs), 0.5) / med, cv = std(rr) / m;
    const spread = (pctLinear(rr, 0.9) - pctLinear(rr, 0.1)) / med;
    let tp = 0, tn = 0, a = 0, bb = 0;
    for (let k = 1; k < n - 1; k++) if (adj[k] && adj[k + 1]) {
      const d0 = rr[k] - rr[k - 1], d1 = rr[k + 1] - rr[k]; tn++; if (d0 * d1 < 0) tp++; a += d0 * d1; bb += 0.5 * (d0 * d0 + d1 * d1);
    }
    const tpr = tn ? tp / tn : 0.5, ddc = bb > 0 ? a / bb : 0, pbig = mean(d.map(v => Math.abs(v) > 0.1 * med ? 1 : 0));
    let num = 0, ss = 0; for (let k = 1; k < n; k++) if (adj[k]) num += (rr[k] - m) * (rr[k - 1] - m);
    for (const v of rr) ss += (v - m) ** 2;
    const den = ss * (d.length / n), ac1 = den > 0 ? num / den : 0;
    const prem = new Array(n).fill(false);
    for (let k = 1; k < n; k++) if (adj[k] && rr[k - 1] < 0.85 * med && rr[k] > 1.08 * med) prem[k - 1] = prem[k] = true;
    const keep = []; for (let k = 1; k < n; k++) if (adj[k] && !prem[k] && !prem[k - 1]) keep.push(Math.abs(rr[k] - rr[k - 1]));
    const masd2 = keep.length >= 4 ? pctLinear(keep, 0.5) / med : masd, pprem = mean(prem.map(Number)), e = 1e-3;
    // steady-beat share: fraction of gaps within 5% / 10% of the usual gap (extra beats: high; AF: low)
    const st5 = mean(rr.map(v => Math.abs(v - med) < 0.05 * med ? 1 : 0)), st10 = mean(rr.map(v => Math.abs(v - med) < 0.10 * med ? 1 : 0));
    const f = [Math.log(rmssd + e), Math.log(masd + e), Math.log(cv + e), Math.log(spread + e), tpr, ddc, pbig, ac1, Math.log(masd2 + e), pprem, st5, st10];
    return f;
  }
  // ---- confidence-weighted beats (ml/af_policies.py, policy 4): nothing thrown out except the impossible; each
  // beat counts by how sure the network was, how much it looks like the other beats and how well its timing fits.
  function afLoose(peaks) {
    const ps = peaks.filter(p => p.label === 'S1' || p.label === 'S2').slice().sort((a, b) => a.t - b.t), out = [];
    const cf = p => p.conf === undefined ? 1 : p.conf;
    for (let i = 0; i + 2 < ps.length; i++) {
      const [p1, p2, p3] = [ps[i], ps[i + 1], ps[i + 2]];
      if (p1.label !== 'S1' || p2.label !== 'S2' || p3.label !== 'S1') continue;
      const sy = p2.t - p1.t, dy = p3.t - p2.t;
      if (sy >= 0.10 && sy <= 0.6 && dy >= Math.max(0.04, 0.08 * (p3.t - p1.t)) && dy <= 1.6) out.push([p1.t, p2.t, p3.t, Math.min(cf(p1), cf(p2), cf(p3))]);
    }
    return out;
  }
  // timing-fit residual of each beat's S1-to-S2 time (the artifact guard's fit). Mirrors guard_keep in ml/af_policies.py.
  function afResid(times, tol = 0.06) {
    const n = times.length; if (n < 4) return new Array(n).fill(0);
    const med = v => pctLinear(v, 0.5), close = (a, b) => Math.abs(a - b) < 1e-6;
    const t1 = times.map(b => b[0]), t3 = times.map(b => b[2]), sysT = times.map(b => b[1] - b[0]), prev = new Array(n).fill(NaN);
    for (let k = 1; k < n; k++) if (close(t1[k], t3[k - 1])) prev[k] = t3[k - 1] - t1[k - 1];
    const h = prev.map(v => !isNaN(v)), nh = h.filter(Boolean).length, hx = prev.filter((v, k) => h[k]), hy = sysT.filter((v, k) => h[k]);
    let b = 0;
    if (nh >= 4 && Math.max(...hx) - Math.min(...hx) > 0.05) {
      let x = hx, y = hy;
      for (let it = 0; it < 2; it++) {
        const xm = mean(x), ym = mean(y); let vx = 0, cxy = 0;
        for (let j = 0; j < x.length; j++) { vx += (x[j] - xm) ** 2; cxy += (x[j] - xm) * (y[j] - ym); }
        b = Math.max(0, Math.min(0.25, vx > 0 ? cxy / vx : 0));
        const r = y.map((v, j) => v - b * x[j]), mr = med(r), keep = r.map(v => Math.abs(v - mr) <= tol);
        if (keep.filter(Boolean).length < 4) break;
        x = x.filter((v, j) => keep[j]); y = y.filter((v, j) => keep[j]);
      }
    }
    const off = nh >= 4 ? med(hy.map((v, j) => v - b * hx[j])) : med(sysT), ms = med(sysT);
    return sysT.map((s, k) => h[k] ? s - b * prev[k] - off : s - ms);
  }
  // weighted quantile, equal values merged first (beat times sit on a 10 ms grid). Mirrors wq in ml/af_policies.py.
  function wq(v, w, q) {
    let ws = 0; for (const x of w) ws += x;
    if (!(ws > 0)) return pctLinear(v, 0.5);
    const o = v.map((x, i) => i).sort((a, b) => v[a] - v[b]), u = [], uw = [];
    for (const i of o) { if (u.length && u[u.length - 1] === v[i]) uw[uw.length - 1] += w[i]; else { u.push(v[i]); uw.push(w[i]); } }
    let tot = 0; for (const x of uw) tot += x;
    const c = []; let cs = 0; for (const x of uw) { cs += x; c.push(cs - 0.5 * x); }
    const x = q * tot;
    if (x <= c[0]) return u[0];
    if (x >= c[c.length - 1]) return u[u.length - 1];
    let j = 1; while (c[j] < x) j++;
    return u[j - 1] + (u[j] - u[j - 1]) * (x - c[j - 1]) / (c[j] - c[j - 1]);
  }
  // afFeatures with every beat weighted by its confidence. Mirrors features_w in ml/af_policies.py.
  function afFeaturesW(rr, adj, w, minN) {
    const n = rr.length; let wsum = 0; for (const x of w) wsum += x;
    if (n < minN || wsum < minN * 0.5) return null;
    const avg = (v, ww) => { let a = 0, s = 0; for (let i = 0; i < v.length; i++) { a += v[i] * ww[i]; s += ww[i]; } return a / s; };
    const m = avg(rr, w), med = wq(rr, w, 0.5), ks = [];
    for (let k = 1; k < n; k++) if (adj[k]) ks.push(k);
    if (ks.length < minN - 2) return null;
    const d = ks.map(k => rr[k] - rr[k - 1]), wd = ks.map(k => Math.min(w[k], w[k - 1]) + 1e-9);
    const rmssd = Math.sqrt(avg(d.map(x => x * x), wd)) / m, masd = wq(d.map(Math.abs), wd, 0.5) / med;
    const cv = Math.sqrt(avg(rr.map(x => (x - m) ** 2), w)) / m, spread = (wq(rr, w, 0.9) - wq(rr, w, 0.1)) / med;
    let tp = 0, tn = 0, a = 0, bb = 0;
    for (let k = 1; k < n - 1; k++) if (adj[k] && adj[k + 1]) {
      const ww = Math.min(w[k - 1], w[k], w[k + 1]), d0 = rr[k] - rr[k - 1], d1 = rr[k + 1] - rr[k];
      tn += ww; if (d0 * d1 < 0) tp += ww; a += ww * d0 * d1; bb += ww * 0.5 * (d0 * d0 + d1 * d1);
    }
    const tpr = tn > 0 ? tp / tn : 0.5, ddc = bb > 0 ? a / bb : 0, pbig = avg(d.map(x => Math.abs(x) > 0.1 * med ? 1 : 0), wd);
    let num = 0; for (const k of ks) num += Math.min(w[k], w[k - 1]) * (rr[k] - m) * (rr[k - 1] - m);
    let sw = 0; for (let i = 0; i < n; i++) sw += w[i] * (rr[i] - m) ** 2;
    let wds = 0; for (const x of wd) wds += x;
    const den = sw * (wds / wsum), ac1 = den > 0 ? num / den : 0;
    const prem = new Array(n).fill(false);
    for (const k of ks) if (rr[k - 1] < 0.85 * med && rr[k] > 1.08 * med) prem[k - 1] = prem[k] = true;
    const kv = [], kw = [];
    for (const k of ks) if (!prem[k] && !prem[k - 1]) { kv.push(Math.abs(rr[k] - rr[k - 1])); kw.push(Math.min(w[k], w[k - 1]) + 1e-9); }
    const masd2 = kv.length >= 4 ? wq(kv, kw, 0.5) / med : masd, e = 1e-3;
    const pprem = avg(prem.map(Number), w);
    const st5 = avg(rr.map(x => Math.abs(x - med) < 0.05 * med ? 1 : 0), w), st10 = avg(rr.map(x => Math.abs(x - med) < 0.10 * med ? 1 : 0), w);
    return [Math.log(rmssd + e), Math.log(masd + e), Math.log(cv + e), Math.log(spread + e), tpr, ddc, pbig, ac1, Math.log(masd2 + e), pprem, st5, st10];
  }
  function afScore(f) {
    const z = f.map((v, j) => (v - AF.mu[j]) / AF.sd[j]);
    let o;
    if (AF.W1) { o = AF.b2; for (let h = 0; h < AF.W1.length; h++) { let s = AF.b1[h]; for (let j = 0; j < z.length; j++) s += AF.W1[h][j] * z[j]; o += AF.W2[h] * Math.tanh(s); } }
    else { o = AF.b; for (let j = 0; j < z.length; j++) o += AF.w[j] * z[j]; }
    return 1 / (1 + Math.exp(-o));
  }
  // beat-shape check: each beat's 12 x 40 band-energy grid (murBeats) against the recording's median beat;
  // a beat that doesn't look like the others (correlation under 0.3) is left out of the rhythm check.
  // Mirrors shape_corr in ml/audio_stress.py.
  function shapeCorr(beats) {
    const n = beats.length; if (n < 3) return beats.map(() => 1);
    const F = beats.map(b => { const v = new Float64Array(MUR_CH * MUR_NB); let k = 0; for (let c = 0; c < MUR_CH; c++) for (let j = 0; j < MUR_NB; j++) v[k++] = b.G[c][j]; return v; });
    const L = F[0].length, T = new Float64Array(L), col = new Array(n);
    for (let k = 0; k < L; k++) { for (let i = 0; i < n; i++) col[i] = F[i][k]; T[k] = pctLinear(col, 0.5); }
    const ctr = v => { let m = 0; for (const x of v) m += x; m /= v.length; return v.map(x => x - m); };
    const Tc = ctr(T); let tn = 0; for (const x of Tc) tn += x * x; tn = Math.sqrt(tn);
    return F.map(v => { const c = ctr(v); let d = 0, nn = 0; for (let k = 0; k < L; k++) { d += c[k] * Tc[k]; nn += c[k] * c[k]; } return d / (Math.sqrt(nn) * tn + 1e-9); });
  }
  function afModel(peaks, hitMoved, shapeBeats) {
    if (!AF) return null;
    const meta = AF._meta || {}, minN = meta.minN || 8;
    const all = afBeats(peaks);
    let odd = new Set();
    if (shapeBeats && shapeBeats.length >= 3) { const cs = shapeCorr(shapeBeats); shapeBeats.forEach((b, k) => { if (cs[k] < (meta.shapeMin || 0.3)) odd.add(b.t1); }); }
    const times = all.filter(b => !(hitMoved && hitMoved(b[0], b[2])) && !odd.has(b[0])), nMoved = all.filter(b => hitMoved && hitMoved(b[0], b[2])).length;
    const nOdd = all.filter(b => odd.has(b[0]) && !(hitMoved && hitMoved(b[0], b[2]))).length;
    const c = afClean(times), fs = afFeatures(c.rr, c.adj, minN);
    const dropped = times.filter((b, k) => !c.ok[k]).concat(all.filter(b => odd.has(b[0]))).map(b => ({ t1: b[0], t2: b[1], t3: b[2] }));
    let f = fs, nDoubt = null, nLoose = null;
    if (meta.policy === 'w+learned') {
      // AI sees: confidence-weighted measures, strict measures, share of doubtful beats (25 inputs)
      const sh = new Map(); if (shapeBeats && shapeBeats.length >= 3) { const cs = shapeCorr(shapeBeats); shapeBeats.forEach((b, k) => sh.set(b.t1, cs[k])); }
      const tl = afLoose(peaks).filter(b => !(hitMoved && hitMoved(b[0], b[2])));
      let fw = null, doubt = 1;
      if (tl.length >= minN) {
        const res = afResid(tl), w = tl.map((b, k) => b[3] * Math.max(0, Math.min(1, (sh.has(b[0]) ? sh.get(b[0]) : 1) / 0.6)) * Math.exp(-((res[k] / 0.06) ** 2)));
        const rr = [], adj = []; let last = null;
        for (const b of tl) { adj.push(last !== null && Math.abs(b[0] - last) < 1e-6); rr.push(b[2] - b[0]); last = b[2]; }
        fw = afFeaturesW(rr, adj, w, minN);
        nDoubt = w.filter(x => x < (meta.weightMin || 0.3)).length; nLoose = tl.length; doubt = nDoubt / nLoose;
      }
      if (!fs) doubt = 1;
      if (!fs && !fw) f = null;
      else { const base = fs || fw; f = (fw || base).concat(fs || base, [doubt]); }
    }
    if (!f) return { n: c.rr.length, kept: c.kept, total: c.total, nMoved, nOdd, nDoubt, nLoose, p: null, th: meta.threshold, flag: false, dropped };
    const p = afScore(f);
    // plain-math rule beside the model: typical beat-to-beat change in S1-to-S1 time (early-beat/pause pairs
    // removed), as a share of the usual gap. Both agree -> flag; only one -> borderline.
    const ri = meta.ruleIndex || 8, rule = Math.exp(f[ri]) - 1e-3, ruleTh = meta.ruleThreshold || 0.128, ruleFlag = rule >= ruleTh, aiFlag = p >= meta.threshold;
    const fb = fs || f;
    return { n: c.rr.length, kept: c.kept, total: c.total, nMoved, nOdd, nDoubt, nLoose, p, th: meta.threshold, aiFlag, rule, ruleTh, ruleFlag,
      flag: aiFlag && ruleFlag, borderline: aiFlag !== ruleFlag, dropped, masd: Math.exp(fb[1]) - 1e-3, ac1: fb[7], f };
  }

  // AF check on beats from the motion sensor (one time per beat, no S1/S2): the same interval measures, AI and
  // math rule as the sound check. Gaps that cross a left-out stretch, or are longer than 2 s, are not used and
  // break the beat-to-beat chain. Every beat counts fully (the motion beat finder has no per-beat certainty yet).
  function afFromBeats(beats, art) {
    if (!AF) return null;
    const meta = AF._meta || {}, minN = meta.minN || 8;
    const cross = (a, b) => (art || []).some(([x, y]) => b > x && a < y);
    const rr = [], adj = []; let chain = false, skipped = 0;
    for (let k = 1; k < beats.length; k++) {
      const d = beats[k] - beats[k - 1];
      if (d < 0.25 || d > 2 || cross(beats[k - 1], beats[k])) { chain = false; skipped++; continue; }
      adj.push(chain); rr.push(d); chain = true;
    }
    const fs = afFeatures(rr, adj, minN);
    const base = { n: rr.length, kept: rr.length, total: rr.length + skipped, nMoved: skipped, nOdd: 0, nDoubt: null, nLoose: null, th: meta.threshold, dropped: [], motion: true };
    if (!fs) return Object.assign(base, { p: null, flag: false });
    let f = fs;
    if (meta.policy === 'w+learned') f = afFeaturesW(rr, adj, rr.map(() => 1), minN).concat(fs, [0]);
    const p = afScore(f), ri = meta.ruleIndex || 8, rule = Math.exp(f[ri]) - 1e-3, ruleTh = meta.ruleThreshold || 0.128, ruleFlag = rule >= ruleTh, aiFlag = p >= meta.threshold;
    return Object.assign(base, { p, aiFlag, rule, ruleTh, ruleFlag, flag: aiFlag && ruleFlag, borderline: aiFlag !== ruleFlag, masd: Math.exp(fs[1]) - 1e-3, ac1: fs[7], f });
  }

  // heart rate variability from beat times (S1 from the sound, or motion beats). Standard time-domain measures on
  // normal-to-normal intervals: a gap that crosses a left-out stretch, or is outside 0.3-2 s, is not used and breaks
  // the chain; a gap more than 20% away from the local median (an extra beat or a missed one) is dropped too.
  function hrv(times, skip) {
    const cross = (a, b) => (skip || []).some(([x, y]) => b > x && a < y);
    const raw = [];
    for (let k = 1; k < times.length; k++) { const d = times[k] - times[k - 1]; raw.push(d >= 0.3 && d <= 2 && !cross(times[k - 1], times[k]) ? d : null); }
    const total = raw.filter(v => v !== null).length, nn = [], adj = [];
    let chain = false;
    for (let k = 0; k < raw.length; k++) {
      const d = raw[k]; if (d === null) { chain = false; continue; }
      const loc = raw.slice(Math.max(0, k - 5), k + 6).filter(v => v !== null), lm = median(loc);
      if (Math.abs(d - lm) > 0.2 * lm) { chain = false; continue; }
      nn.push(d); adj.push(chain); chain = true;
    }
    if (nn.length < 3) return { n: nn.length, total };
    const m = mean(nn), sdnn = std(nn) * 1000, diffs = [];
    for (let k = 1; k < nn.length; k++) if (adj[k]) diffs.push(nn[k] - nn[k - 1]);
    const rmssd = diffs.length ? Math.sqrt(mean(diffs.map(v => v * v))) * 1000 : null;
    const pnn50 = diffs.length ? diffs.filter(v => Math.abs(v) > 0.05).length / diffs.length * 100 : null;
    return { n: nn.length, total, nDiff: diffs.length, meanNN: m * 1000, hr: 60 / m, sdnn, rmssd, pnn50 };
  }

  function setSegModel(w) { SEG = w; }
  let SEGF = null;      // the same network trained further on fast hearts (ml/fast); used only when the heart is fast
  function setSegFast(w) { SEGF = w; }
  const FAST_NET = 155, SEG_RATE = 50, SEG_BANDS = [[25, 45], [45, 80], [80, 150], [150, 400]], SEG_DIL = [1, 2, 4, 8, 16, 32];
  function segFeatures(pcg, fd) {
    const chans = [pcg].concat(SEG_BANDS.map(([lo, hi]) => filtfilt(bandpass(lo, hi, fd), pcg, fd)));
    return chans.map(y => {
      const e = Float32Array.from(envelope(y, fd, 0.04, SEG_RATE), v => Math.log(v + 1e-8));
      const lo = percentile(e, 0.05), md = percentile(e, 0.5), hi = percentile(e, 0.95);
      return e.map(v => (v - md) / (hi - lo + 1e-6));
    });
  }
  function conv(x, W, B, dil, relu) {           // x: [cin][T], W: [cout][cin][k]
    const T = x[0].length, k = W[0][0].length, pad = dil * (k - 1) / 2, out = [];
    for (let o = 0; o < W.length; o++) {
      const y = new Float32Array(T).fill(B[o]);
      for (let c = 0; c < x.length; c++) {
        const xc = x[c], w = W[o][c];
        for (let j = 0; j < k; j++) {
          const wj = w[j], off = j * dil - pad;
          const t0 = Math.max(0, -off), t1 = Math.min(T, T - off);
          for (let t = t0; t < t1; t++) y[t] += wj * xc[t + off];
        }
      }
      if (relu) for (let t = 0; t < T; t++) if (y[t] < 0) y[t] = 0;
      out.push(y);
    }
    return out;
  }
  function segNet(F, W) {
    const relu = a => a.map(y => y.map(v => v > 0 ? v : 0));
    let h = conv(F, W['inp.weight'], W['inp.bias'], 1, true);
    SEG_DIL.forEach((d, i) => {
      const c = conv(h, W['blocks.' + i + '.weight'], W['blocks.' + i + '.bias'], d, true);
      const m = conv(c, W['mix.' + i + '.weight'], W['mix.' + i + '.bias'], 1, false);
      h = h.map((y, o) => y.map((v, t) => v + m[o][t]));
    });
    return conv(relu(h), W['out.weight'], W['out.bias'], 1, false);   // [4][T] logits
  }
  function segViterbi(L, stay = 0.85) {
    const T = L[0].length, ls = Math.log(stay), la = Math.log(1 - stay);
    const lp = t => { const m = Math.max(L[0][t], L[1][t], L[2][t], L[3][t]); const z = m + Math.log(L.reduce((s, r) => s + Math.exp(r[t] - m), 0)); return [0, 1, 2, 3].map(k => L[k][t] - z); };
    let dp = lp(0); const bp = new Int8Array(T * 4);
    for (let t = 1; t < T; t++) {
      const l = lp(t), nd = [];
      for (let k = 0; k < 4; k++) { const p = (k + 3) % 4, sk = dp[k] + ls, ad = dp[p] + la; bp[t * 4 + k] = sk >= ad ? k : p; nd.push(Math.max(sk, ad) + l[k]); }
      dp = nd;
    }
    const path = new Int8Array(T); path[T - 1] = dp.indexOf(Math.max(...dp));
    for (let t = T - 1; t > 0; t--) path[t - 1] = bp[t * 4 + path[t]];
    return path;
  }
  function segPeaks(pcg, fd, env, rate, W) {
    const L = segNet(segFeatures(pcg, fd), W || SEG), path = segViterbi(L), out = [];
    // the network's certainty that a frame is in state s (softmax of its four outputs)
    const prob = (s, t) => { const m = Math.max(L[0][t], L[1][t], L[2][t], L[3][t]); let z = 0; for (let k = 0; k < 4; k++) z += Math.exp(L[k][t] - m); return Math.exp(L[s][t] - m) / z; };
    for (let t = 0; t < path.length;) {
      const s = path[t]; let u = t; while (u < path.length && path[u] === s) u++;
      if (s === 0 || s === 2) {
        // the loudest point in or just before the segment the network marked (its labels run slightly late)
        const a = Math.max(0, Math.round((t / SEG_RATE - 0.08) * rate)), b = Math.min(env.length - 1, Math.round((u / SEG_RATE + 0.03) * rate));
        let m = Math.min(a, env.length - 1); for (let i = a; i <= b; i++) if (env[i] > env[m]) m = i;
        let cf = 0; for (let i = t; i < u; i++) cf += prob(s, i);
        out.push({ t: m / rate, label: s === 0 ? 'S1' : 'S2', amp: env[m], conf: cf / (u - t) });
      }
      t = u;
    }
    return out;
  }

  // ---------- main analysis ----------
  function analyze(input, fs, opts) {
    opts = Object.assign({ denoise: false, contrast: true, labeler: 'dp', moved: [] }, opts);
    // moved: the phone moved (motion sensor); spoken: the app was speaking an instruction. Beats in either are left out.
    // acrossTalk: two sounds with a cut between them did not follow each other, so their spacing means nothing
    const acrossTalk = (t0, t1) => (opts.spoken || []).some(([a, b]) => t1 > a && t0 < b);
    const moved = opts.moved || [], spoken = opts.spoken || [], skip = moved.concat(spoken), hitMoved = (t0, t1) => skip.some(([a, b]) => t1 > a && t0 < b);
    const N = input.length, dur = N / fs;
    if (dur < 4) return { error: 'Recording is shorter than 4 seconds.' };

    let ss = 0, clip = 0;
    for (let i = 0; i < N; i++) { const v = input[i]; ss += v * v; if (Math.abs(v) >= 0.985) clip++; }
    const rmsDb = 20 * Math.log10(Math.sqrt(ss / N) + 1e-12);

    const d = decimate(input, fs, 2000), fd = d.fs;
    const pcg = filtfilt(bandpass(25, 400, fd), d.x, fd);
    const low = filtfilt(bandpass(25, 150, fd), d.x, fd);
    const hi = fs >= 2400 ? filtfilt(butter4('hp', 600, fs), input, fs) : null;

    const edge = 0.35; // seconds ignored at each end (filter settling, handling thumps)
    let bandsMemo; const bandsOnce = () => bandsMemo === undefined ? (bandsMemo = murBands(d.x, fd, edge)) : bandsMemo;
    const a = Math.round(edge * fd), b = pcg.length - a;
    const rPcg = rms(pcg, a, b) + 1e-12, rLow = rms(low, a, b);
    const rHi = hi ? rms(hi, edge * fs, N - edge * fs) : 0;

    const rate = 100;
    const env = envelope(pcg, fd, 0.03, rate);
    const e0 = Math.round(edge * rate), e1 = env.length - e0;
    const seg = env.subarray(e0, e1), n = seg.length;
    // optional spectral subtraction for segmentation only (off by default: no gain on bursty breath noise in tests)
    const pcgD = opts.denoise ? denoise(pcg, fd) : pcg;
    let segD = envelope(pcgD, fd, 0.03, rate).subarray(e0, e1);
    // local contrast: divide by a 0.8 s moving median so short heart sounds still stand out during
    // long noise bursts (breathing, rubbing) instead of the bursts setting one global threshold
    if (opts.contrast) {
      const base = movingMedian(segD, Math.round(0.8 * rate)), floor = 0.05 * median(segD) + 1e-12;
      segD = Float32Array.from(segD, (v, i) => Math.log((v + floor) / (base[i] + floor)));
    }
    const em = mean(segD), es = std(segD) || 1;
    const z = Float32Array.from(segD, v => (v - em) / es);

    // autocorrelation of the envelope (unbiased, normalised)
    const maxLag = Math.min(Math.round(2.2 * rate), n - 1);
    const r = new Float32Array(maxLag + 1);
    for (let l = 0; l <= maxLag; l++) {
      let s = 0; for (let i = 0; i + l < n; i++) s += z[i] * z[i + l];
      r[l] = s / (n - l);
    }
    const r0 = r[0] || 1; for (let l = 0; l <= maxLag; l++) r[l] /= r0;
    const localMax = (lo, hiL) => {
      let best = -1, bv = -Infinity;
      for (let l = Math.max(1, lo); l <= Math.min(hiL, maxLag - 1); l++)
        if (r[l] >= r[l - 1] && r[l] >= r[l + 1] && r[l] > bv) { bv = r[l]; best = l; }
      return best;
    };
    let L = localMax(Math.round(0.35 * rate), Math.round(2.0 * rate));
    // a periodic signal correlates about as well at 2T or 3T as at T: take the shortest strong peak
    if (L > 0) {
      const lo = Math.round(0.35 * rate), lim = 0.75 * r[L];
      for (let l = Math.max(1, lo); l < L; l++)
        if (r[l] >= r[l - 1] && r[l] >= r[l + 1] && r[l] >= lim) { L = l; break; }
    }
    let fastMemo = null; const fastPeaks = () => fastMemo || (fastMemo = SEGF && opts.seg !== false ? segPeaks(pcg, fd, env, rate, SEGF).filter(p => p.t >= e0 / rate && p.t <= e1 / rate) : []);
    // very fast hearts (about 171-230 bpm): a cycle under 0.35 s. The S1-to-S2 gap falls here too at ordinary rates, so it counts as a
    // cycle only if the sound repeats just as well at 2 and 3 times the gap (ml/fast)
    if (L > 0) {
      const top = (a, b) => { let v = -Infinity; for (let l = a; l <= Math.min(b, maxLag); l++) if (r[l] > v) v = r[l]; return v; };
      let l0 = -1; for (let l = Math.round(0.26 * rate); l <= Math.round(0.35 * rate); l++) if (r[l] >= r[l - 1] && r[l] >= r[l + 1] && (l0 < 0 || r[l] > r[l0])) l0 = l;
      if (l0 > 0 && l0 < L && r[l0] >= 0.25 && r[l0] >= top(2 * l0 - 2, 2 * l0 + 2) && top(3 * l0 - 3, 3 * l0 + 3) >= 0.7 * r[l0]) {
        // and only if the sounds really come that close together: two a cycle, so under 0.24 s apart
        const f = fastPeaks(), g = []; for (let k = 1; k < f.length; k++) g.push(f[k].t - f[k - 1].t);
        if (g.length >= 10 && median(g) < 0.24) L = l0;
      }
    }
    let periodicity = 0, T = 0;
    if (L > 0) {
      const y0 = r[L - 1], y1 = r[L], y2 = r[L + 1], den = y0 - 2 * y1 + y2;
      const off = den ? 0.5 * (y0 - y2) / den : 0;
      T = (L + Math.max(-0.5, Math.min(0.5, off))) / rate; periodicity = y1;
    }
    const hrAuto = T ? 60 / T : 0;

    // systolic interval (S1->S2) from a secondary autocorrelation peak, or a rate-based prior
    let sys = Math.min(0.45, Math.max(0.2, 0.47 - 0.0021 * (hrAuto || 70)));
    {
      // lags S1->S2 and S2->S1 both give peaks; systole is the shorter, so stay below T/2
      // search only after the first dip: a murmur filling systole keeps the autocorrelation high at short
      // lags and makes ripples there that are not the S1->S2 interval
      let dip = Math.round(0.08 * rate);
      while (dip < maxLag - 1 && !(r[dip] <= r[dip - 1] && r[dip] <= r[dip + 1])) dip++;
      const Ls = localMax(Math.max(Math.round(0.18 * rate), dip + 1), Math.floor((T ? Math.min(0.49 * T, 0.5) : 0.5) * rate));
      if (Ls > 0 && r[Ls] > 0.05 && r[Ls] - r[dip] > 0.1) sys = Ls / rate;
    }

    // peak picking on the envelope
    const med = median(z), p97 = percentile(z, 0.97), thr = med + 0.3 * (p97 - med);
    const W = Math.round(0.07 * rate);
    let pk = [];
    for (let i = 1; i < n - 1; i++) {
      if (z[i] < thr) continue;
      let ok = true;
      for (let j = Math.max(0, i - W); j <= Math.min(n - 1, i + W); j++) if (z[j] > z[i] || (z[j] === z[i] && j < i)) { ok = false; break; }
      if (ok) pk.push(i);
    }
    const minSep = Math.round(0.15 * rate), kept = [];
    for (const i of pk) {
      const last = kept[kept.length - 1];
      if (last !== undefined && i - last < minSep) { if (z[i] > z[last]) kept[kept.length - 1] = i; }
      else kept.push(i);
    }
    pk = kept;

    // S1/S2 labelling: S1 is followed by S2 after ~systole; S2 by S1 after ~diastole
    const dia = T ? Math.max(0.15, T - sys) : 0.5;
    const times = pk.map(i => (i + e0) / rate);
    const peaks = times.map((t, k) => ({ t, label: '?', amp: env[pk[k] + e0] }));
    if (opts.labeler !== 'greedy' && (opts.dpAll !== false || !T || dia > 1.35 * sys)) {
      const h = Math.round(0.04 * fd);
      const zc = p => { const c = Math.round(p.t * fd); let z = 0, n = 0; for (let i = Math.max(1, c - h); i < Math.min(pcg.length, c + h); i++) { if ((pcg[i] >= 0) !== (pcg[i - 1] >= 0)) z++; n++; } return z / Math.max(1, n); };
      const wd = p => { const c = Math.round(p.t * rate), m = env[c] * 0.5; let a = c, b = c; while (a > 0 && env[a] > m && c - a < 15) a--; while (b < env.length - 1 && env[b] > m && b - c < 15) b++; return (b - a) / rate; };
      const zs = peaks.map(zc), ws = peaks.map(wd), zsd = std(Float32Array.from(zs)) || 1, wsd = std(Float32Array.from(ws)) || 1, zm = median(zs), wm = median(ws);
      peaks.forEach((p, k) => { p.pz = (zs[k] - zm) / zsd; p.wz = (ws[k] - wm) / wsd; });
      labelSequence(peaks, sys, dia, T, opts.emis === undefined ? EMIS : opts.emis);
    } else if (!T || dia > 1.35 * sys) {
      // systole is far more constant than diastole (even in AF): pair sounds spaced ~one systole apart
      for (let k = 0; k + 1 < peaks.length; k++) {
        if (peaks[k].label !== '?') continue;
        const d = peaks[k + 1].t - peaks[k].t;
        if (d >= 0.7 * sys && d <= 1.3 * sys) { peaks[k].label = 'S1'; peaks[k + 1].label = 'S2'; k++; continue; }
        // a loud murmur can make its own peak in mid-systole, between S1 and S2
        const q = peaks[k + 2];
        if (q && d < 0.7 * sys && q.t - peaks[k].t >= 0.7 * sys && q.t - peaks[k].t <= 1.3 * sys) {
          peaks[k].label = 'S1'; peaks[k + 1].label = 'x'; q.label = 'S2'; k += 2;
        }
      }
      // lone sounds: an S1 whose S2 was missed is followed by the next S1 after a full cycle
      for (let k = 0; k < peaks.length; k++) {
        if (peaks[k].label !== '?') continue;
        const prev = peaks[k - 1], next = peaks[k + 1];
        if (prev && prev.label === 'S2' && next && next.label === 'S1' && T && Math.abs(next.t - peaks[k].t - T) < 0.3 * T) peaks[k].label = 'S1';
      }
    } else {
      // fast rates: systole and diastole are similar, so use the cycle length too
      peaks.forEach((p, k) => {
        const next = peaks[k + 1], prev = peaks[k - 1];
        let eS1, eS2;
        if (next) { const dn = next.t - p.t; eS1 = Math.abs(dn - sys) / sys; eS2 = Math.abs(dn - dia) / dia; }
        else if (prev) { const dp = p.t - prev.t; eS1 = Math.abs(dp - dia) / dia; eS2 = Math.abs(dp - sys) / sys; }
        if (eS1 !== undefined && Math.min(eS1, eS2) < 0.45) p.label = eS1 <= eS2 ? 'S1' : 'S2';
      });
    }

    // Which group is really S1? Timing alone fails at fast rates, where diastole gets as short as systole.
    // orientFeatures describes how the two labelled groups differ (pitch, length, loudness, timing); a small
    // logistic model trained on CirCor expert labels (ORIENT_W) decides whether to swap them.
    const orient = orientFeatures(peaks, pcg, fd, env, rate, T);
    let flipP = null;
    const OW = opts.orientW === undefined ? ORIENT_W : opts.orientW;
    if (orient && OW) {
      let z = OW[0]; for (let k = 0; k < orient.length; k++) z += OW[k + 1] * orient[k];
      flipP = 1 / (1 + Math.exp(-z));
      if (flipP > 0.5) for (const p of peaks) p.label = p.label === 'S1' ? 'S2' : p.label === 'S2' ? 'S1' : p.label;
    }

    // the trained network replaces the rule-based labels when its weights are loaded
    // It learned from children's stethoscope recordings, so on other recordings it can be wrong where the
    // rules are right. Systole barely varies, so if the network's S1-to-S2 timing is erratic (over 40 ms spread)
    // and the rules' is at least twice as steady, keep the rules.
    let segUsed = false, segFast = false;
    if (SEG && opts.seg !== false) {
      const lo = e0 / rate, hi = e1 / rate;
      let net = segPeaks(pcg, fd, env, rate).filter(p => p.t >= lo && p.t <= hi);
      const rateOf = ps => { const t = ps.filter(p => p.label === 'S1').map(p => p.t), d = []; for (let k = 1; k < t.length; k++) if (t[k] - t[k - 1] >= 0.26 && t[k] - t[k - 1] <= 2.2 && !acrossTalk(t[k - 1], t[k])) d.push(t[k] - t[k - 1]); return d.length >= 8 ? 60 / median(d) : 0; };
      if (SEGF && (T && T < 0.5 || rateOf(net) >= 110) && rateOf(fastPeaks()) >= FAST_NET) { net = fastPeaks(); segFast = true; }
      const steadiness = ps => {
        const m = ps.filter(p => p.label === 'S1' || p.label === 'S2'), d = [];
        for (let k = 0; k + 1 < m.length; k++) if (m[k].label === 'S1' && m[k + 1].label === 'S2' && !acrossTalk(m[k].t, m[k + 1].t)) d.push(m[k + 1].t - m[k].t);
        return d.length >= 3 ? std(Float32Array.from(d)) : Infinity;
      };
      const sn = steadiness(net), sr = steadiness(peaks);
      if (opts.seg === true || !(sn > 0.04 && sr < 0.5 * sn)) { peaks.length = 0; peaks.push(...net); segUsed = true; }
    }

    // the app's own voice isn't a heart sound
    if (spoken.length) { const keep = peaks.filter(p => !spoken.some(([a, b]) => p.t >= a && p.t <= b)); peaks.length = 0; peaks.push(...keep); }

    // rhythm from consecutive S1s
    const s1 = peaks.filter(p => p.label === 'S1').map(p => p.t);
    let rr = [], rrT = [];      // rrT: when each gap ends
    for (let k = 1; k < s1.length; k++) { const dd = s1[k] - s1[k - 1]; if (dd >= (segFast ? 0.26 : 0.3) && dd <= 2.2 && !acrossTalk(s1[k - 1], s1[k])) { rr.push(dd); rrT.push(s1[k]); } }
    const rrMed = median(rr);
    const gaps = rr.filter(v => v > 1.75 * rrMed).length;
    rrT = rrT.filter((t, k) => rr[k] <= 1.75 * rrMed); rr = rr.filter(v => v <= 1.75 * rrMed);
    const hrBeats = rr.length >= 3 ? 60 / median(rr) : null;
    // when beat-by-beat labelling skipped many beats, its rate is a fraction of the true one; trust the
    // autocorrelation then (S1-to-S1 gaps near 2x or 3x the cycle)
    const hr = hrBeats && hrAuto && hrBeats < 0.7 * hrAuto && rr.length < 0.5 * dur / (60 / hrAuto) ? hrAuto : hrBeats || hrAuto || null;

    // exploratory: energy between the heart sounds relative to the sounds themselves
    const seg2 = (t0, t1) => rms(pcg, t0 * fd, t1 * fd);
    const sysR = [], diaR = [];
    const main = peaks.filter(p => p.label !== 'x');
    for (let k = 0; k + 1 < main.length; k++) {
      const p = main[k], q = main[k + 1]; if (acrossTalk(p.t, q.t)) continue;
      if (p.label === 'S1' && q.label === 'S2') {
        const w0 = p.t + 0.06, w1 = q.t - 0.05;
        if (w1 - w0 >= 0.05) sysR.push(seg2(w0, w1) / (seg2(p.t - 0.04, p.t + 0.04) + 1e-12));
      }
      if (p.label === 'S2' && q.label === 'S1') {
        const w0 = p.t + 0.06, w1 = p.t + 0.06 + 0.5 * (q.t - p.t - 0.12);
        if (w1 - w0 >= 0.05) diaR.push(seg2(w0, w1) / (seg2(p.t - 0.04, p.t + 0.04) + 1e-12));
      }
    }

    // S1->S2 interval consistency: systole barely varies beat to beat (even in AF), random noise peaks do
    const sysInts = [];
    for (let k = 0; k + 1 < main.length; k++) if (main[k].label === 'S1' && main[k + 1].label === 'S2' && !acrossTalk(main[k].t, main[k + 1].t)) sysInts.push(main[k + 1].t - main[k].t);
    const sysSd = sysInts.length >= 3 ? std(sysInts) : null;
    const cycle = hr ? 60 / hr : T, coverage = cycle ? sysInts.length / Math.max(1, (dur - 2 * edge) / cycle) : 0;

    // signal quality heuristics
    const peakAmps = peaks.map(p => p.amp);
    const prominence = peakAmps.length ? median(peakAmps) / (median(seg) + 1e-12) : 0;
    const noiseRatio = rHi / rPcg, lowFrac = rLow / rPcg, clipFrac = clip / N;
    const reasons = [];
    if (rmsDb < -65) reasons.push('Very quiet input: press the microphone edge firmly onto bare skin.');
    if (clipFrac > 0.001) reasons.push('Clipping: the signal is overloading. Ease pressure or avoid tapping the phone.');
    if (noiseRatio > 1.5) reasons.push('Lots of high-frequency noise (rubbing, voices or room noise). Hold still in a quiet room.');
    if (periodicity < 0.25) reasons.push(prominence >= 6
      ? 'Weak repeating pattern despite clear sounds: the rhythm itself may be irregular.'
      : 'No clear repeating heartbeat pattern found.');
    if (prominence < 2) reasons.push('Heart sounds barely stand out from the background.');
    if (coverage < 0.4) reasons.push('Clear S1–S2 pairs were found in only ' + Math.round(coverage * 100) + '% of beats.');
    if (sysSd !== null && sysSd > 0.04) reasons.push('S1-to-S2 timing jumps around (±' + Math.round(sysSd * 1000) + ' ms), which suggests noise peaks are being mistaken for heart sounds.');
    if (lowFrac < 0.3) reasons.push('Little low-frequency energy: the microphone may be filtering out heart sounds.');
    // an irregular rhythm lowers periodicity, so very distinct sounds can stand in for it
    const movedSec = moved.reduce((s, [a, b]) => s + b - a, 0);
    if (movedSec >= 1) reasons.push('The phone moved for about ' + Math.round(movedSec) + ' s (motion sensor). Heartbeats in those moments were left out of the murmur and rhythm checks.');
    const consistent = sysSd !== null && sysSd <= 0.03;
    let grade = 'Fair';
    if (prominence < 2 || rmsDb < -70 || coverage < 0.3 || sysSd === null || sysSd > 0.06 || (periodicity < 0.2 && prominence < 4)) grade = 'Poor';
    else if (consistent && coverage >= 0.6 && prominence >= 3 && noiseRatio <= 1.5 && clipFrac <= 0.001 && (periodicity >= 0.4 || prominence >= 6)) grade = 'Good';

    // the beats' sound pictures, for the beat checks and the confidence numbers
    const shape = opts.af === false ? null : (() => { const B = bandsOnce(); return B ? murBeats(B, fd, peaks) : null; })();
    const beat = rhythmSound(peaks, hitMoved, shape); if (grade === 'Poor' && beat.cv !== null) { beat.cv = beat.rmssd = null; beat.word = 'unclear'; }
    return {
      fs, fd, dur, pcg, env, envRate: rate, edge, peaks, T, sys, periodicity, autocorr: r,
      hr, hrAuto, hrBeats, rr, rrT, cv: beat.cv, rmssd: beat.rmssd, rhythm: beat.word, beat, gaps,
      murmur: { sys: sysR.length ? median(sysR) : null, dia: diaR.length ? median(diaR) : null, nSys: sysR.length, nDia: diaR.length },
      rhythmReliable: grade === 'Good', orient, flipP, segUsed, segFast,
      ai: opts.mur === false ? null : murmurModel(d.x, fd, peaks, edge, hitMoved, bandsOnce()),
      af: opts.af === false ? null : afModel(peaks, hitMoved, shape),
      shape,
      moved, movedSec, spoken,
      quality: { grade, periodicity, prominence, noiseRatio, lowFrac, clipFrac, rmsDb, coverage, sysSd, reasons }
    };
  }

  // ---------- spectrogram ----------
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -TAU / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const ar = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, ai = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
          re[i + k + len / 2] = re[i + k] - ar; im[i + k + len / 2] = im[i + k] - ai;
          re[i + k] += ar; im[i + k] += ai;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  function ifft(re, im) {
    for (let i = 0; i < im.length; i++) im[i] = -im[i];
    fft(re, im);
    const n = re.length;
    for (let i = 0; i < n; i++) { re[i] /= n; im[i] = -im[i] / n; }
  }

  // spectral subtraction: noise floor per frequency = 20th percentile of frame power (minimum statistics)
  function denoise(x, fs) {
    const N = 128, H = 32, n = x.length, half = N / 2;
    const win = Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / N));
    const frames = Math.max(1, Math.ceil(Math.max(0, n - N) / H) + 1);
    const R = new Float32Array(frames * N), I = new Float32Array(frames * N), P = new Float32Array(frames * (half + 1));
    const re = new Float32Array(N), im = new Float32Array(N);
    for (let f = 0; f < frames; f++) {
      for (let i = 0; i < N; i++) { const j = f * H + i; re[i] = j < n ? x[j] * win[i] : 0; im[i] = 0; }
      fft(re, im);
      R.set(re, f * N); I.set(im, f * N);
      for (let k = 0; k <= half; k++) P[f * (half + 1) + k] = re[k] * re[k] + im[k] * im[k];
    }
    const noise = new Float32Array(half + 1), col = new Float32Array(frames);
    for (let k = 0; k <= half; k++) { for (let f = 0; f < frames; f++) col[f] = P[f * (half + 1) + k]; noise[k] = percentile(col, 0.2); }
    const y = new Float32Array(n + N), norm = new Float32Array(n + N);
    for (let f = 0; f < frames; f++) {
      for (let i = 0; i < N; i++) { re[i] = R[f * N + i]; im[i] = I[f * N + i]; }
      for (let k = 0; k <= half; k++) {
        const g = Math.max(0.12, Math.sqrt(Math.max(0, 1 - 1.5 * noise[k] / (P[f * (half + 1) + k] + 1e-20))));
        re[k] *= g; im[k] *= g;
        if (k && k < half) { re[N - k] *= g; im[N - k] *= g; }
      }
      ifft(re, im);
      for (let i = 0; i < N; i++) { y[f * H + i] += re[i] * win[i]; norm[f * H + i] += win[i] * win[i]; }
    }
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = norm[i] > 1e-6 ? y[i] / norm[i] : 0;
    return out;
  }

  // two-microphone adaptive noise cancellation (NLMS): the reference mic (away from the chest) hears the room;
  // whatever part of the chest signal is predictable from it is subtracted
  function anc(d, ref, fs, taps, mu) {
    taps = taps || 32; mu = mu || 0.05;
    const n = Math.min(d.length, ref.length), w = new Float64Array(taps), out = new Float32Array(n);
    let pw = 1e-9;
    for (let i = 0; i < n; i++) {
      pw += ref[i] * ref[i] - (i >= taps ? ref[i - taps] * ref[i - taps] : 0);
      let y = 0; for (let k = 0; k < taps && k <= i; k++) y += w[k] * ref[i - k];
      const e = d[i] - y, g = mu * e / (pw + 1e-9);
      for (let k = 0; k < taps && k <= i; k++) w[k] += g * ref[i - k];
      out[i] = e;
    }
    return out;
  }

  // RMS in a frequency band (used to tell which microphone is on the chest: contact couples the low band)
  function bandRms(x, fs, lo, hi) {
    const d = decimate(x, fs, 2000), y = filtfilt(bandpass(lo, hi, d.fs), d.x, d.fs);
    return rms(y, 0.3 * d.fs, y.length - 0.3 * d.fs);
  }

  // ---------- room calibration ----------
  const nextPow2 = v => { let p = 1; while (p < v) p <<= 1; return p; };
  function hann(N) { return Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / N)); }

  // Welch power spectrum (mean power per FFT bin)
  function welch(x, fs, N) {
    N = N || nextPow2(0.064 * fs);
    const H = N / 2, win = hann(N), half = N / 2, p = new Float64Array(half + 1), re = new Float32Array(N), im = new Float32Array(N);
    let frames = 0;
    for (let a = 0; a + N <= x.length; a += H) {
      for (let i = 0; i < N; i++) { re[i] = x[a + i] * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k <= half; k++) p[k] += re[k] * re[k] + im[k] * im[k];
      frames++;
    }
    for (let k = 0; k <= half; k++) p[k] /= Math.max(1, frames);
    return { p, binHz: fs / N, N, frames };
  }

  // Where the phone went from the air onto the chest: the 25-400 Hz level changes sharply (up from contact
  // and heart sounds, or down when the skin seals out a loud room). Returns a sample index, or -1.
  function findPlacement(x, fs, roomEnd) {
    const d = decimate(x, fs, 2000), y = filtfilt(bandpass(25, 400, d.fs), d.x, d.fs);
    const B = Math.round(0.05 * d.fs), nb = Math.floor(y.length / B), e = new Float32Array(nb);
    for (let b = 0; b < nb; b++) { let s = 0; for (let i = b * B; i < (b + 1) * B; i++) s += y[i] * y[i]; e[b] = s / B + 1e-14; }
    const r0 = Math.round(0.3 * d.fs / B), r1 = Math.floor(roomEnd / fs * d.fs / B);
    if (r1 - r0 < 10) return -1;
    const ref = median(e.subarray(r0, r1)), W = 10;
    const mean = (b0, b1) => { let m = 0; for (let j = b0; j < b1; j++) m += e[j]; return m / (b1 - b0); };
    // contact changes the level for good; a bump or a word only for a moment, so the change must hold for 1.5 s
    for (let b = r1; b + 3 * W <= nb; b++) {
      const lr = k => Math.log(mean(b + k * W, b + (k + 1) * W) / ref);
      const l0 = lr(0);
      if (Math.abs(l0) > Math.log(3) && [1, 2].every(k => Math.sign(lr(k)) === Math.sign(l0) && Math.abs(lr(k)) > Math.log(2)))
        return Math.round(b * B / d.fs * fs);
    }
    return -1;
  }

  // The steady part of a room recording: drops 0.1 s blocks much louder than the median
  // (the tap on Record, handling the phone, a word)
  function quietPart(x, fs) {
    const B = Math.max(1, Math.round(0.1 * fs)), nb = Math.floor(x.length / B); if (nb < 3) return x;
    const e = []; for (let b = 0; b < nb; b++) { let s = 0; for (let i = b * B; i < (b + 1) * B; i++) s += x[i] * x[i]; e.push(s / B); }
    const lim = 2 * median(e), keep = []; e.forEach((v, b) => { if (v <= lim) keep.push(b); });
    const out = new Float32Array(keep.length * B); keep.forEach((b, k) => out.set(x.subarray(b * B, (b + 1) * B), k * B));
    return out;
  }

  // Spectral subtraction with a measured room profile. A mic sealed against skin hears room noise much weaker,
  // and more so at high frequencies, so the attenuation is estimated per frequency: quiet moments on the chest
  // (20th-percentile frame power) divided by quiet moments in the room. Heart sounds occupy a minority of
  // frames, so the chest's 20th percentile is mostly noise. Noise estimate = attenuation x mean room power,
  // which also covers room noise that comes and goes (speech, TV).
  function roomSubtract(x, fs, room) {
    const N = nextPow2(0.064 * fs), H = N / 4, half = N / 2, n = x.length, win = hann(N);
    const re = new Float32Array(N), im = new Float32Array(N);
    const framePowers = sig => {
      const m = sig.length, F = Math.max(1, Math.ceil(Math.max(0, m - N) / H) + 1), P = new Float32Array(F * (half + 1));
      for (let f = 0; f < F; f++) {
        for (let i = 0; i < N; i++) { const j = f * H + i; re[i] = j < m ? sig[j] * win[i] : 0; im[i] = 0; }
        fft(re, im);
        for (let k = 0; k <= half; k++) P[f * (half + 1) + k] = re[k] * re[k] + im[k] * im[k];
      }
      return { P, F };
    };
    const rp = framePowers(room), cp = framePowers(x), frames = cp.F, P = cp.P;
    const fr = f => { for (let i = 0; i < N; i++) { const j = f * H + i; re[i] = j < n ? x[j] * win[i] : 0; im[i] = 0; } fft(re, im); };
    const att = new Float32Array(half + 1), roomMean = new Float32Array(half + 1);
    const colR = new Float32Array(rp.F), colC = new Float32Array(frames);
    for (let k = 0; k <= half; k++) {
      let s = 0; for (let f = 0; f < rp.F; f++) { colR[f] = rp.P[f * (half + 1) + k]; s += colR[f]; }
      roomMean[k] = s / rp.F;
      for (let f = 0; f < frames; f++) colC[f] = P[f * (half + 1) + k];
      att[k] = Math.min(1, percentile(colC, 0.2) / (percentile(colR, 0.2) + 1e-20));
    }
    const attS = Float32Array.from(att, (_, k) => median(att.subarray(Math.max(0, k - 4), Math.min(half + 1, k + 5))));
    const noise = Float32Array.from(attS, (v, k) => v * roomMean[k]);
    const scale = median(attS.subarray(1));
    const y = new Float32Array(n + N), norm = new Float32Array(n + N);
    for (let f = 0; f < frames; f++) {
      fr(f);
      for (let k = 0; k <= half; k++) {
        const g = Math.max(0.15, Math.sqrt(Math.max(0, 1 - noise[k] / (P[f * (half + 1) + k] + 1e-20))));
        re[k] *= g; im[k] *= g;
        if (k && k < half) { re[N - k] *= g; im[N - k] *= g; }
      }
      ifft(re, im);
      for (let i = 0; i < N; i++) { y[f * H + i] += re[i] * win[i]; norm[f * H + i] += win[i] * win[i]; }
    }
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = norm[i] > 1e-6 ? y[i] / norm[i] : 0;
    return { y: out, scale };
  }

  // grade the recording in overlapping windows so the cleanest stretch can be used
  function scan(x, fs, win, step) {
    win = win || 6; step = step || 1;
    const W = Math.round(win * fs), S = Math.round(step * fs), out = [];
    if (x.length < W + S) return out;
    for (let a = 0; a + W <= x.length; a += S) {
      const r = analyze(x.subarray(a, a + W), fs);
      if (r.error) continue;
      const q = r.quality;
      const score = 0.5 * Math.max(0, Math.min(1, q.periodicity)) + 0.5 * Math.min(q.prominence, 8) / 8
        - (q.noiseRatio > 1.5 ? 0.2 : 0) - (q.clipFrac > 0.001 ? 0.2 : 0);
      out.push({ t0: a / fs, t1: (a + W) / fs, grade: q.grade, score, hr: r.hr });
    }
    return out;
  }

  // beat averaging aligned on S1. The coherent average sharpens S1/S2; the power-averaged spectrogram keeps
  // murmurs, which are turbulent (random phase) and would cancel out in a coherent average.
  function ensemble(a) {
    const s1 = a.peaks.filter(p => p.label === 'S1').map(p => p.t);
    const rrMed = a.rr.length ? median(a.rr) : a.T;
    if (s1.length < 3 || !rrMed) return null;
    const fd = a.fd, pre = 0.1, L = Math.round((pre + 0.85 * rrMed) * fd), P0 = Math.round(pre * fd), sh = Math.round(0.03 * fd);
    const starts = s1.map(t => Math.round(t * fd) - P0).filter(i => i - sh >= 0 && i + L + sh <= a.pcg.length && !(a.spoken || []).some(([p, q]) => i + L > p * fd && i < q * fd));
    if (starts.length < 3) return null;
    const segAt = i => a.pcg.subarray(i, i + L);
    const avgOf = list => { const m = new Float32Array(L); for (const i of list) { const s = segAt(i); for (let j = 0; j < L; j++) m[j] += s[j] / list.length; } return m; };
    let tmpl = avgOf(starts), aligned = starts.slice(), corr = [];
    for (let pass = 0; pass < 2; pass++) {
      let tn = 0; for (const v of tmpl) tn += v * v; tn = Math.sqrt(tn) || 1;
      corr = [];
      aligned = starts.map(i0 => {
        let best = i0, bv = -Infinity;
        for (let d = -sh; d <= sh; d++) { const s = segAt(i0 + d); let dot = 0; for (let j = 0; j < L; j++) dot += s[j] * tmpl[j]; if (dot > bv) { bv = dot; best = i0 + d; } }
        const s = segAt(best); let sn = 0; for (const v of s) sn += v * v;
        corr.push(bv / (tn * Math.sqrt(sn) || 1));
        return best;
      });
      tmpl = avgOf(aligned);
    }
    let keep = aligned.filter((_, k) => corr[k] >= 0.3);
    if (keep.length < 3) keep = aligned.map((i, k) => [i, corr[k]]).sort((p, q) => q[1] - p[1]).slice(0, Math.max(3, Math.ceil(aligned.length / 2))).map(p => p[0]);
    const avg = avgOf(keep);
    let sp = null, pow = null;
    for (const i of keep) {
      const s = spectrogram(segAt(i), fd, 128, 16, 500, true);
      if (!pow) { pow = new Float32Array(s.db.length); sp = s; }
      for (let j = 0; j < pow.length; j++) pow[j] += s.db[j] / keep.length;
    }
    const db = Float32Array.from(pow, v => 10 * Math.log10(v + 1e-14));
    return { avg, fd, pre, sys: a.sys, used: keep.length, total: starts.length, corr: median(corr), spec: Object.assign({}, sp, { db }) };
  }

  function spectrogram(x, fs, size, hop, fmax, linear) {
    const win = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / (size - 1)));
    const bins = Math.min(size / 2, Math.ceil(fmax * size / fs));
    const cols = Math.max(0, Math.floor((x.length - size) / hop) + 1);
    const db = new Float32Array(cols * bins), re = new Float32Array(size), im = new Float32Array(size);
    for (let c = 0; c < cols; c++) {
      for (let i = 0; i < size; i++) { re[i] = x[c * hop + i] * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < bins; k++) { const pw = re[k] * re[k] + im[k] * im[k]; db[c * bins + k] = linear ? pw : 10 * Math.log10(pw + 1e-14); }
    }
    return { db, cols, bins, hop, size, fs, binHz: fs / size };
  }

  // ---------- synthetic heart sounds (for the demo and tests) ----------
  function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function synth(o) {
    o = Object.assign({ fs: 8000, dur: 20, hr: 72, jitter: 0, murmur: null, noise: 0.03, seed: 7 }, o);
    const fs = o.fs, n = Math.round(o.dur * fs), x = new Float32Array(n), R = rng(o.seed);
    const white = Float32Array.from({ length: n }, () => R() * 2 - 1);
    const band = filtfilt(bandpass(120, 380, fs), white, fs);
    const bs = rms(band, 0, n) || 1;
    const sound = (t0, f, len, amp) => {
      const c = Math.round(t0 * fs), h = Math.round(len * fs / 2), ph = R() * TAU;
      for (let i = -h; i <= h; i++) {
        const j = c + i; if (j < 0 || j >= n) continue;
        const u = i / h, w = Math.exp(-4.5 * u * u), tt = i / fs;
        x[j] += amp * w * Math.sin(TAU * (f + 25 * u) * tt + ph);
      }
    };
    const beats = [];
    let t = 0.4;
    while (t < o.dur - 0.2) {
      const base = 60 / o.hr, cyc = base * (1 + o.jitter * (R() * 2 - 1));
      const sy = Math.min(0.42, Math.max(0.22, 0.47 - 0.0021 * o.hr));
      sound(t, 48, 0.12, 1); sound(t + sy, 70, 0.09, 0.75);
      beats.push(t);
      if (o.murmur) {
        const a0 = t + (o.murmur === 'holo' ? 0.03 : 0.06), a1 = t + sy - (o.murmur === 'holo' ? 0.02 : 0.05);
        for (let j = Math.round(a0 * fs); j < Math.min(n, a1 * fs); j++) {
          const u = (j / fs - a0) / (a1 - a0), env = o.murmur === 'holo' ? 1 : 1 - Math.abs(2 * u - 1);
          x[j] += 0.28 * env * band[j] / bs;
        }
      }
      t += cyc;
    }
    for (let j = 0; j < n; j++) x[j] += o.noise * white[(j * 7919) % n] + 0.04 * Math.sin(TAU * 0.25 * j / fs) * band[(j * 31) % n] / bs;
    let m = 0; for (const v of x) m = Math.max(m, Math.abs(v));
    for (let j = 0; j < n; j++) x[j] *= 0.5 / m;
    return { x, fs, beats };
  }

  // ---------- WAV ----------
  function encodeWav(x, fs) {
    const n = x.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, Math.round(fs), true); v.setUint32(28, Math.round(fs) * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) { const s = Math.max(-1, Math.min(1, x[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
    return buf;
  }

  // ---------- chest motion: seismocardiography (accelerometer) and gyrocardiography (gyroscope) ----------
  // S: [{t (s), a: [x,y,z] without gravity | null, g: [x,y,z] with gravity | null, w: [alpha,beta,gamma] deg/s | null}].
  // Uses readings in [t0, t1]; all returned times are seconds from t0.
  // Steps: even resampling at the phone's own rate -> 4-40 Hz band-pass per axis (below Nyquist) -> artifact
  // check (gaps, phone moved, app speaking, bursts far above the heartbeat) -> per-axis heartbeat clarity
  // (autocorrelation of the energy envelope at 0.33-1.6 s) -> combined envelope weighted by clarity -> beats.
  // opts: { s1: [times of S1 from the sound], moved: [[a,b]], spoken: [[a,b]] }
  const MCG_HALF = 0.7, MCG_SEEN = 1.1, MCG_FAINT = 0.95;          // spikiness: noise alone about 0.6-0.8 in simulation
  const MCG_NAMES = ['Acc X', 'Acc Y', 'Acc Z', 'Rot α', 'Rot β', 'Rot γ'];
  function mcg(S, t0, t1, opts) {
    opts = opts || {};
    const P = S.filter(m => m.t >= t0 - 0.5 && m.t <= t1 + 0.5 && (m.a || m.g || m.w));     // some browsers also send empty readings
    if (P.length < 50) return null;
    const dts = []; for (let i = 1; i < P.length; i++) { const d = P[i].t - P[i - 1].t; if (d > 0) dts.push(d); }
    const rate = 1 / median(dts), fs = Math.max(20, Math.min(200, Math.round(rate))), n = Math.floor((t1 - t0) * fs);
    if (n < 4 * fs) return null;
    const get = [0, 1, 2].map(k => m => { const v = m.a || m.g; return v ? v[k] : null; }).concat([0, 1, 2].map(k => m => m.w ? m.w[k] : null));
    const raw = get.map(() => new Float32Array(n)), gap = new Uint8Array(n);
    let j = 0;
    for (let i = 0; i < n; i++) {
      const t = t0 + i / fs;
      while (j < P.length - 2 && P[j + 1].t < t) j++;
      const A = P[j], B = P[j + 1] || A, span = B.t - A.t, f = span > 0 ? Math.max(0, Math.min(1, (t - A.t) / span)) : 0;
      if (span > 0.25 || t < A.t - 0.1 || t > B.t + 0.1) gap[i] = 1;
      for (let c = 0; c < 6; c++) { const va = get[c](A), vb = get[c](B); raw[c][i] = va == null ? NaN : vb == null ? va : va + (vb - va) * f; }
    }
    const have = raw.map(x => { let k = 0; for (const v of x) if (!isNaN(v)) k++; return k > 0.8 * n; });
    for (const x of raw) { let m = 0, k = 0; for (const v of x) if (!isNaN(v)) { m += v; k++; } m = k ? m / k : 0; for (let i = 0; i < n; i++) x[i] = isNaN(x[i]) ? 0 : x[i] - m; }
    // two bands: the usual seismocardiography band (4-40 Hz: the sharp vibration of each beat), and a slow band
    // (1-10 Hz) in case the heartbeat mostly rocks the whole phone, as it may with only its edge on the chest.
    // The band where the heartbeat is clearer is used; the raw readings are always kept.
    const runs = [[4, Math.min(40, 0.45 * fs)], [1, Math.min(10, 0.45 * fs)]].map(([lo, hi]) => perBand(lo, hi));
    let out = runs[0].vis >= runs[1].vis ? runs[0] : runs[1];
    // Motion results (opts.count): beats are counted again by their shape, and the 4-40 Hz band is used whenever it is good enough,
    // because the slow band often counts body sway as beats (ml/motcount)
    if (opts.count) {
      for (const r of runs) { r.beats = motRecount(r, null); const d = []; for (let k = 1; k < r.beats.length; k++) { const q = r.beats[k] - r.beats[k - 1]; if (q < 2) d.push(q); } r.hr = r.seen !== 'not seen' && d.length >= 3 ? 60 / median(d) : null;
        if (r.hr && r.fast && r.q >= 0.5 && r.hr < 0.75 * 60 / r.L) r.hr = 60 / r.L; }      // fast and steady, but beats were skipped: the repeat time is the better rate
     
      out = motJudge(runs[0]).ok ? runs[0] : motJudge(runs[1]).ok ? runs[1] : out;
    }
    out.other = runs[0] === out ? { band: runs[1].band, vis: runs[1].vis, q: runs[1].q } : { band: runs[0].band, vis: runs[0].vis, q: runs[0].q };
    return out;

    function perBand(lo, hi) {
    const sec = bandpass(lo, hi, fs), filt = raw.map((x, c) => have[c] ? filtfilt(sec, x, fs) : new Float32Array(n));

    // artifacts
    const art = Uint8Array.from(gap), mark = (a, b) => { for (let i = Math.max(0, Math.floor(a * fs)); i < Math.min(n, Math.ceil(b * fs)); i++) art[i] = 1; };
    for (const [a, b] of (opts.moved || []).concat(opts.spoken || [])) mark(a, b);
    const scale = filt.map((x, c) => { if (!have[c]) return 1; const v = []; for (let i = 0; i < n; i += 2) if (!art[i]) v.push(Math.abs(x[i])); return (v.length ? median(v) : 0) || 1e-9; });
    const smooth = (x, w) => { const k = Math.max(1, Math.round(w * fs)), y = new Float32Array(n); let s = 0; for (let i = 0; i < n + k; i++) { if (i < n) s += x[i]; if (i - k >= 0) s -= x[i - k]; const o = i - (k >> 1); if (o >= 0 && o < n) y[o] = s / k; } return y; };
    const eC = filt.map((x, c) => { const y = new Float32Array(n); if (have[c]) for (let i = 0; i < n; i++) y[i] = (x[i] / scale[c]) ** 2; return smooth(y, 0.08); });
    const tot = new Float32Array(n); eC.forEach((e, c) => { if (have[c]) for (let i = 0; i < n; i++) tot[i] += e[i]; });
    const B = Math.max(1, Math.round(0.25 * fs)), blk = [];
    for (let i = 0; i < n; i += B) { let m = 0; for (let k = i; k < Math.min(n, i + B); k++) if (!art[k]) m = Math.max(m, tot[k]); blk.push(m); }
    // a bump: far above the typical heartbeat peak (median of the largest value in each 2 s stretch)
    const W2 = 8, wmax = []; for (let b = 0; b < blk.length; b += W2) wmax.push(Math.max(...blk.slice(b, b + W2)));
    const ref = median(wmax.filter(v => v > 0)) || 1;
    blk.forEach((v, b) => { if (v > 6 * ref) mark(b * B / fs - 0.3, (b + 1) * B / fs + 0.3); });
    let artN = 0; for (const v of art) artN += v;

    // heartbeat clarity per axis and combined
    const L0 = Math.round(0.33 * fs), L1 = Math.min(Math.round(1.6 * fs), n - 1);
    function clarity(e) {
      const ok = []; for (let i = 0; i < n; i++) if (!art[i]) ok.push(e[i]);
      if (ok.length < 4 * fs) return { q: 0, L: null };
      const m = ok.reduce((s, v) => s + v, 0) / ok.length, z = new Float32Array(n);
      for (let i = 0; i < n; i++) z[i] = art[i] ? 0 : e[i] - m;
      let e0 = 0; for (let i = 0; i < n; i++) e0 += z[i] * z[i];
      let best = 0, L = null; const ac = new Float32Array(L1 + 1), LF = Math.round(0.27 * fs);
      for (let l = LF; l <= L1; l++) { let s = 0; for (let i = 0; i + l < n; i++) s += z[i] * z[i + l]; s /= e0 * (n - l) / n || 1; ac[l] = s; if (l >= L0 && s > best) { best = s; L = l; } }
      // fast hearts: two or three cycles repeat as well as one. List the half, third and quarter if the signal repeats there nearly as well
      const half = []; if (L) for (const k of [4, 3, 2]) {
        const c = L / k; if (c < LF + 1) continue; let q = -1; for (let l = Math.max(LF + 1, Math.floor(c - 0.03 * fs)); l <= Math.ceil(c + 0.03 * fs); l++) if (ac[l] >= ac[l - 1] && ac[l] >= ac[l + 1] && (q < 0 || ac[l] > ac[q])) q = l;
        if (q > 0 && ac[q] >= MCG_HALF * best) half.push(q);
      }
      return { q: best, L: L ? L / fs : null, half };
    }
    // spikiness: heartbeats make short bumps well above the quiet between them; steady noise doesn't.
    // log(p95 / p50) of the energy envelope. Works whatever the rhythm.
    const spiky = e => { const v = []; for (let i = 0; i < n; i += 2) if (!art[i]) v.push(e[i]); return v.length > 2 * fs ? Math.log(percentile(v, 0.95) / (percentile(v, 0.5) || 1e-12)) : 0; };
    const pk = eC.map((e, c) => have[c] ? spiky(e) : 0), pmax = Math.max(...pk);
    const qc = eC.map((e, c) => have[c] ? clarity(e).q : 0);
    const w = pk.map((v, c) => have[c] ? Math.max(0, v - Math.max(1.2, 0.6 * pmax)) + 1e-6 : 0), ws = w.reduce((s, v) => s + v, 0) || 1;
    const env = new Float32Array(n); eC.forEach((e, c) => { if (w[c]) for (let i = 0; i < n; i++) env[i] += w[c] * e[i] / ws; });
    for (let i = 0; i < n; i++) env[i] = Math.sqrt(env[i]);
    const cl = clarity(env), best = pk.indexOf(pmax), vis = spiky(env.map(v => v * v));
    // is the shorter interval a whole beat, or just the gap between the two bumps (S1 and S2) of one beat? In a fast heart each bump looks like
    // the next one; S1 and S2 differ, so there every second bump looks alike and neighbours don't (ml/fast)
    const alike = l => {
      const H = Math.round(0.09 * fs), G = Math.round(0.7 * l), at = [];
      for (let i = H + 3; i < n - H - 3; i++) { if (art[i]) continue; let ok = true; for (let k = Math.max(0, i - G); k <= Math.min(n - 1, i + G); k++) if (env[k] > env[i] || env[k] === env[i] && k < i) { ok = false; break; } if (ok) at.push(i); }
      const ax = filt.map((x, c) => c).filter(c => have[c] && pk[c] >= 0.6 * pmax);
      const cor = (i, j) => { let b = -1; for (let d = -3; d <= 3; d++) { let p = 0, u = 0, v = 0; for (const c of ax) { const x = filt[c], g = 1 / scale[c] ** 2; for (let k = -H; k <= H; k++) { const a = x[i + k], e = x[j + d + k]; p += a * e * g; u += a * a * g; v += e * e * g; } } b = Math.max(b, p / (Math.sqrt(u * v) + 1e-9)); } return b; };
      const near = [], skip = [], even = [];
      for (let k = 0; k + 2 < at.length; k++) { const d1 = at[k + 1] - at[k], d2 = at[k + 2] - at[k + 1]; if (Math.abs(d1 / l - 1) > 0.35 || Math.abs(d2 / l - 1) > 0.35) continue; near.push(cor(at[k], at[k + 1])); skip.push(cor(at[k], at[k + 2])); even.push(Math.abs(d1 - d2) / l); }
      return near.length < 6 ? null : { near: median(near), skip: median(skip), uneven: median(even), n: near.length / (n / l) };
    };
    // fast: a steady cycle under 0.6 s (over 100 bpm) that passed this check. Every fast-heart rule below needs it
    cl.fast = false;
    if (cl.q >= 0.3 && cl.L) for (const l of cl.half.concat(cl.L < 0.6 ? [Math.round(cl.L * fs)] : [])) {
      const w = alike(l); if (w && w.near >= 0.5 && w.near >= w.skip - 0.15 && w.uneven <= 0.17 && w.n >= 0.35) { cl.L = l / fs; cl.fast = cl.L < 0.6; break; }
    }

    // beats: strongest bump in each cycle, away from artifacts
    const beats = [];
    {
      // shortest gap between beats: 0.33 s, or 45% of a clear regular cycle (keeps the second bump of a beat out)
      const R = Math.round((cl.q >= 0.3 && cl.L ? cl.fast && cl.L < 0.43 ? 0.7 * cl.L : Math.max(0.3, Math.min(0.6, 0.45 * cl.L)) : 0.3) * fs), W = Math.round(2 * fs);
      const gv = []; for (let i = 0; i < n; i += 2) if (!art[i]) gv.push(env[i]); const floor = 1.5 * percentile(gv, 0.2);
      for (let i = 1; i < n - 1; i++) {
        if (art[i] || env[i] < env[i - 1] || env[i] < env[i + 1]) continue;
        let isMax = true; for (let k = Math.max(0, i - R); k <= Math.min(n - 1, i + R); k++) if (env[k] > env[i]) { isMax = false; break; }
        if (!isMax) continue;
        const loc = []; for (let k = Math.max(0, i - W); k < Math.min(n, i + W); k++) if (!art[k]) loc.push(env[k]);
        if (env[i] >= 0.4 * percentile(loc, 0.9) && env[i] >= floor) {
          // time between samples: peak of the parabola through the three points around the maximum
          const den = env[i - 1] - 2 * env[i] + env[i + 1], dl = den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (env[i - 1] - env[i + 1]) / den)) : 0;
          beats.push((i + dl) / fs);
        }
      }
    }
    const ints = []; for (let k = 1; k < beats.length; k++) { const d = beats[k] - beats[k - 1]; if (d < 2) ints.push(d); }
    const seen = vis >= MCG_SEEN ? 'clear' : vis >= MCG_FAINT ? 'faint' : 'not seen';
    const hr = seen !== 'not seen' && ints.length >= 3 ? 60 / median(ints) : null;

    // agreement with S1 from the sound (motion and sound clocks can differ by tens of ms: use the median offset)
    let match = null;
    const s1 = (opts.s1 || []).filter(t => t > 0 && t < n / fs && !art[Math.min(n - 1, Math.round(t * fs))]);
    if (s1.length >= 3 && beats.length >= 3) {
      const near = (t, arr) => arr.reduce((b, v) => Math.abs(v - t) < Math.abs(b - t) ? v : b, Infinity);
      const d = s1.map(t => near(t, beats) - t).filter(v => Math.abs(v) < 0.3), off = d.length >= 3 ? median(d) : 0;
      const hit = s1.filter(t => Math.abs(near(t + off, beats) - t - off) <= 0.08).length;
      match = { n: s1.length, hit, share: hit / s1.length, offset: off };
    }
    const spans = []; for (let i = 0; i < n; i++) if (art[i]) { if (spans.length && i - spans[spans.length - 1][2] <= 1) { spans[spans.length - 1][1] = (i + 1) / fs; spans[spans.length - 1][2] = i; } else spans.push([i / fs, (i + 1) / fs, i]); }
    return { fs, rate, dur: n / fs, names: MCG_NAMES, have, raw, filt, env, art: spans.map(s => [s[0], s[1]]), artSec: artN / fs, qc, pk, q: cl.q, L: cl.L, fast: cl.fast, vis, seen, best, beats, hr, match, band: [lo, Math.round(hi)] };
    }
  }

  // ---- motion AF additions (tested in ml/motion_af): beat certainty, whole-recording vote ----
  // Count beats again by their shape (tested on real phones in ml/motcount). The recording's own typical beat (every clear axis, sharp shape at its start plus the outline of
  // what follows, so the second bump of a beat does not pass for a beat) is slid along the recording; of the bumps
  // already found, the set that fits best is kept. Nothing here assumes an even rhythm: the only timing rule is the shortest possible gap.
  function motRecount(m, P) {
    P = Object.assign({ gap: m.fast && m.L < 0.43 ? 0.77 * m.L : 0.33, wl: 0.45, mix: 0.7, th: 0.6, its: 3, keep: 1 }, P || {});
    const { fs, filt, have, env, art, pk } = m, n = env.length, H = Math.round(0.12 * fs), A = Math.round(0.15 * fs), Z = Math.round(P.wl * fs), bad = new Uint8Array(n);
    for (const [a, b] of art) for (let i = Math.max(0, Math.floor(a * fs)); i < Math.min(n, b * fs); i++) bad[i] = 1;
    const pmax = Math.max(...pk), use = []; filt.forEach((x, c) => { if (!have[c] || pk[c] < 0.6 * pmax) return; const v = []; for (let i = 0; i < n; i += 2) if (!bad[i]) v.push(Math.abs(x[i])); const s = median(v) || 1e-9, y = new Float32Array(n); for (let i = 0; i < n; i++) y[i] = Math.max(-12, Math.min(12, x[i] / s)); use.push(y); });
    const len = use.length * (2 * H + 1), ev = []; for (let i = 0; i < n; i += 2) if (!bad[i]) ev.push(env[i]); const em = percentile(ev, 0.5), cap = percentile(ev, 0.97), E = Float32Array.from(env, v => Math.min(v, cap) - em);
    const snip = i => { const v = new Float64Array(len); let k = 0; for (const x of use) for (let j = -H; j <= H; j++) v[k++] = x[i + j]; return v; }, out = i => Float64Array.from({ length: A + Z + 1 }, (_, k) => E[i - A + k]);
    const cor = (u, v) => { let a = 0, b = 0, c = 0; for (let k = 0; k < u.length; k++) { a += u[k] * v[k]; b += u[k] * u[k]; c += v[k] * v[k]; } return a / (Math.sqrt(b * c) + 1e-9); };
    const cen = v => { const q = mean(v); return v.map(x => x - q); }, inside = i => i - Math.max(H, A) - 3 >= 0 && i + Math.max(H, Z) + 3 < n;
    const loc = new Float32Array(n), W = Math.round(2 * fs), hop = Math.round(0.25 * fs); for (let i = 0; i < n; i += hop) { const v = []; for (let k = Math.max(0, i - W); k < Math.min(n, i + W); k += 2) if (!bad[k]) v.push(env[k]); const q = v.length ? percentile(v, 0.9) : 1; for (let k = i; k < Math.min(n, i + hop); k++) loc[k] = q || 1e-9; }
    let B = m.beats.map(t => Math.round(t * fs)).filter(inside); if (B.length < 8) return m.beats;
    const S0 = B.map(snip), best = (T, i, r) => { let c = -2, at = i; for (let d = -r; d <= r; d++) { const q = cor(T, snip(i + d)); if (q > c) { c = q; at = i + d; } } return [c, at]; };
    // start from the beat that looks most like the others
    let bi = 0, bs = -9; S0.forEach((s, k) => { const v = B.map((i, q) => q === k ? -1 : best(s, i, 2)[0]).sort((a, b) => b - a), z = mean(v.slice(0, Math.max(4, Math.floor(v.length * 0.4)))); if (z > bs) { bs = z; bi = k; } });
    const own = P.keep ? new Set(m.beats.flatMap(t => { const q = Math.round(t * fs), o = []; for (let d = -4; d <= 4; d++) o.push(q + d); return o; })) : null;
    let T = S0[bi], O = null, res = null; const col = [];
    const medv = V => { const o = new Float64Array(V[0].length); for (let k = 0; k < o.length; k++) { col.length = 0; for (const v of V) col.push(v[k]); o[k] = median(col); } return o; };
    for (let it = 0; it < P.its; it++) {
      const g = B.map(i => best(T, i, 2)), cut = Math.max(0.2, pctLinear(g.map(x => x[0]), 0.5)), ks = g.filter(x => x[0] >= cut).map(x => x[1]).filter(inside); if (ks.length < 4) return m.beats;
      T = medv(ks.map(snip)); O = cen(medv(ks.map(out)));
      const score = new Float32Array(n).fill(-1); for (let i = 0; i < n; i++) if ((!own || own.has(i) || own.has(i - 1) || own.has(i + 1)) && inside(i) && !bad[i]) score[i] = ((1 - P.mix) * Math.max(0, cor(T, snip(i))) + P.mix * Math.max(0, cor(O, cen(out(i))))) * Math.min(1, 0.3 + 0.7 * Math.max(env[i], env[i - 1], env[i + 1]) / (0.7 * loc[i]));
      const c = []; for (let i = 1; i < n - 1; i++) if ((!own || own.has(i)) && score[i] > 0.1 && score[i] >= score[i - 1] && score[i] > score[i + 1]) c.push(i);
      if (c.length < 6) return m.beats;
      const top = pctLinear(B.filter(i => score[i] > 0).map(i => Math.max(score[i - 1], score[i], score[i + 1])), 0.6), th = P.th * top;
      // best set of places at least `gap` apart: sum of (score - th)
      const R = Math.round(P.gap * fs), V = [], from = [], pre = []; let bu = -1; const cum = [];
      let p = 0; for (let k = 0; k < c.length; k++) { while (p < k && c[k] - c[p] >= R) p++; let q = p - 1; const v = score[c[k]] - th + (q >= 0 ? cum[q][0] : 0); from.push(q >= 0 ? cum[q][1] : -1); const was = k ? cum[k - 1] : [0, -1]; cum.push(v > was[0] ? [v, k] : was); }
      res = []; for (let k = cum[cum.length - 1][1]; k >= 0; k = from[k]) res.push(c[k]); res.reverse(); if (res.length < 6) return m.beats; B = res.filter(inside);
      m._sc = score;
    }
    return res.map(i => { const s = m._sc, d = s[i - 1] - 2 * s[i] + s[i + 1]; return (i + (d < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (s[i - 1] - s[i + 1]) / d)) : 0)) / fs; });
  }
  // Beat certainty (idea: the "noise" class of Mehrang 2022; the sound check already weights beats). The recording's
  // own typical beat (all axes) is the template. Each beat is weighted by how much it looks like the template and how
  // strong it is; long gaps are searched for a weak beat that matches the template.
  function motBeats(m) {
    const { fs, filt, have, env, art } = m, n = env.length, H = Math.round(0.12 * fs), inArt = t => art.some(([a, b]) => t >= a && t <= b);
    const ax = []; filt.forEach((x, c) => { if (!have[c]) return; const v = []; for (let i = 0; i < n; i += 2) v.push(Math.abs(x[i])); const s = median(v) || 1e-9; ax.push([x, s, m.pk[c]]); });
    const pmax = Math.max(...ax.map(a => a[2])), use = ax.filter(a => a[2] >= 0.6 * pmax), len = use.length * (2 * H + 1);
    const snip = i => { if (i - H < 0 || i + H >= n) return null; const v = new Float64Array(len); let k = 0; for (const [x, s] of use) for (let j = -H; j <= H; j++) v[k++] = x[i + j] / s; return v; };
    const corr = (u, v) => { let a = 0, b = 0, c = 0; for (let k = 0; k < len; k++) { a += u[k] * v[k]; b += u[k] * u[k]; c += v[k] * v[k]; } return a / (Math.sqrt(b * c) + 1e-12); };
    const near = (i, T, r) => { let best = -1, at = i; for (let d = -r; d <= r; d++) { const s = snip(i + d); if (!s) continue; const c = corr(s, T); if (c > best) { best = c; at = i + d; } } return [best, at]; };
    const idx = m.beats.map(t => Math.round(t * fs)).filter(i => i - H - 2 >= 0 && i + H + 2 < n);
    if (idx.length < 6) return { beats: m.beats, w: m.beats.map(() => 1), added: 0 };
    let T = null;
    for (let it = 0; it < 3; it++) {
      let S = idx.map(i => snip(T ? near(i, T, 2)[1] : i)).filter(Boolean);
      if (T) { const c = S.map(s => corr(s, T)), cut = median(c); S = S.filter((s, k) => c[k] >= cut); }
      const nT = new Float64Array(len), col = []; for (let k = 0; k < len; k++) { for (let j = 0; j < S.length; j++) col[j] = S[j][k]; col.length = S.length; nT[k] = median(col); } T = nT;
    }
    const hs = median(idx.map(i => env[i])) || 1e-9, cl = v => Math.max(0, Math.min(1, v));
    const score = (i, r) => { const [c, at] = near(i, T, r); return { c, at, w: cl((c - 0.1) / 0.5) * cl((env[i] / hs - 0.15) / 0.35) }; };
    let B = m.beats.map(t => { const s = score(Math.round(t * fs), 2); return { t, w: s.w, c: s.c }; });
    // look inside long gaps for a weak beat that still has the typical shape
    const T0 = m.fast && m.q >= 0.5 ? m.L : 0;      // a fast, steady cycle
    const ds = []; for (let k = 1; k < B.length; k++) ds.push(B[k].t - B[k - 1].t); const md = median(ds), add = [];
    for (let k = 1; k < B.length; k++) {
      const a = B[k - 1].t, b = B[k].t; if (b - a < (T0 ? 1.5 * T0 : Math.max(0.7, 1.35 * md)) || b - a > 4 || art.some(([x, y]) => b > x && a < y)) continue;
      const lo = Math.round((a + (T0 ? 0.77 * T0 : 0.33)) * fs), hi = Math.round((b - (T0 ? 0.77 * T0 : 0.3)) * fs); let best = null;
      for (let i = lo; i <= hi; i++) { if (env[i] < env[i - 1] || env[i] < env[i + 1] || inArt(i / fs)) continue; const s = score(i, 1); if (s.c >= 0.55 && (!best || s.c > best.c)) best = { t: i / fs, w: s.w, c: s.c }; }
      if (best) add.push(best);
    }
    B = B.concat(add).sort((a, b) => a.t - b.t);
    return { beats: B.map(b => b.t), w: B.map(b => b.w), added: add.length };
  }
  // the AF network and math rule on motion beats, each beat counting by its certainty (as in the sound check)
  function motAfScore(beats, w, art, t0, t1) {
    if (!AF) return null;
    const meta = AF._meta || {}, minN = meta.minN || 8, cross = (a, b) => (art || []).some(([x, y]) => b > x && a < y);
    const rr = [], adj = [], ww = [], srr = [], sadj = []; let chain = false, sch = false;
    for (let k = 1; k < beats.length; k++) {
      if (beats[k - 1] < t0 || beats[k] > t1) { chain = sch = false; continue; }
      const d = beats[k] - beats[k - 1]; if (d < 0.25 || d > 2 || cross(beats[k - 1], beats[k])) { chain = sch = false; continue; }
      const q = Math.min(w[k - 1], w[k]); rr.push(d); adj.push(chain); ww.push(q); chain = true;
      if (q >= 0.3) { srr.push(d); sadj.push(sch); sch = true; } else sch = false;
    }
    const fw = afFeaturesW(rr, adj, ww, minN), fs = afFeatures(srr, sadj, minN); if (!fw && !fs) return { n: rr.length, p: null };
    const doubt = fs ? ww.filter(x => x < 0.3).length / ww.length : 1, f = (fw || fs).concat(fs || fw, [doubt]), rule = Math.exp(f[meta.ruleIndex || 8]) - 1e-3;
    return { n: rr.length, p: afScore(f), rule, doubt, f };
  }
  // whole-recording vote: the AF score of each 30 s stretch (half overlapping)
  function motVote(beats, w, art, dur) {
    const out = []; for (let a = 0; a + 30 <= dur + 0.5; a += 15) { const s = motAfScore(beats, w, art, a, a + 30); if (s && s.p !== null) out.push(s); } return out;
  }
  // ---- extra inputs for the motion AF network (Jafari Tadi 2018, Mehrang 2019), see ml/motion_af ----
  // timing measures beyond the first 25: rr = gaps that can be trusted, adj = follows directly on the one before
  const MOT_T = ['ac2','ac3','sinfit','lag2','sampen','p_double','p_short','p_long','entropy','loc20','loc50','loghr','added'];
  function motTiming(beats, w, art, added) {
    const cross = (a, b) => (art || []).some(([x, y]) => b > x && a < y), rr = [], adj = [], tt = []; let ch = false;
    for (let k = 1; k < beats.length; k++) { const d = beats[k] - beats[k - 1]; if (d < 0.25 || d > 2 || cross(beats[k - 1], beats[k]) || Math.min(w[k], w[k - 1]) < 0.3) { ch = false; continue; } rr.push(d); adj.push(ch); tt.push(beats[k]); ch = true; }
    const n = rr.length; if (n < 8) return null; const md = pctLinear(rr, 0.5), x = rr.map(v => Math.max(0.4, Math.min(2.2, v / md))), m = mean(x); let ss = 0; for (const v of x) ss += (v - m) ** 2; ss = ss || 1e-9;
    const run = new Array(n).fill(0); for (let k = 1; k < n; k++) run[k] = adj[k] ? run[k - 1] + 1 : 0;
    const lag = L => { let a = 0, b = 0; for (let k = L; k < n; k++) if (run[k] >= L) { a += (x[k] - m) * (x[k - L] - m); b++; } return b >= 4 ? a / b / (ss / n) : 0; };
    let sf = 0; for (let f = 0.08; f <= 0.45; f += 0.01) { let cc = 0, s2 = 0, cs = 0, xc = 0, xs = 0, mc = 0, ms = 0; const C = tt.map(t => Math.cos(6.2832 * f * t)), Q = tt.map(t => Math.sin(6.2832 * f * t)); for (let i = 0; i < n; i++) { mc += C[i] / n; ms += Q[i] / n; } for (let i = 0; i < n; i++) { const c = C[i] - mc, s = Q[i] - ms, v = x[i] - m; cc += c * c; s2 += s * s; cs += c * s; xc += v * c; xs += v * s; } const D = cc * s2 - cs * cs; if (D > 1e-6) sf = Math.max(sf, (xc * xc * s2 - 2 * xc * xs * cs + xs * xs * cc) / D / ss); }
    const l2 = []; for (let k = 2; k < n; k++) if (run[k] >= 2) l2.push(Math.abs(x[k] - x[k - 2]));
    let A = 0, B = 0; for (let i = 0; i < n - 1; i++) for (let j = i + 1; j < n - 1; j++) if (Math.abs(x[i] - x[j]) < 0.05) { B++; if (adj[i + 1] && adj[j + 1] && Math.abs(x[i + 1] - x[j + 1]) < 0.05) A++; }
    const h = new Array(18).fill(0); for (const v of x) h[Math.min(17, Math.floor((v - 0.4) / 0.1))]++; let en = 0; for (const v of h) if (v) en -= v / n * Math.log(v / n);
    const lc = []; for (let k = 4; k < n; k++) if (run[k] >= 4) { const q = x.slice(k - 4, k + 1); lc.push(Math.max(...q) - Math.min(...q)); }
    return [lag(2), lag(3), sf, Math.log((l2.length >= 4 ? pctLinear(l2, 0.5) : 0.1) + 1e-3), -Math.log((A + 1) / (B + 2)), mean(x.map(v => Math.abs(v - 0.5) < 0.08 || Math.abs(v - 2) < 0.12 || Math.abs(v - 1.5) < 0.06 ? 1 : 0)), mean(x.map(v => v < 0.8 ? 1 : 0)), mean(x.map(v => v > 1.2 ? 1 : 0)), en, Math.log((lc.length >= 4 ? pctLinear(lc, 0.2) : 0.1) + 1e-3), Math.log((lc.length >= 4 ? pctLinear(lc, 0.5) : 0.2) + 1e-3), Math.log(60 / md), added / n];
  }
  // the papers' measures of the signal itself, in 10-second pieces (75% overlap), middle value over the pieces.
  // Does the energy of the beat repeat (envelope of all axes).
  const MOT_P = ['side_peak','hnr','lag_var','env_specent','env_peakshare','env_flux','env_tpr','env_energyent','env_sampen','env_higuchi','env_centroid','env_spread','even_share'];
  function motSignal(m) {
    const { fs, env, art } = m, n = env.length, W = Math.round(10 * fs), hop = Math.round((n > 70 * fs ? 5 : 2.5) * fs), P = []; let last = null;
    const spec = (x, f0, f1, df) => { const o = []; for (let f = f0; f <= f1 + 1e-9; f += df) { const c0 = 2 * Math.cos(6.2831853 * f / fs); let a = 0, b = 0; for (let i = 0; i < x.length; i++) { const t = x[i] + c0 * a - b; b = a; a = t; } o.push(Math.max(1e-15, a * a + b * b - c0 * a * b)); } let s = 0; for (const v of o) s += v; return o.map(v => v / s); };
    const cen = (p, f0, df) => { let c = 0, s = 0; p.forEach((v, i) => c += v * (f0 + i * df)); p.forEach((v, i) => s += v * (f0 + i * df - c) ** 2); return [c, Math.sqrt(s)]; }, ent = p => { let e = 0; for (const v of p) e -= v * Math.log(v); return e / Math.log(p.length); };
    const hig = x => { const X = [], Y = []; for (const k of [1, 2, 4, 6]) { let L = 0; for (let a = 0; a < k; a++) { let s = 0, c = 0; for (let i = a + k; i < x.length; i += k) { s += Math.abs(x[i] - x[i - k]); c++; } L += s * (x.length - 1) / (c * k) / k; } X.push(Math.log(1 / k)); Y.push(Math.log(L / k + 1e-12)); } const mx = mean(X), my = mean(Y); let a = 0, b = 0; X.forEach((v, i) => { a += (v - mx) * (Y[i] - my); b += (v - mx) ** 2; }); return a / b; };
    for (let a = 0; a + W <= n + 2; a += hop) {
      const e = Math.min(n, a + W); if (art.some(([p, q]) => Math.min(q * fs, e) - Math.max(p * fs, a) > 0.3 * W)) continue;
      const x = Array.from(env.slice(a, e)), mx = mean(x), L = x.length; let sd = 0; for (let i = 0; i < L; i++) { x[i] -= mx; sd += x[i] * x[i]; } sd = Math.sqrt(sd / L) || 1e-9; for (let i = 0; i < L; i++) x[i] /= sd;
      const R = []; for (let l = 0; l <= Math.min(L >> 1, Math.round(4.6 * fs)); l++) { let s = 0; for (let i = 0; i + l < L; i++) s += x[i] * x[i + l]; R.push(s / (L - l)); }
      const l0 = Math.round(0.33 * fs), l1 = Math.round(1.6 * fs); let bl = l0; for (let l = l0; l <= l1 && l < R.length; l++) if (R[l] > R[bl]) bl = l; const r = Math.max(0.01, Math.min(0.99, R[bl]));
      let ev = r >= 0.4 ? 1 : 0; for (const k of [2, 3]) { let v = -1; for (let l = Math.round(k * bl * 0.95); l <= Math.round(k * bl * 1.05) && l < R.length; l++) v = Math.max(v, R[l]); if (v < 0.25) ev = 0; }
      const p = spec(x, 0.5, 8, 0.1), [c, s] = cen(p, 0.5, 0.1); let fl = 0; if (last) for (let i = 0; i < p.length; i++) fl += (p[i] - last[i]) ** 2; last = p;
      let tp = 0; for (let i = 1; i < L - 1; i++) if ((x[i] - x[i - 1]) * (x[i + 1] - x[i]) < 0) tp++;
      const E = []; for (let k = 0; k < 10; k++) { let q = 0; for (let i = Math.floor(k * L / 10); i < Math.floor((k + 1) * L / 10); i++) q += (x[i] + mx / sd) ** 2; E.push(q + 1e-9); } const es = E.reduce((u, v) => u + v, 0);
      const dz = []; const st = fs / 10; for (let i = 0; i * st < L; i++) dz.push(x[Math.min(L - 1, Math.round(i * st))]); let A = 0, B = 0; for (let i = 0; i < dz.length - 2; i++) for (let j = i + 1; j < dz.length - 2; j++) if (Math.abs(dz[i] - dz[j]) < 0.2 && Math.abs(dz[i + 1] - dz[j + 1]) < 0.2) { B++; if (Math.abs(dz[i + 2] - dz[j + 2]) < 0.2) A++; }
      P.push([r, Math.log(r / (1 - r)), bl / fs, ent(p), Math.max(...p), Math.log(fl + 1e-4), tp / L, ent(E.map(v => v / es)), -Math.log((A + 1) / (B + 2)), hig(x), c, s, ev]);
    }
    if (P.length < 2) return null; const col = (M, j) => pctLinear(M.map(v => v[j]), 0.5), lg = P.map(v => v[2]), lm = pctLinear(lg, 0.5);
    const p = P[0].map((_, j) => col(P, j)); p[2] = pctLinear(lg.map(v => Math.abs(v - lm)), 0.5) / lm; p[12] = mean(P.map(v => v[12])); return p;
  }
  // the vote of three models trained on simulated motion recordings (ml/motion_af/export.py): neural net, SVM and boosted
  // trees, as the papers compared (Jafari Tadi 2018, Mehrang 2019). Returns a score; the cut-offs are stored with it.
  function motVoteScore(x) {
    const M = AF.motion, z = x.map((v, j) => Math.max(-4, Math.min(4, (v - M.mu[j]) / M.sd[j]))), dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
    const nn = mean(M.mlp.map(n => n.b2 + dot(n.W2, n.W1.map((r, h) => Math.tanh(dot(r, z) + n.b1[h])))));
    const sv = 2.5 * (M.svm.b + dot(M.svm.w, M.svm.O.map((r, k) => Math.cos(dot(r, z) + M.svm.c[k]) * Math.sqrt(2 / M.svm.w.length))));
    const B = z.map((v, j) => { let k = 0; for (const e of M.edges[j]) if (e < v) k++; return k; });
    let bt = 0; for (const t of M.trees) { let n = 0; for (let d = 0; d < t.length - 1; d++) n = 2 * n + (B[t[d][0][n]] > t[d][1][n] ? 1 : 0); bt += t[t.length - 1][n]; }
    return Math.tanh(nn / 4) + Math.tanh(sv / 4) + Math.tanh(bt / 4);
  }
  // AF check for a motion recording: beats weighted by certainty decide; the vote over 30 s stretches can only soften
  // "likely" to "possible", never clear a recording (letting it clear recordings missed AF in ml/motion_af tests).
  const motShow = v => { const M = AF.motion; return v < M.any ? 0.5 * (v + 3) / (M.any + 3) : v < M.likely ? 0.5 + 0.25 * (v - M.any) / (M.likely - M.any) : 0.75 + 0.25 * (v - M.likely) / (3 - M.likely); };
  function afMotion(m) {
    const base = afFromBeats(m.beats, m.art); if (!base) return null;
    const b = motBeats(m), s = motAfScore(b.beats, b.w, m.art, -1, 1e9);
    if (!s || s.p === null) return Object.assign(base, { p: null, flag: false, borderline: false });
    if (AF.motion) {
      const T = motTiming(b.beats, b.w, m.art, b.added), P = motSignal(m), M = AF.motion; if (!T || !P) return Object.assign(base, { p: null, flag: false, borderline: false });
      const v = motVoteScore(s.f.concat(T, P)), p = motShow(v);
      return Object.assign(base, { n: s.n, p, th: 0.75, rule: s.rule, ruleTh: 0, aiFlag: v >= M.likely, ruleFlag: v >= M.any, flag: v >= M.likely, borderline: v >= M.any && v < M.likely, doubt: s.doubt, found: b.added, f: s.f });
    }
    const two = (p, r) => (p >= base.th ? 1 : 0) + (r >= base.ruleTh ? 1 : 0), v = motVote(b.beats, b.w, m.art, m.dur), ruleTh = (AF._meta || {}).ruleThreshold || 0.128;
    base.ruleTh = ruleTh; let k = two(s.p, s.rule);
    const vote = v.length ? two(mean(v.map(x => x.p)), median(v.map(x => x.rule))) : null, softened = k === 2 && vote !== null && vote < 2;
    if (softened) k = 1;
    return Object.assign(base, { n: s.n, p: s.p, rule: s.rule, aiFlag: s.p >= base.th, ruleFlag: s.rule >= ruleTh, flag: k === 2, borderline: k === 1, softened, doubt: s.doubt, found: b.added, f: s.f });
  }

  // ---------- how sure each result is (for the results sheet; tested in ml/confidence) ----------
  // The same check is run again on many re-drawn versions of the recording's own beats (bootstrap). ci: middle 95% of the
  // values; agree: share of re-draws that give the same answer. This shows how much the answer depends on which beats
  // happened to be recorded. It cannot show errors that affect every beat, such as noise taken for a murmur.
  function confRng(s) { return () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function confSum(v, k, k0, asked) { return v.length < 0.5 * asked ? null : { lo: pctLinear(v, 0.025), hi: pctLinear(v, 0.975), agree: k.filter(q => q === k0).length / k.length, n: v.length }; }
  const cvOf = v => { const m = mean(v); let s = 0; for (const q of v) s += (q - m) ** 2; return Math.sqrt(s / v.length) / m; }, cvWord = c => c < 0.08 ? 0 : c < 0.15 ? 1 : 2;
  // rhythm: variation of the beat-to-beat gaps, re-drawn in runs of 3 so neighbouring gaps stay together
  function confRhythm(rr, R = 400) {
    const n = rr.length; if (n < 8) return null; const u = confRng(n), v = [], k = [], full = cvOf(rr);
    for (let r = 0; r < R; r++) { const x = []; while (x.length < n) { const i = Math.floor(u() * n); for (let j = 0; j < 3 && x.length < n; j++) x.push(rr[(i + j) % n]); } const c = cvOf(x) * Math.sqrt(n / (n - 1)); v.push(c); k.push(cvWord(c)); }
    return Object.assign({ value: full }, confSum(v, k, cvWord(full), R));
  }
  // murmur screen: the score is the average over beats, so the beats are re-drawn
  function confMurmur(ai, R = 400) {
    if (!ai || ai.pMur === null || ai.beats.length < 5) return null; const L = ai.beats.map(b => { const p = Math.max(1e-6, Math.min(1 - 1e-6, b.pm)); return Math.log(p / (1 - p)); }), n = L.length, u = confRng(n), v = [], k = [];
    for (let r = 0; r < R; r++) { let s = 0; for (let i = 0; i < n; i++) s += L[Math.floor(u() * n)]; const p = 1 / (1 + Math.exp(-(s / n * (ai.mul || 1) + (ai.off || 0)))); v.push(p); k.push(p >= ai.thMur ? 1 : 0); }
    return Object.assign({ value: ai.pMur }, confSum(v, k, ai.flagMur ? 1 : 0, R));
  }
  // Breath hold: did the extra sound between S1 and S2 change while the breath was held? Beat by beat, held against
  // normal breathing. Levels in dB; the extra sound is what is left of 100-400 Hz mid-systole after taking away the same
  // beat's quiet diastole. "rel" is the extra sound against that beat's own S1 and S2, so a change in how hard the phone
  // is pressed cancels out. Limits set on real recordings with pretend holds (ml/hold).
  const HOLD_MIN = 4, REST_MIN = 6, HOLD_DB = 3, HOLD_Z = 2.576;
  function holdCompare(a, span) {
    if (!a.ai || !a.ai.beats || !span) return null;
    const fd = a.fd, x = a.pcg, y = filtfilt(butter4('hp', 100, fd), x, fd), skip = (a.moved || []).concat(a.spoken || []);
    const pw = (z, t0, t1) => { const i0 = Math.max(0, Math.round(t0 * fd)), i1 = Math.min(z.length, Math.round(t1 * fd)); let s = 0; for (let i = i0; i < i1; i++) s += z[i] * z[i]; return i1 > i0 ? s / (i1 - i0) : 0; };
    const dB = v => 10 * Math.log10(v + 1e-14), H = [], R = [];
    for (const b of a.ai.beats) {
      if (skip.some(([p, q]) => q > b.t1 - 0.05 && p < b.t3)) continue;
      const inH = b.t1 >= span[0] && b.t3 <= span[1] + 0.1; if (!inH && b.t3 > span[0] && b.t1 < span[1]) continue;
      const s1 = dB(pw(x, b.t1 - 0.05, b.t1 + 0.07)), s2 = dB(pw(x, b.t2 - 0.04, b.t2 + 0.06));
      const sy = pw(y, b.t1 + 0.09, b.t2 - 0.05), di = pw(y, b.t2 + 0.12, Math.max(b.t2 + 0.2, b.t3 - 0.08)), m = dB(Math.max(sy - di, 0.1 * sy));
      const p = Math.max(1e-6, Math.min(1 - 1e-6, b.pm));
      (inH ? H : R).push({ s1, s2, m, rel: m - (s1 + s2) / 2, l: Math.log(p / (1 - p)) });
    }
    const out = { nHold: H.length, nRest: R.length };
    if (H.length < HOLD_MIN || R.length < REST_MIN) return Object.assign(out, { k: 'few' });
    const med = (L, k) => pctLinear(L.map(b => b[k]), 0.5), d = k => med(H, k) - med(R, k), sc = L => 1 / (1 + Math.exp(-mean(L.map(b => b.l))));
    // rank test (Mann-Whitney, normal approximation)
    let U = 0; for (const h of H) for (const r of R) U += h.rel > r.rel ? 1 : h.rel === r.rel ? 0.5 : 0;
    const nn = H.length * R.length, z = (U - nn / 2) / Math.sqrt(nn * (H.length + R.length + 1) / 12);
    Object.assign(out, { s1: d('s1'), s2: d('s2'), m: d('m'), rel: d('rel'), z, pHold: sc(H), pRest: sc(R) });
    const th = a.ai.thMur, seen = a.ai.flagMur || out.pHold >= th || out.pRest >= th;
    out.k = !seen ? 'none' : Math.abs(out.rel) >= HOLD_DB && Math.abs(z) >= HOLD_Z ? out.rel > 0 ? 'up' : 'down' : 'same';
    return out;
  }
  // Average heartbeat, measured (ml/shape). Murmur-band energy (above 100 Hz) from the end of S1 to the start of S2, averaged
  // over the beats as energy (averaging the wave itself would cancel a murmur), against each beat's own S1, S2 and quiet part.
  const SHAPE_M = 10, SHAPE_LASTS = -4, SHAPE_FADES = -8;
  function beatShape(a) {
    if (!a.ai || !a.ai.beats) return null;
    const fd = a.fd, x = a.pcg, y = filtfilt(butter4('hp', 100, fd), x, fd), skip = (a.moved || []).concat(a.spoken || []), NB = 24;
    const pw = (z, t0, t1) => { const i0 = Math.max(0, Math.round(t0 * fd)), i1 = Math.min(z.length, Math.round(t1 * fd)); let s = 0; for (let i = i0; i < i1; i++) s += z[i] * z[i]; return i1 > i0 ? s / (i1 - i0) : 0; };
    const C = [], F = [], R = [], S = [], D = [];
    for (const b of a.ai.beats) {
      if (skip.some(([p, q]) => q > b.t1 - 0.05 && p < b.t3)) continue;
      const sy = b.t2 - b.t1, s1 = pw(x, b.t1 - 0.05, b.t1 + 0.07), s2 = pw(x, b.t2 - 0.04, b.t2 + 0.06), nrm = Math.sqrt(s1 * s2); if (!(nrm > 0) || sy < 0.15) continue;
      const c = Array.from({ length: NB }, (_, k) => pw(y, b.t1 + sy * k / NB, b.t1 + sy * (k + 1) / NB) / nrm), u0 = 0.07 / sy, u1 = 1 - 0.05 / sy;
      C.push(Array.from({ length: SHAPE_M }, (_, j) => { const p = Math.max(0, Math.min(NB - 1, (u0 + (u1 - u0) * j / (SHAPE_M - 1)) * NB - 0.5)), i = Math.min(NB - 2, Math.floor(p)); return c[i] + (c[i + 1] - c[i]) * (p - i); }));
      F.push(pw(y, b.t2 + 0.12, Math.max(b.t2 + 0.2, b.t3 - 0.08)) / nrm); R.push(10 * Math.log10(s1 / s2)); S.push(sy); D.push(b.t3 - b.t2);
    }
    const n = C.length; if (n < 6) return null;
    const med = L => pctLinear(L, 0.5), f = med(F), m = Math.max(1, Math.floor(n * 0.8));
    const P = Array.from({ length: SHAPE_M }, (_, j) => mean(C.map(c => c[j]).sort((p, q) => p - q).slice(0, m))), top = Math.max(...P);      // the loudest fifth is left out: knocks
    const e = P.map(p => Math.max(p - f, top * 0.003)), dB = e.map(v => 10 * Math.log10(v)), late = mean(dB.slice(7)) - mean(dB.slice(0, 4)), hi = Math.max(...e);
    return { n, sys: med(S), dia: med(D), s1s2: med(R), late, k: late >= SHAPE_LASTS ? 'lasts' : late <= SHAPE_FADES ? 'fades' : 'mid', amp: e.map(v => Math.sqrt(v / hi)) };
  }
  // The chest's movement over one average heartbeat, lined up on S1 heard in the sound. m: DSP.mcg result, B: [{t1, t2, t3}] in the
  // motion's clock. Shown only if two halves of the beats (odd and even) give the same picture (r). Tested in ml/shape/motion.js
  const MAVG_R = 0.7, MAVG_N = 8, MAVG_PRE = 0.1, MAVG_DT = 0.01;
  function motAverage(m, B) {
    if (!m || !B || B.length < MAVG_N) return null;
    const x = m.filt[m.best], n = x.length, rr = pctLinear(B.map(b => b.t3 - b.t1), 0.5), sys = pctLinear(B.map(b => b.t2 - b.t1), 0.5), L = Math.round((MAVG_PRE + Math.min(0.9 * rr, sys * 2.4)) / MAVG_DT), C = [];
    for (const b of B) {
      const a = b.t1 - MAVG_PRE, z = a + L * MAVG_DT; if (a < 0 || z * m.fs >= n - 2 || m.art.some(([p, q]) => q > a && p < z)) continue;
      C.push(Float64Array.from({ length: L }, (_, j) => { const p = (a + j * MAVG_DT) * m.fs, i = Math.floor(p); return x[i] + (x[i + 1] - x[i]) * (p - i); }));
    }
    if (C.length < MAVG_N) return null;
    const at = (S, q) => Array.from({ length: L }, (_, j) => pctLinear(S.map(c => c[j]), q)), u = at(C.filter((_, i) => i % 2), 0.5), v = at(C.filter((_, i) => !(i % 2)), 0.5);
    const mu = mean(u), mv = mean(v); let a = 0, b = 0, c = 0; for (let j = 0; j < L; j++) { a += (u[j] - mu) * (v[j] - mv); b += (u[j] - mu) ** 2; c += (v[j] - mv) ** 2; }
    const same = a / (Math.sqrt(b * c) || 1e-12);
    return { n: C.length, same, ok: same >= MAVG_R, pre: MAVG_PRE, dt: MAVG_DT, sys, avg: at(C, 0.5), lo: at(C, 0.25), hi: at(C, 0.75), axis: m.names[m.best] };
  }
  const afLevel = q => q.flag ? 2 : q.borderline ? 1 : 0;
  // AF screen, sound: runs of 6 beats re-drawn and laid end to end with a pause, so no made-up gap is counted
  function confAf(peaks, skip, shape, af, R = 100) {
    if (!af || af.p === null) return null;
    const ps = peaks.filter(p => (p.label === 'S1' || p.label === 'S2') && !(skip || []).some(([a, b]) => p.t > a && p.t < b)).slice().sort((a, b) => a.t - b.t), s1 = []; ps.forEach((p, i) => { if (p.label === 'S1') s1.push(i); });
    const L = 6, m = s1.length - 1; if (m < 12) return null; const u = confRng(m), v = [], k = [], by = new Map((shape || []).map(b => [b.t1, b]));
    const crosses = (a, b) => (skip || []).some(([x, y]) => b > x && a < y);
    for (let r = 0; r < R; r++) {
      const out = [], sh = []; let at = 0;
      for (let got = 0; got < m; got += L) {
        const i = Math.floor(u() * (m - L + 1)), a = s1[i], b = s1[i + L], t0 = ps[a].t;
        for (let j = a; j <= b; j++) { const p = ps[j]; if (p.label === 'S1' && j > a && crosses(ps[j - 1].t, p.t)) at += 3; out.push({ t: p.t - t0 + at, label: p.label, conf: p.conf }); const q = j < b && by.get(p.t); if (q) sh.push({ G: q.G, t1: p.t - t0 + at }); }
        at += ps[b].t - t0 + 3;
      }
      const q = afModel(out, null, sh.length ? sh : null); if (q && q.p !== null) { v.push(q.p); k.push(afLevel(q)); }
    }
    const c = confSum(v, k, afLevel(af), R); return c && Object.assign({ value: af.p }, c);
  }
  // AF screen, motion: a random half of the recording is left out each time, in 5 s pieces, keeping the timing of the rest.
  //
  function confAfMotion(m, af, R = 60) {
    if (!af || af.p === null || m.dur < 40 || !AF.motion) return null; const b = motBeats(m), P = motSignal(m), M = AF.motion, u = confRng(m.beats.length), v = [], k = [], nb = Math.floor(m.dur / 5); if (!P) return null;
    for (let r = 0; r < R; r++) {
      const id = Array.from({ length: nb }, (_, i) => i); for (let i = nb - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); [id[i], id[j]] = [id[j], id[i]]; }
      const art = m.art.concat(id.slice(0, nb >> 1).map(i => [i * 5, i === nb - 1 ? m.dur + 1 : i * 5 + 5])), s = motAfScore(b.beats, b.w, art, -1, 1e9), T = s && s.p !== null && motTiming(b.beats, b.w, art, b.added); if (!T) continue;
      const z = motVoteScore(s.f.concat(T, P)); v.push(motShow(z)); k.push(z >= M.likely ? 2 : z >= M.any ? 1 : 0);
    }
    const c = confSum(v, k, afLevel(af), R); return c && Object.assign({ value: af.p }, c);
  }
  function confSound(a) { const skip = (a.moved || []).concat(a.spoken || []); return { rhythm: a.cv === null ? null : confRhythm(a.beat.gaps), murmur: confMurmur(a.ai), af: confAf(a.peaks, skip, a.shape, a.af) }; }

  // Can this motion recording be judged? (tested in ml/motion_af/gate.js; ideas: noise class of Mehrang 2022, six axes
  // together as in Jafari Tadi 2018.) `fit`: the recording's own typical beat, across every clear axis, is slid along the
  // recording; the typical match where it fits best. High only if the same beat shape keeps coming back.
  function motFit(m) {
    const { fs, filt, have, env, art, pk } = m, n = env.length, H = Math.round(0.12 * fs), bad = new Uint8Array(n);
    for (const [a, b] of art) for (let i = Math.max(0, Math.floor(a * fs)); i < Math.min(n, b * fs); i++) bad[i] = 1;
    const pmax = Math.max(...pk), use = []; filt.forEach((x, c) => { if (!have[c] || pk[c] < 0.6 * pmax) return; const v = []; for (let i = 0; i < n; i += 2) if (!bad[i]) v.push(Math.abs(x[i])); use.push([x, median(v) || 1e-9]); });
    const len = use.length * (2 * H + 1), snip = i => { const v = new Float64Array(len); let k = 0; for (const [x, s] of use) for (let j = -H; j <= H; j++) v[k++] = x[i + j] / s; return v; };
    const fit = (T, tn, i) => { let a = 0, b = 0, k = 0; for (const [x, s] of use) for (let j = -H; j <= H; j++) { const u = x[i + j] / s; a += u * T[k++]; b += u * u; } return [a / tn, a / (tn * Math.sqrt(b) + 1e-12)]; };
    let B = m.beats.map(t => Math.round(t * fs)).filter(i => i > H + 3 && i < n - H - 4); if (B.length < 6) return 0;
    let T = null, tn = 1, P = null, C = null, peaks = null;
    for (let it = 0; it < 3; it++) {
      let S = B.map(i => { if (!T) return snip(i); let bi = i, bc = -2; for (let d = -2; d <= 2; d++) { const c = fit(T, tn, i + d)[1]; if (c > bc) { bc = c; bi = i + d; } } return snip(bi); });
      if (T) { const c = S.map(s => { let a = 0, b = 0; for (let k = 0; k < len; k++) { a += s[k] * T[k]; b += s[k] * s[k]; } return a / Math.sqrt(b + 1e-12); }), cut = median(c); S = S.filter((s, k) => c[k] >= cut); }
      const nT = new Float64Array(len), col = []; for (let k = 0; k < len; k++) { col.length = 0; for (const s of S) col.push(s[k]); nT[k] = median(col); }
      T = nT; tn = Math.sqrt(T.reduce((s, v) => s + v * v, 0)) || 1e-9;
      if (it < 1) continue;
      P = new Float32Array(n); C = new Float32Array(n); for (let i = H; i < n - H; i++) { const f = fit(T, tn, i); P[i] = Math.max(0, f[0]); C[i] = f[1]; }
      const R = Math.round(0.3 * fs), W = Math.round(2 * fs); peaks = [];
      for (let i = H + 1; i < n - H - 1; i++) {
        if (bad[i] || P[i] <= 0 || P[i] < P[i - 1] || P[i] <= P[i + 1]) continue; let top = true; for (let k = Math.max(0, i - R); k <= Math.min(n - 1, i + R); k++) if (P[k] > P[i] && !bad[k]) { top = false; break; } if (!top) continue;
        const loc = []; for (let k = Math.max(0, i - W); k < Math.min(n, i + W); k += 1) if (!bad[k]) loc.push(P[k]); if (P[i] >= 0.35 * percentile(loc, 0.97) && C[i] >= 0.25) peaks.push(i);
      }
      if (peaks.length < 6) return 0; B = peaks.filter(i => i > H + 3 && i < n - H - 4);
    }
    return median(peaks.map(i => C[i]));
  }
  // Tremor guard: a tremor is a steady to-and-fro wave (about 4-12 Hz), so the raw wave matches itself a fraction of a second
  // later; a heartbeat is a short burst that dies away. Highest self-match 0.12-0.27 s later, axes weighted by clarity.
  function motRing(m) {
    const { fs, filt, have, art, pk } = m, n = m.env.length, bad = new Uint8Array(n); for (const [a, b] of art) for (let i = Math.max(0, Math.floor(a * fs)); i < Math.min(n, b * fs); i++) bad[i] = 1;
    let out = 0; const use = []; filt.forEach((x, c) => { if (!have[c]) return; const v = []; for (let i = 0; i < n; i += 2) if (!bad[i]) v.push(Math.abs(x[i])); use.push([x, median(v) || 1e-9]); });
    for (let l = Math.round(0.12 * fs); l <= Math.round(0.27 * fs); l++) {
      let s = 0; for (const [x, md] of use) { let a = 0, b = 0, c = 0, lim = 6 * md; const q = v => Math.max(-lim, Math.min(lim, v)); for (let i = 0; i + l < n; i++) { if (bad[i] || bad[i + l]) continue; const u = q(x[i]), v = q(x[i + l]); a += u * v; b += u * u; c += v * v; } s += a / (Math.sqrt(b * c) + 1e-12); }
      out = Math.max(out, s / use.length);
    }
    return out;
  }
  const MOT_FIT = 0.45, MOT_RING = 0.3;
  function motJudge(m) {
    const fit = motFit(m), ring = motRing(m), why = ring >= MOT_RING ? 'tremor' : m.vis < MCG_SEEN ? 'faint' : fit < MOT_FIT ? 'uneven' : '';
    return { ok: !why, why, fit, ring };
  }

  // ---------- live heartbeat for the flashing heart (Sound mode) ----------
  // step(e, t): energy of each small block of the live filtered sound, t = seconds of sound received. Returns 1 when the heart
  // should flash. sync(s1, sys): S1 times and S1-S2 time from the full detector, run about every second on the last 6 s, says which
  // sounds are S1; between those runs the rises in the live sound are followed.
  // Every flash is a sound that was just heard, never a guess, so the heart cannot keep beating by itself.
  function makePulse() {
    const ev = []; let env = 0, hist = [], hs = 0, hc = 0, hAt = 0, floor = 0, pk = 0, up = false, lastEv = -9;
    let on = false, sys = 0.3, S = [], lastFlash = -9, pt = null, inst = [], instAt = -9;
    const rr = () => { const d = []; for (let i = Math.max(1, S.length - 6); i < S.length; i++) d.push(S[i] - S[i - 1]); return d; };
    const flash = t => { const d = rr(), m = d.length ? median(d) : 0.7; if (t - lastFlash < Math.max(0.27, 0.5 * m)) return 0; lastFlash = t; return 1; };
    // a new sound at time t: S1 or not?
    const isS1 = t => {
      const L = S[S.length - 1]; if (L === undefined) return false; const g = t - L; if (g < 0.27) return false;
      const d = rr(), m = d.length >= 3 ? median(d) : 0, even = m && d.every(v => Math.abs(v - m) < 0.25 * m);
      if (even) {                                       // fairly steady: is t nearer to where S1 or S2 should be?
        let u = g % m; const s1 = Math.min(u, m - u), s2 = Math.min(Math.abs(u - sys), Math.abs(u - sys - m)); return s1 < s2;
      }
      if (g < sys + 0.09) return false;                 // uneven: S2 follows S1 at a nearly fixed time
      if (m && g > m && Math.abs(g % m - sys) < 0.07) return false;
      return true;
    };
    return {
      get on() { return on; },
      // live heart rate: the average of the last 5 beat-to-beat rates (60 / gap between two S1s heard live); null when the last
      // believable gap is over 2.5 s old. k: how many to average
      rate(t, k) { const v = inst.slice(-(k || 5)); return on && v.length && t - instAt < 2.5 ? mean(v) : null; },
      off() { on = false; S = []; inst = []; },
      sync(s1, sy) {
        if (s1.length < 4) { this.off(); return; } on = true; if (sy > 0.15 && sy < 0.5) sys = sy; S = s1.slice();
        // the live rise comes a little before the detector's time (middle of the sound): learn the usual difference
        const d = []; for (const a of S) for (const e of ev) if (Math.abs(e - a) < 0.09) d.push(e - a); const off = d.length >= 3 ? median(d) : -0.03; S = S.map(v => v + off);
        for (const e of ev) if (e > S[S.length - 1] + 0.1 && isS1(e)) S.push(e);
      },
      step(e, t) {
        const dt = pt === null ? 0.003 : Math.max(1e-4, t - pt); pt = t; env += (Math.sqrt(e) - env) * (1 - Math.exp(-dt / 0.012));
        hs = Math.max(hs, env); if (t >= hAt) { hist.push(hs); hs = 0; hAt = t + 0.04; if (hist.length > 75) hist.shift(); if (++hc % 5 === 0 && hist.length > 25) { floor = percentile(hist, 0.25); pk = percentile(hist, 0.92); } }
        const th = floor + 0.4 * (pk - floor); let out = 0;
        if (!up && env > th && pk > 1.8 * floor && t - lastEv > 0.12) {
          up = true; lastEv = t; ev.push(t); while (ev.length && ev[0] < t - 9) ev.shift();
          if (on && isS1(t)) {
            // a gap about twice (missed beat) or half (extra sound) the usual one is not shown
            const g = t - S[S.length - 1], d = rr(), m = d.length >= 3 ? median(d) : g; if (g > 0.55 * m && g < 1.6 * m && g > 0.3 && g < 2) { if (t - instAt > 5) inst = []; inst.push(60 / g); if (inst.length > 5) inst.shift(); instAt = t; }
            S.push(t); if (S.length > 12) S.shift(); out = flash(t); }
        } else if (up && env < floor + 0.25 * (pk - floor)) up = false;
        return out;
      }
    };
  }

  // Breathing rate from the chest tipping the phone as it rises and falls (tested in ml/breath). S: raw motion readings;
  // skip: [[a, b], ...] seconds from t0 left out (voice, breath hold, bumps). The tilt comes two ways: from the direction of
  // gravity and from the turning rate added up over time. In each stretch of about 24 s the steady rhythm between 6 and 36 a
  // minute that explains most of the slow movement is found; the stretches must agree.
  function breath(S, t0, t1, skip, opts) {
    const o = Object.assign({ min: 0.45, agree: 3, win: 24, need: 15 }, opts), fs = 5, n = Math.floor((t1 - t0) * fs), none = why => ({ rate: null, why, clear: 0, secs: 0 });
    if (n < o.need * fs) return none('short');
    const sum = Array.from({ length: 6 }, () => new Float64Array(n)), cnt = [new Uint16Array(n), new Uint16Array(n)], bad = new Uint8Array(n);
    for (const m of S) {
      const i = Math.floor((m.t - t0) * fs); if (i < 0 || i >= n) continue;
      if (m.g) { cnt[0][i]++; for (let c = 0; c < 3; c++) sum[c][i] += m.g[c] - (m.a ? m.a[c] : 0); }
      if (m.w) { cnt[1][i]++; for (let c = 0; c < 3; c++) sum[3 + c][i] += m.w[c]; }
    }
    for (const [a, b] of skip || []) for (let i = Math.max(0, Math.floor(a * fs)); i < Math.min(n, Math.ceil(b * fs)); i++) bad[i] = 1;
    const kinds = [0, 1].filter(k => { let c = 0; for (const v of cnt[k]) if (v) c++; return c > 0.8 * n; }); if (!kinds.length) return none('nodata');
    for (let i = 0; i < n; i++) if (kinds.some(k => !cnt[k][i] && !(i && cnt[k][i - 1]))) bad[i] = 1;       // 0.4 s without readings
    // the unbroken stretches, cut into overlapping windows
    const wins = []; let secs = 0;
    for (let i = 0; i < n;) {
      if (bad[i]) { i++; continue; } let j = i; while (j < n && !bad[j]) j++;
      const len = j - i; if (len >= 9 * fs) { secs += len / fs; const W = Math.min(len, o.win * fs); for (let a = i; a + W <= j; a += 6 * fs) wins.push([a, W]); if ((len - W) % (6 * fs) > fs) wins.push([j - W, W]); }
      i = j;
    }
    if (secs < o.need) return none('short');
    const F = []; for (let f = 0.1; f <= 0.601; f += 0.005) F.push(f);
    const solve = (A, b) => { const m = b.length; for (let i = 0; i < m; i++) { let p = i; for (let r = i + 1; r < m; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r; [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]]; for (let r = i + 1; r < m; r++) { const q = A[r][i] / (A[i][i] || 1e-12); for (let c = i; c < m; c++) A[r][c] -= q * A[i][c]; b[r] -= q * b[i]; } } for (let i = m - 1; i >= 0; i--) { for (let c = i + 1; c < m; c++) b[i] -= A[i][c] * b[c]; b[i] /= A[i][i] || 1e-12; } return b; };
    const fitErr = (X, y) => { const m = X.length, A = X.map(p => X.map(q => { let s = 0; for (let i = 0; i < y.length; i++) s += p[i] * q[i]; return s; })), b = X.map(p => { let s = 0; for (let i = 0; i < y.length; i++) s += p[i] * y[i]; return s; }), k = solve(A, b.slice()); let e = 0; for (let i = 0; i < y.length; i++) { let v = y[i]; for (let j = 0; j < m; j++) v -= k[j] * X[j][i]; e += v * v; } return e; };
    const res = [];
    for (const [a, W] of wins) {
      const P = [0, 1, 2].map(p => Float64Array.from({ length: W }, (_, i) => (2 * i / (W - 1) - 1) ** p));             // slow drift
      const score = new Float64Array(F.length); let used = 0;
      for (const k of kinds) {
        const Y = [0, 1, 2].map(c => { const y = new Float64Array(W); let last = 0, acc = 0; for (let i = 0; i < W; i++) { const q = cnt[k][a + i]; if (q) last = sum[3 * k + c][a + i] / q; y[i] = k ? (acc += last / fs) : last; } return y; });
        const base = Y.map(y => fitErr(P, y)), tot = base.reduce((x, v) => x + v, 0); if (!(tot > 1e-9)) continue; used++;
        F.forEach((f, j) => { const X = P.concat([Float64Array.from({ length: W }, (_, i) => Math.sin(6.283185 * f * i / fs)), Float64Array.from({ length: W }, (_, i) => Math.cos(6.283185 * f * i / fs))]); let e = 0; for (const y of Y) e += fitErr(X, y); score[j] += 1 - e / tot; });
      }
      if (!used) continue; let b = -1; for (let j = 1; j < F.length - 1; j++) if (score[j] >= score[j - 1] && score[j] >= score[j + 1] && (b < 0 || score[j] > score[b])) b = j;
      if (b < 0) { res.push([null, 0, W]); continue; }
      const den = score[b - 1] - 2 * score[b] + score[b + 1], d = den ? 0.5 * (score[b - 1] - score[b + 1]) / den : 0; res.push([60 * (F[b] + 0.005 * d), score[b] / used, W]);
    }
    const ok = res.filter(r => r[0]); if (!ok.length) return Object.assign(none('unclear'), { secs });
    const rate = median(ok.map(r => r[0])), clear = median(res.map(r => r[1])), agree = res.filter(r => r[0] && Math.abs(r[0] - rate) <= Math.max(o.agree, 0.2 * rate)).length / res.length;
    // only short stretches: two or three breaths can look regular by chance, so ask for more
    const longest = Math.max(...wins.map(w => w[1])) / fs, good = longest >= 14 ? clear >= o.min && agree >= 0.6 : clear >= 0.7 && agree === 1; return { rate: good ? rate : null, guess: rate, clear, agree, secs, why: good ? '' : 'unclear' };
  }

  const DSP = { setPicModel, picScore, picJoin, rhythmSound, rhythmMotion, confSound, confRhythm, confMurmur, confAf, confAfMotion, breath, motVoteScore, motTiming, motSignal, makePulse, motJudge, motFit, motRing, motBeats, motAfScore, motVote, afMotion, mcg, afFromBeats, hrv, setAfModel, afBeats, afClean, afFeatures, afModel, shapeCorr, setMurModel, murBands, murBeats, murmurModel, setSegModel, setSegFast, segPeaks, welch, findPlacement, quietPart, roomSubtract, anc, bandRms, denoise, scan, ensemble, biquad, butter4, bandpass, filtfilt, makeStream, decimate, envelope, holdCompare, beatShape, motAverage, analyze, spectrogram, synth, encodeWav, percentile, median };
  if (typeof module !== 'undefined' && module.exports) module.exports = DSP; else root.DSP = DSP;
})(typeof self !== 'undefined' ? self : this);
