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

  // ---------- main analysis ----------
  function analyze(input, fs) {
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
    const a = Math.round(edge * fd), b = pcg.length - a;
    const rPcg = rms(pcg, a, b) + 1e-12, rLow = rms(low, a, b);
    const rHi = hi ? rms(hi, edge * fs, N - edge * fs) : 0;

    const rate = 100;
    const env = envelope(pcg, fd, 0.03, rate);
    const e0 = Math.round(edge * rate), e1 = env.length - e0;
    const seg = env.subarray(e0, e1), n = seg.length;
    const em = mean(seg), es = std(seg) || 1;
    const z = Float32Array.from(seg, v => (v - em) / es);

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
      const Ls = localMax(Math.round(0.18 * rate), Math.floor((T ? Math.min(0.49 * T, 0.5) : 0.5) * rate));
      if (Ls > 0 && r[Ls] > 0.05) sys = Ls / rate;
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
    if (!T || dia > 1.35 * sys) {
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

    // rhythm from consecutive S1s
    const s1 = peaks.filter(p => p.label === 'S1').map(p => p.t);
    let rr = [];
    for (let k = 1; k < s1.length; k++) { const dd = s1[k] - s1[k - 1]; if (dd >= 0.3 && dd <= 2.2) rr.push(dd); }
    const rrMed = median(rr);
    const gaps = rr.filter(v => v > 1.75 * rrMed).length;
    rr = rr.filter(v => v <= 1.75 * rrMed);
    const cv = rr.length >= 3 ? std(rr) / mean(rr) : null;
    let rmssd = null;
    if (rr.length >= 3) { let s = 0; for (let k = 1; k < rr.length; k++) s += (rr[k] - rr[k - 1]) ** 2; rmssd = Math.sqrt(s / (rr.length - 1)) * 1000; }
    const hrBeats = rr.length >= 3 ? 60 / median(rr) : null;
    const hr = hrBeats || hrAuto || null;
    let rhythm = 'unknown';
    if (cv !== null) rhythm = cv < 0.08 ? 'regular' : cv < 0.15 ? 'variable' : 'irregular';

    // exploratory: energy between the heart sounds relative to the sounds themselves
    const seg2 = (t0, t1) => rms(pcg, t0 * fd, t1 * fd);
    const sysR = [], diaR = [];
    const main = peaks.filter(p => p.label !== 'x');
    for (let k = 0; k + 1 < main.length; k++) {
      const p = main[k], q = main[k + 1];
      if (p.label === 'S1' && q.label === 'S2') {
        const w0 = p.t + 0.06, w1 = q.t - 0.05;
        if (w1 - w0 >= 0.05) sysR.push(seg2(w0, w1) / (seg2(p.t - 0.04, p.t + 0.04) + 1e-12));
      }
      if (p.label === 'S2' && q.label === 'S1') {
        const w0 = p.t + 0.06, w1 = p.t + 0.06 + 0.5 * (q.t - p.t - 0.12);
        if (w1 - w0 >= 0.05) diaR.push(seg2(w0, w1) / (seg2(p.t - 0.04, p.t + 0.04) + 1e-12));
      }
    }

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
    if (lowFrac < 0.3) reasons.push('Little low-frequency energy: the microphone may be filtering out heart sounds.');
    // an irregular rhythm lowers periodicity, so very distinct sounds can stand in for it
    let grade = 'Fair';
    if (prominence < 2 || rmsDb < -70 || (periodicity < 0.2 && prominence < 4)) grade = 'Poor';
    else if (prominence >= 3.5 && noiseRatio <= 1.5 && clipFrac <= 0.001 && (periodicity >= 0.45 || (prominence >= 6 && periodicity >= 0.1))) grade = 'Good';

    return {
      fs, fd, dur, pcg, env, envRate: rate, edge, peaks, T, sys, periodicity, autocorr: r,
      hr, hrAuto, hrBeats, rr, cv, rmssd, rhythm, gaps,
      murmur: { sys: sysR.length ? median(sysR) : null, dia: diaR.length ? median(diaR) : null, nSys: sysR.length, nDia: diaR.length },
      quality: { grade, periodicity, prominence, noiseRatio, lowFrac, clipFrac, rmsDb, reasons }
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
  function spectrogram(x, fs, size, hop, fmax) {
    const win = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / (size - 1)));
    const bins = Math.min(size / 2, Math.ceil(fmax * size / fs));
    const cols = Math.max(0, Math.floor((x.length - size) / hop) + 1);
    const db = new Float32Array(cols * bins), re = new Float32Array(size), im = new Float32Array(size);
    for (let c = 0; c < cols; c++) {
      for (let i = 0; i < size; i++) { re[i] = x[c * hop + i] * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < bins; k++) db[c * bins + k] = 10 * Math.log10(re[k] * re[k] + im[k] * im[k] + 1e-14);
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

  const DSP = { biquad, butter4, bandpass, filtfilt, makeStream, decimate, envelope, analyze, spectrogram, synth, encodeWav, percentile, median };
  if (typeof module !== 'undefined' && module.exports) module.exports = DSP; else root.DSP = DSP;
})(typeof self !== 'undefined' ? self : this);
