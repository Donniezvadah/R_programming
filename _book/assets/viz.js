/* Interactive figures for the course. No dependencies.
   Usage in a page:  <div class="viz" data-viz="sampler" data-mode="hmc"></div>            */
(function () {
  "use strict";
  const C = { ink: "#16243b", muted: "#5a6b80", line: "#d5dee8", mist: "#f1f5f9", s: ["#2456a6", "#c2385a", "#d98e04"], green: "#1b6e4f" };
  const FONT = '"Schibsted Grotesk", system-ui, sans-serif';
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- small numerical helpers ---------- */
  const rnd = Math.random;
  const randn = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const rpois = l => { let L = Math.exp(-l), k = 0, p = 1; do { k++; p *= rnd(); } while (p > L); return k - 1; };
  const lfact = [0]; for (let i = 1; i < 400; i++) lfact[i] = lfact[i - 1] + Math.log(i);
  const dpois = (x, l) => Math.exp(x * Math.log(l) - l - lfact[x]);
  const sum = a => a.reduce((p, q) => p + q, 0);
  const mix = (a, b, t) => { const h = s => [1, 3, 5].map(i => parseInt(s.substr(i, 2), 16)), p = h(a), q = h(b); return "rgb(" + p.map((v, i) => Math.round(v + (q[i] - v) * t)).join(",") + ")"; };
  const lgam = z => { const g = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, .1208650973866179e-2, -.5395239384953e-5]; let x = z, y = z, t = x + 5.5; t -= (x + .5) * Math.log(t); let s = 1.000000000190015; for (const c of g) s += c / ++y; return -t + Math.log(2.5066282746310005 * s / x); };
  const QUAKES = [13,14,8,10,16,26,32,27,18,32,36,24,22,23,22,18,25,21,21,14,8,11,14,23,18,17,19,20,22,19,13,26,13,14,22,24,21,22,26,21,23,24,27,41,31,27,35,26,28,36,39,21,17,22,17,19,15,34,10,15,22,18,15,20,15,22,19,16,30,27,29,23,20,16,21,21,25,16,18,15,18,14,10,15,8,15,6,11,8,7,18,16,13,12,13,20,15,16,12,18,15,16,13,15,16,11,11];

  /* ---------- figure shell ---------- */
  function shell(el, o) {
    const add = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt) e.textContent = txt; el.appendChild(e); return e; };
    if (o.title) add("p", "viz-title", o.title);
    if (o.note) add("p", "viz-note", o.note);
    const cv = add("canvas"); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", o.label || o.title || "Interactive figure");
    const ctx = cv.getContext("2d");
    const read = o.read === false ? null : add("div", "viz-read");
    const bar = add("div", "viz-bar");
    const f = { el, cv, ctx, W: 0, H: 0, running: false, val: {} };
    f.say = h => { if (read) read.innerHTML = h; };
    f.size = () => {
      const w = el.clientWidth - 2, r = window.devicePixelRatio || 1;
      f.W = w; f.H = o.height(w); cv.width = w * r; cv.height = f.H * r; cv.style.height = f.H + "px";
      ctx.setTransform(r, 0, 0, r, 0, 0); if (f.draw) f.draw();
    };
    f.text = (s, x, y, p = {}) => { ctx.font = (p.w || 500) + " " + (p.size || 13) + "px " + FONT; ctx.fillStyle = p.c || C.muted; ctx.textAlign = p.a || "left"; ctx.textBaseline = p.b || "alphabetic"; ctx.fillText(s, x, y); };
    f.line = (pts, c, w = 2, dash) => { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
    f.dot = (x, y, r, c, stroke) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); if (c) { ctx.fillStyle = c; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.8; ctx.stroke(); } };
    f.clear = () => ctx.clearRect(0, 0, f.W, f.H);
    f.button = (t, fn, quiet) => { const b = document.createElement("button"); b.type = "button"; b.textContent = t; if (quiet) b.className = "quiet"; b.onclick = () => fn(b); bar.appendChild(b); return b; };
    f.slider = (t, k, min, max, step, v, fn, fmt) => {
      const l = document.createElement("label"), i = document.createElement("input"), out = document.createElement("output");
      const show = () => { out.textContent = fmt ? fmt(+i.value) : i.value; };
      i.type = "range"; i.min = min; i.max = max; i.step = step; i.value = v; f.val[k] = v; show();
      i.oninput = () => { f.val[k] = +i.value; show(); fn && fn(); };
      l.append(t, i, out); bar.appendChild(l); return i;
    };
    f.select = (t, k, opts, fn) => {
      const l = document.createElement("label"), s = document.createElement("select");
      opts.forEach(([v, n]) => { const op = document.createElement("option"); op.value = v; op.textContent = n; s.appendChild(op); });
      f.val[k] = opts[0][0]; s.onchange = () => { f.val[k] = s.value; fn(); }; l.append(t, s); bar.appendChild(l);
    };
    let last = 0, visible = true, btn = null;
    const loop = ts => { if (!f.running) return; if (visible && ts - last >= (f.interval || 16)) { last = ts; f.step(); f.draw(); } requestAnimationFrame(loop); };
    f.play = on => { if (on === f.running) return; f.running = on; if (btn) btn.textContent = on ? "Pause" : "Play"; if (on) requestAnimationFrame(loop); };
    f.playButton = () => { btn = f.button("Play", () => { if (!f.running && f.onplay) f.onplay(); f.play(!f.running); }); return btn; };
    new IntersectionObserver(e => { visible = e[0].isIntersecting; }).observe(el);
    let rw = 0; new ResizeObserver(() => { if (el.clientWidth !== rw) { rw = el.clientWidth; f.size(); } }).observe(el);
    if (document.fonts) document.fonts.ready.then(() => f.W && f.draw && f.draw());
    return f;
  }
  const V = {};

  /* ---------- 1. a hidden Markov model running live ---------- */
  V["hmm-live"] = el => {
    const full = el.dataset.controls === "full";
    const f = shell(el, { title: full ? "A two-state Poisson HMM, running" : "",
      note: full ? "The upper track is the hidden chain, which an analyst never sees. The bars are the counts, which is all the analyst sees. Bar colour is the forward algorithm's running guess: blue for state 1, red for state 2." : "",
      label: "Live simulation of a two-state hidden Markov model with filtered state probabilities", height: w => w < 600 ? 330 : 400 });
    let z, x, phi, pred, hit, tot, frac;
    const par = () => ({ l: [f.val.l1 || 4, f.val.l2 || 13], g: 1 - (f.val.stay || 0.93) });
    const push = () => {
      const p = par(); const zt = z.length ? (rnd() < p.g ? 1 - z[z.length - 1] : z[z.length - 1]) : 0; const xt = rpois(p.l[zt]);
      const w = [0, 1].map(j => pred[j] * dpois(xt, p.l[j])), s = sum(w) || 1e-300; const q = [w[0] / s, w[1] / s];
      pred = [q[0] * (1 - p.g) + q[1] * p.g, q[0] * p.g + q[1] * (1 - p.g)];
      z.push(zt); x.push(xt); phi.push(q[1]); tot++; if ((q[1] > .5) === (zt === 1)) hit++;
      if (z.length > 90) { z.shift(); x.shift(); phi.shift(); }
    };
    const reset = () => { z = []; x = []; phi = []; pred = [.5, .5]; hit = tot = 0; frac = 0; for (let i = 0; i < 80; i++) push(); f.draw && f.draw(); };
    f.step = () => { frac += .06; if (frac >= 1) { frac = 0; push(); } };
    f.draw = () => {
      if (!f.W) return; f.clear(); const n = f.W < 600 ? 34 : 68, pad = 18, left = f.W < 600 ? 14 : 124, bw = (f.W - left - pad) / n, base = f.H - 26, top = 118, m = Math.max(14, ...x);
      const yz = [84, 36], k0 = Math.max(0, z.length - n - 1);
      if (f.W >= 600) { f.text("Hidden state 2", 18, yz[1] + 4, { c: C.s[1], w: 600 }); f.text("Hidden state 1", 18, yz[0] + 4, { c: C.s[0], w: 600 }); f.text("Counts", 18, top + 20, { c: C.ink, w: 600 }); f.text("we observe", 18, top + 37, {}); }
      f.ctx.save(); f.ctx.beginPath(); f.ctx.rect(left, 0, f.W - left - pad, f.H); f.ctx.clip();
      f.line([[left, yz[0]], [f.W, yz[0]]], C.line, 1); f.line([[left, yz[1]], [f.W, yz[1]]], C.line, 1);
      for (let i = k0; i < z.length; i++) {
        const X = left + (i - k0 - (z.length - k0 > n ? frac : 0)) * bw + bw / 2;
        if (i > k0) f.line([[X - bw, yz[z[i - 1]]], [X, yz[z[i]]]], C.ink, 1.5);
        const h = x[i] / m * (base - top); f.ctx.fillStyle = mix(C.s[0], C.s[1], phi[i]); f.ctx.fillRect(X - bw * .4, base - h, bw * .8, Math.max(h, 1.5));
      }
      for (let i = k0; i < z.length; i++) { const X = left + (i - k0 - (z.length - k0 > n ? frac : 0)) * bw + bw / 2; f.dot(X, yz[z[i]], Math.min(5.5, bw * .42), C.s[z[i]]); }
      f.ctx.restore(); f.line([[left, base], [f.W - pad, base]], C.ink, 1.2);
      f.say("The colour of each bar matches the hidden state above it <strong>" + Math.round(100 * hit / tot) + "%</strong> of the time (" + tot + " observations). Purple bars are where the model is genuinely unsure.");
    };
    f.playButton(); f.button("Restart", reset, true);
    if (full) { f.slider("Mean in state 1", "l1", 1, 12, 1, 4, reset); f.slider("Mean in state 2", "l2", 2, 20, 1, 13, reset); f.slider("Chance of staying", "stay", .5, .99, .01, .93, reset, v => v.toFixed(2)); }
    reset(); f.size(); if (!full && !calm) f.play(true);
  };

  /* ---------- 2. trellis: forward, Viterbi, FFBS ---------- */
  V.trellis = el => {
    const mode = el.dataset.mode || "forward";
    const T = { forward: ["The forward algorithm, one column at a time", "Circle fill shows the filtered probability of each state. Arrow width shows how much probability flows along each transition."],
      viterbi: ["The Viterbi algorithm", "Each node keeps only its best incoming arrow. When the last column is reached, the winning path is read off backwards."],
      ffbs: ["Forward filtering, backward sampling", "The forward pass is deterministic. The backward pass is random: press Play again and a different path is drawn, each in proportion to its posterior probability."] }[mode];
    const f = shell(el, { title: T[0], note: T[1], height: w => w < 600 ? 270 : 300 });
    const x = [14, 11, 17, 25, 31, 24, 18, 13], l = [15.4, 26.0], G = [[.93, .07], [.12, .88]], n = x.length;
    let t, phi, score, back, path, dir, flow;
    const reset = () => { t = -1; dir = 1; phi = []; score = []; back = []; flow = []; path = Array(n).fill(null); f.say("Press Play, or Step to go one column at a time. Observed counts: " + x.join(", ") + "."); f.draw && f.draw(); };
    f.interval = 900;
    f.step = () => {
      if (dir === 1) {
        if (t === n - 1) { if (mode === "forward") { f.play(false); return; } dir = -1; t = n; f.step(); return; }
        t++; const e = l.map(v => dpois(x[t], v)), pr = t ? [0, 1].map(j => phi[t - 1][0] * G[0][j] + phi[t - 1][1] * G[1][j]) : [.5, .5];
        flow[t] = t ? [0, 1].map(i => [0, 1].map(j => phi[t - 1][i] * G[i][j] * e[j])) : null; const w = pr.map((p, j) => p * e[j]), s = sum(w); phi[t] = w.map(v => v / s); if (flow[t]) flow[t] = flow[t].map(r => r.map(v => v / s));
        if (t) { back[t] = []; score[t] = [0, 1].map(j => { const c = [0, 1].map(i => score[t - 1][i] + Math.log(G[i][j])); back[t][j] = c[1] > c[0] ? 1 : 0; return Math.max(...c) + Math.log(e[j]); }); } else score[0] = e.map(v => Math.log(.5 * v));
        f.say(mode === "viterbi" ? "Column " + (t + 1) + ", count " + x[t] + ". Best log score ending in state 1: <strong>" + score[t][0].toFixed(2) + "</strong>; in state 2: <strong>" + score[t][1].toFixed(2) + "</strong>."
          : "Column " + (t + 1) + ", count " + x[t] + ". Predict: Pr(state 2) = " + pr[1].toFixed(3) + ". After seeing the count: <strong>" + phi[t][1].toFixed(3) + "</strong>. Scaling constant " + s.toFixed(4) + ".");
      } else {
        t--; if (t < 0) { f.play(false); f.say((mode === "viterbi" ? "Most probable path: " : "Sampled path: ") + "<strong>" + path.map(v => v + 1).join(" ") + "</strong>" + (mode === "ffbs" ? ". Press Play to draw another." : ".")); return; }
        if (mode === "viterbi") path[t] = t === n - 1 ? (score[t][1] > score[t][0] ? 1 : 0) : back[t + 1][path[t + 1]];
        else { const w = [0, 1].map(j => phi[t][j] * (t === n - 1 ? 1 : G[j][path[t + 1]])), p = w[1] / sum(w); path[t] = rnd() < p ? 1 : 0; f.say("Backward, column " + (t + 1) + ". Pr(state 2 | next state, data so far) = <strong>" + p.toFixed(3) + "</strong>. Drew state " + (path[t] + 1) + "."); }
      }
    };
    f.draw = () => {
      if (!f.W) return; f.clear(); const L = f.W < 600 ? 34 : 96, dx = (f.W - L - 40) / (n - 1), Y = [178, 78], r = Math.min(24, dx * .27), X = i => L + i * dx, up = dir === 1 ? t : n - 1;
      if (f.W >= 600) { f.text("State 2", 16, Y[1] + 5, { c: C.s[1], w: 700, size: 14 }); f.text("State 1", 16, Y[0] + 5, { c: C.s[0], w: 700, size: 14 }); f.text("Count", 16, 256, { w: 600 }); }
      for (let i = 1; i < n; i++) for (const a of [0, 1]) for (const b of [0, 1]) {
        let c = C.line, w = 1.2; if (i <= up && flow[i]) { if (mode === "viterbi") { if (back[i][b] === a) { c = C.ink; w = 2; } } else { c = mix(C.line, C.ink, Math.min(1, flow[i][a][b] * 1.2)); w = 1 + 7 * flow[i][a][b]; } }
        if (path[i] === b && path[i - 1] === a) { c = C.s[2]; w = 6; }
        const ang = Math.atan2(Y[b] - Y[a], dx), c0 = Math.cos(ang) * r, s0 = Math.sin(ang) * r; f.line([[X(i - 1) + c0, Y[a] + s0], [X(i) - c0, Y[b] - s0]], c, w);
      }
      for (let i = 0; i < n; i++) { for (const j of [0, 1]) { const on = i <= up && phi[i]; f.dot(X(i), Y[j], r, "#fff", null); if (on) { f.ctx.globalAlpha = .12 + .88 * phi[i][j]; f.dot(X(i), Y[j], r, C.s[j]); f.ctx.globalAlpha = 1; } f.dot(X(i), Y[j], r, null, path[i] === j ? C.s[2] : on ? C.s[j] : C.line); if (path[i] === j) f.dot(X(i), Y[j], r + 4, null, C.s[2]); if (on && r > 14) f.text(phi[i][j].toFixed(2), X(i), Y[j] + 1, { a: "center", b: "middle", size: 12, w: 700, c: phi[i][j] > .45 ? "#fff" : C.ink }); }
        f.text(x[i], X(i), 256, { a: "center", w: 700, size: 16, c: i === t ? C.s[2] : C.ink }); }
    };
    f.onplay = () => { if (t < 0 && dir === -1) { t = n; path = Array(n).fill(null); } else if (mode === "forward" && t === n - 1) reset(); };
    f.playButton(); f.button("Step", () => { f.play(false); f.onplay(); f.step(); f.draw(); }, true); f.button("Reset", () => { f.play(false); reset(); }, true); reset(); f.size();
  };

  /* ---------- 3. EM on the earthquake data ---------- */
  V.em = el => {
    const f = shell(el, { title: "EM climbing the likelihood", note: "Left: how the two Poisson components split the earthquake counts. Right: the log-likelihood after each iteration. It never goes down.", height: w => w < 640 ? 500 : 300 });
    const x = QUAKES, n = x.length, h = Array(46).fill(0); x.forEach(v => h[v]++); let l, G, tr, share;
    const reset = () => { l = [f.val.a, f.val.b]; G = [[.5, .5], [.5, .5]]; tr = []; e(); f.draw(); };
    function e(up) {
      const ph = [], pr = [], u = Array(n); let p = [.5, .5], ll = 0;
      for (let t = 0; t < n; t++) { pr[t] = p; const w = p.map((v, j) => v * dpois(x[t], l[j])), s = sum(w); ll += Math.log(s); ph[t] = w.map(v => v / s); p = [0, 1].map(j => ph[t][0] * G[0][j] + ph[t][1] * G[1][j]); }
      u[n - 1] = ph[n - 1]; const Vv = [[0, 0], [0, 0]];
      for (let t = n - 2; t >= 0; t--) { u[t] = [0, 0]; for (const i of [0, 1]) for (const j of [0, 1]) { const q = ph[t][i] * G[i][j] * u[t + 1][j] / pr[t + 1][j]; Vv[i][j] += q; u[t][i] += q; } }
      const o = [0, 1].map(j => sum(u.map(v => v[j]))); share = o.map(v => v / n);
      if (up) { l = [0, 1].map(j => sum(u.map((v, t) => v[j] * x[t])) / o[j]); G = Vv.map(r => r.map(v => v / sum(r))); return e(false); }
      tr.push(ll); f.say("Iteration " + (tr.length - 1) + ". Means <strong>" + l[0].toFixed(2) + "</strong> and <strong>" + l[1].toFixed(2) + "</strong>; switching probabilities " + G[0][1].toFixed(3) + " and " + G[1][0].toFixed(3) + "; log-likelihood <strong>" + ll.toFixed(3) + "</strong>.");
    }
    f.interval = 260; f.step = () => { e(true); const k = tr.length; if (k > 60 || (k > 3 && tr[k - 1] - tr[k - 2] < 1e-5)) f.play(false); };
    f.draw = () => {
      if (!f.W || !tr) return; f.clear(); const nar = f.W < 640, w1 = nar ? f.W - 50 : f.W * .56, x0 = 34, y0 = 255, sx = v => x0 + v / 45 * (w1 - 20), sy = v => y0 - v * 2350;
      h.forEach((c, i) => { f.ctx.fillStyle = C.line; f.ctx.fillRect(sx(i) - (w1 / 45) * .4, sy(c / n), w1 / 45 * .8, c / n * 2350); });
      const cur = [[], []], tot = []; for (let i = 1; i < 45; i++) { const d = [0, 1].map(j => share[j] * dpois(i, l[j])); d.forEach((v, j) => cur[j].push([sx(i), sy(v)])); tot.push([sx(i), sy(sum(d))]); }
      f.line(tot, C.ink, 1.5, [5, 4]); f.line(cur[0], C.s[0], 3); f.line(cur[1], C.s[1], 3); f.line([[x0, y0], [x0 + w1, y0]], C.ink, 1.2);
      [0, 10, 20, 30, 40].forEach(v => f.text(v, sx(v), y0 + 18, { a: "center" })); f.text("Earthquakes per year", x0, y0 + 38);
      const X0 = nar ? 60 : w1 + 104, Y0 = nar ? 300 : 0, wx = f.W - X0 - 24, lo = Math.min(tr[0], -350), hi = -341, px = i => X0 + i / Math.max(20, tr.length) * wx, py = v => Y0 + 20 + (hi - v) / (hi - lo) * (nar ? 140 : 225);
      [lo, -342.57].forEach(v => { f.line([[X0, py(v)], [X0 + wx, py(v)]], C.line, 1); f.text(v.toFixed(0), X0 - 8, py(v) + 4, { a: "right" }); });
      f.line(tr.map((v, i) => [px(i), py(v)]), C.ink, 2); tr.forEach((v, i) => f.dot(px(i), py(v), 3.2, C.s[2])); f.text("Log-likelihood by iteration", X0, Y0 + (nar ? 185 : 255) + 38 - (nar ? 0 : 0));
    };
    f.playButton(); f.button("One iteration", () => { f.play(false); f.step(); f.draw(); }, true); f.button("Reset", () => { f.play(false); reset(); }, true);
    f.slider("Start mean 1", "a", 5, 40, 1, 18, () => { f.play(false); reset(); }); f.slider("Start mean 2", "b", 5, 40, 1, 21, () => { f.play(false); reset(); });
    l = [18, 21]; f.size(); reset();
  };

  /* ---------- 4. samplers: random walk, Gibbs, HMC, or all three ---------- */
  V.sampler = el => {
    const mode = el.dataset.mode || "mh", modes = mode === "all" ? ["mh", "gibbs", "hmc"] : [mode], NM = { mh: "Random-walk Metropolis", gibbs: "Gibbs", hmc: "Hamiltonian Monte Carlo" };
    const N1 = { mh: "Amber lines are proposals. Accepted moves join the dark path; rejected ones flash red and the chain repeats its current value.", gibbs: "Each update moves along one axis only. As the correlation rises the ridge narrows and the steps shrink.", hmc: "The amber curve is a leapfrog trajectory: a ball rolling over the negative log density after a random push.", all: "Same target, same number of iterations. Watch the lower traces: a good sampler looks like noise, a poor one wanders." };
    const f = shell(el, { title: mode === "all" ? "Three samplers, one target" : NM[mode] + " in motion", note: N1[mode], height: w => mode === "all" ? (w < 640 ? 900 : Math.min((w - 72) / 3, 262) + 138) : (w < 640 ? 520 : 390) });
    let ch, dens = {}; const tgt = () => f.val.target || el.dataset.target || "normal", rho = () => f.val.rho ?? .85;
    const U = q => { if (tgt() === "banana") { const y = q[1] - .6 * (q[0] * q[0] - 1.6); return q[0] * q[0] / 2.6 + y * y / .5; } if (tgt() === "modes") { const a = (q[0] + 1.35) ** 2 + (q[1] - 1.35) ** 2, b = (q[0] - 1.35) ** 2 + (q[1] + 1.35) ** 2; return -Math.log(Math.exp(-a / .5) + Math.exp(-b / .5) + 1e-300); } const r = rho(); return (q[0] * q[0] - 2 * r * q[0] * q[1] + q[1] * q[1]) / (2 * (1 - r * r)); };
    const dU = q => { const h = 1e-4; return [(U([q[0] + h, q[1]]) - U([q[0] - h, q[1]])) / 2 / h, (U([q[0], q[1] + h]) - U([q[0], q[1] - h])) / 2 / h]; };
    const reset = () => { ch = modes.map(() => ({ q: tgt() === "modes" ? [-1.35, 1.35] : [-1.8, -1.6], hist: [], tr: null, acc: 0, n: 0, rej: null })); dens = {}; f.draw(); };
    const kern = {
      mh: c => { const s = f.val.s ?? .5, p = [c.q[0] + s * randn(), c.q[1] + s * randn()], ok = rnd() < Math.exp(U(c.q) - U(p)); c.tr = [c.q, p]; c.rej = ok ? null : p; if (ok) { c.q = p; c.acc++; } },
      gibbs: c => { const r = rho(), s = Math.sqrt(1 - r * r), a = [r * c.q[1] + s * randn(), c.q[1]], b = [a[0], r * a[0] + s * randn()]; c.tr = [c.q, a, b]; c.q = b; c.acc++; },
      hmc: c => { const e = f.val.e ?? .22, L = Math.max(1, Math.round((f.val.L ?? 12) * (.7 + .6 * rnd()))); let q = c.q.slice(), p = [randn(), randn()], H0 = U(q) + (p[0] ** 2 + p[1] ** 2) / 2, tr = [q.slice()], g = dU(q); for (let i = 0; i < L; i++) { p = p.map((v, k) => v - e / 2 * g[k]); q = q.map((v, k) => v + e * p[k]); g = dU(q); p = p.map((v, k) => v - e / 2 * g[k]); tr.push(q.slice()); } const H1 = U(q) + (p[0] ** 2 + p[1] ** 2) / 2, ok = rnd() < Math.exp(H0 - H1); c.tr = tr; c.rej = ok ? null : q; if (ok) { c.q = q; c.acc++; } }
    };
    f.interval = 170; f.step = () => { const sp = f.running ? f.val.speed || 5 : 1; f.interval = Math.max(16, 900 * Math.pow(.56, sp - 1)); const reps = sp > 8 ? (sp - 8) * 4 : 1; for (let r = 0; r < reps; r++) ch.forEach((c, i) => { kern[modes[i]](c); c.n++; c.hist.push(c.q); if (c.hist.length > 4000) c.hist.shift(); }); };
    const ess = h => { const n = h.length; if (n < 30) return null; const v = h.map(q => q[0]), m = sum(v) / n, g = k => { let s = 0; for (let i = 0; i + k < n; i++) s += (v[i] - m) * (v[i + k] - m); return s / n; }; const g0 = g(0); let t = 1; for (let k = 1; k < n / 2; k += 2) { const a = (g(k) + g(k + 1)) / g0; if (a <= 0) break; t += 2 * a; } return Math.min(n * 1.5, n / t); };
    function panel(c, m, x0, y0, S, tx, ty, tw, th) {
      const lim = 3.2, X = v => x0 + (v + lim) / (2 * lim) * S, Y = v => y0 + S - (v + lim) / (2 * lim) * S, g = f.ctx;
      const key = Math.round(S); if (!dens[key]) { const o = document.createElement("canvas"); o.width = o.height = 90; const k = o.getContext("2d"), im = k.createImageData(90, 90); let mn = 1e9; const u = []; for (let j = 0; j < 90; j++) for (let i = 0; i < 90; i++) { const v = U([-lim + (i + .5) / 90 * 2 * lim, lim - (j + .5) / 90 * 2 * lim]); u.push(v); mn = Math.min(mn, v); } u.forEach((v, i) => { const a = Math.exp(mn - v), b = Math.round(a * 7) / 7; im.data.set([36, 86, 166, Math.round(b * 105)], i * 4); }); k.putImageData(im, 0, 0); dens[key] = o; }
      g.save(); g.beginPath(); g.rect(x0, y0, S, S); g.clip(); g.imageSmoothingEnabled = true; g.drawImage(dens[key], x0, y0, S, S);
      const H = c.hist; g.fillStyle = C.ink; g.globalAlpha = .35; H.slice(0, -1).forEach(q => { g.beginPath(); g.arc(X(q[0]), Y(q[1]), 2, 0, 7); g.fill(); }); g.globalAlpha = .55; if (m !== "gibbs") f.line(H.slice(-12).map(q => [X(q[0]), Y(q[1])]), C.ink, 1.2); g.globalAlpha = 1;
      if (c.tr) f.line(c.tr.map(q => [X(q[0]), Y(q[1])]), C.s[2], 2.6); if (c.rej) { const a = X(c.rej[0]), b = Y(c.rej[1]); f.line([[a - 6, b - 6], [a + 6, b + 6]], C.s[1], 3); f.line([[a - 6, b + 6], [a + 6, b - 6]], C.s[1], 3); }
      f.dot(X(c.q[0]), Y(c.q[1]), 6, C.ink, "#fff"); g.restore(); g.strokeStyle = C.line; g.lineWidth = 1; g.strokeRect(x0, y0, S, S);
      const last = H.slice(-200); f.line([[tx, ty + th / 2], [tx + tw, ty + th / 2]], C.line, 1); g.save(); g.beginPath(); g.rect(tx, ty, tw, th); g.clip(); f.line(last.map((q, i) => [tx + i / 199 * tw, ty + th / 2 - q[0] / (2 * lim) * th]), C.s[0], 1.5); g.restore();
    }
    f.draw = () => {
      if (!f.W || !ch) return; f.clear(); const nar = f.W < 640;
      if (mode === "all") { const w = nar ? f.W - 32 : (f.W - 32 - 40) / 3, S = nar ? 190 : Math.min(w, 262); ch.forEach((c, i) => { const x0 = nar ? 16 : 16 + i * (w + 20), y0 = nar ? 26 + i * 300 : 30; f.text(NM[modes[i]], x0, y0 - 9, { c: C.ink, w: 700, size: 14 }); panel(c, modes[i], x0, y0, S, x0, y0 + S + 12, S, nar ? 50 : 62); const e = ess(c.hist); f.text(c.n + " draws, worth " + (e ? Math.round(e) : "–") + " independent", x0, y0 + S + (nar ? 78 : 92), { size: 12.5 }); }); f.say(""); }
      else { const S = nar ? Math.min(f.W - 32, 340) : 366, tx = nar ? 16 : S + 44, tw = f.W - tx - 18; panel(ch[0], mode, 16, 10, S, tx, nar ? S + 34 : 34, tw, nar ? 100 : 150); const c = ch[0], e = ess(c.hist); if (!nar) { f.text("Trace of the first coordinate, last 200 draws", tx, 22, { c: C.ink, w: 600 }); const b = 32, h = Array(b).fill(0); c.hist.forEach(q => { const k = Math.floor((q[0] + 3.2) / 6.4 * b); if (k >= 0 && k < b) h[k]++; }); const mx = Math.max(1, ...h); f.text("Histogram so far", tx, 216, { c: C.ink, w: 600 }); h.forEach((v, i) => { f.ctx.fillStyle = C.s[0]; f.ctx.globalAlpha = .75; f.ctx.fillRect(tx + i / b * tw, 372 - v / mx * 140, tw / b - 1.5, v / mx * 140); f.ctx.globalAlpha = 1; }); f.line([[tx, 372], [tx + tw, 372]], C.ink, 1.2); }
        f.say("Draws: <strong>" + c.n + "</strong>. " + (mode === "gibbs" ? "Every draw is accepted. " : "Acceptance rate: <strong>" + (c.n ? Math.round(100 * c.acc / c.n) : 0) + "%</strong>. ") + "Effective sample size of the first coordinate: <strong>" + (e ? Math.round(e) : "needs 30 draws") + "</strong>."); }
    };
    /* the figure opens with sixty draws, and redraws them whenever a control moves while paused */
    const start = () => { reset(); for (let i = 0; i < 60; i++) f.step(); f.draw(); }, retune = () => { if (!f.running) start(); };
    f.playButton(); f.button("One draw", () => { f.play(false); f.step(); f.draw(); }, true); f.button("Reset", () => { f.play(false); reset(); }, true);
    if (mode !== "gibbs" && mode !== "all" && !el.dataset.target) f.select("Target", "target", [["normal", "Correlated normal"], ["banana", "Banana"], ["modes", "Two modes"]], () => { f.play(false); start(); });
    if (el.dataset.target !== "modes") f.slider("Correlation", "rho", 0, .98, .02, mode === "all" ? .94 : .8, () => { if (f.running) reset(); else start(); }, v => v.toFixed(2));
    if (modes.includes("mh")) f.slider("Proposal size", "s", .05, 3, .05, .6, retune, v => v.toFixed(2));
    if (modes.includes("hmc")) { f.slider("Step size", "e", .05, .9, .01, .2, retune, v => v.toFixed(2)); f.slider("Steps", "L", 1, 40, 1, 12, retune); }
    f.slider("Speed", "speed", 1, 10, 1, 5); f.size(); start();
  };

  /* ---------- 5. leapfrog in phase space ---------- */
  V.leapfrog = el => {
    const f = shell(el, { title: "Why the leapfrog integrator works", note: "A standard normal target in phase space. The exact path is the grey circle. Leapfrog traces a slightly squashed ellipse that never drifts, while Euler's method spirals outward. Push the step size past 2 and leapfrog explodes too: that is a divergence.", height: w => w < 640 ? 560 : 340 });
    let a, b, A, B, E; const reset = () => { a = [1.5, 0]; b = [1.5, 0]; A = [a]; B = [b]; E = []; f.draw(); };
    f.interval = 90; f.step = () => { const e = f.val.e; let p = a[1] - e / 2 * a[0], q = a[0] + e * p; p -= e / 2 * q; a = [q, p]; A.push(a); b = [b[0] + e * b[1], b[1] - e * b[0]]; B.push(b); E.push((a[0] ** 2 + a[1] ** 2) / 2); if (A.length > 400 || Math.abs(a[0]) > 1e4) f.play(false); };
    f.draw = () => { if (!f.W || !A) return; f.clear(); const S = Math.min(f.W - 30, 310), cx = 16 + S / 2, cy = 14 + S / 2, k = S / 6.4; f.ctx.save(); f.ctx.beginPath(); f.ctx.rect(16, 14, S, S); f.ctx.clip(); f.line([[16, cy], [16 + S, cy]], C.line, 1); f.line([[cx, 14], [cx, 14 + S]], C.line, 1); f.dot(cx, cy, 1.5 * k, null, "#a9b8c8"); const m = q => [cx + q[0] * k, cy - q[1] * k]; f.line(B.map(m), C.s[1], 1.6, [4, 4]); f.line(A.map(m), C.s[0], 1.6); A.forEach(q => { const z = m(q); f.dot(z[0], z[1], 3, C.s[0]); }); f.ctx.restore(); f.ctx.strokeStyle = C.line; f.ctx.strokeRect(16, 14, S, S); f.text("position", 16 + S - 6, cy - 6, { a: "right" }); f.text("momentum", cx + 6, 28);
      const nar = f.W < 640, x0 = nar ? 50 : S + 90, y0 = nar ? S + 50 : 44, w = f.W - x0 - 20, h = nar ? 140 : 230; f.text("Energy error of leapfrog", x0, y0 - 14, { c: C.ink, w: 600 }); f.line([[x0, y0 + h / 2], [x0 + w, y0 + h / 2]], C.line, 1); f.ctx.save(); f.ctx.beginPath(); f.ctx.rect(x0, y0, w, h); f.ctx.clip(); f.line(E.map((v, i) => [x0 + i / Math.max(60, E.length) * w, y0 + h / 2 - (v - 1.125) / 1.125 * h / 2]), C.s[0], 2); f.ctx.restore(); f.text("+100%", x0 - 8, y0 + 8, { a: "right", size: 12 }); f.text("0", x0 - 8, y0 + h / 2 + 4, { a: "right", size: 12 }); f.text("−100%", x0 - 8, y0 + h, { a: "right", size: 12 });
      f.text("Leapfrog", x0, y0 + h + 24, { c: C.s[0], w: 700 }); f.text("Euler", x0 + 80, y0 + h + 24, { c: C.s[1], w: 700 }); f.say("Steps taken: <strong>" + (A.length - 1) + "</strong>. " + (f.val.e > 2 ? "The step size is beyond the stability limit, so the energy grows without bound." : "The energy error oscillates but stays bounded.")); };
    f.playButton(); f.button("Reset", () => { f.play(false); reset(); }, true); const start = () => { reset(); for (let i = 0; i < 40; i++) f.step(); f.draw(); }; f.slider("Step size", "e", .05, 2.1, .05, .35, () => { if (f.running) reset(); else start(); }, v => v.toFixed(2)); f.size(); start();
  };

  /* ---------- 6. particle filter ---------- */
  V.particles = el => {
    const f = shell(el, { title: "A particle filter following a hidden signal", note: "Each dot is a guess about the hidden value. Dots move, are weighted by how well they explain the new observation (dot size), then the fit ones multiply and the rest die out.", height: () => 330 });
    let x, y, P, W, t, est, phase; const T = 40; const reset = () => { x = [0]; for (let i = 1; i < T; i++) x.push(.95 * x[i - 1] + .6 * randn()); y = x.map(v => v + .8 * randn()); t = -1; phase = 0; est = []; P = []; W = []; f.draw(); f.say("The grey line is the hidden truth, amber squares are the noisy observations."); };
    f.interval = 300; f.step = () => { const n = f.val.n; if (phase === 0) { if (t >= T - 1) { f.play(false); return; } t++; P[t] = t ? P[t - 1].map(v => .95 * v + .6 * randn()) : Array.from({ length: n }, () => 1.5 * randn()); W[t] = P[t].map(() => 1 / P[t].length); phase = 1; f.say("Time " + (t + 1) + ". <strong>Propagate</strong>: move every particle with the state equation."); }
      else if (phase === 1) { const w = P[t].map(v => Math.exp(-((y[t] - v) ** 2) / (2 * .64))), s = sum(w) || 1; W[t] = w.map(v => v / s); est[t] = sum(P[t].map((v, i) => v * W[t][i])); phase = 2; f.say("Time " + (t + 1) + ". <strong>Weight</strong>: effective sample size " + (1 / sum(W[t].map(v => v * v))).toFixed(0) + " of " + P[t].length + "."); }
      else { const n2 = P[t].length, o = []; let u = rnd() / n2, c = W[t][0], j = 0; for (let i = 0; i < n2; i++) { while (u > c && j < n2 - 1) c += W[t][++j]; o.push(P[t][j]); u += 1 / n2; } P[t] = o; W[t] = o.map(() => 1 / n2); phase = 0; f.say("Time " + (t + 1) + ". <strong>Resample</strong>: copy the heavy particles, drop the light ones."); } };
    f.draw = () => { if (!f.W || !x) return; f.clear(); const X = i => 24 + i / (T - 1) * (f.W - 48), m = 4.6, Y = v => 165 - v / m * 150; f.line(x.map((v, i) => [X(i), Y(v)]), "#a9b8c8", 3); P.forEach((p, i) => p.forEach((v, k) => { f.ctx.globalAlpha = i === t ? .65 : .16; f.dot(X(i), Y(v), i === t ? Math.max(1.2, Math.min(9, 2.8 * Math.sqrt(W[i][k] * p.length))) : 2, C.s[0]); f.ctx.globalAlpha = 1; })); y.forEach((v, i) => { if (i <= t) { f.ctx.fillStyle = C.s[2]; f.ctx.fillRect(X(i) - 4, Y(v) - 4, 8, 8); } }); f.line(est.map((v, i) => [X(i), Y(v)]), C.s[1], 2.4); f.text("Hidden truth", 24, 322, { c: "#7d8ea1", w: 700 }); f.text("Observations", 124, 322, { c: "#9a6200", w: 700 }); f.text("Filter estimate", 226, 322, { c: C.s[1], w: 700 }); };
    f.playButton(); f.button("Step", () => { f.play(false); f.step(); f.draw(); }, true); f.button("New data", () => { f.play(false); reset(); }, true); const start = () => { f.play(false); reset(); for (let i = 0; i < 30; i++) f.step(); f.draw(); f.say("The grey line is the hidden truth and the amber squares are the noisy observations. Ten time points are done. Press Play to carry on, or Step to see each stage."); }; f.slider("Particles", "n", 10, 300, 10, 80, start); f.size(); start();
  };

  /* ---------- 7. beta-binomial updating ---------- */
  V.beta = el => {
    const f = shell(el, { title: "Belief, updated one toss at a time", note: "Set a prior, then toss. The posterior after each toss is the prior for the next.", height: () => 310 }); let h = 0, n = 0;
    const lb = (p, a, b) => (a - 1) * Math.log(p) + (b - 1) * Math.log(1 - p) + lgam(a + b) - lgam(a) - lgam(b);
    const toss = k => { for (let i = 0; i < k; i++) { n++; if (rnd() < f.val.p) h++; } f.draw(); };
    f.draw = () => { if (!f.W) return; f.clear(); const g = [], a = f.val.a, b = f.val.b; for (let i = 1; i < 300; i++) g.push(i / 300); const pr = g.map(p => Math.exp(lb(p, a, b))), li = n ? g.map(p => Math.exp(lb(p, h + 1, n - h + 1))) : null, po = g.map(p => Math.exp(lb(p, a + h, b + n - h))), m = Math.max(2.5, ...po.slice(4, -4), ...pr.slice(12, -12)), X = p => 30 + p * (f.W - 60), Y = v => 262 - v / m * 225, L = d => d.map((v, i) => [X(g[i]), Math.max(4, Y(v))]);
      f.ctx.beginPath(); f.ctx.moveTo(X(0), Y(0)); L(po).forEach(q => f.ctx.lineTo(q[0], q[1])); f.ctx.lineTo(X(1), Y(0)); f.ctx.fillStyle = "rgba(194,56,90,.14)"; f.ctx.fill(); f.line(L(pr), C.s[0], 2.4); if (li) f.line(L(li), C.s[2], 2.2, [6, 5]); f.line(L(po), C.s[1], 3.2); f.line([[X(0), Y(0)], [X(1), Y(0)]], C.ink, 1.2); f.line([[X(f.val.p), 20], [X(f.val.p), Y(0)]], C.muted, 1.2, [2, 4]); [0, .25, .5, .75, 1].forEach(v => f.text(v, X(v), 280, { a: "center" }));
      f.text("Prior", 30, 303, { c: C.s[0], w: 700 }); f.text("Likelihood (rescaled)", 80, 303, { c: "#9a6200", w: 700 }); f.text("Posterior", 232, 303, { c: C.s[1], w: 700 }); f.say("<strong>" + h + "</strong> heads in <strong>" + n + "</strong> tosses. Posterior is Beta(" + (a + h) + ", " + (b + n - h) + ") with mean <strong>" + ((a + h) / (a + b + n)).toFixed(3) + "</strong>. The dotted line is the coin's true bias."); };
    f.button("Toss once", () => toss(1)); f.button("Toss 10", () => toss(10), true); f.button("Toss 100", () => toss(100), true); f.button("Reset", () => { h = n = 0; f.draw(); }, true);
    f.slider("Prior a", "a", 1, 30, 1, 2, () => f.draw()); f.slider("Prior b", "b", 1, 30, 1, 2, () => f.draw()); f.slider("True bias", "p", .05, .95, .05, .7, () => { h = n = 0; f.draw(); }, v => v.toFixed(2)); f.size();
  };

  /* ---------- 8. Monte Carlo estimate of pi ---------- */
  V.pi = el => {
    const f = shell(el, { title: "Estimating π with random points", note: "The fraction of points landing inside the quarter circle, times four. The shaded band is ±1.96 standard errors: it halves only when the sample quadruples.", height: w => w < 640 ? 500 : 300 }); let P, k, n, tr; const reset = () => { P = []; k = n = 0; tr = []; f.draw(); };
    f.step = () => { for (let i = 0; i < 12; i++) { const p = [rnd(), rnd()]; const q = p[0] ** 2 + p[1] ** 2 < 1; n++; if (q) k++; if (P.length < 4000) P.push([p, q]); } tr.push([n, 4 * k / n]); if (n > 9600) f.play(false); };
    f.draw = () => { if (!f.W || !P) return; f.clear(); const S = 270; f.ctx.strokeStyle = C.line; f.ctx.strokeRect(16, 14, S, S); P.forEach(([p, q]) => { f.ctx.fillStyle = q ? C.s[0] : C.s[2]; f.ctx.fillRect(15 + p[0] * S, 13 + S - p[1] * S, 2.4, 2.4); }); f.ctx.beginPath(); f.ctx.arc(16, 14 + S, S, -Math.PI / 2, 0); f.ctx.strokeStyle = C.ink; f.ctx.lineWidth = 2; f.ctx.stroke(); const nar = f.W < 640, x0 = nar ? 46 : S + 80, y0 = nar ? S + 40 : 24, w = f.W - x0 - 20, h = nar ? 160 : 240, X = v => x0 + v / 9600 * w, Y = v => y0 + h / 2 - (v - Math.PI) / .45 * h / 2, up = [], dn = []; for (let i = 60; i <= 9600; i += 60) { const s = 1.96 * 1.642 / Math.sqrt(i); up.push([X(i), Math.max(y0, Y(Math.PI + s))]); dn.unshift([X(i), Math.min(y0 + h, Y(Math.PI - s))]); } f.ctx.beginPath(); up.concat(dn).forEach((q, i) => i ? f.ctx.lineTo(...q) : f.ctx.moveTo(...q)); f.ctx.fillStyle = "rgba(36,86,166,.13)"; f.ctx.fill(); f.line([[x0, Y(Math.PI)], [x0 + w, Y(Math.PI)]], C.ink, 1.2, [4, 4]); f.ctx.save(); f.ctx.beginPath(); f.ctx.rect(x0, y0, w, h); f.ctx.clip(); f.line(tr.map(q => [X(q[0]), Y(q[1])]), C.s[1], 2.2); f.ctx.restore(); f.text("π", x0 - 10, Y(Math.PI) + 5, { a: "right", size: 17, c: C.ink }); f.text("Points drawn, up to 9,600", x0, y0 + h + 20); f.say(n ? "Points: <strong>" + n + "</strong>. Estimate: <strong>" + (4 * k / n).toFixed(4) + "</strong>. Error: " + Math.abs(4 * k / n - Math.PI).toFixed(4) + "." : "Press Play to throw points."); };
    f.onplay = () => { if (n > 9600) reset(); }; f.playButton(); f.button("Reset", () => { f.play(false); reset(); }, true); f.size(); reset(); for (let i = 0; i < 20; i++) f.step(); f.draw();
  };

  /* ---------- 9. shrinkage in the eight schools ---------- */
  V.shrink = el => {
    const f = shell(el, { title: "Partial pooling, controlled by one number", note: "Squares are the raw estimates with ±1 standard error. Circles are the posterior means given τ, the spread between schools. At τ = 0 every school is the same; as τ grows, each stands alone.", height: () => 360 });
    const y = [28, 8, -3, 7, -1, 1, 18, 12], s = [15, 10, 16, 11, 9, 11, 10, 18];
    f.draw = () => { if (!f.W) return; f.clear(); const t = f.val.t, w = s.map(v => 1 / (v * v + t * t)), mu = sum(w.map((v, i) => v * y[i])) / sum(w), X = v => 90 + (v + 22) / 70 * (f.W - 120), Y = i => 26 + i * 38; [-20, 0, 20, 40].forEach(v => { f.line([[X(v), 8], [X(v), 316]], C.line, 1); f.text(v, X(v), 334, { a: "center" }); }); f.line([[X(mu), 8], [X(mu), 316]], C.ink, 1.6, [5, 4]); y.forEach((v, i) => { const sh = s[i] ** 2 / (s[i] ** 2 + t * t), th = sh * mu + (1 - sh) * v; f.text("School " + "ABCDEFGH"[i], 14, Y(i) + 5, { c: C.ink, w: 600 }); f.line([[X(v - s[i]), Y(i)], [X(v + s[i]), Y(i)]], "#a9b8c8", 2); f.line([[X(v), Y(i)], [X(th), Y(i)]], C.s[2], 3); f.ctx.fillStyle = C.s[0]; f.ctx.fillRect(X(v) - 5, Y(i) - 5, 10, 10); f.dot(X(th), Y(i), 6.5, C.s[1]); }); f.text("Effect on test score", 90, 354); f.say("τ = <strong>" + t.toFixed(1) + "</strong>. Overall mean " + mu.toFixed(1) + " (dashed). School A moves from 28 to <strong>" + ((s[0] ** 2 * mu + t * t * y[0]) / (s[0] ** 2 + t * t)).toFixed(1) + "</strong>; its estimate is noisy, so it borrows the most."); };
    f.slider("Between-school spread τ", "t", 0, 40, .5, 6, () => f.draw(), v => v.toFixed(1)); f.size();
  };

  /* ---------- 10. references and copies in Rcpp ---------- */
  V.proxy = el => {
    const f = shell(el, { title: "One block of memory, or two?", note: "An Rcpp vector is a label attached to R's memory. Assigning it copies the label. Only clone() copies the numbers.", height: w => w < 600 ? 250 : 240 }); let kind = "ref", v, hot, k;
    const reset = m => { kind = m; v = { x: [3, 1, 4, 1, 5], y: [3, 1, 4, 1, 5] }; hot = k = -1; f.play(false); f.draw(); f.say(m === "ref" ? "<code>NumericVector y = x;</code> Two names, one block. Press Run to compute <code>y = y * 10</code>, one element at a time." : "<code>NumericVector y = clone(x);</code> Two names, two blocks. Now press Run."); };
    f.interval = 520; f.step = () => { k++; if (k > 4) { f.play(false); hot = -1; f.say(kind === "ref" ? "The R user's <code>x</code> has <strong>changed</strong>, although the code only mentioned <code>y</code>." : "<code>x</code> is untouched. <code>clone()</code> cost one allocation and bought safety."); return; } hot = k; v.y[k] *= 10; if (kind === "ref") v.x[k] = v.y[k]; };
    f.draw = () => { if (!f.W || !v) return; f.clear(); const cw = Math.min(74, (f.W - 150) / 5), x0 = 122, row = (a, y, c) => a.forEach((q, i) => { f.ctx.fillStyle = i === hot && (y > 130 || kind === "ref") ? "#fbe7b8" : "#fff"; f.ctx.fillRect(x0 + i * cw, y, cw, 48); f.ctx.strokeStyle = c; f.ctx.lineWidth = 2; f.ctx.strokeRect(x0 + i * cw, y, cw, 48); f.text(q, x0 + i * cw + cw / 2, y + 31, { a: "center", size: 18, w: 700, c: C.ink }); }), tag = (s, y, c, y2) => { f.ctx.fillStyle = c; f.ctx.fillRect(18, y, 44, 34); f.text(s, 40, y + 23, { a: "center", c: "#fff", w: 700, size: 17 }); f.line([[62, y + 17], [x0 - 6, y2]], c, 2.4); f.dot(x0 - 6, y2, 4, c); };
      if (kind === "ref") { row(v.x, 88, C.ink); tag("x", 50, C.s[0], 104); tag("y", 142, C.s[1], 120); } else { row(v.x, 38, C.s[0]); row(v.y, 146, C.s[1]); tag("x", 45, C.s[0], 62); tag("y", 153, C.s[1], 170); } };
    f.button("Run", () => { if (k < 0) f.play(true); else { reset(kind); f.play(true); } }); f.button("y = x", () => reset("ref"), true); f.button("y = clone(x)", () => reset("clone"), true); f.size(); reset("ref");
  };

  /* ---------- 11. cache lines and column-major storage ---------- */
  V.cache = el => {
    const f = shell(el, { title: "Walking a matrix with and against the grain", note: "R stores matrices column by column. Memory arrives in blocks of eight doubles, called cache lines. Amber cells are in cache; each red flash is a slow trip to main memory.", height: w => w < 640 ? 560 : 330 }); const N = 8; let a, b;
    const mk = by => ({ by, i: -1, cache: [], miss: 0, last: null, seen: new Set() }), reset = () => { a = mk("col"); b = mk("row"); f.draw(); };
    const adv = s => { if (s.i >= N * N - 1) return; s.i++; const q = Math.floor(s.i / N), r = s.i % N, row = s.by === "col" ? r : q, col = s.by === "col" ? q : r; s.last = [row, col]; s.seen.add(row + "," + col); s.hit = s.cache.includes(col); if (!s.hit) { s.miss++; s.cache.push(col); if (s.cache.length > 3) s.cache.shift(); } };
    f.interval = 110; f.step = () => { adv(a); adv(b); if (a.i >= N * N - 1) f.play(false); };
    f.draw = () => { if (!f.W || !a) return; f.clear(); const nar = f.W < 640, S = nar ? 220 : Math.min(256, f.W / 2 - 138); [a, b].forEach((s, k) => { const x0 = nar ? 20 : 24 + k * (f.W / 2), y0 = nar ? 34 + k * 275 : 40, c = S / N; f.text(k ? "Row by row (inner loop over j)" : "Column by column (inner loop over i)", x0, y0 - 14, { c: C.ink, w: 700, size: 14 }); for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { f.ctx.fillStyle = s.cache.includes(j) ? "#fbe7b8" : s.seen.has(i + "," + j) ? "#dfe8f2" : "#fff"; if (s.last && s.last[0] === i && s.last[1] === j) f.ctx.fillStyle = s.hit ? C.s[0] : C.s[1]; f.ctx.fillRect(x0 + j * c, y0 + i * c, c, c); f.ctx.strokeStyle = C.line; f.ctx.lineWidth = 1; f.ctx.strokeRect(x0 + j * c, y0 + i * c, c, c); } f.text("Memory trips", x0 + S + 16, y0 + 22, {}); f.text(s.miss, x0 + S + 16, y0 + 62, { size: 34, w: 800, c: k ? C.s[1] : C.s[0] }); }); f.say(a.i < 0 ? "Both loops visit the same 64 cells. Press Play." : "After " + (a.i + 1) + " reads: <strong>" + a.miss + "</strong> trips by column, <strong>" + b.miss + "</strong> by row. (The cache here holds three lines; real ones hold thousands, so the effect needs big matrices.)"); };
    f.onplay = () => { if (a.i >= N * N - 1) reset(); }; f.playButton(); f.button("Reset", () => { f.play(false); reset(); }, true); f.size(); reset();
  };

  document.querySelectorAll("[data-viz]").forEach(el => { const k = V[el.dataset.viz]; if (k) { el.classList.add("viz"); k(el); } });
  /* let wide tables scroll inside their own box */
  document.querySelectorAll("main.content table").forEach(t => { if (!t.closest(".table-wrap") && !t.closest(".sourceCode")) { const w = document.createElement("div"); w.className = "table-wrap"; t.parentNode.insertBefore(w, t); w.appendChild(t); } });
})();
