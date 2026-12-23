const $ = id => document.getElementById(id);
const lin = h => [1, 3, 5].map(i => Math.pow(parseInt(h.slice(i, i + 2), 16) / 255, 2.2));
const FILM = new URLSearchParams(location.search).has("film"), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Backdrops are flat poster colours chosen against each season's foliage.
const LOOKS = [
  { name: "Spring", bg: "#7fbccb", ink: "#0f3440", sun: [-.55, .95, .62], sunCol: [2.05, 1.92, 1.74], sky: [.80, .90, 1.0], moss: [.9, 1, 1], snow: 0 },
  { name: "Summer", bg: "#f0b93c", ink: "#3f2a04", sun: [-.42, 1.15, .5], sunCol: [2.2, 2.0, 1.66], sky: [.86, .92, .92], moss: [1, 1.1, .9], snow: 0 },
  { name: "Autumn", bg: "#1e6468", ink: "#fbeedd", sun: [-.8, .72, .55], sunCol: [2.35, 1.9, 1.42], sky: [.62, .78, .84], moss: [1.5, .9, .7], snow: 0 },
  { name: "Winter", bg: "#c94a35", ink: "#fff3ea", sun: [-.6, .8, .75], sunCol: [1.8, 1.82, 1.9], sky: [.84, .90, 1.04], moss: [.8, .8, .9], snow: 1 },
].map(l => ({ ...l, bgHex: l.bg, bg: lin(l.bg), glaze: lin("#efe9dc"), glow: 0 }));

class App {
  constructor() {
    this.sim = new Sim(WEIGHTS); this.tree = new Tree(); this.debris = new Debris(this.tree); this.view = new Renderer();
    this.season = 0; this.look = structuredClone(LOOKS[0]); this.signals = 0; this.t = 0;
    this.az = .32; this.el = .16; this.zoom = 1; this.azV = 0; this.elGoal = null; this.rate = 10; this.acc = 0; this.hold = 0; this.cuts = 0; this.idle = 0;
    this.changed = -99; this.touched = 0; this.side = 0; this.stroke = null; this.trail = []; this.events = []; this.buds = 0; this.scale = 1; this.slow = 0;
    this.plant();
  }
  plant(state) { this.sim.plant(state); this.tree.goal.fill(0); this.sim.request(true); this.absorb(); this.planted = this.t; }
  setSeason(k) {
    if (k === this.season) return; this.season = k; this.changed = this.t;
    this.sim.setSeason([0, 1, 2, 3].map(i => +(i === k)));
  }
  camera(w, h) {
    const fov = 24 * Math.PI / 180, asp = w / h, half = Math.tan(fov / 2);
    const foot = this.foot || 0, head = this.head || 0, d = Math.max(27 / half / (1 - foot - head), 28 / (half * asp * (1 - this.side))) * this.zoom, // shares of the screen the stacked buttons and the title cover
      ce = Math.cos(this.el), at = [.5, this.aim ?? 14.6, 0];
    const eye = [at[0] + Math.sin(this.az) * ce * d, at[1] + Math.sin(this.el) * d, at[2] + Math.cos(this.az) * ce * d];
    const P = M.persp(fov, asp, d * .3, d * 6); P[8] = this.side - (this.shift || 0); P[9] = head - foot; // lens shift, to frame off-centre without tilting
    const VP = M.mul(P, M.look(eye, at, [0, 1, 0]));
    return { eye, VP, inv: M.inv(VP), focus: d - 5, aperture: .8, d, px: h / (2 * half) };
  }
  project(cam, x, y, z) {
    const m = cam.VP, w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * .5 + .5) * this.view.w, ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * .5 + .5) * this.view.h, w];
  }
  pick(px, py) { // the cell under a pixel, or -1
    const c = this.cam, m = c.inv, x = px / this.view.w * 2 - 1, y = py / this.view.h * 2 - 1, q = [0, 1, 2, 3].map(k => m[k] * x + m[4 + k] * y + m[8 + k] + m[12 + k]), d = V.norm([0, 1, 2].map(k => q[k] / q[3] - c.eye[k]));
    for (let t = c.d - 45; t < c.d + 45; t += .4) { const p = V.add(c.eye, d, t); if (this.tree.at(...p) > .4) return (Math.round(p[2] + ORIGIN[2]) * GH + Math.round(p[1] + ORIGIN[1])) * GW + Math.round(p[0] + ORIGIN[0]); }
    return -1;
  }
  aboveSoil(py) { return !this.cam || py > this.project(this.cam, 0, -.5, 0)[1]; } // strokes up here cut, drags on the pot turn it
  cut(a, b) { // a, b: pixels, y up. The stroke passes straight through, front to back.
    const T = this.tree, S = this.sim, c = this.cam, dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1, gone = [];
    for (let i = 0; i < CELLS; i++) {
      if (!T.solid(i)) continue; const y = Math.floor(i / GW) % GH; if (y < 2) continue;
      const q = this.project(c, i % GW - ORIGIN[0], y - ORIGIN[1], Math.floor(i / (GW * GH)) - ORIGIN[2]);
      const t = clamp(((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / L2, 0, 1), d = Math.hypot(q[0] - a[0] - dx * t, q[1] - a[1] - dy * t);
      if (d < c.px / q[2] * .92) gone.push(i);
    }
    if (!gone.length) return 0;
    const pivot = [0, 0, 0], l = Math.sqrt(L2), ri = V.norm([c.VP[0], c.VP[4], c.VP[8]]), up = V.norm([c.VP[1], c.VP[5], c.VP[9]]);
    const n = [0, 1, 2].map(k => ri[k] * -dy / l + up[k] * dx / l), along = [0, 1, 2].map(k => ri[k] * dx / l + up[k] * dy / l);
    for (const i of gone) {
      pivot[0] += (i % GW - ORIGIN[0]) / gone.length; pivot[1] += (Math.floor(i / GW) % GH - ORIGIN[1]) / gone.length; pivot[2] += (Math.floor(i / (GW * GH)) - ORIGIN[2]) / gone.length;
      const s = this.debris.rnd() < .5 ? 1 : -1; if (T.a[i] > .4) this.debris.spray(i, [0, 1, 2].map(k => n[k] * s * .5 + along[k] * .8), 9);
      S.kill(i); T.remove(i);
    }
    this.drop(pivot, true); S.applyKill(); this.hold = .55; this.lastCut = this.t;
    return gone.length;
  }
  drop(pivot, real) {
    const T = this.tree;
    for (const part of T.loose()) {
      const full = part.filter(i => T.a[i] > .4); // cells the network is still unsure about just fade
      if (full.length > 14) { this.debris.chunk(full, pivot || [0, 0, 0]); this.fell = (this.fell || 0) + full.length; }
      else if (real) for (const i of full) this.debris.spray(i, [0, 0, 0], 3);
      for (const i of part) { this.sim.kill(i); if (real || full.length > 14) T.remove(i); else T.goal[i * 4 + 3] = 0; }
    }
  }
  absorb() { // take in the newest network state
    const T = this.tree, turning = this.t - this.changed < 14, was = turning ? T.goal.slice() : null, before = T.count;
    T.read(this.sim.out);
    if (was) for (let i = 0; i < CELLS; i++) if (was[i * 4 + 3] > 120 && T.goal[i * 4 + 3] <= 26 && T.a[i] > .5 && this.debris.rnd() < .55) { this.debris.shed(i); T.a[i] = 0; T.va[i] = 0; }
    this.drop(null, false); this.sim.applyKill();
    const born = T.count - before; if (born > 6) this.buds += born;
  }
  advance(dt, sync) {
    this.t += dt; const S = this.sim, T = this.tree;
    this.hold -= dt;
    if (!sync && S.poll()) this.absorb();
    if (this.hold <= 0 && !this.frozen) {
      const still = this.t - Math.max(this.planted, this.changed, this.touched, this.lastCut || 0); // a finished tree slowly loses its colours, so it is run slower once nothing is happening
      this.acc = Math.min(this.acc + dt * this.rate * mix(1, .1, smooth(24, 32, still)), 3); const n = Math.floor(this.acc);
      if (n) { this.acc -= n; S.step(n); S.request(sync); if (sync) this.absorb(); }
    } else if (Math.abs(S.signals - this.signals) > .01) S.request(sync);
    S.signals += (this.signals - S.signals) * (1 - Math.exp(-dt * 5));
    T.update(Math.min(dt, .033)); this.debris.update(Math.min(dt, .033));
    if (T.count < 24 && this.t - this.planted > 7 && this.t - (this.lastCut || 0) > 6) this.plant(); // it can be lost entirely; then a new seed goes in

    const L = LOOKS[this.season], k = 1 - Math.exp(-dt * 2.1);
    for (const f of ["bg", "sun", "sunCol", "sky", "moss"]) for (let i = 0; i < 3; i++) this.look[f][i] += (L[f][i] - this.look[f][i]) * k;
    this.look.snow += (L.snow - this.look.snow) * (1 - Math.exp(-dt * .9)); this.look.glow = S.signals;
    this.trail = this.trail.map(q => [q[0], q[1], q[2] - dt * 26 * this.view.h / 1080, 0]).filter(q => q[2] > 0);
    this.view.trail = this.trail.map((q, i, a) => [q[0], q[1], q[2] * Math.min(1, i / 3, 1)]);
  }
  frame() {
    this.cam = this.camera(this.view.w, this.view.h);
    this.view.draw(this.tree, this.debris, this.cam, this.look, this.t);
  }
  slash(x, y, first) { // pointer moved with the blade down
    const w = this.view.h / 1080 * 4.6, p = [x, y];
    let n = 0; if (!first && this.stroke) n = this.cut(this.stroke, p); this.stroke = p; this.trail.push([x, y, w, 0]); return n;
  }
}

function boot() {
  if (!gl) { $("lost").hidden = false; return; }
  const app = window.PRUNE = new App();
  if (FILM) { document.body.classList.add("film"); return; }
  let sound = null, muted = false, last = performance.now(), ema = 16, warm = 0, easy = 0, rose = -1e9, patience = 2500;
  const size = () => { const dpr = Math.min(devicePixelRatio || 1, 2) * app.scale, w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } app.view.resize(w, h); };
  const want = {}, fit = () => { // the shares of the screen that are covered, so the tree can be framed in what is left
    const lab = app.lab.open && $("lab").getBoundingClientRect(), beside = lab && lab.left > innerWidth * .3, stacked = $("tools").offsetTop > $("seasons").offsetTop + 20;
    want.side = beside ? 1 - lab.left / innerWidth : 0; want.foot = lab && !beside ? 1 - lab.top / innerHeight : stacked ? document.querySelector("footer").offsetHeight / innerHeight : 0;
    want.head = lab && !beside ? .1 : stacked && innerWidth > innerHeight * .6 ? .12 : 0;
  }; addEventListener("resize", fit); document.fonts.ready.then(fit);
  app.lab = new Lab(app); $("lab-open").addEventListener("click", () => app.lab.toggle()); if (location.hash === "#lab") app.lab.toggle(true);
  const at = e => [e.clientX / innerWidth * app.view.w, (1 - e.clientY / innerHeight) * app.view.h];
  const paint = () => { const l = LOOKS[app.season]; document.documentElement.style.setProperty("--ink", l.ink); document.documentElement.style.setProperty("--bg", l.bgHex); document.querySelectorAll("#seasons button").forEach((b, i) => b.setAttribute("aria-pressed", i === app.season)); };

  $("seasons").innerHTML = LOOKS.map((l, i) => `<button type="button" id="s${i}" class="s${i}"><i></i>${l.name}</button>`).join("");
  $("seasons").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { app.setSeason(+b.id[1]); paint(); } });
  $("signals").addEventListener("click", () => { app.signals = app.signals ? 0 : 1; $("signals").setAttribute("aria-pressed", !!app.signals); document.body.classList.toggle("sig", !!app.signals); });
  $("seed").addEventListener("click", () => { for (let i = 0; i < CELLS; i++) if (app.tree.solid(i)) { if (app.debris.rnd() < .5) app.debris.shed(i); app.tree.remove(i); } app.plant(); });
  $("mute").addEventListener("click", () => { muted = !muted; $("mute").setAttribute("aria-pressed", !muted); $("mute").textContent = muted ? "Sound off" : "Sound on"; if (sound) sound.out.gain.value = muted ? 0 : .9; });

  const fingers = new Map(); let mode = null, pinch = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    if (!sound) try { sound = new Sound(new (window.AudioContext || window.webkitAudioContext)()); if (muted) sound.out.gain.value = 0; } catch { }
    canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); app.idle = 0;
    if (fingers.size > 1) { mode = "orbit"; app.stroke = null; pinch = 0; }
    else { mode = e.button === 2 || !app.aboveSoil(at(e)[1]) ? "orbit" : "cut"; if (mode === "cut") app.slash(...at(e), true); }
    canvas.style.cursor = mode === "cut" ? "crosshair" : "grabbing";
  });
  canvas.addEventListener("pointermove", e => {
    if (!fingers.has(e.pointerId)) { if (e.pointerType === "mouse" && !app.moved) { app.moved = 1; requestAnimationFrame(() => { app.moved = 0; canvas.style.cursor = app.aboveSoil(at(e)[1]) ? "crosshair" : "grab"; }); } return; }
    const was = fingers.get(e.pointerId), dx = e.clientX - was[0], dy = e.clientY - was[1]; fingers.set(e.pointerId, [e.clientX, e.clientY]); app.idle = 0;
    if (mode === "cut") {
      if (Math.hypot(dx, dy) < 2) { fingers.set(e.pointerId, was); return; }
      const n = app.slash(...at(e)); if (n && !app.snipped) { app.snipped = true; app.cuts++; document.body.classList.add("cut"); if (sound) sound.snip(sound.ctx.currentTime, e.clientX / innerWidth * 2 - 1); }
    } else if (mode === "orbit") {
      const k = 1 / fingers.size; app.azV = -dx * .3 * k; app.az -= dx * .006 * k; app.el = clamp(app.el + dy * .005 * k, .02, 1.25);
      if (fingers.size === 2) { const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) app.zoom = clamp(app.zoom * pinch / d, .45, 1.6); pinch = d; }
    }
  });
  const up = e => { fingers.delete(e.pointerId); if (!fingers.size) { mode = null; app.stroke = null; app.snipped = false; canvas.style.cursor = "grab"; } pinch = 0; };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", e => { e.preventDefault(); app.idle = 0; app.zoom = clamp(app.zoom * Math.exp(e.deltaY * .0012), .45, 1.6); }, { passive: false });
  addEventListener("keydown", e => {
    const k = e.key; if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (k === "ArrowLeft") app.az -= .08; else if (k === "ArrowRight") app.az += .08; else if (k === "ArrowUp") app.el = Math.min(1.25, app.el + .05); else if (k === "ArrowDown") app.el = Math.max(.02, app.el - .05);
    else if (k >= "1" && k <= "4") { app.setSeason(+k - 1); paint(); } else return; app.idle = 0;
  });

  let shown = -1;
  const loop = now => {
    requestAnimationFrame(loop); const ms = now - last, dt = Math.min(.05, ms / 1000); last = now; size();
    if (warm++ > 40) { // give up pixels before giving up smoothness
      ema += (Math.min(ms, 100) - ema) * .04;
      if (ema > 24 && app.scale > .6) { app.scale *= .85; ema = 16; if (now - rose < 4000) patience *= 2; easy = 0; }
      else if (ema < 18 && app.scale < 1) { if ((easy += ms) > patience) { app.scale = Math.min(1, app.scale / .85); easy = 0; rose = now; } } else easy = 0; } // and take them back once there is room
    app.idle += dt; app.az += app.azV * dt * .12; app.azV *= Math.exp(-dt * 4);
    if (!calm && !fingers.size && app.idle > 2.5) app.az += dt * .055 * smooth(2.5, 5, app.idle);
    for (const k in want) app[k] = (app[k] || 0) + (want[k] - (app[k] || 0)) * (calm || warm < 5 ? 1 : 1 - Math.exp(-dt * 7));
    app.lab.tick(dt); app.advance(dt); app.frame();
    if (sound && !muted) {
      const t = sound.ctx.currentTime + .01; for (const h of app.debris.hits) sound.hit(t, h);
      if (app.buds > 40) { app.buds = 0; sound.bud(t, clamp(app.tree.count / 5800, 0, 1) * .8 + Math.random() * .2, Math.random() - .5); }
    }
    app.debris.hits.length = 0;
    const c = Math.round(app.tree.count / 10) * 10; if (c !== shown) { shown = c; $("alive").textContent = c.toLocaleString("en-US"); }
  };
  paint(); fit(); size(); requestAnimationFrame(loop);
}
boot();
