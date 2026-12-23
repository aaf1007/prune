// The Lab: open the network up while it runs. Every control here changes the same 19,392 numbers the tree is growing from.
const BITS = [32, 12, 10, 8, 7, 6, 5, 4, 3], NOISE = [0, .01, .02, .03, .05, .08, .12, .2], TRIAL = 160, COLS = 16;
const CHANNEL = ["red", "green", "blue", "opacity", "the depth signal", "the height signal", "the sideways signal", "the depth wave", "the height wave", "the sideways wave", "the second depth wave", "the second height wave", "the second sideways wave", "the distance-to-surface signal", "a spare channel", "the other spare channel"];
const FILTER = ["", ", side to side", ", bottom to top", ", front to back", ", against its neighbours"];
const PARTS = [[0, 15360], [15360, 18432], [18432, 18624], [18624, 19392]]; // the matrices, rounded and disturbed one at a time

const GOALS = [
  { name: "Flood the tray", text: "A few units tell the tree when to stop. Mute the right one and it grows past 12,000 cells.",
    check: L => { const n = L.app.tree.count, ok = L.muted === 1 && L.plain; return [ok ? n / 12000 : 0, ok && n > 12000, ok ? `${n.toLocaleString("en-US")} of 12,000 cells` : L.muted ? "Mute only one, and leave the rest alone." : "Nothing muted yet."]; },
    won: "Flooded. That one unit was holding the whole shape in.", hint: r => r < 12 },
  { name: "Stunt it", text: "Mute one unit, then grow a new tree. It has to finish under 3,000 cells.",
    check: L => { const r = L.result; return [L.trial ? L.progress : 0, r && r.muted === 1 && r.plain && r.cells < 3000, r ? r.muted === 1 ? `Last tree: ${r.cells.toLocaleString("en-US")} cells` : "Mute exactly one." : "Grow one from a seed to find out."]; },
    won: "Stunted. No other unit can do that job.", hint: r => r < 40 },
  { name: "Prune the network", text: "Mute as many units as you can and still grow a new tree with an error under 0.40.",
    check: L => { const r = L.result; if (r && r.error < .4 && r.plain) L.best = Math.max(L.best, r.muted); return [L.best / 12, L.best >= 12, r && r.muted && r.error >= .4 ? `Error ${r.error.toFixed(2)} with ${r.muted} muted. Too many, or the wrong ones.` : L.best ? `Best so far: ${L.best} muted` : "12 is good. Small dots are doing the least work."]; },
    won: "Pruned. Keep going if you like: every extra unit counts.", hint: r => r > 151 },
  { name: "Round it off", text: "Rounded numbers take less memory. Find the fewest bits that grow a new tree with an error under 0.45.",
    check: L => { const r = L.result; if (r && r.error < .45 && !r.muted) L.fewest = Math.min(L.fewest, r.bits); return [(32 - L.fewest) / 24, L.fewest <= 8, r && r.bits < 32 && r.error >= .45 ? `${r.bits} bits: error ${r.error.toFixed(2)}. Too rough.` : L.fewest < 32 ? `Best so far: ${L.fewest} bits` : "Move Rounding, then grow a new tree."]; },
    won: "8 bits is a quarter of the memory, and it still knows how to be a tree." },
];

class Lab {
  constructor(app) {
    this.app = app; this.open = false; this.base = WEIGHTS; this.gain = app.sim.gain; this.noise = 0; this.bits = 32; this.sel = 0; this.tips = new Set(); this.hover = -1; this.best = 0; this.fewest = 32;
    this.work = new Float32Array(192); this.peak = 1; this.goal = 0; this.done = new Set(); this.trial = null; this.result = null; this.wait = 0;
    this.build();
  }
  get muted() { let n = 0; for (const g of this.gain) n += g === 0; return n; }
  get plain() { return !this.noise && this.bits === 32 && this.gain.every(g => g === 0 || g === 1); }
  get progress() { return this.trial ? clamp((this.app.sim.tick - this.trial.from) / TRIAL, 0, 1) : 0; }

  // --- the numbers ---
  apply() { // rebuild the weights from the trained ones: disturb, then round, then the volume knobs
    let w = this.base; const S = this.app.sim;
    if (this.noise || this.bits < 32) {
      w = w.slice();
      if (this.noise && !this.dice) { this.dice = new Float32Array(w.length); for (let i = 0; i < w.length; i++) this.dice[i] = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.2831853 * Math.random()); }
      for (const [a, b] of PARTS) {
        let sum = 0, top = 0; for (let i = a; i < b; i++) sum += w[i] * w[i]; const sd = Math.sqrt(sum / (b - a));
        if (this.noise) for (let i = a; i < b; i++) w[i] += this.dice[i] * sd * this.noise;
        if (this.bits < 32) { for (let i = a; i < b; i++) top = Math.max(top, Math.abs(w[i])); const q = top / (2 ** (this.bits - 1) - 1); for (let i = a; i < b; i++) w[i] = Math.round(w[i] / q) * q; }
      }
    }
    if (!this.noise) this.dice = null; // the next disturbance is a new one
    S.load(w); this.app.touched = this.app.t; this.trial = null; this.result = null; this.show();
  }
  mute(u, off) { if ((this.gain[u] === 0) === off) return; this.gain[u] = off ? 0 : 1; this.sel = u; this.touchedUnit = true; this.apply(); }
  grow() { // the standard test: one cell, 160 steps, measure
    const A = this.app; A.frozen = false; A.debris.clear(); A.tree.clear(); A.plant(); A.touched = A.t; this.result = null; this.trial = { from: A.sim.tick }; this.show();
  }
  restore() {
    const A = this.app; this.gain.fill(1); this.noise = 0; this.bits = 32; this.apply();
    if (A.frozen || A.tree.count > 9000 || A.tree.count < 24) this.grow();
  }
  error() { // squared difference from the target tree, per target cell: the number training pushes down
    const g = this.app.tree.goal, T = this.target, s = this.app.season * CELLS; let e = 0;
    for (let i = 0; i < CELLS; i++) { const a = i * 4, b = (s + i) * 4; if (!g[a + 3] && !T[b + 3]) continue; for (let k = 0; k < 4; k++) { const d = (g[a + k] - T[b + k]) / 255; e += d * d; } }
    return e / this.size[this.app.season];
  }
  unpack() {
    const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), on = raw(LAB.solid), rgb = raw(LAB.colour); this.target = new Uint8Array(CELLS * 16); this.size = [0, 0, 0, 0];
    for (let i = 0, k = 0; i < CELLS * 4; i++) if (on[i >> 3] >> (i & 7) & 1) { for (let q = 0; q < 3; q++) this.target[i * 4 + q] = rgb[k++]; this.target[i * 4 + 3] = 255; this.size[Math.floor(i / CELLS)]++; }
  }

  // --- every frame ---
  tick(dt) {
    if (!this.open) return; const A = this.app, S = A.sim, w = S.probed();
    if (w) for (let u = 0; u < 192; u++) this.work[u] += (w[u] * this.push[u] - this.work[u]) * .3;
    this.wait -= dt;
    if (this.wait <= 0) { // four times a second: sample cells near the pointer, or anywhere
      this.wait = .25; const near = this.point ? A.pick(...this.point) : -1, cells = []; this.near = near >= 0;
      if (near >= 0) { const x = near % GW, y = Math.floor(near / GW) % GH, z = Math.floor(near / (GW * GH)); for (let i = 0; i < 200 && cells.length < 24; i++) { const r = () => Math.floor(Math.random() * 5) - 2, X = x + r(), Y = y + r(), Z = z + r(), j = (Z * GH + Y) * GW + X; if (X >= 0 && Y >= 0 && Z >= 0 && X < GW && Y < GH && Z < GD && A.tree.solid(j)) cells.push(j); } }
      else for (let i = 0; i < 4000 && cells.length < 24; i++) { const j = Math.floor(Math.random() * CELLS); if (A.tree.solid(j)) cells.push(j); }
      S.probe(cells); if (!A.signals && S.signals < .02) this.err = this.error(); this.show();
    }
    if (this.trial) {
      A.rate = 40;
      if (this.progress >= 1) { this.result = { error: this.error(), cells: A.tree.count, muted: this.muted, bits: this.bits, plain: this.plain }; this.trial = null; this.show(); }
    } else A.rate = A.t - A.touched < 20 ? 18 : 10;
    if (!A.frozen && A.tree.count > 26000) { A.frozen = true; this.trial = null; this.show(); } // enough: every cell costs time
    this.draw();
  }
  draw() {
    const c = this.grid, g = c.getContext("2d"), dpr = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = c.clientHeight, k = W / COLS; if (!W) return;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    let top = 0; for (const v of this.work) top = Math.max(top, v); this.peak += (Math.max(top, 1e-4) - this.peak) * .1;
    const css = getComputedStyle(document.documentElement), text = css.getPropertyValue("--bg"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); g.lineWidth = 1.5; g.strokeStyle = text;
    const tip = this.tips.has(this.goal) && GOALS[this.goal].hint;
    for (let u = 0; u < 192; u++) {
      const x = (u % COLS + .5) * k, y = (Math.floor(u / COLS) + .5) * k, off = this.gain[u] === 0, r = k * (.11 + .33 * Math.sqrt(clamp(this.work[u] / this.peak, 0, 1)));
      g.beginPath(); g.arc(x, y, off ? k * .16 : r, 0, 7); g.globalAlpha = off ? .75 : 1;
      const dim = tip && !tip(LAB.rank[u]) ? .2 : 1; g.globalAlpha *= dim;
      if (off) { g.stroke(); g.beginPath(); g.moveTo(x - k * .26, y + k * .26); g.lineTo(x + k * .26, y - k * .26); g.stroke(); } else { g.fillStyle = this.tint[u]; g.fill(); g.globalAlpha = .35 * dim; g.stroke(); }
      if (u === this.shownUnit && (this.hover >= 0 || this.touchedUnit || document.activeElement === c && c.matches(":focus-visible"))) { g.globalAlpha = 1; g.beginPath(); g.roundRect(x - k * .47, y - k * .47, k * .94, k * .94, k * .3); g.stroke(); }
    }
    g.globalAlpha = 1;
  }
  get shownUnit() { return this.hover >= 0 ? this.hover : this.sel; }

  // --- the panel ---
  say(id, html) { const e = $(id); if (e.dataset.v !== html) { e.dataset.v = html; e.innerHTML = html; } }
  about(u) {
    const [a, b] = LAB.listens[u].map(i => CHANNEL[i % 16] + FILTER[i >> 4]), W = this.base; let top = 0, at = 0;
    for (let o = 0; o < 16; o++) { const v = W[15360 + (o >> 2) * 768 + 4 * u + (o & 3)]; if (Math.abs(v) > Math.abs(top)) { top = v; at = o; } }
    const does = at === 3 ? top > 0 ? "makes cells more solid" : "makes cells fade" : at < 3 ? `${top > 0 ? "adds" : "removes"} ${CHANNEL[at]}` : `${top > 0 ? "raises" : "lowers"} ${CHANNEL[at]}`;
    return `<b>Unit ${u + 1}</b>${this.gain[u] === 0 ? " (muted)" : this.gain[u] !== 1 ? ` (${this.gain[u].toFixed(1)}×)` : ""} listens to ${a} and ${b}. Its strongest effect: ${does}.`;
  }
  show() {
    const A = this.app, G = GOALS[this.goal], [p, won, msg] = G.check(this); if (won) this.done.add(this.goal);
    const done = this.done.has(this.goal);
    this.say("lab-goal", `<small>Goal ${this.goal + 1} of ${GOALS.length}</small><h3>${G.name}</h3><p>${done ? G.won : G.text}</p>`);
    $("lab-bar").style.transform = `scaleX(${done ? 1 : clamp(p, 0, 1)})`; this.say("lab-state", A.frozen ? "The tray is full, so it has been stopped." : this.trial ? `Growing: step ${Math.round(this.progress * TRIAL)} of ${TRIAL}` : done && this.goal !== 2 ? "Done" : msg);
    $("lab-next").textContent = this.goal === GOALS.length - 1 ? "First goal" : "Next goal"; $("lab-next").classList.toggle("go", done);
    this.say("lab-err", this.err === undefined ? "…" : this.err > 99 ? "99+" : this.err.toFixed(2)); this.say("lab-cells", A.tree.count.toLocaleString("en-US"));
    this.say("lab-unit", this.hover >= 0 || this.touchedUnit ? this.about(this.shownUnit) : this.near ? "The dots now show how hard each unit works <b>where you are pointing</b>." : "Bigger dots are working harder. Click one to mute it, or point at the tree to see which units work there.");
    $("lab-hint").hidden = !G.hint || done; $("lab-hint").setAttribute("aria-pressed", this.tips.has(this.goal));
    const u = this.sel, gain = $("lab-gain"); if (document.activeElement !== gain || +gain.value !== this.gain[u]) gain.value = this.gain[u]; this.say("lab-gain-v", this.gain[u].toFixed(1) + "×"); this.say("lab-gain-l", `Strength of unit ${u + 1}`);
    $("lab-noise").value = NOISE.indexOf(this.noise); this.say("lab-noise-v", Math.round(this.noise * 100) + "%"); $("lab-bits").value = BITS.indexOf(this.bits); this.say("lab-bits-v", this.bits + " bits");
    $("lab-reset").disabled = this.plain && !this.muted;
  }
  build() {
    const el = document.createElement("aside"); el.id = "lab"; el.hidden = true; el.setAttribute("aria-label", "Lab");
    el.innerHTML = `
      <div class="top"><h2>Lab</h2><dl><div><dt>Error</dt><dd id="lab-err"></dd></div><div><dt>Cells</dt><dd id="lab-cells"></dd></div></dl><button type="button" id="lab-close">Close</button></div>
      <div class="goal"><div class="turn"><button type="button" id="lab-hint">Hint</button><button type="button" id="lab-next"></button></div><div id="lab-goal" aria-live="polite"></div><div class="bar"><i id="lab-bar"></i></div><p id="lab-state"></p></div>
      <canvas id="lab-grid" tabindex="0" role="application" aria-label="The 192 hidden units. Arrow keys move, Enter mutes or unmutes."></canvas>
      <p id="lab-unit" aria-live="polite"></p>
      <div class="knobs">
        <label for="lab-gain" id="lab-gain-l"></label><input type="range" id="lab-gain" min="0" max="3" step="0.1"><output id="lab-gain-v"></output>
        <label for="lab-noise">Noise in the weights</label><input type="range" id="lab-noise" min="0" max="${NOISE.length - 1}" step="1"><output id="lab-noise-v"></output>
        <label for="lab-bits">Rounding</label><input type="range" id="lab-bits" min="0" max="${BITS.length - 1}" step="1"><output id="lab-bits-v"></output>
      </div>
      <div class="acts"><button type="button" id="lab-grow">Grow from a seed</button><button type="button" id="lab-reset">Put it all back</button></div>`;
    document.body.append(el); this.el = el; const c = this.grid = $("lab-grid");
    // what each unit does to a cell: how strongly it pushes, and towards which colour
    this.push = new Float32Array(192); this.tint = [];
    for (let u = 0; u < 192; u++) {
      const o = [...Array(16).keys()].map(o => this.base[15360 + (o >> 2) * 768 + 4 * u + (o & 3)]), rgb = o.slice(0, 3), m = Math.max(...rgb.map(Math.abs)) || 1; this.push[u] = Math.hypot(...o);
      this.tint.push(`rgb(${rgb.map(v => Math.round(255 * Math.pow(.5 + .48 * v / m, .8))).join(" ")})`);
    }
    const at = e => { const r = c.getBoundingClientRect(), k = r.width / COLS, x = Math.floor((e.clientX - r.left) / k), y = Math.floor((e.clientY - r.top) / k); return x >= 0 && x < COLS && y >= 0 && y < 12 ? y * COLS + x : -1; };
    let paint = null;
    c.addEventListener("pointerdown", e => { const u = at(e); if (u < 0) return; c.setPointerCapture(e.pointerId); paint = this.gain[u] !== 0; this.mute(u, paint); });
    c.addEventListener("pointermove", e => { const u = at(e); if (paint !== null && u >= 0) this.mute(u, paint); if (e.pointerType === "mouse") { this.hover = u; this.show(); } });
    for (const n of ["pointerup", "pointercancel"]) c.addEventListener(n, () => paint = null); c.addEventListener("pointerleave", () => { this.hover = -1; this.show(); });
    c.addEventListener("keydown", e => { const d = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -COLS, ArrowDown: COLS }[e.key]; if (d) { this.sel = (this.sel + d + 192) % 192; this.touchedUnit = true; this.show(); } else if (e.key === "Enter" || e.key === " ") this.mute(this.sel, this.gain[this.sel] !== 0); else return; e.preventDefault(); });
    el.addEventListener("keydown", e => { if (e.key === "Escape") this.toggle(false); e.stopPropagation(); }); // arrow keys in here are for the controls, not the camera
    $("lab-gain").addEventListener("input", e => { this.gain[this.sel] = +e.target.value; this.apply(); });
    $("lab-noise").addEventListener("input", e => { this.noise = NOISE[e.target.value]; this.apply(); });
    $("lab-bits").addEventListener("input", e => { this.bits = BITS[e.target.value]; this.apply(); });
    $("lab-grow").addEventListener("click", () => this.grow()); $("lab-reset").addEventListener("click", () => this.restore());
    $("lab-next").addEventListener("click", () => { this.goal = (this.goal + 1) % GOALS.length; this.result = null; this.show(); });
    $("lab-close").addEventListener("click", () => this.toggle(false));
    $("lab-hint").addEventListener("click", () => { this.tips[this.tips.has(this.goal) ? "delete" : "add"](this.goal); this.show(); });
    canvas.addEventListener("pointermove", e => { this.touchedUnit = false; this.point = [e.clientX / innerWidth * this.app.view.w, (1 - e.clientY / innerHeight) * this.app.view.h]; }); canvas.addEventListener("pointerleave", () => this.point = null);
  }
  async toggle(on = !this.open) {
    if (on && !this.target) { await new Promise((ok, no) => { const s = document.createElement("script"); s.src = "labdata.js"; s.onload = ok; s.onerror = no; document.head.append(s); }); this.unpack(); }
    this.open = on; this.el.hidden = !on; document.body.classList.toggle("lab", on); $("lab-open").setAttribute("aria-expanded", on);
    if (on) { this.show(); this.grid.focus({ preventScroll: true, focusVisible: false }); } else { this.restore(); this.app.rate = 10; $("lab-open").focus({ focusVisible: false }); }
    dispatchEvent(new Event("resize"));
  }
}
