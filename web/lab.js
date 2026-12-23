// The Lab: open the network up while it runs. Every control here changes the same 19,392 numbers the tree is growing from.
const BITS = [32, 12, 10, 8, 7, 6, 5, 4, 3], NOISE = [0, .01, .02, .03, .05, .08, .12, .2], TRIAL = 160, COLS = 16;
const CHANNEL = ["red", "green", "blue", "opacity", "the depth signal", "the height signal", "the sideways signal", "the depth wave", "the height wave", "the sideways wave", "the second depth wave", "the second height wave", "the second sideways wave", "the distance-to-surface signal", "a spare channel", "the other spare channel"];
const FILTER = ["", ", side to side", ", bottom to top", ", front to back", ", against its neighbours"];
const PARTS = [[0, 15360], [15360, 18432], [18432, 18624], [18624, 19392]]; // the matrices, rounded and disturbed one at a time

const STORY = { // one good run, and four with a single thing changed
  clean: { name: "The good run", text: "A learning rate of 0.002, practice on trees of every age, and the whole tray open." },
  hot: { name: "Steps too big", text: "The same recipe with a learning rate five times higher.", clue: "The curve stops early: the numbers overflowed and training was over.", why: "It kept overshooting, and after about 150 steps its numbers overflowed." },
  cold: { name: "Steps too small", text: "The same recipe with a learning rate a hundred times lower.", clue: "The curve barely moves. A grown tree just stands there, and a cut never mends.", why: "It was heading the right way, a hundred times too slowly." },
  old: { name: "Never saw a young tree", text: "It practised only on finished trees, cut or whole. It never had to start one.", clue: "It keeps a grown tree alive and mends a cut, but a seed goes nowhere.", why: "A network only learns what it practises." },
  fence: { name: "Trained behind a fence", text: "In training, cells could only live close to the target. Here the fence is gone.", clue: "Watch how far it spreads.", why: "It let the fence do the stopping, and never learned to stop itself." },
};
const RATES = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], TABS = ["units", "training", "live"];
const WOUNDS = { key: "2 key units", quarter: "48 spare units", half: "96 spare units", mine: "" };
const AXIS = (W, Y) => [0, 1, 2].map(v => `<path d="M22 ${Y(v)}H${W - 10}"/><text x="4" y="${Y(v) + 4.5}">${v}</text>`).join("") + `<text x="${W - 10}" y="${Y(2) - 5}" text-anchor="end">error</text>`;
const WHOLE = .5; // below this error, a person would call it a tree
const limit = e => e + (PRUNE.season === 3 ? .5 : 0), stunted = () => PRUNE.season === 3 ? 1400 : 3000; // winter's tree is bare and small: the healthy network scores 0.65 there, not 0.2

const GOALS = { units: [
  { name: "Flood the tray", text: "A few units tell the tree when to stop. Mute the right one and it grows past 12,000 cells.",
    check: L => { const n = L.app.tree.count, ok = L.muted === 1 && L.plain; return [ok ? n / 12000 : 0, ok && n > 12000, ok ? `${n.toLocaleString("en-US")} of 12,000 cells` : L.muted ? "Mute only one." : "Nothing muted yet."]; },
    won: "Flooded. That one unit was holding the whole shape in.", hint: r => r < 12 },
  { name: "Stunt it", get text() { return `Mute one unit, then grow a new tree. It has to finish under ${stunted().toLocaleString("en-US")} cells.`; },
    check: L => { const r = L.result; return [L.trial ? L.progress : 0, r && r.muted === 1 && r.plain && r.cells < stunted(), r ? r.muted === 1 ? `Last tree: ${r.cells.toLocaleString("en-US")} cells` : "Mute exactly one." : L.muted ? "Now grow a new tree." : "Nothing muted yet."]; },
    won: "Stunted. The other 191 could not cover for it.", hint: r => r < 40 },
  { name: "Prune the network", get text() { return `Mute as many units as you can and still grow a new tree with an error under ${limit(.4).toFixed(2)}.`; },
    check: L => { const r = L.result; if (r && r.error < limit(.4) && r.plain) L.best = Math.max(L.best, r.muted); return [L.best / 12, L.best >= 12, r && r.muted && r.error >= limit(.4) ? `${r.muted} muted: error ${r.error.toFixed(2)}, too high` : L.best ? `Best so far: ${L.best} muted` : L.muted ? "Now grow a new tree." : "12 is a good score."]; },
    won: "Pruned. Keep going if you like: every extra unit counts.", hint: r => r > 151 },
  { name: "Round it off", get text() { return `Rounded numbers take less memory. Find the fewest bits that grow a new tree with an error under ${limit(.45).toFixed(2)}.`; },
    check: L => { const r = L.result; if (r && r.error < limit(.45) && !r.muted) L.fewest = Math.min(L.fewest, r.bits); return [(32 - L.fewest) / 24, L.fewest <= 8, r && r.bits < 32 && r.error >= limit(.45) ? `${r.bits} bits: error ${r.error.toFixed(2)}` : L.fewest < 32 ? `Best so far: ${L.fewest} bits` : L.bits < 32 ? "Now grow a new tree." : "Move the Rounding slider."]; },
    won: "8 bits is a quarter of the memory, and it still knows how to be a tree." },
], training: [
  { name: "Find the turning point", get text() { return `Early on, a seed goes nowhere. Find the first point in the good run that grows a tree with an error under ${limit(WHOLE).toFixed(2)}.`; },
    check: L => { const r = RUNS.clean, s = L.app.season, first = r.error.findIndex(e => e[s] < limit(WHOLE)), here = L.result && L.run === "clean" && L.at; return [here === false || here === null ? 0 : clamp(here / first, 0, 1), here === first, here === false || here === null ? "Drag the curve, then let go." : here > first ? "A tree, but not the first." : here < first ? "Not a tree yet." : ""]; },
    won: "That's it. Before this point it was learning too; it just could not finish." },
  { name: "Name the mistake", text: "One thing was changed in this run. Try it on a seed and on a grown tree, cut that tree, then say what went wrong.",
    enter: L => L.deal(), check: L => [L.named.size / 4, L.named.size === 4, `${L.named.size} of 4 named`],
    won: "All four. You can now read a training run from its symptoms." },
], live: [
  { name: "Bring it back", get text() { return `Two key units are switched off, so the tree runs wild. Train the other 190 to work around them: get the error of a planted tree under ${limit(.8).toFixed(2)}.`; }, wound: "key", under: .8,
    won: "That was real training, done here on your own graphics chip. The network learned to live without those two units." },
  { name: "Find the right learning rate", get text() { return `Same damage. Too high and it never settles; too low and it barely moves. Get a planted tree's error under ${limit(.4).toFixed(2)}.`; }, wound: "key", under: .4,
    won: "Big enough to arrive, small enough to settle. A lot of training is finding that number." },
  { name: "Do more with less", get text() { return `Switch off 48 spare units, a quarter of the network, and it falls apart. Train it back to under ${limit(.65).toFixed(2)}.`; }, wound: "quarter", under: .65,
    won: "A quarter of the network is gone and it still grows the tree. Big models are made smaller the same way. Now try 96." },
] };
for (const g of GOALS.live) Object.assign(g, { enter: L => L.hurt(g.wound), check: L => { const b = L.wound === g.wound && L.plants.length > 1 ? Math.min(...L.plants.slice(1).map(p => p.e)) : 9, from = Math.min(L.plants[0]?.e ?? 2, 2.4); return [clamp((from - b) / (from - limit(g.under)), 0, 1), b < limit(g.under), b < 9 ? `Best tree so far: ${b.toFixed(2)}` : L.wound === g.wound ? "Press Start training." : `For this goal, switch off ${WOUNDS[g.wound]}.`]; } });

class Lab {
  constructor(app) {
    this.app = app; this.open = false; this.base = WEIGHTS; this.gain = app.sim.gain; this.noise = 0; this.bits = 32; this.sel = 0; this.tips = new Set(); this.hover = -1; this.best = 0; this.fewest = 32;
    this.work = new Float32Array(192); this.peak = 1; this.tab = "units"; this.at = 0; this.run = "clean"; this.named = new Set(); this.goals = { units: 0, training: 0, live: 0 }; this.plants = []; this.curve = []; this.pace = 4; this.spent = 0; this.done = new Set(); this.trial = null; this.result = null; this.wait = 0;
    this.build();
  }
  get goal() { return GOALS[this.tab][this.goals[this.tab]]; }
  get muted() { let n = 0; for (const g of this.gain) n += g === 0; return n; }
  get rank() { return LAB.rank[this.app.season]; } // how much the tree misses each unit, 0 the most; it differs by season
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
  async whole() { await this.fetch("trainer.js"); this.grow(lesson(this.target, this.app.season)); } // the other test: can it look after a finished tree?
  grow(tree) { // the standard test: one cell, 160 steps, measure
    const A = this.app; A.frozen = false; A.debris.clear(); A.tree.clear(); A.plant(tree); A.touched = A.t; this.result = null; this.trial = { from: A.sim.tick, tree: !!tree }; this.show();
  }
  restore() {
    const A = this.app; this.stop(); this.base = this.tab === "units" || !this.open ? WEIGHTS : this.base; this.gain.fill(1); this.noise = 0; this.bits = 32; this.apply();
    if (A.frozen || A.tree.count > 9000 || A.tree.count < 24) this.grow();
  }
  // --- training ---
  async fetch(src) { this.got ||= {}; return this.got[src] ||= new Promise((ok, no) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => { delete this.got[src]; no(new Error(src)); }; document.head.append(s); }); }
  async scrub(run, at, grow) { // put the network back to how it was at one point of one run
    const r = RUNS[run]; this.run = run; this.at = clamp(at, 0, r.steps.length - 1); this.verdict = null; this.show();
    if (!r.weights) { await this.fetch(`run-${run}.js`); if (this.run !== run) return; }
    if (!r.numbers) {
      const h = new Uint16Array(Uint8Array.from(atob(r.weights), c => c.charCodeAt(0)).buffer), f = r.numbers = new Float32Array(h.length); r.weights = "read";
      for (let i = 0; i < h.length; i++) { const e = h[i] >> 10 & 31, m = h[i] & 1023; f[i] = (h[i] >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : m * 2 ** -24); }
    }
    const n = WEIGHTS.length; this.base = r.numbers.subarray(this.at * n, (this.at + 1) * n); this.apply(); if (grow) this.grow();
  }
  play() { if (this.playing) return this.stop(); this.playing = true; this.scrub(this.run, this.at >= RUNS[this.run].steps.length - 1 ? 0 : this.at, true); }
  stop() { this.playing = this.learning = false; this.rest = 0; }
  // --- training it here ---
  hurt(kind) { // switch units off, forget any earlier training, and show what the damage does
    this.stop(); this.wound = kind; this.base = WEIGHTS; this.season = this.app.season; this.plants = []; this.curve = []; this.spent = 0; this.coach?.end(); this.coach = null; this.trouble = "";
    for (let u = 0; u < 192; u++) this.gain[u] = kind === "mine" ? this.mine[u] : +!(kind === "key" ? LAB.wound.includes(u) : this.rank[u] >= (kind === "half" ? 96 : 144));
    this.apply(); this.grow();
  }
  async learn() { // keep training until told to stop; every few seconds tick() plants a tree from the newest weights
    if (this.learning) { this.stop(); this.graft(); return this.show(); }
    this.learning = true; this.trouble = ""; this.show(); const season = this.season, into = 18624 + season * 192;
    if (!this.coach) {
      const T = await Trainer.start(); if (!T) { this.learning = false; this.trouble = "Training needs WebGPU, which is not available here. Current Chrome, Edge and Safari on a computer have it."; return this.show(); }
      if (!this.learning) return T.end(); const w = WEIGHTS.slice(0, NUMS); for (let i = 0; i < 192; i++) w[18432 + i] += WEIGHTS[into + i]; // one season, so it folds into the bias
      T.begin({ goal: lesson(this.target, season), w, gain: this.gain }); this.coach = T;
    }
    const T = this.coach; let bad = 0;
    try {
      while (this.learning && this.coach === T) {
        if (document.hidden) { await new Promise(ok => setTimeout(ok, 300)); continue; }
        const t = performance.now(), { error, skipped } = await T.update(RATES[this.pace]); if (this.coach !== T) return; this.spent += (performance.now() - t) / 1000; this.curve.push(Math.min(error, 9));
        if (skipped && ++bad > 8) { this.stop(); this.trouble = "The numbers blew up. Break it again and try a lower learning rate."; }
      }
    } catch { if (this.coach === T) { this.stop(); this.coach = null; this.trouble = "The graphics chip was reset, so this training is lost. Press Start training to begin again."; this.curve = []; this.plants.length = 1; } }
    this.show();
  }
  graft() { // put the trained weights into the living tree and grow it from a seed
    if (!this.coach) return; const w = WEIGHTS.slice(), into = 18624 + this.season * 192; w.set(this.coach.mean); for (let i = 0; i < 192; i++) w[18432 + i] -= WEIGHTS[into + i];
    this.base = w; this.apply(); this.grow(); this.trial.n = this.curve.length;
  }
  graph() { // the practice error of every update, and how each planted tree turned out
    const n = this.curve.length, N = Math.max(300, Math.ceil(n / 100) * 100), top = 2.4, W = 376, H = 150, X = i => 22 + i / N * (W - 32), Y = e => 8 + (1 - Math.min(e, top) / top) * (H - 30), goal = this.goal, line = Y(limit(goal.under)), last = this.plants[this.plants.length - 1];
    let ema = 0, d = ""; const every = Math.max(1, Math.floor(n / 180)); this.curve.forEach((e, i) => { ema = i ? ema + (Math.min(e, 3) - ema) * .1 : Math.min(e, 3); if (i % every === 0) d += `${d ? "L" : "M"}${X(i + 1).toFixed(1)} ${Y(ema).toFixed(1)}`; });
    this.say("live-chart", `<g class="grid">${AXIS(W, Y)}${[0, .5, 1].map(f => `<text x="${X(f * N)}" y="${H - 5}" text-anchor="${["start", "middle", "end"][f * 2]}">${f * N}${f ? "" : " updates"}</text>`).join("")}</g>
      <path class="aim" d="M22 ${line}H${W - 10}"/><text x="${W - 10}" y="${line + 14}" text-anchor="end">goal ${limit(goal.under).toFixed(2)}</text>
      <path class="ref" d="${d}"/><path class="now" d="${this.plants.map((p, i) => `${i ? "L" : "M"}${X(p.n).toFixed(1)} ${Y(p.e).toFixed(1)}`).join("")}"/>${this.plants.map((p, i, a) => `<circle class="dot" cx="${X(p.n)}" cy="${Y(p.e)}" r="${i === a.length - 1 ? 7 : 4.5}"/>`).join("")}`);
    this.say("live-at", this.trouble || (n ? `<b>${n} updates</b> in ${Math.round(this.spent)} s. ${last && last.n ? `Last tree planted: error ${last.e > 99 ? "99+" : last.e.toFixed(2)}.` : "Planting a tree soon."}` : "Dots: planted trees. Faint line: error in practice."));
  }
  deal() { // hide a run the visitor has not named yet
    const left = ["hot", "cold", "old", "fence"].filter(k => RUNS[k] && !this.named.has(k)); if (!left.length) return;
    this.secret = left[Math.floor(Math.random() * left.length)]; this.scrub(this.secret, 99, true);
  }
  guess(k) {
    this.stop(); if (k !== this.secret) { this.verdict = `Not that one. ${STORY[this.secret].clue}`; return this.show(); }
    this.named.add(k); const said = `Yes: ${STORY[k].name.toLowerCase()}. ${STORY[k].why} ${this.named.size < 4 ? "Here is another." : ""}`; this.deal(); this.verdict = said; this.show();
  }
  async turn(tab) { // switch between taking it apart and watching it learn
    this.stop(); if (tab === "training") await this.fetch("training.js"); if (tab === "live") await this.fetch("trainer.js");
    const brought = this.tab === "units" && tab === "live" && this.muted > 0;
    if (brought) { this.mine = this.gain.map(g => +(g !== 0)); WOUNDS.mine = `Yours (${this.muted})`; }
    if (tab !== "live") { this.coach?.end(); this.coach = null; }
    this.tab = tab; this.gain.fill(1); this.noise = 0; this.bits = 32; this.touchedUnit = false; for (const k of TABS) { $("lab-" + k).hidden = k !== tab; $("tab-" + k).setAttribute("aria-selected", k === tab); $("tab-" + k).tabIndex = k === tab ? 0 : -1; }
    if (tab === "units") { this.base = WEIGHTS; this.apply(); if (this.app.frozen || this.app.tree.count > 9000 || this.app.tree.count < 3000) this.grow(); }
    else if (tab === "live") this.hurt(brought ? "mine" : this.goal.wound);
    else if (this.goal.enter) this.goal.enter(this); else this.scrub("clean", this.at || Math.floor(RUNS.clean.steps.length / 2), true);
  }
  chart() {
    const r = RUNS[this.run], good = RUNS.clean, s = this.app.season, N = good.steps.length - 1, top = 2.4, W = 376, H = 150, X = i => 22 + i / N * (W - 32), Y = e => 8 + (1 - Math.min(e, top) / top) * (H - 30);
    const line = q => q.error.map((e, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(e[s]).toFixed(1)}`).join(""), other = this.run !== "clean", at = this.at, e = r.error[at][s], end = r.error[r.error.length - 1][s];
    const mid = good.steps.indexOf(1000), ticks = [0, 100, 1000, good.steps[N]].map(v => good.steps.indexOf(v)).filter((v, i, a) => v >= 0 && a.indexOf(v) === i);
    const tick = ticks.map((i, k) => `<text x="${X(i)}" y="${H - 5}" text-anchor="${i === 0 ? "start" : i === N ? "end" : "middle"}">${good.steps[i].toLocaleString("en-US")}${k === 0 ? " steps" : ""}</text>`).join("");
    this.say("lab-chart", `<g class="grid">${AXIS(W, Y)}${tick}</g>
      ${other ? `<path class="ref" d="${line(good)}"/><text class="name" x="${X(mid) + 9}" y="${Y(good.error[mid][s]) - 3}">good run</text>` : ""}
      <path class="now" d="${line(r)}"/>${this.ghost >= 0 && this.ghost !== at && r.steps[this.ghost] !== undefined ? `<circle class="ghost" cx="${X(this.ghost)}" cy="${Y(r.error[this.ghost][s])}" r="5"/>` : ""}
      <path class="hair" d="M${X(at)} 8V${H - 22}"/><circle class="dot" cx="${X(at)}" cy="${Y(e)}" r="7"/>`);
    const i = this.ghost >= 0 && r.steps[this.ghost] !== undefined ? this.ghost : at; this.say("lab-at", `<b>Step ${r.steps[i].toLocaleString("en-US")}</b>: grown from a seed, error ${r.error[i][s] > 99 ? "99+" : r.error[i][s].toFixed(2)}`);
    const scrub = $("lab-scrub"); scrub.max = N; scrub.value = at; scrub.setAttribute("aria-valuetext", `Step ${r.steps[at]}, error ${e.toFixed(2)}`);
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
      if (this.tab === "units") S.probe(cells); if (!A.signals && S.signals < .02) this.err = this.error(); this.show();
    }
    if (this.tab === "live" && this.season !== A.season) this.hurt(this.wound); // one season at a time: a new one starts over
    if (this.trial) {
      A.rate = this.playing || this.learning ? 60 : 40;
      if (this.progress >= 1 && S.signals < .02 || this.tab === "live" && A.tree.count > 26000) {
        if (this.tab === "live") this.plants.push({ n: this.trial.n || 0, e: this.error() }); this.result = this.trial.tree ? null : { error: this.error(), cells: A.tree.count, muted: this.muted, bits: this.bits, plain: this.plain }; this.trial = null; this.show(); }
    } else A.rate = A.t - A.touched < 20 ? 18 : 10;
    if (this.learning && this.coach && !this.trial && (this.rest += dt) > .5 && this.curve.length - (this.plants[this.plants.length - 1]?.n ?? 0) >= 15) { this.rest = 0; A.frozen = false; this.graft(); }
    if (this.playing && !this.trial && (this.rest += dt) > .9) { this.rest = 0; if (this.at < RUNS[this.run].steps.length - 1) this.scrub(this.run, this.at + 1, true); else { this.stop(); this.show(); } }
    if (!A.frozen && A.tree.count > 26000) { A.frozen = true; this.trial = null; this.show(); } // enough: every cell costs time
    if (this.tab === "units") this.draw();
  }
  draw() {
    const c = this.grid, g = c.getContext("2d"), dpr = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = c.clientHeight, k = W / COLS; if (!W) return;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    let top = 0; for (const v of this.work) top = Math.max(top, v); this.peak += (Math.max(top, 1e-4) - this.peak) * .1;
    const css = getComputedStyle(document.documentElement), text = css.getPropertyValue("--bg"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); g.lineWidth = 1.5; g.strokeStyle = text;
    const tip = this.tips.has(this.goal) && this.goal.hint;
    for (let u = 0; u < 192; u++) {
      const x = (u % COLS + .5) * k, y = (Math.floor(u / COLS) + .5) * k, off = this.gain[u] === 0, r = k * (.11 + .33 * Math.sqrt(clamp(this.work[u] / this.peak, 0, 1)));
      g.beginPath(); g.arc(x, y, off ? k * .16 : r, 0, 7); g.globalAlpha = off ? .75 : 1;
      const dim = tip && !tip(this.rank[u]) ? .2 : 1; g.globalAlpha *= dim;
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
    const A = this.app, G = this.goal, list = GOALS[this.tab], n = list.indexOf(G), [p, won, msg] = G.check(this); if (won) this.done.add(G);
    const done = this.done.has(G);
    this.say("lab-goal", `<small>Goal ${n + 1} of ${list.length}</small><h3>${G.name}</h3><p>${done ? G.won : G.text}</p>`);
    $("lab-bar").style.transform = `scaleX(${done ? 1 : clamp(p, 0, 1)})`; this.say("lab-state", this.learning ? `Training${this.curve.length ? "" : " soon"}. ${msg.startsWith("Best") ? msg : ""}` : A.frozen ? "Stopped: the tray is full." : this.trial && this.progress >= 1 && A.signals ? "Turn the signals off to measure this tree." : this.trial ? `${this.trial.tree ? "Holding" : "Growing"}: step ${Math.round(this.progress * TRIAL)} of ${TRIAL}` : done && G.name !== "Prune the network" ? "Done" : msg);
    $("lab-next").textContent = n === list.length - 1 ? "First goal" : "Next goal"; $("lab-next").classList.toggle("go", done);
    this.say("lab-err", this.err === undefined ? "…" : this.err > 99 ? "99+" : this.err.toFixed(2)); this.say("lab-cells", A.tree.count.toLocaleString("en-US"));
    $("lab-hint").hidden = !G.hint || done; $("lab-hint").setAttribute("aria-pressed", this.tips.has(G));
    if (this.tab === "training") {
      this.chart(); const game = G.enter && !done; $("lab-play").textContent = this.playing ? "Stop" : "Play";
      for (const b of $("lab-runs").children) { b.hidden = !RUNS[b.value] || game && b.value === "clean"; b.setAttribute("aria-pressed", !game && b.value === this.run); }
      this.say("lab-run", this.verdict || (game ? "What was changed?" : STORY[this.run].text)); return;
    }
    if (this.tab === "live") {
      this.graph(); const go = $("live-go"); go.textContent = this.learning ? "Stop" : this.curve.length ? "Keep training" : "Start training"; $("live-again").disabled = !this.curve.length;
      for (const b of $("live-cuts").children) { b.hidden = !WOUNDS[b.value]; if (WOUNDS[b.value] && b.textContent !== WOUNDS[b.value]) b.textContent = WOUNDS[b.value]; b.setAttribute("aria-pressed", b.value === this.wound); }
      $("live-rate").value = this.pace; $("live-rate").setAttribute("aria-valuetext", RATES[this.pace].toFixed(5).replace(/0+$/, "")); this.say("live-rate-v", RATES[this.pace].toFixed(5).replace(/0+$/, "")); return;
    }
    this.say("lab-unit", this.hover >= 0 || this.touchedUnit ? this.about(this.shownUnit) : this.near ? "The dots now show how hard each unit works <b>where you are pointing</b>." : "Bigger dots are working harder. Click one to mute it, or point at the tree to see which units work there.");
    const u = this.sel, gain = $("lab-gain"); if (document.activeElement !== gain || +gain.value !== this.gain[u]) gain.value = this.gain[u]; this.say("lab-gain-v", this.gain[u].toFixed(1) + "×"); this.say("lab-gain-l", `Strength of unit ${u + 1}`);
    $("lab-noise").value = NOISE.indexOf(this.noise); this.say("lab-noise-v", Math.round(this.noise * 100) + "%"); $("lab-bits").value = BITS.indexOf(this.bits); this.say("lab-bits-v", this.bits + " bits");
    $("lab-reset").disabled = this.plain && !this.muted;
  }
  build() {
    const el = document.createElement("aside"); el.id = "lab"; el.hidden = true; el.setAttribute("aria-label", "Lab");
    el.innerHTML = `
      <div class="top"><div role="tablist" aria-label="Lab"><button type="button" role="tab" id="tab-units" aria-controls="lab-units" aria-selected="true">Take it apart</button><button type="button" role="tab" id="tab-training" aria-controls="lab-training" aria-selected="false" tabindex="-1">Watch it learn</button><button type="button" role="tab" id="tab-live" aria-controls="lab-live" aria-selected="false" tabindex="-1">Train it</button></div><button type="button" id="lab-close" aria-label="Close the lab"><svg viewBox="0 0 14 14" aria-hidden="true"><path d="M2 2l10 10M12 2L2 12"/></svg></button></div>
      <div class="goal"><div class="turn"><button type="button" id="lab-hint">Hint</button><button type="button" id="lab-next"></button></div><div id="lab-goal" aria-live="polite"></div><div class="bar"><i id="lab-bar"></i></div><div class="read"><p id="lab-state"></p><dl><div><dt>Error</dt><dd id="lab-err"></dd></div><div><dt>Cells</dt><dd id="lab-cells"></dd></div></dl></div></div>
      <section id="lab-units" role="tabpanel" aria-labelledby="tab-units"><canvas id="lab-grid" tabindex="0" role="application" aria-label="The 192 hidden units. Arrow keys move, Enter mutes or unmutes."></canvas>
      <p id="lab-unit" aria-live="polite"></p>
      <div class="knobs">
        <label for="lab-gain" id="lab-gain-l"></label><input type="range" id="lab-gain" min="0" max="3" step="0.1"><output id="lab-gain-v"></output>
        <label for="lab-noise">Noise in the weights</label><input type="range" id="lab-noise" min="0" max="${NOISE.length - 1}" step="1"><output id="lab-noise-v"></output>
        <label for="lab-bits">Rounding</label><input type="range" id="lab-bits" min="0" max="${BITS.length - 1}" step="1"><output id="lab-bits-v"></output>
      </div>
      <div class="acts"><button type="button" id="lab-grow">Grow from a seed</button><button type="button" id="lab-reset">Put it all back</button></div></section>
      <section id="lab-training" role="tabpanel" aria-labelledby="tab-training" hidden>
        <div class="plot"><svg id="lab-chart" viewBox="0 0 376 150" aria-hidden="true"></svg><input type="range" id="lab-scrub" min="0" step="1" aria-label="Point in training"></div>
        <p id="lab-at"></p>
        <div id="lab-runs" class="picks" role="group" aria-label="Training run">${Object.entries(STORY).map(([k, v]) => `<button type="button" value="${k}">${v.name}</button>`).join("")}</div>
        <p id="lab-run" aria-live="polite"></p>
        <div class="acts"><button type="button" id="lab-again" class="go">From a seed</button><button type="button" id="lab-whole">From a grown tree</button><button type="button" id="lab-play"></button></div>
      </section>
      <section id="lab-live" role="tabpanel" aria-labelledby="tab-live" hidden>
        <div class="plot"><svg id="live-chart" viewBox="0 0 376 150" role="img" aria-label="Error while training"></svg></div>
        <p id="live-at" aria-live="polite"></p>
        <div class="knobs"><label for="live-rate">Learning rate</label><input type="range" id="live-rate" min="0" max="${RATES.length - 1}" step="1"><output id="live-rate-v"></output></div>
        <p id="live-how">One update: run a tree for 12 to 20 steps, compare it with the target, trace the error back through every step, and nudge all ${(18624).toLocaleString("en-US")} numbers to shrink it. The learning rate is the size of the nudge.</p>
        <p id="live-off">Switched off</p><div id="live-cuts" class="picks" role="group" aria-labelledby="live-off">${Object.keys(WOUNDS).map(k => `<button type="button" value="${k}"></button>`).join("")}</div>
        <div class="acts"><button type="button" id="live-go" class="go"></button><button type="button" id="live-again">Break it again</button></div>
      </section>`;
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
    $("lab-next").addEventListener("click", () => { this.stop(); this.goals[this.tab] = (this.goals[this.tab] + 1) % GOALS[this.tab].length; this.result = null; this.verdict = null; if (this.goal.enter && (this.tab === "live" || !this.done.has(this.goal))) this.goal.enter(this); else if (this.tab === "training") this.scrub("clean", this.at, true); this.show(); });
    for (const k of TABS) $("tab-" + k).addEventListener("click", () => k !== this.tab && this.turn(k));
    el.querySelector("[role=tablist]").addEventListener("keydown", e => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") { const k = TABS[(TABS.indexOf(this.tab) + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length]; this.turn(k).then(() => $("tab-" + k).focus()); } });
    const bar = $("lab-scrub"); bar.addEventListener("input", () => { this.stop(); this.ghost = -1; this.scrub(this.run, +bar.value, false); }); bar.addEventListener("change", () => this.scrub(this.run, this.at, true));
    bar.addEventListener("pointermove", e => { const r = bar.getBoundingClientRect(); this.ghost = e.buttons || e.pointerType !== "mouse" ? -1 : Math.round(clamp((e.clientX - r.left - 10) / (r.width - 20), 0, 1) * +bar.max); this.show(); }); bar.addEventListener("pointerleave", () => { this.ghost = -1; this.show(); });
    $("lab-runs").addEventListener("click", e => { const k = e.target.value; if (!k) return; this.stop(); if (this.goal.enter && !this.done.has(this.goal)) this.guess(k); else this.scrub(k, Math.min(this.at, RUNS[k].steps.length - 1), true); });
    $("lab-again").addEventListener("click", () => { this.stop(); this.grow(); }); $("lab-whole").addEventListener("click", () => { this.stop(); this.whole(); }); $("lab-play").addEventListener("click", () => { this.play(); this.show(); });
    $("live-go").addEventListener("click", () => this.learn()); $("live-again").addEventListener("click", () => this.hurt(this.wound)); $("live-rate").addEventListener("input", e => { this.pace = +e.target.value; this.show(); });
    $("live-cuts").addEventListener("click", e => e.target.value && this.hurt(e.target.value));
    $("lab-close").addEventListener("click", () => this.toggle(false));
    $("lab-hint").addEventListener("click", () => { this.tips[this.tips.has(this.goal) ? "delete" : "add"](this.goal); this.show(); });
    canvas.addEventListener("pointermove", e => { this.touchedUnit = false; this.point = [e.clientX / innerWidth * this.app.view.w, (1 - e.clientY / innerHeight) * this.app.view.h]; }); canvas.addEventListener("pointerleave", () => this.point = null);
  }
  async toggle(on = !this.open) {
    if (on && !this.target) { await this.fetch("labdata.js"); this.unpack(); }
    this.open = on; this.el.hidden = !on; document.body.classList.toggle("lab", on); $("lab-open").setAttribute("aria-expanded", on);
    if (on) await this.turn(this.tab); else { this.restore(); this.coach?.end(); this.coach = null; this.app.rate = 10; $("lab-open").focus({ focusVisible: false }); }
    dispatchEvent(new Event("resize"));
  }
}
