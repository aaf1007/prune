// The film, scripted against the same App the page runs. Injected into index.html?film by shoot.js.
const FPS = 60, TALL = innerHeight > innerWidth, KEY = (pts, t) => { // smooth keyframes
  if (t <= pts[0][0]) return pts[0][1]; for (let i = 1; i < pts.length; i++) if (t < pts[i][0]) return mix(pts[i - 1][1], pts[i][1], smooth(pts[i - 1][0], pts[i][0], t)); return pts[pts.length - 1][1];
};
const CUTS = [ // start, duration, from, to (screen fractions of the frame's short side around the centre, y up)
  { t: 1.0, d: .13, a: [-.42, -.045], b: [.46, -.115] },
  { t: 10.6, d: .11, a: [-.10, .40], b: [-.16, -.10] },
  { t: 14.9, d: .15, a: [-.50, -.12], b: [.50, .30] },
];
const SEASON = [[8.6, 1], [12.9, 2], [18.6, 3], [27.2, 0]], SIGNALS = [22.6, 26.6], END = 32.5;
const LINES = [
  [.25, 3.9, "This bonsai is<br>a neural network."], [4.2, 8.3, "Cut it and it<br>grows back."],
  [8.9, 12.6, "One tiny network,<br>19,392 numbers."], [13.2, 18.2, "Every cell runs it.<br>Each sees only<br>its neighbours."],
  [18.9, 22.3, "The season is<br>one more input."], [22.9, 26.5, "These signals tell<br>each cell where it is."], [28.6, 99, "<b>Prune</b>"],
];
const style = document.createElement("style");
style.textContent = `#say{position:fixed;font-weight:900;line-height:1.06;letter-spacing:-.03em;color:var(--ink);${TALL ? "left:0;width:100%;top:9vh;text-align:center;font-size:9.4vw" : "left:5vw;top:8.5vh;font-size:4vw"}}#say b{font-size:${TALL ? "24vw" : "11vw"};letter-spacing:-.05em;line-height:.85;font-weight:900}`;
document.head.append(style); const say = document.body.appendChild(document.createElement("div")); say.id = "say";
const audio = []; // [time, kind, data]

function setup(ss) {
  const A = PRUNE; canvas.width = innerWidth * ss; canvas.height = innerHeight * ss; A.view.resize(canvas.width, canvas.height);
  A.rate = 30; for (let i = 0; i < 260; i++) A.advance(1 / 30, true); // start from a grown tree
  A.debris.clear(); A.debris.hits.length = 0; A.debris.seed = 11; A.debris.time = 0; A.t = 0; A.changed = -99; A.planted = 0; A.lastCut = 0; A.buds = 0;
  return document.fonts.load('900 40px "Zen Maru Gothic"').then(() => document.fonts.ready).then(() => A.tree.count);
}
function shot(f) {
  const A = PRUNE, t = f / FPS, S = Math.min(A.view.w, A.view.h), at = p => [A.view.w * (1 + A.shift) / 2 + p[0] * S, A.view.h / 2 + p[1] * S];
  A.az = KEY([[0, .22], [4, .34], [8.5, .62], [12.8, .30], [18.5, -.12], [22.6, .25], [27, .85], [END, 1.25]], t);
  A.el = KEY([[0, .13], [3, .17], [8.5, .11], [13, .2], [18.5, .1], [22.6, .16], [27, .24], [END, .13]], t);
  A.zoom = KEY([[0, .97], [1, .95], [3.4, 1.02], [8.4, .93], [12.8, 1.0], [15.5, 1.04], [18.4, .96], [22.6, .84], [26.5, .74], [28.4, 1.0], [END, 1.03]], t) * (TALL ? 1.0 : 1);
  A.aim = KEY([[0, 14.4], [2, 12.5], [8, 14.6], [22.6, 16], [26.5, 19], [28.4, 14.4]], t);
  A.shift = TALL ? 0 : .19;
  A.cam = A.camera(A.view.w, A.view.h);
  for (const [s, k] of SEASON) if (t >= s && t < s + 1 / FPS - 1e-6) A.setSeason(k);
  A.signals = t > SIGNALS[0] && t < SIGNALS[1] ? 1 : 0;
  A.rate = KEY([[0, 14], [1.4, 1], [2.5, 1], [3.1, 11], [6, 12], [8.2, 22], [14.8, 22], [15.3, 9], [18, 12], [18.6, 24]], t); // wait for the crash, then let the regrowth be seen
  for (const c of CUTS) {
    const u = (t - c.t) / c.d, du = 1 / FPS / c.d; if (u < 0 || u > 1 + du) continue;
    for (let q = 0; q < 4; q++) { // several sub-strokes per frame keep the blade continuous
      const v = clamp(u - du + du * (q + 1) / 4, 0, 1), first = u < du * .99 && q === 0;
      if (A.slash(...at([mix(c.a[0], c.b[0], v), mix(c.a[1], c.b[1], v)]), first) && !c.done) { c.done = 1; audio.push([t, "snip", 0]); }
    }
    if (u + du > 1) A.stroke = null;
  }
  A.advance(1 / FPS, true); A.frame();
  for (const h of A.debris.hits) audio.push([t, "hit", { ...h }]); A.debris.hits.length = 0;
  if (A.buds > 60) { A.buds = 0; audio.push([t, "bud", clamp(A.tree.count / 5800, 0, 1) * .85 + (f * 7 % 13) / 90]); }
  const L = LOOKS[A.season]; document.documentElement.style.setProperty("--ink", L.ink);
  const l = LINES.find(l => t >= l[0] && t < l[1]); const html = l ? l[2] : ""; if (say.dataset.t !== html) { say.dataset.t = html; say.innerHTML = html; }
  say.style.opacity = l ? smooth(l[0], l[0] + .18, t) * (1 - smooth(l[1] - .16, l[1], t)) : 0;
  return A.tree.count;
}
async function soundtrack(seconds) { // same synthesiser, rendered offline to 16-bit stereo
  const ctx = new OfflineAudioContext(2, 48000 * seconds, 48000), s = new Sound(ctx);
  for (const [t, kind, d] of audio) kind === "hit" ? s.hit(t, d) : kind === "snip" ? s.snip(t, 0) : s.bud(t, d, Math.sin(t * 9) * .5);
  const b = await ctx.startRendering(), L = b.getChannelData(0), R = b.getChannelData(1), o = new Int16Array(b.length * 2); let peak = 0;
  for (let i = 0; i < b.length; i++) { peak = Math.max(peak, Math.abs(L[i]), Math.abs(R[i])); o[i * 2] = clamp(L[i], -1, 1) * 32767; o[i * 2 + 1] = clamp(R[i], -1, 1) * 32767; }
  let bin = ""; const u = new Uint8Array(o.buffer); for (let i = 0; i < u.length; i += 32768) bin += String.fromCharCode(...u.subarray(i, i + 32768));
  return { pcm: btoa(bin), peak, events: audio.length };
}
