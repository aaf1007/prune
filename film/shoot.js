// node shoot.js wide|tall [startSec endSec]   renders ../media/prune-wide.mp4 or prune-tall.mp4, frame by frame
// node shoot.js wide stills 1.4,3,7           saves single frames instead
const { chromium } = require("playwright-core"), { spawn } = require("child_process"), fs = require("fs"), http = require("http"), path = require("path");
const [kind = "wide", a, b] = process.argv.slice(2), [W, H] = kind === "tall" ? [1080, 1920] : [1920, 1080], web = path.join(__dirname, "../web"), media = path.join(__dirname, "../media");
const stills = a === "stills" ? b.split(",").map(Number) : null, T1 = stills ? Math.max(...stills) + .02 : +(b || 32.5), T0 = stills ? 0 : +(a || 0);
(async () => {
  const srv = http.createServer((q, s) => fs.readFile(path.join(web, q.url.split("?")[0] === "/" ? "index.html" : q.url.split("?")[0]), (e, d) => { s.writeHead(e ? 404 : 200, { "content-type": q.url.endsWith(".js") ? "text/javascript" : "text/html" }); s.end(d); }));
  await new Promise(r => srv.listen(0, "127.0.0.1", r));
  const br = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const page = await br.newPage({ viewport: { width: W, height: H } });
  page.on("console", m => console.log("page:", m.text().slice(0, 600))); page.on("pageerror", e => { console.log("page error:", e.message); process.exit(1); });
  await page.goto(`http://127.0.0.1:${srv.address().port}/?film`); await page.addScriptTag({ path: path.join(__dirname, "timeline.js") });
  console.log("grown to", await page.evaluate(ss => setup(ss), stills ? 1.5 : 2), "cells");
  const out = path.join(media, `prune-${kind}`), N = Math.round(T1 * 60);
  const ff = stills ? null : spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-framerate", "60", "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709", out + ".silent.mp4"], { stdio: ["pipe", "inherit", "inherit"] });
  const t0 = Date.now();
  for (let f = 0; f < N; f++) {
    const n = await page.evaluate(f => shot(f), f);
    if (stills ? stills.some(s => Math.round(s * 60) === f) : f >= T0 * 60) {
      const jpg = await page.screenshot({ type: "jpeg", quality: 97 });
      if (stills) fs.writeFileSync(path.join(media, `still-${kind}-${(f / 60).toFixed(1)}.jpg`), jpg);
      else if (!ff.stdin.write(jpg)) await new Promise(r => ff.stdin.once("drain", r));
    }
    if (f % 120 === 0) console.log(`${(f / 60).toFixed(0)}s  ${n} cells  ${((Date.now() - t0) / 1000).toFixed(0)}s elapsed`);
  }
  if (!stills) {
    ff.stdin.end(); await new Promise(r => ff.on("close", r));
    const s = await page.evaluate(n => soundtrack(n), T1); fs.writeFileSync(out + ".pcm", Buffer.from(s.pcm, "base64")); console.log("audio events", s.events, "peak", s.peak.toFixed(2));
    await new Promise(r => spawn("ffmpeg", ["-v", "error", "-y", "-i", out + ".silent.mp4", "-ss", String(T0), "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", out + ".pcm", "-c:v", "copy", "-af", "volume=3,acompressor=threshold=0.05:ratio=5:attack=2:release=120:makeup=6,alimiter=limit=0.84:level=false", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", out + ".mp4"], { stdio: "inherit" }).on("close", r));
    fs.unlinkSync(out + ".silent.mp4"); fs.unlinkSync(out + ".pcm");
  }
  await br.close(); srv.close();
})();
