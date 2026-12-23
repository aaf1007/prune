// node poster.js   renders ../media/prune-poster.png: one tree grown by the network, taken through its four seasons
const { chromium } = require("playwright-core"), { execFileSync } = require("child_process"), fs = require("fs"), http = require("http"), path = require("path");
const web = path.join(__dirname, "../web"), media = path.join(__dirname, "../media"), W = 1200, H = 1500;
(async () => {
  const srv = http.createServer((q, s) => { const f = q.url.split("?")[0]; fs.readFile(path.join(web, f === "/" ? "index.html" : f), (e, d) => { s.writeHead(e ? 404 : 200, { "content-type": f.endsWith(".js") ? "text/javascript" : "text/html" }); s.end(d); }); });
  await new Promise(r => srv.listen(0, "127.0.0.1", r));
  const br = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"] });
  const page = await br.newPage({ viewport: { width: W, height: H } }), parts = [];
  page.on("pageerror", e => { console.log("page error:", e.message); process.exit(1); });
  await page.goto(`http://127.0.0.1:${srv.address().port}/?film`); await page.addScriptTag({ path: path.join(__dirname, "timeline.js") });
  await page.evaluate(() => setup(2));
  for (let s = 0; s < 4; s++) {
    console.log(["spring", "summer", "autumn", "winter"][s], await page.evaluate(s => {
      const A = PRUNE; if (s) { A.setSeason(s); A.rate = 30; for (let i = 0; i < 260; i++) A.advance(1 / 30, true); } // let the leaves turn and the last petals settle
      A.debris.clear(); A.shift = 0; A.az = .22; A.el = .13; A.zoom = 1.0; A.aim = 14.4; A.cam = A.camera(A.view.w, A.view.h); A.frame(); say.style.opacity = 0; return A.tree.count;
    }, s), "cells");
    parts.push(path.join(media, `.poster${s}.png`)); await page.screenshot({ path: parts[s] });
  }
  execFileSync("ffmpeg", ["-v", "error", "-y", ...parts.flatMap(p => ["-i", p]), "-filter_complex", "xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0", "-frames:v", "1", path.join(media, "prune-poster.png")]);
  parts.forEach(p => fs.unlinkSync(p)); await br.close(); srv.close();
})();
