// Everything heard is synthesised from what the physics does. The same voices run live and in an offline render.
class Sound {
  constructor(ctx) {
    this.ctx = ctx; const n = ctx.sampleRate;
    this.out = ctx.createGain(); this.out.gain.value = .9;
    const lim = ctx.createDynamicsCompressor(); lim.threshold.value = -14; lim.ratio.value = 6; this.out.connect(lim); lim.connect(ctx.destination);
    this.noise = ctx.createBuffer(1, n, n); const d = this.noise.getChannelData(0); let s = 1; for (let i = 0; i < n; i++) { s = (s * 16807) % 2147483647; d[i] = s / 1073741823.5 - 1; }
    const len = Math.floor(n * .7), ir = ctx.createBuffer(2, len, n); // a small, soft room
    for (let c = 0; c < 2; c++) { const q = ir.getChannelData(c); let lp = 0; for (let i = 0; i < len; i++) { lp += (d[(i * (c ? 7 : 3) + c * 991) % n] - lp) * .35; q[i] = lp * Math.exp(-i / n * 9) * .5; } }
    this.room = ctx.createConvolver(); this.room.buffer = ir; const wet = ctx.createGain(); wet.gain.value = .35; this.room.connect(wet); wet.connect(this.out);
    this.budget = 0; this.last = 0;
  }
  voice(t, dur, gain, pan, make) {
    const g = this.ctx.createGain(), p = this.ctx.createStereoPanner(); p.pan.value = clamp(pan, -.8, .8);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(gain, t + .0015); g.gain.exponentialRampToValueAtTime(gain * .001, t + dur);
    make(g); g.connect(p); p.connect(this.out); p.connect(this.room);
  }
  tone(t, f0, f1, dur, gain, pan) { this.voice(t, dur, gain, pan, g => { const o = this.ctx.createOscillator(); o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(f1, t + dur); o.connect(g); o.start(t); o.stop(t + dur); }); }
  hiss(t, type, f, q, dur, gain, pan) { this.voice(t, dur, gain, pan, g => { const s = this.ctx.createBufferSource(), b = this.ctx.createBiquadFilter(); s.buffer = this.noise; b.type = type; b.frequency.value = f; b.Q.value = q; s.connect(b); b.connect(g); s.start(t, Math.random() * .8); s.stop(t + dur); }); }
  hit(t, h) {
    const pan = h.x / 45;
    if (h.size > 12) {
      const g = clamp(h.size / 1500, .12, 1) * clamp(h.v / 45, .3, 1);
      this.tone(t, 150, 52, .28, .8 * g, pan); this.hiss(t, "lowpass", 700, .7, .12, .55 * g, pan); this.hiss(t, "bandpass", 1900, 1, .05, .3 * g, pan);
    } else {
      if (t - this.last > .1) this.budget = 6; this.last = Math.max(this.last, t); // a rattle, not a wall of noise
      if (this.budget <= 0) { if (Math.random() < .12) this.budget = 2; return; } this.budget -= .6;
      const g = clamp(h.v / 42, .05, 1) ** 1.4, f = 1500 + Math.random() * 1900; // small dry wooden bead
      this.tone(t + Math.random() * .014, f, f * .93, .028 + Math.random() * .02, .14 * g, pan); this.hiss(t, "bandpass", f * 1.7, 2.5, .012, .2 * g, pan);
    }
  }
  snip(t, pan) { this.hiss(t, "bandpass", 5200, 1.2, .05, .32, pan); this.tone(t, 3100, 2500, .04, .06, pan); this.hiss(t + .055, "highpass", 3800, .8, .035, .3, pan); this.tone(t + .057, 4300, 4100, .07, .045, pan); }
  bud(t, h, pan) { const f = [392, 440, 523.25, 587.33, 698.46, 784, 880, 1046.5][clamp(Math.floor(h * 8), 0, 7)]; this.tone(t, f, f * .995, .16, .018, pan); this.tone(t, f * 3.01, f * 3, .05, .006, pan); }
}
