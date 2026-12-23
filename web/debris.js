// What falls. A severed piece drops as one rigid body, crumbles from the point of impact,
// and its cells become loose beads that bounce off the tree, the pot, the ground and each other.
const GROUND = -7.0, GRAV = 74, MAXB = 9000, POT = { a: 16.4, b: 11.4, lip: 0.35, n: 4 };
const FREE = 0, HELD = 1, REST = 2, GONE = 3;

class Debris {
  constructor(tree) {
    this.tree = tree; this.n = 0; this.spare = []; this.awake = 0; this.chunks = []; this.time = 0; this.hits = []; this.seed = 7;
    const f = k => new Float32Array(MAXB * k);
    this.p = f(3); this.v = f(3); this.c = f(3); this.q = f(4); this.w = f(3); this.r = f(1); this.goalR = f(1);
    this.life = f(1); this.release = f(1); this.quiet = f(1); this.state = new Uint8Array(MAXB); this.petal = new Uint8Array(MAXB); this.struck = new Uint8Array(MAXB);
    this.HS = 1 << 14; this.head = new Int32Array(this.HS); this.next = new Int32Array(MAXB);
  }
  rnd() { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }
  add(cell, petal) {
    let i;
    if (this.spare.length) i = this.spare.pop();
    else if (this.n < MAXB) i = this.n++;
    else { this.evict = ((this.evict || 0) + 1) % MAXB; i = this.evict; for (const ch of this.chunks) ch.ids = ch.ids.filter(k => k !== i); }
    const t = this.tree, x = cell % GW, y = Math.floor(cell / GW) % GH, z = Math.floor(cell / (GW * GH));
    this.p[i * 3] = x - ORIGIN[0]; this.p[i * 3 + 1] = y - ORIGIN[1]; this.p[i * 3 + 2] = z - ORIGIN[2];
    this.v.fill(0, i * 3, i * 3 + 3); this.w.fill(0, i * 3, i * 3 + 3); this.q.set([0, 0, 0, 1], i * 4);
    for (let k = 0; k < 3; k++) this.c[i * 3 + k] = t.c[cell * 3 + k];
    this.r[i] = clamp(t.a[cell], .2, 1); this.goalR[i] = petal ? .62 + .2 * this.rnd() : .86 + .1 * this.rnd();
    this.life[i] = this.rnd() < .03 ? 1e9 : 5 + 15 * this.rnd() ** 1.5; this.quiet[i] = 0; this.state[i] = FREE; this.petal[i] = petal ? 1 : 0; this.struck[i] = 0;
    return i;
  }
  spray(cell, dir, speed) {
    const i = this.add(cell), k = i * 3;
    for (let a = 0; a < 3; a++) { this.v[k + a] = dir[a] * speed * (.4 + this.rnd()) + (this.rnd() - .5) * 9; this.w[k + a] = (this.rnd() - .5) * 16; }
    this.v[k + 1] += 5 + 6 * this.rnd();
  }
  shed(cell) {
    const i = this.add(cell, true), k = i * 3;
    for (let a = 0; a < 3; a++) { this.v[k + a] = (this.rnd() - .5) * 4; this.w[k + a] = (this.rnd() - .5) * 6; }
  }
  chunk(cells, pivot) {
    const ids = cells.map(c => this.add(c)), com = [0, 0, 0];
    for (const i of ids) for (let a = 0; a < 3; a++) com[a] += this.p[i * 3 + a] / ids.length;
    const off = new Float32Array(ids.length * 3); let rad = 1;
    ids.forEach((i, j) => {
      this.state[i] = HELD; this.release[i] = 1e9;
      let d = 0; for (let a = 0; a < 3; a++) { off[j * 3 + a] = this.p[i * 3 + a] - com[a]; d += off[j * 3 + a] ** 2; }
      rad = Math.max(rad, Math.sqrt(d));
    });
    // it tips over the cut: spin away from the point that was holding it
    const lean = [com[0] - pivot[0], 0, com[2] - pivot[2]], L = Math.hypot(lean[0], lean[2]);
    const d = L > .5 ? [lean[0] / L, 0, lean[2] / L] : V.norm([this.rnd() - .5, 0, this.rnd() - .5]);
    this.chunks.push({ ids, off, com, d, v: [d[0] * 9, 0, d[2] * 9], q: [0, 0, 0, 1], w: [0, 0, 0], tip: clamp(L / rad, .25, 1) * (ids.length > 900 ? 2.3 : 3.2), t: 0, hit: 0, size: cells.length });
  }
  spin(q, o, wx, wy, wz, dt) {
    const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3], h = dt * .5;
    q[o] += h * (wx * w + wy * z - wz * y); q[o + 1] += h * (wy * w + wz * x - wx * z); q[o + 2] += h * (wz * w + wx * y - wy * x); q[o + 3] -= h * (wx * x + wy * y + wz * z);
    const l = 1 / Math.hypot(q[o], q[o + 1], q[o + 2], q[o + 3]); for (let a = 0; a < 4; a++) q[o + a] *= l;
  }
  floor(x, z, r) { // height of the surface below a point, and whether it is over the pot
    const e = Math.pow(Math.abs(x) / (POT.a + r * .3), POT.n) + Math.pow(Math.abs(z) / (POT.b + r * .3), POT.n);
    return e < 1 ? POT.lip : GROUND;
  }
  update(dt) {
    this.time += dt; const { p, v, w, q, r } = this;
    const ease = 1 - Math.exp(-dt * 6); this.awake = 0;
    for (let i = 0; i < this.n; i++) {
      const s = this.state[i]; if (s === GONE) continue; if (s === FREE) this.awake++;
      if (s === REST) { // litter rots away within twenty seconds, and at once where the tree grows into it
        this.life[i] -= dt; const k = i * 3;
        if (this.life[i] < 0 || this.tree.at(p[k], p[k + 1], p[k + 2]) > .3) this.goalR[i] = 0;
        if (r[i] < .06 && this.goalR[i] === 0) { this.state[i] = GONE; r[i] = 0; this.spare.push(i); continue; }
      }
      r[i] += (this.goalR[i] - r[i]) * (this.goalR[i] ? ease : ease * .4);
    }
    for (const ch of this.chunks) this.moveChunk(ch, dt);
    this.chunks = this.chunks.filter(c => c.ids.length);
    const sub = this.awake > 2200 ? 1 : 2, h = dt / sub;
    for (let s = 0; s < sub; s++) this.relax(h);
  }
  moveChunk(ch, dt) {
    ch.t += dt;
    const slow = ch.hit ? Math.exp(-dt * 7) : 1;
    if (!ch.hit) {
      ch.v[1] -= GRAV * dt * smooth(0, .22, ch.t);
      const tq = ch.tip * dt * (ch.t < .8 ? 1.6 : 0); ch.w[0] += ch.d[2] * tq; ch.w[2] -= ch.d[0] * tq;
    }
    for (let a = 0; a < 3; a++) { ch.v[a] *= slow; ch.w[a] *= slow; ch.com[a] += ch.v[a] * dt; }
    this.spin(ch.q, 0, ch.w[0], ch.w[1], ch.w[2], dt);
    const [x, y, z, s] = ch.q, R = [1 - 2 * (y * y + z * z), 2 * (x * y - z * s), 2 * (x * z + y * s), 2 * (x * y + z * s), 1 - 2 * (x * x + z * z), 2 * (y * z - x * s), 2 * (x * z - y * s), 2 * (y * z + x * s), 1 - 2 * (x * x + y * y)];
    let deep = 0, at = -1, keep = 0;
    const m = ch.ids.length, impact = Math.hypot(...ch.v);
    for (let j = 0; j < m; j++) {
      const i = ch.ids[j], o = j * 3, X = ch.off[o], Y = ch.off[o + 1], Z = ch.off[o + 2], k = i * 3;
      const rx = R[0] * X + R[1] * Y + R[2] * Z, ry = R[3] * X + R[4] * Y + R[5] * Z, rz = R[6] * X + R[7] * Y + R[8] * Z;
      this.p[k] = ch.com[0] + rx; this.p[k + 1] = ch.com[1] + ry; this.p[k + 2] = ch.com[2] + rz;
      this.q.set(ch.q, i * 4);
      const fl = this.floor(this.p[k], this.p[k + 2], 1) + .45, under = fl - this.p[k + 1];
      let go = this.time > this.release[i];
      if (under > 0 && !(fl > 0 && this.p[k + 1] < -3)) { go = true; if (under > deep) { deep = under; at = i; } }
      else if (ch.t > .12 && this.tree.at(this.p[k], this.p[k + 1], this.p[k + 2]) > .5) go = true; // scraped off by a living branch
      if (go) {
        this.state[i] = FREE;
        const kick = ch.hit ? ch.kick : impact, s2 = kick * .16;
        this.v[k] = ch.v[0] * .5 + (ch.w[1] * rz - ch.w[2] * ry) + (this.rnd() - .5) * s2 * 2 + rx * kick * .012;
        this.v[k + 1] = Math.max(-18, ch.v[1] * .3) + (ch.w[2] * rx - ch.w[0] * rz) * .5 + this.rnd() * s2;
        this.v[k + 2] = ch.v[2] * .5 + (ch.w[0] * ry - ch.w[1] * rx) + (this.rnd() - .5) * s2 * 2 + rz * kick * .012;
        for (let a = 0; a < 3; a++) this.w[k + a] = (this.rnd() - .5) * 14;
      } else { ch.ids[keep] = i; ch.off.copyWithin(keep * 3, o, o + 3); keep++; }
    }
    ch.ids.length = keep;
    if (at >= 0 && !ch.hit) { // the crack runs outwards from the first contact
      ch.hit = 1; ch.kick = impact; this.hits.push({ t: this.time, v: impact, size: ch.size, x: this.p[at * 3] });
      const cx = this.p[at * 3], cy = this.p[at * 3 + 1], cz = this.p[at * 3 + 2];
      for (const i of ch.ids) this.release[i] = this.time + Math.hypot(this.p[i * 3] - cx, this.p[i * 3 + 1] - cy, this.p[i * 3 + 2] - cz) / 62 + this.rnd() * .09;
    }
  }
  key(x, y, z) { return ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & (this.HS - 1); }
  relax(h) {
    const { p, v, w, q, r, state, head, next } = this, fl = Math.floor;
    head.fill(-1);
    for (let i = 0; i < this.n; i++) { if (state[i] === HELD || state[i] === GONE) continue; const k = i * 3, c = this.key(fl(p[k]), fl(p[k + 1]), fl(p[k + 2])); next[i] = head[c]; head[c] = i; }
    for (let i = 0; i < this.n; i++) {
      if (state[i] !== FREE) continue;
      const k = i * 3, R = r[i] * .5; let touching = false;
      if (this.petal[i]) { // leaves drift
        const t = this.time * 3 + i; const drag = Math.exp(-h * 3.4);
        v[k] = v[k] * drag + Math.sin(t) * 16 * h; v[k + 2] = v[k + 2] * drag + Math.cos(t * .8) * 16 * h; v[k + 1] = v[k + 1] * drag - 46 * h;
      } else v[k + 1] -= GRAV * h;
      for (let a = 0; a < 3; a++) p[k + a] += v[k + a] * h;
      // beads
      const X = fl(p[k]), Y = fl(p[k + 1]), Z = fl(p[k + 2]);
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) {
        for (let j = head[this.key(X + a, Y + b, Z + c)]; j >= 0; j = next[j]) {
          if (j === i) continue; const m = j * 3;
          const dx = p[k] - p[m], dy = p[k + 1] - p[m + 1], dz = p[k + 2] - p[m + 2], D = (r[i] + r[j]) * .47, d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= D * D || d2 < 1e-6) continue;
          const d = Math.sqrt(d2), s = (D - d) / d * (state[j] === REST ? .8 : .42), nx = dx / d, ny = dy / d, nz = dz / d;
          p[k] += dx * s; p[k + 1] += dy * s; p[k + 2] += dz * s;
          const vn = v[k] * nx + v[k + 1] * ny + v[k + 2] * nz;
          if (vn < 0) { const J = -1.15 * vn; v[k] += nx * J; v[k + 1] += ny * J; v[k + 2] += nz * J; if (state[j] === FREE) { v[m] -= nx * J * .35; v[m + 1] -= ny * J * .35; v[m + 2] -= nz * J * .35; } }
          if (ny > .3) touching = true;
        }
      }
      // living cells
      if (p[k + 1] > -.4 && this.tree.at(p[k], p[k + 1], p[k + 2]) > .4) {
        const T = this.tree, e = 1.1; let g = [T.at(p[k] - e, p[k + 1], p[k + 2]) - T.at(p[k] + e, p[k + 1], p[k + 2]), T.at(p[k], p[k + 1] - e, p[k + 2]) - T.at(p[k], p[k + 1] + e, p[k + 2]) + .25, T.at(p[k], p[k + 1], p[k + 2] - e) - T.at(p[k], p[k + 1], p[k + 2] + e)];
        g[0] += (this.rnd() - .5) * .5; g[2] += (this.rnd() - .5) * .5; g = V.norm(g);
        for (let a = 0; a < 3; a++) p[k + a] += g[a] * .5;
        const vn = v[k] * g[0] + v[k + 1] * g[1] + v[k + 2] * g[2];
        if (vn < 0) { this.strike(i, -vn); for (let a = 0; a < 3; a++) v[k + a] = (v[k + a] - g[a] * vn * 1.3) * .8; }
      }
      // pot wall, soil, ground
      const top = this.floor(p[k], p[k + 2], r[i]);
      if (top > 0 && p[k + 1] < -2) { // hit the side: push out along the nearer axis
        const ex = Math.abs(p[k]) / POT.a, ez = Math.abs(p[k + 2]) / POT.b;
        if (ex > ez) { p[k] = Math.sign(p[k]) * (POT.a + R + .3); v[k] = Math.abs(v[k]) * .3 * Math.sign(p[k]); }
        else { p[k + 2] = Math.sign(p[k + 2]) * (POT.b + R + .3); v[k + 2] = Math.abs(v[k + 2]) * .3 * Math.sign(p[k + 2]); }
      }
      const base = (top > 0 && p[k + 1] > -2 ? top : GROUND) + R;
      if (p[k + 1] < base) {
        p[k + 1] = base; if (v[k + 1] < 0) { this.strike(i, -v[k + 1]); v[k + 1] *= v[k + 1] < -5 ? -.34 : 0; }
        touching = true;
      }
      if (touching) {
        const f = Math.exp(-h * (this.petal[i] ? 14 : 4.2)); v[k] *= f; v[k + 2] *= f;
        w[k] = v[k + 2] / Math.max(R, .2); w[k + 2] = -v[k] / Math.max(R, .2); w[k + 1] *= f;
        this.quiet[i] = v[k] ** 2 + v[k + 1] ** 2 + v[k + 2] ** 2 < 1.6 ? this.quiet[i] + h : 0;
        if (this.quiet[i] > .22) { state[i] = REST; v.fill(0, k, k + 3); w.fill(0, k, k + 3); }
      }
      this.spin(q, i * 4, w[k], w[k + 1], w[k + 2], h);
    }
  }
  strike(i, speed) { if (this.struck[i] < 3 && speed > 7) { this.struck[i]++; this.hits.push({ t: this.time, v: speed, size: 1, x: this.p[i * 3] }); } }
  clear() { this.n = 0; this.spare = []; this.chunks = []; }
  instances(buf, n) {
    for (let i = 0; i < this.n; i++) {
      const o = n * 12, k = i * 3; if (this.state[i] === GONE || this.r[i] < .03) continue;
      buf[o] = this.p[k]; buf[o + 1] = this.p[k + 1]; buf[o + 2] = this.p[k + 2]; buf[o + 3] = this.r[i];
      buf[o + 4] = this.c[k]; buf[o + 5] = this.c[k + 1]; buf[o + 6] = this.c[k + 2]; buf[o + 7] = 1;
      for (let a = 0; a < 4; a++) buf[o + 8 + a] = this.q[i * 4 + a]; n++;
    }
    return n;
  }
}
