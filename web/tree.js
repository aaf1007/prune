// CPU view of the living tree: smooths what is displayed, finds what a cut disconnects, answers collisions.
const ORIGIN = [23, -.5, 20]; // world = cell - ORIGIN, so y = 0 is the soil line
const MAXCELLS = 14000; // most surface cells drawn at once, about 4x a full tree
const NB26 = []; for (let z = -1; z < 2; z++) for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) if (x || y || z) NB26.push([x, y, z]);

class Tree {
  constructor() {
    this.goal = new Uint8Array(CELLS * 4);      // newest state from the network
    this.a = new Float32Array(CELLS);            // displayed size, a damped spring towards goal alpha
    this.va = new Float32Array(CELLS);
    this.c = new Float32Array(CELLS * 3);        // displayed colour
    this.rooted = new Uint8Array(CELLS);
    this.volume = new Uint8Array(CELLS * 4);     // premultiplied linear colour + occupancy, for lighting
    this.active = new Uint8Array(CELLS);
    this.stack = new Int32Array(CELLS);
    this.count = 0;
    this.lin = new Float32Array(256); for (let i = 0; i < 256; i++) this.lin[i] = Math.pow(i / 255, 2.2);
  }
  solid(i) { return this.goal[i * 4 + 3] > 26; } // same 0.1 threshold the network uses
  read(out) {
    const g = this.goal;
    for (let i = 0; i < CELLS; i++) {
      const s = atlas[i] * 4, d = i * 4;
      g[d] = out[s]; g[d + 1] = out[s + 1]; g[d + 2] = out[s + 2]; g[d + 3] = out[s + 3];
      if (g[d + 3]) this.active[i] = 1;
    }
  }
  flood(from, tag, seen) { // 26-connected fill, returns the cells
    const st = this.stack, out = []; let n = 0; st[n++] = from; seen[from] = tag;
    while (n) {
      const i = st[--n]; out.push(i);
      const x = i % GW, y = Math.floor(i / GW) % GH, z = Math.floor(i / (GW * GH));
      for (const [a, b, c] of NB26) {
        const X = x + a, Y = y + b, Z = z + c;
        if (X < 0 || Y < 0 || Z < 0 || X >= GW || Y >= GH || Z >= GD) continue;
        const j = (Z * GH + Y) * GW + X;
        if (!seen[j] && this.solid(j)) { seen[j] = tag; st[n++] = j; }
      }
    }
    return out;
  }
  // Everything not connected to the two lowest layers, as separate pieces.
  loose() {
    const seen = this.rooted; seen.fill(0); this.count = 0;
    for (let z = 0; z < GD; z++) for (let y = 0; y < 2; y++) for (let x = 0; x < GW; x++) {
      const i = (z * GH + y) * GW + x;
      if (!seen[i] && this.solid(i)) this.count += this.flood(i, 1, seen).length;
    }
    const parts = [];
    for (let i = 0; i < CELLS; i++) if (!seen[i] && this.goal[i * 4 + 3] > 26) parts.push(this.flood(i, 2, seen));
    return parts;
  }
  clear() { for (const k of ["goal", "a", "va", "volume", "active"]) this[k].fill(0); this.count = 0; }
  remove(i) { this.goal[i * 4 + 3] = 0; this.a[i] = 0; this.va[i] = 0; }
  update(dt) {
    const k = 190, c = 19, kc = 1 - Math.exp(-dt * 9), g = this.goal;
    for (let i = 0; i < CELLS; i++) {
      if (!this.active[i]) continue;
      const al = g[i * 4 + 3], t = al < 90 ? 0 : Math.min(1, .35 + al / 255 * .75); // drawn once the network is fairly sure of it
      if (this.a[i] < .02 && t > 0) for (let q = 0; q < 3; q++) this.c[i * 3 + q] = this.lin[g[i * 4 + q]];
      this.va[i] += (k * (t - this.a[i]) - c * this.va[i]) * dt; this.a[i] += this.va[i] * dt;
      if (t > 0) for (let q = 0; q < 3; q++) this.c[i * 3 + q] += (this.lin[g[i * 4 + q]] - this.c[i * 3 + q]) * kc;
      if (this.a[i] < .01) { this.a[i] = Math.max(0, this.a[i]); if (t === 0) { this.a[i] = 0; this.va[i] = 0; this.active[i] = 0; } }
      const o = clamp(this.a[i], 0, 1), v = i * 4;
      this.volume[v] = this.c[i * 3] * o * 255; this.volume[v + 1] = this.c[i * 3 + 1] * o * 255; this.volume[v + 2] = this.c[i * 3 + 2] * o * 255;
      this.volume[v + 3] = o * 255;
    }
  }
  at(x, y, z) { // displayed size of the cell containing a world point
    x = Math.round(x + ORIGIN[0]); y = Math.round(y + ORIGIN[1]); z = Math.round(z + ORIGIN[2]);
    return x < 0 || y < 0 || z < 0 || x >= GW || y >= GH || z >= GD ? 0 : this.a[(z * GH + y) * GW + x];
  }
  // Fills instance data for cells with at least one open face. 12 floats: position, size, colour, kind, quaternion.
  instances(buf, n) {
    const A = this.a, open = i => A[i] < .93;
    for (let i = 0; i < CELLS; i++) {
      if (A[i] < .03 || n >= MAXCELLS) continue;
      const x = i % GW, y = Math.floor(i / GW) % GH, z = Math.floor(i / (GW * GH));
      if (!(x === 0 || x === GW - 1 || y === 0 || y === GH - 1 || z === 0 || z === GD - 1 ||
        open(i - 1) || open(i + 1) || open(i - GW) || open(i + GW) || open(i - GW * GH) || open(i + GW * GH))) continue;
      const o = n * 12;
      buf[o] = x - ORIGIN[0]; buf[o + 1] = y - ORIGIN[1]; buf[o + 2] = z - ORIGIN[2]; buf[o + 3] = Math.min(A[i], 1.12);
      buf[o + 4] = this.c[i * 3]; buf[o + 5] = this.c[i * 3 + 1]; buf[o + 6] = this.c[i * 3 + 2]; buf[o + 7] = 0;
      buf[o + 8] = buf[o + 9] = buf[o + 10] = 0; buf[o + 11] = 1; n++;
    }
    return n;
  }
}
