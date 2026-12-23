// Real training, in the page: gradient descent with backpropagation through time, written out for WebGPU.
// One update takes a tree, runs the network 12 to 20 steps, measures how far it ended from the target, then walks the same
// steps backwards to learn how each weight contributed. It is the same recipe as train/train.py, one tree and one season at a time.
const NUMS = 18624, BLOCKS = 1200, SPLIT = 16, LONGEST = 20, ROW = 120, BYTES = CELLS * 64; // NUMS: both matrices and the bias. ROW: vec4s kept for each cell that updated

const TRAIN_WGSL = `
const G=vec3i(${GW},${GH},${GD});const CELLS=${CELLS}u;const ROW=${ROW}u;const SPLIT=${SPLIT}u;
struct Step{tick:u32,n:f32};
@group(0) @binding(0) var<uniform> u:Step;
fn pcg(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return (w>>22u)^w;}
fn at(i:u32)->vec3i{let n=i32(i);return vec3i(n%G.x,(n/G.x)%G.y,n/(G.x*G.y));}
fn inside(c:vec3i)->bool{return all(c>=vec3i(0))&&all(c<G);}
fn index(c:vec3i)->u32{return u32((c.z*G.y+c.y)*G.x+c.x);}
const S=vec3f(.25,.5,.25);const D=vec3f(-.5,0.,.5);
fn slopes(x:i32,y:i32,z:i32)->vec4f{return vec4f(S[z]*S[y]*D[x],S[z]*D[y]*S[x],D[z]*S[y]*S[x],S[z]*S[y]*S[x]-select(0.,1.,x==1&&y==1&&z==1));}
`;
// The network runs over a compact list of the cells that update, one row each, and reads its rows straight from the buffer.
// Copying a row into a local array first is many times slower on the chips tested, and so is doing the looking and the thinking in one pass.
const NET_WGSL = `struct Net{w1:array<mat4x4f,960>,w2:array<mat4x4f,192>,bias:array<vec4f,48>,gain:array<vec4f,48>};
@group(0) @binding(1) var<storage,read> net:Net;`;
const PASSES = {
  // half the living cells look at their 3x3x3 neighbourhood; each gets a row, starting with the 80 numbers it saw
  gather: [`
@group(0) @binding(1) var<storage,read> x:array<vec4f>;@group(0) @binding(2) var<storage,read> live:array<u32>;@group(0) @binding(3) var<storage,read_write> rows:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> who:array<u32>;@group(0) @binding(5) var<storage,read_write> slot:array<u32>;@group(0) @binding(6) var<storage,read_write> count:atomic<u32>;`, `
  slot[i]=0u;if(live[i]==0u||(pcg(i+pcg(u.tick))&1u)==0u){return;}
  var p:array<vec4f,20>;let c=at(i);for(var q=0u;q<4u;q++){p[q]=x[i*4u+q];}
  for(var z=0;z<3;z++){for(var y=0;y<3;y++){for(var k=0;k<3;k++){
    let n=c+vec3i(k,y,z)-1;if(!inside(n)){continue;}
    let j=index(n)*4u;let w=slopes(k,y,z);let a=x[j];let b=x[j+1u];let e=x[j+2u];let f=x[j+3u];
    p[4]+=w.x*a;p[5]+=w.x*b;p[6]+=w.x*e;p[7]+=w.x*f;p[8]+=w.y*a;p[9]+=w.y*b;p[10]+=w.y*e;p[11]+=w.y*f;
    p[12]+=w.z*a;p[13]+=w.z*b;p[14]+=w.z*e;p[15]+=w.z*f;p[16]+=w.w*a;p[17]+=w.w*b;p[18]+=w.w*e;p[19]+=w.w*f;
  }}}
  let m=atomicAdd(&count,1u);who[m]=i;slot[i]=m+1u;for(var j=0u;j<20u;j++){rows[m*ROW+j]=p[j];}`],
  // and changes itself a little
  move: [NET_WGSL + `
@group(0) @binding(2) var<storage,read> rows:array<vec4f>;@group(0) @binding(3) var<storage,read> who:array<u32>;@group(0) @binding(4) var<storage,read> count:u32;@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;`, `
  if(i>=count){return;}let m=i*ROW;let o=who[i]*4u;var a=y[o];var b=y[o+1u];var c=y[o+2u];var e=y[o+3u];
  for(var r=0u;r<48u;r++){
    var h=net.bias[r];for(var j=0u;j<20u;j++){h+=net.w1[r*20u+j]*rows[m+j];}
    h=max(h,vec4f(0))*net.gain[r];a+=net.w2[r]*h;b+=net.w2[48u+r]*h;c+=net.w2[96u+r]*h;e+=net.w2[144u+r]*h;
  }
  y[o]=a;y[o+1u]=b;y[o+2u]=c;y[o+3u]=e;`],
  // cells with no living neighbour are cleared
  keep: [`
@group(0) @binding(1) var<storage,read> y:array<vec4f>;@group(0) @binding(2) var<storage,read_write> x:array<vec4f>;@group(0) @binding(3) var<storage,read_write> live:array<u32>;`, `
  let c=at(i);var on=0u;
  for(var z=-1;z<=1;z++){for(var b=-1;b<=1;b++){for(var a=-1;a<=1;a++){let n=c+vec3i(a,b,z);if(inside(n)&&y[index(n)*4u].w>.1){on=1u;}}}}
  live[i]=on;for(var q=0u;q<4u;q++){x[i*4u+q]=select(vec4f(0),y[i*4u+q],on==1u);}`],
  // the error, and its slope for every number in every cell
  grade: [`
@group(0) @binding(1) var<storage,read> x:array<vec4f>;@group(0) @binding(2) var<storage,read> goal:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> g:array<vec4f>;@group(0) @binding(4) var<storage,read_write> tally:array<atomic<u32>,4>;`, `
  let a=x[i*4u];let t=goal[i*4u];let d=a-t;let on=a.w>.1;
  for(var q=0u;q<4u;q++){
    let v=x[i*4u+q];var s=.02*sign(v)*vec4f(abs(v)>vec4f(2.)); // keep the numbers small
    if(q==0u){s+=2.*d;s.w+=select(0.,.25*(1.-t.w),a.w>.04);}   // match the tree, and leave no faint fog around it
    else if(on){var e=v-goal[i*4u+q];if(q==3u){e=vec4f(e.xy,0.,0.);}s+=e;} // the private channels should hold position and depth
    g[i*4u+q]=s/u.n;
  }
  atomicAdd(&tally[0],u32(min(dot(d,d),60.)*1024.+.5));if(on){atomicAdd(&tally[1],1u);}`],
  // back through the network: from "how should this change have differed" to "how should each hidden unit have differed"
  hidden: [NET_WGSL + `
@group(0) @binding(2) var<storage,read_write> rows:array<vec4f>;@group(0) @binding(3) var<storage,read> who:array<u32>;@group(0) @binding(4) var<storage,read> count:u32;
@group(0) @binding(5) var<storage,read> g:array<vec4f>;@group(0) @binding(6) var<storage,read> next:array<u32>;`, `
  if(i>=count){return;}let m=i*ROW;let o=who[i];let on=f32(next[o]);let a=g[o*4u]*on;let b=g[o*4u+1u]*on;let c=g[o*4u+2u]*on;let e=g[o*4u+3u]*on;
  for(var r=0u;r<48u;r++){
    var h=net.bias[r];for(var j=0u;j<20u;j++){h+=net.w1[r*20u+j]*rows[m+j];}
    rows[m+20u+r]=max(h,vec4f(0))*net.gain[r];
    rows[m+68u+r]=(a*net.w2[r]+b*net.w2[48u+r]+c*net.w2[96u+r]+e*net.w2[144u+r])*net.gain[r]*vec4f(h>vec4f(0));
  }
  rows[m+116u]=a;rows[m+117u]=b;rows[m+118u]=c;rows[m+119u]=e;`],
  // to "how should what it saw have differed"
  blame: [NET_WGSL + `
@group(0) @binding(2) var<storage,read> rows:array<vec4f>;@group(0) @binding(3) var<storage,read> count:u32;@group(0) @binding(4) var<storage,read_write> dp:array<vec4f>;`, `
  if(i>=count){return;}let m=i*ROW+68u;
  for(var j=0u;j<20u;j++){var s=vec4f(0);for(var r=0u;r<48u;r++){s+=rows[m+r]*net.w1[r*20u+j];}dp[i*20u+j]=s;}`],
  // and out to the neighbours it was looking at
  spread: [`
@group(0) @binding(1) var<storage,read> live:array<u32>;@group(0) @binding(2) var<storage,read> next:array<u32>;@group(0) @binding(3) var<storage,read> slot:array<u32>;
@group(0) @binding(4) var<storage,read> dp:array<vec4f>;@group(0) @binding(5) var<storage,read_write> g:array<vec4f>;`, `
  if(live[i]==0u){return;}
  let c=at(i);let on=f32(next[i]);var a=g[i*4u]*on;var b=g[i*4u+1u]*on;var e=g[i*4u+2u]*on;var f=g[i*4u+3u]*on;
  for(var z=0;z<3;z++){for(var y=0;y<3;y++){for(var k=0;k<3;k++){
    let n=c-(vec3i(k,y,z)-1);if(!inside(n)){continue;}
    let m=slot[index(n)];if(m==0u){continue;}
    let w=slopes(k,y,z);let o=(m-1u)*20u;let me=select(0.,1.,k==1&&y==1&&z==1);
    a+=me*dp[o]+w.x*dp[o+4u]+w.y*dp[o+8u]+w.z*dp[o+12u]+w.w*dp[o+16u];b+=me*dp[o+1u]+w.x*dp[o+5u]+w.y*dp[o+9u]+w.z*dp[o+13u]+w.w*dp[o+17u];
    e+=me*dp[o+2u]+w.x*dp[o+6u]+w.y*dp[o+10u]+w.z*dp[o+14u]+w.w*dp[o+18u];f+=me*dp[o+3u]+w.x*dp[o+7u]+w.y*dp[o+11u]+w.z*dp[o+15u]+w.w*dp[o+19u];
  }}}
  g[i*4u]=a;g[i*4u+1u]=b;g[i*4u+2u]=e;g[i*4u+3u]=f;`],
  // each weight's share: what came in times what should have come out, summed over cells and steps
  share: [`
@group(0) @binding(1) var<storage,read> rows:array<vec4f>;@group(0) @binding(2) var<storage,read> count:u32;@group(0) @binding(3) var<storage,read_write> part:array<mat4x4f>;`, `
  let b=i/SPLIT;var out=0u;var into=0u;let lone=b>=1152u;
  if(b<960u){out=68u+b/20u;into=b%20u;}else if(b<1152u){out=116u+(b-960u)/48u;into=20u+(b-960u)%48u;}else{out=68u+b-1152u;}
  var s=mat4x4f();
  for(var m=i%SPLIT;m<count;m+=SPLIT){let q=rows[m*ROW+out];let p=select(rows[m*ROW+into],vec4f(1,0,0,0),lone);s+=mat4x4f(q*p.x,q*p.y,q*p.z,q*p.w);}
  part[i]+=s;`],
  total: [`
@group(0) @binding(1) var<storage,read> part:array<mat4x4f>;@group(0) @binding(2) var<storage,read_write> sum:array<mat4x4f>;`, `
  var s=mat4x4f();for(var k=0u;k<SPLIT;k++){s+=part[i*SPLIT+k];}sum[i]=s;`],
};
const MOST = CELLS / 2 * 1.05, JOBS = { move: MOST, hidden: MOST, blame: MOST, share: BLOCKS * SPLIT, total: BLOCKS };

class Trainer {
  static async start() { // null when this browser or graphics chip cannot do it
    try {
      const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }); if (!a) return null;
      const d = await a.requestDevice(); for (const k of ["out-of-memory", "validation"]) d.pushErrorScope(k); // it needs about 250 MB of graphics memory
      const T = new Trainer(d), bad = await d.popErrorScope() || await d.popErrorScope(); if (bad) { console.warn(bad.message); T.end(); return null; } return T;
    } catch { return null; }
  }
  constructor(device) {
    this.dev = device; const U = GPUBufferUsage, buf = (size, usage = U.STORAGE | U.COPY_DST | U.COPY_SRC) => device.createBuffer({ size, usage }), many = (n, size) => Array.from({ length: n }, () => buf(size));
    this.x = many(LONGEST + 1, BYTES); this.live = many(LONGEST + 1, CELLS * 4); this.y = buf(BYTES); this.g = buf(BYTES); this.goal = buf(BYTES); this.dp = buf(MOST * 320); this.rows = buf(MOST * ROW * 16); this.who = buf(MOST * 4); this.slot = buf(CELLS * 4);
    this.net = buf((BLOCKS - 48) * 64 + 96 * 16); this.count = buf(4); this.tally = buf(16); this.part = buf(BLOCKS * SPLIT * 64); this.sum = buf(BLOCKS * 64); this.step = buf((LONGEST + 1) * 256, U.UNIFORM | U.COPY_DST);
    this.back = buf(BLOCKS * 64 + 16, U.MAP_READ | U.COPY_DST); this.stock = [0, 1].map(() => buf(BYTES)); this.pool = many(4, BYTES);
    this.pipe = {}; for (const [k, [head, body]] of Object.entries(PASSES)) {
      const module = device.createShaderModule({ code: `${TRAIN_WGSL}${head}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;if(i>=${JOBS[k] || CELLS}u){return;}_=u.tick;${body}\n}` });
      this.pipe[k] = device.createComputePipeline({ label: k, layout: "auto", compute: { module, entryPoint: "main" } });
    }
    const group = (k, t, ...b) => device.createBindGroup({ layout: this.pipe[k].getBindGroupLayout(0), entries: [{ buffer: this.step, offset: t * 256, size: 8 }, ...b.map(buffer => ({ buffer }))].map((resource, binding) => ({ binding, resource })) });
    const each = f => Array.from({ length: LONGEST + 1 }, (_, t) => f(t)), N = LONGEST;
    this.bind = {
      gather: each(t => group("gather", t, this.x[t], this.live[t], this.rows, this.who, this.slot, this.count)), move: [group("move", 0, this.net, this.rows, this.who, this.count, this.y)],
      keep: each(t => group("keep", t, this.y, this.x[t], this.live[t])), grade: each(t => group("grade", t, this.x[t], this.goal, this.g, this.tally)),
      hidden: each(t => t < N && group("hidden", t, this.net, this.rows, this.who, this.count, this.g, this.live[t + 1])), blame: [group("blame", 0, this.net, this.rows, this.count, this.dp)],
      spread: each(t => t < N && group("spread", t, this.live[t], this.live[t + 1], this.slot, this.dp, this.g)),
      share: [group("share", 0, this.rows, this.count, this.part)], total: [group("total", 0, this.part, this.sum)],
    };
  }
  end() { this.dev.destroy(); }
  put(buffer, data, at = 0) { this.dev.queue.writeBuffer(buffer, at, data); }
  // goal: 16 numbers per cell, the target tree with its private signals. w: matrices and bias for one season. gain: 0 for a dead unit.
  begin({ goal, w, gain, random = Math.random }) {
    this.size = 0; for (let i = 0; i < CELLS; i++) this.size += goal[i * 16 + 3]; this.random = random; this.gain = gain.slice();
    this.w = w.slice(0, NUMS); this.mean = this.w.slice(); this.m = new Float32Array(NUMS); this.v = new Float32Array(NUMS); this.n = 0; this.age = [0, 0, 0, 0];
    const seed = new Float32Array(CELLS * 16), i = (SEED[2] * GH + SEED[1]) * GW + SEED[0]; for (const k of [3, 10, 11, 12]) seed[i * 16 + k] = 1;
    this.put(this.goal, goal); this.put(this.stock[0], seed); this.put(this.stock[1], goal); const e = this.dev.createCommandEncoder(); this.pool.forEach((b, k) => e.copyBufferToBuffer(this.stock[k % 2], 0, b, 0, BYTES)); this.dev.queue.submit([e.finish()]);
  }
  async slope(from, T, tick) { // run T steps from a stored tree and return the error and its gradient
    const Q = this.dev.queue, s = new ArrayBuffer((LONGEST + 1) * 256), net = new Float32Array(NUMS + 192); net.set(this.w); net.set(this.gain, NUMS); this.put(this.net, net);
    for (let t = 0; t <= LONGEST; t++) { new Uint32Array(s, t * 256, 1)[0] = tick + t; new Float32Array(s, t * 256 + 4, 1)[0] = this.size; } this.put(this.step, s);
    let e = this.dev.createCommandEncoder(); const go = (k, t = 0) => { const p = e.beginComputePass(); p.setPipeline(this.pipe[k]); p.setBindGroup(0, this.bind[k][t]); p.dispatchWorkgroups(Math.ceil((JOBS[k] || CELLS) / 64)); p.end(); }, flush = () => { Q.submit([e.finish()]); e = this.dev.createCommandEncoder(); };
    e.copyBufferToBuffer(from, 0, this.y, 0, BYTES); e.clearBuffer(this.tally); e.clearBuffer(this.part); go("keep", 0);
    for (let t = 0; t < T; t++) { e.clearBuffer(this.count); e.copyBufferToBuffer(this.x[t], 0, this.y, 0, BYTES); go("gather", t); go("move"); go("keep", t + 1); if (t % 4 === 3) flush(); } // short submissions, so the page can draw in between
    go("grade", T);
    for (let t = T - 1; t >= 0; t--) { e.clearBuffer(this.count); go("gather", t); go("hidden", t); go("share"); if (t) { go("blame"); go("spread", t); } if (t % 4 === 0) flush(); }
    go("total"); e.copyBufferToBuffer(this.sum, 0, this.back, 0, BLOCKS * 64); e.copyBufferToBuffer(this.tally, 0, this.back, BLOCKS * 64, 16); flush();
    await this.back.mapAsync(GPUMapMode.READ); const raw = this.back.getMappedRange().slice(0); this.back.unmap();
    const f = new Float32Array(raw, 0, BLOCKS * 16), g = f.slice(0, NUMS), [err, cells] = new Uint32Array(raw, BLOCKS * 64, 2); for (let r = 0; r < 48; r++) g.set(f.subarray((1152 + r) * 16, (1152 + r) * 16 + 4), 18432 + r * 4);
    return { g, error: err / 1024 / this.size, cells };
  }
  async update(rate) { // one step of training: Adam on the normalised gradient, plus a running average of the weights, which is what gets planted
    const k = Math.floor(this.random() * 4), T = 12 + Math.floor(this.random() * 9), n = ++this.n, { g, error, cells } = await this.slope(this.pool[k], T, n * 128);
    for (const [a, b] of [[0, 15360], [15360, 18432], [18432, NUMS]]) {
      let s = 0; for (let i = a; i < b; i++) s += g[i] * g[i]; if (!Number.isFinite(s)) return { error, cells, skipped: true }; s = 1 / (Math.sqrt(s) + 1e-8);
      const c1 = 1 - .9 ** n, c2 = 1 - .999 ** n, q = Math.max(.04, 1 / (n + 1));
      for (let i = a; i < b; i++) { const d = g[i] * s; this.m[i] = .9 * this.m[i] + .1 * d; this.v[i] = .999 * this.v[i] + .001 * d * d; this.w[i] -= rate * this.m[i] / c1 / (Math.sqrt(this.v[i] / c2) + 1e-8); this.mean[i] += q * (this.w[i] - this.mean[i]); }
    }
    this.age[k] += T; const again = this.age[k] > 260 || error > 3 || cells > 20000 || this.age[k] > 100 && this.random() < .15; if (again) this.age[k] = 0;
    const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(again ? this.stock[k % 2] : this.x[T], 0, this.pool[k], 0, BYTES); this.dev.queue.submit([e.finish()]);
    return { error, cells };
  }
}

// The target with its private signals filled in: position from the seed, the same position as waves, and depth below the surface.
function lesson(rgba, season) {
  const goal = new Float32Array(CELLS * 16), on = i => rgba[(season * CELLS + i) * 4 + 3] > 0, w = 2 * Math.PI / 16, FAR = 1e3;
  const reach = want => { // squared distance to the nearest cell that is (or is not) tree, one axis at a time
    let d = new Float32Array(CELLS); for (let i = 0; i < CELLS; i++) d[i] = on(i) === want ? 0 : FAR;
    for (const [step, len] of [[1, GW], [GW, GH], [GW * GH, GD]]) { const e = new Float32Array(CELLS); for (let i = 0; i < CELLS; i++) { const c = Math.floor(i / step) % len; let m = FAR; for (let k = Math.max(-c, -7); k <= Math.min(len - 1 - c, 7); k++) m = Math.min(m, d[i + k * step] + k * k); e[i] = m; } d = e; }
    return d;
  }, out = reach(false), into = reach(true);
  for (let i = 0; i < CELLS; i++) {
    const p = [Math.floor(i / (GW * GH)) - SEED[2], Math.floor(i / GW) % GH - SEED[1], i % GW - SEED[0]], o = i * 16, a = (season * CELLS + i) * 4;
    for (let k = 0; k < 4; k++) goal[o + k] = rgba[a + k] / 255;
    for (let k = 0; k < 3; k++) { goal[o + 4 + k] = p[k] / 22; goal[o + 7 + k] = Math.sin(p[k] * w); goal[o + 10 + k] = Math.cos(p[k] * w); }
    goal[o + 13] = Math.max(-1, Math.min(1, (on(i) ? .5 - Math.sqrt(out[i]) : Math.sqrt(into[i]) - .5) / 6));
  }
  return goal;
}
