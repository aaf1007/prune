// The living part. Every voxel is a texel holding 16 numbers; one shader pass is one step of the network.
const GW = 48, GH = 40, GD = 40, CELLS = GW * GH * GD, TILES = 8, AW = GW * TILES, AH = GH * Math.ceil(GD / TILES);
const SEED = [21, 0, 20]; // x, y, z
const atlas = new Uint32Array(CELLS); // cell index (z, y, x order) -> texel index
for (let z = 0, i = 0; z < GD; z++) for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++, i++)
  atlas[i] = (Math.floor(z / TILES) * GH + y) * AW + (z % TILES) * GW + x;

const GRID_GLSL = `
const ivec3 G=ivec3(${GW},${GH},${GD});
ivec3 cellOf(ivec2 t){return ivec3(t.x%G.x,t.y%G.y,(t.y/G.y)*${TILES}+t.x/G.x);}
ivec2 texelOf(ivec3 c){return ivec2((c.z%${TILES})*G.x+c.x,(c.z/${TILES})*G.y+c.y);}
bool inside(ivec3 c){return all(greaterThanEqual(c,ivec3(0)))&&all(lessThan(c,G));}
uniform sampler2D s0,s1,s2,s3;
layout(location=0) out vec4 o0;layout(location=1) out vec4 o1;layout(location=2) out vec4 o2;layout(location=3) out vec4 o3;
bool alive(ivec3 c){
  for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    ivec3 n=c+ivec3(x,y,z); if(inside(n)&&texelFetch(s0,texelOf(n),0).a>.1)return true;}
  return false;}
`;
const NET_GLSL = `
// 192 hidden units as 48 vec4s; the weights are split so every block fits WebGL 2's guaranteed 16 KB
layout(std140) uniform WA{mat4 wa[240];};layout(std140) uniform WB{mat4 wb[240];};layout(std140) uniform WC{mat4 wc[240];};layout(std140) uniform WD{mat4 wd[240];};
layout(std140) uniform WE{mat4 w2[192];vec4 bias[48];};
void look(ivec3 c,out vec4 p[20]){ // the 3x3x3 neighbourhood through five fixed filters: itself, three slopes, blur minus itself
  const float S[3]=float[3](.25,.5,.25),D[3]=float[3](-.5,0.,.5);
  for(int i=0;i<20;i++)p[i]=vec4(0);
  ivec2 t=texelOf(c);p[0]=texelFetch(s0,t,0);p[1]=texelFetch(s1,t,0);p[2]=texelFetch(s2,t,0);p[3]=texelFetch(s3,t,0);
  for(int z=0;z<3;z++)for(int y=0;y<3;y++)for(int x=0;x<3;x++){
    ivec3 n=c+ivec3(x,y,z)-1;if(!inside(n))continue;
    ivec2 q=texelOf(n);
    vec4 a=texelFetch(s0,q,0),b=texelFetch(s1,q,0),e=texelFetch(s2,q,0),f=texelFetch(s3,q,0);
    vec4 w=vec4(S[z]*S[y]*D[x],S[z]*D[y]*S[x],D[z]*S[y]*S[x],S[z]*S[y]*S[x]-(x==1&&y==1&&z==1?1.:0.));
    for(int k=0;k<4;k++){int i=4+k*4;p[i]+=w[k]*a;p[i+1]+=w[k]*b;p[i+2]+=w[k]*e;p[i+3]+=w[k]*f;}
  }
}
`;
const STEP_FS = GRID_GLSL + NET_GLSL + `
uniform uint tick;uniform bool every;
uint pcg(uint v){uint s=v*747796405u+2891336453u;uint w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}
void main(){
  ivec2 t=ivec2(gl_FragCoord.xy);ivec3 c=cellOf(t);
  o0=o1=o2=o3=vec4(0);
  if(!alive(c))return;
  o0=texelFetch(s0,t,0);o1=texelFetch(s1,t,0);o2=texelFetch(s2,t,0);o3=texelFetch(s3,t,0);
  uint id=uint(c.z*G.y*G.x+c.y*G.x+c.x);
  if(!every&&(pcg(id+pcg(tick))&1u)==0u)return; // each step, a random half of the cells sit out
  vec4 p[20];look(c,p);
  vec4 d[4];for(int i=0;i<4;i++)d[i]=vec4(0);
  for(int i=0;i<12;i++){
    vec4 e=bias[i],f=bias[i+12],g=bias[i+24],h=bias[i+36];
    for(int j=0;j<20;j++){int q=i*20+j;e+=wa[q]*p[j];f+=wb[q]*p[j];g+=wc[q]*p[j];h+=wd[q]*p[j];}
    e=max(e,0.);f=max(f,0.);g=max(g,0.);h=max(h,0.);
    for(int k=0;k<4;k++){int q=k*48+i;d[k]+=w2[q]*e+w2[q+12]*f+w2[q+24]*g+w2[q+36]*h;}
  }
  o0+=d[0];o1+=d[1];o2+=d[2];o3+=d[3];
}`;
// How hard each hidden unit is working, averaged over a few cells: 48 texels of 4 units.
const PROBE_FS = GRID_GLSL + NET_GLSL + `
uniform ivec3 at[24];uniform int n;
void main(){
  int i=int(gl_FragCoord.x);vec4 sum=vec4(0),p[20];
  for(int s=0;s<n;s++){
    look(at[s],p);vec4 h=bias[i];
    for(int j=0;j<20;j++){int q=(i%12)*20+j;h+=(i<12?wa[q]:i<24?wb[q]:i<36?wc[q]:wd[q])*p[j];}
    sum+=max(h,0.);
  }
  o0=sum/float(n);
}`;
const MASK_FS = GRID_GLSL + `
uniform sampler2D kill;
void main(){
  ivec2 t=ivec2(gl_FragCoord.xy);
  o0=o1=o2=o3=vec4(0);
  if(texelFetch(kill,t,0).r>.5||!alive(cellOf(t)))return;
  o0=texelFetch(s0,t,0);o1=texelFetch(s1,t,0);o2=texelFetch(s2,t,0);o3=texelFetch(s3,t,0);
}`;
// What the renderer sees: the 4 public channels, or the cell's own idea of where it is (private channels 7 to 12).
const PACK_FS = `
uniform sampler2D s0,s1,s2,s3;uniform float signals;out vec4 o;
void main(){
  ivec2 t=ivec2(gl_FragCoord.xy);vec4 a=texelFetch(s0,t,0);
  if(a.a<=.02){o=vec4(0);return;}
  vec4 b=texelFetch(s1,t,0),c=texelFetch(s2,t,0),d=texelFetch(s3,t,0);
  vec3 u=clamp(.5+.5*vec3(c.x,c.y,b.w),0.,1.),h=mix(mix(vec3(.13,.17,.55),vec3(1.,.38,.27),u.x),mix(vec3(.05,.62,.58),vec3(1.,.90,.66),u.x),u.y)*(.72+.33*u.z);
  o=vec4(clamp(mix(a.rgb,h,signals),0.,1.),clamp(a.a,0.,1.));
}`;

class Sim {
  constructor(weights) {
    const F32 = FLOAT_OK;
    this.stepP = program(TRI, STEP_FS, "step"); this.maskP = program(TRI, MASK_FS, "mask"); this.packP = program(TRI, PACK_FS, "pack");
    this.fmt = [F32 ? gl.RGBA32F : gl.RGBA16F, gl.RGBA, gl.FLOAT];
    this.sets = [0, 1].map(() => {
      const tex = [0, 1, 2, 3].map(() => texture(AW, AH, this.fmt[0], this.fmt[1], F32 ? gl.FLOAT : gl.HALF_FLOAT));
      return { tex, fbo: framebuffer(tex) };
    });
    this.packTex = texture(AW, AH, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE); this.packFbo = framebuffer([this.packTex]);
    this.killData = new Uint8Array(AW * AH); this.killDirty = false;
    this.killTex = texture(AW, AH, gl.R8, gl.RED, gl.UNSIGNED_BYTE, gl.NEAREST, this.killData);
    this.out = new Uint8Array(AW * AH * 4); this.pbo = gl.createBuffer(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo); gl.bufferData(gl.PIXEL_PACK_BUFFER, this.out.length, gl.DYNAMIC_COPY); // *_READ makes Chrome keep, and complain about, a shadow copy
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.tick = 1; this.signals = 0; this.fence = null; this.every = false;

    // layout: hidden-from-perception (960 mat4), update-from-hidden (192 mat4), bias (192), then 4 season vectors of 192
    this.w = weights; const last = new Float32Array(3072 + 192); last.set(weights.subarray(15360, 18432));
    this.ubo = [0, 1, 2, 3].map(i => weights.subarray(i * 3840, (i + 1) * 3840)).concat([last]).map((d, i) => {
      const b = gl.createBuffer(); gl.bindBufferBase(gl.UNIFORM_BUFFER, i, b); gl.bufferData(gl.UNIFORM_BUFFER, d, gl.DYNAMIC_DRAW); return b;
    });
    this.bindNet(this.stepP); this.gain = new Float32Array(192).fill(1); // one volume knob per hidden unit
    this.setSeason([1, 0, 0, 0]);
  }
  bindNet(prog) { ["WA", "WB", "WC", "WD", "WE"].forEach((n, i) => gl.uniformBlockBinding(prog.p, gl.getUniformBlockIndex(prog.p, n), i)); }
  load(w) { // swap in other numbers while it runs; the tree carries on from whatever state it is in
    this.w = w; const out = w.slice(15360, 18432);
    for (let i = 0; i < 4; i++) { gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo[i]); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, w.subarray(i * 3840, (i + 1) * 3840)); }
    for (let i = 0; i < 3072; i++) out[i] *= this.gain[(i % 768) >> 2];
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo[4]); gl.bufferSubData(gl.UNIFORM_BUFFER, 0, out);
    this.setSeason(this.season);
  }
  setSeason(s) { // the season is one more input, equal for all cells, so it folds into the bias
    this.season = s;
    const b = this.w.slice(18432, 18624);
    for (let k = 0; k < 4; k++) if (s[k]) for (let i = 0; i < 192; i++) b[i] += s[k] * this.w[18624 + k * 192 + i];
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo[4]); gl.bufferSubData(gl.UNIFORM_BUFFER, 3072 * 4, b);
  }
  plant() {
    this.killData.fill(0); this.killDirty = false; this.stale = !!this.fence;
    const px = atlas[SEED[2] * GH * GW + SEED[1] * GW + SEED[0]], d = new Float32Array(AW * AH * 4);
    for (let k = 0; k < 4; k++) {
      d.set([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]][k], px * 4); // opaque, black, at position 0
      gl.bindTexture(gl.TEXTURE_2D, this.sets[0].tex[k]); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AW, AH, gl.RGBA, gl.FLOAT, d);
    }
  }
  run(prog, src, fbo) {
    gl.useProgram(prog.p); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, AW, AH);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    src.tex.forEach((t, i) => { if (prog.u["s" + i]) bindTex(i, t, prog.u["s" + i]); });
  }
  kill(cell) { this.killData[atlas[cell]] = 255; this.killDirty = true; }
  step(n = 1) {
    const [a, b] = this.sets;
    for (let i = 0; i < n; i++) {
      this.run(this.stepP, a, b.fbo);
      gl.uniform1ui(this.stepP.u.tick, this.tick++); gl.uniform1i(this.stepP.u.every, this.every);
      fullscreen();
      this.mask(b, a);
    }
  }
  mask(src, dst) {
    if (this.killDirty) {
      gl.bindTexture(gl.TEXTURE_2D, this.killTex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AW, AH, gl.RED, gl.UNSIGNED_BYTE, this.killData); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    }
    this.run(this.maskP, src, dst.fbo); bindTex(5, this.killTex, this.maskP.u.kill); fullscreen();
    if (this.killDirty) {
      this.killData.fill(0); this.killDirty = false;
      gl.bindTexture(gl.TEXTURE_2D, this.killTex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AW, AH, gl.RED, gl.UNSIGNED_BYTE, this.killData); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    }
  }
  applyKill() { if (this.killDirty) { this.mask(this.sets[0], this.sets[1]); this.sets.reverse(); this.stale = !!this.fence; } }
  probe(cells) { // ask how hard each unit is working in these cells; probed() has the answer a frame or so later
    if (this.probing || !cells.length) return;
    if (!this.probeP) {
      this.probeP = program(TRI, PROBE_FS, "probe"); this.bindNet(this.probeP); this.probeFbo = framebuffer([texture(48, 1, this.fmt[0], gl.RGBA, FLOAT_OK ? gl.FLOAT : gl.HALF_FLOAT)]);
      this.work = new Float32Array(192); this.probePbo = gl.createBuffer(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.probePbo); gl.bufferData(gl.PIXEL_PACK_BUFFER, 768, gl.DYNAMIC_COPY); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    const n = Math.min(24, cells.length), at = new Int32Array(72); for (let i = 0; i < n; i++) at.set([cells[i] % GW, Math.floor(cells[i] / GW) % GH, Math.floor(cells[i] / (GW * GH))], i * 3);
    this.run(this.probeP, this.sets[0], this.probeFbo); gl.viewport(0, 0, 48, 1); gl.uniform3iv(this.probeP.u.at, at); gl.uniform1i(this.probeP.u.n, n); fullscreen();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.probePbo); gl.readPixels(0, 0, 48, 1, gl.RGBA, gl.FLOAT, 0); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.probing = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }
  probed() {
    if (!this.probing || gl.getSyncParameter(this.probing, gl.SYNC_STATUS) !== gl.SIGNALED) return null;
    gl.deleteSync(this.probing); this.probing = null;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.probePbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.work); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    return this.work;
  }
  request(sync) { // copy the visible state back to the CPU, without stalling unless sync
    if (this.fence && !sync) return;
    this.run(this.packP, this.sets[0], this.packFbo); gl.uniform1f(this.packP.u.signals, this.signals); fullscreen();
    if (sync) { gl.readPixels(0, 0, AW, AH, gl.RGBA, gl.UNSIGNED_BYTE, this.out); return; }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo); gl.readPixels(0, 0, AW, AH, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
  }
  poll() {
    if (!this.fence || gl.getSyncParameter(this.fence, gl.SYNC_STATUS) !== gl.SIGNALED) return false;
    gl.deleteSync(this.fence); this.fence = null;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.out); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    if (this.stale) { this.stale = false; this.request(); return false; } // a cut happened while this copy was in flight
    return true;
  }
}
