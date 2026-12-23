// Studio lighting for a small object. One soft sun with a contact-hardening shadow map; everything else
// (ambient shade, colour bounce, light through leaves) is cone-traced through the tree's own voxel grid.
const LIGHT_GLSL = `
uniform sampler3D vol;uniform sampler2D shadowTex;uniform mat4 shadowM;
uniform vec3 sun,sunCol,sky,bg,eye;uniform float uTime;
const vec3 DIM=vec3(${GW}.,${GH}.,${GD}.),ORG=vec3(${ORIGIN.map(v => v.toFixed(1)).join(",")});
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
vec4 cone(vec3 o,vec3 d,float ap,float far){
  float t=1.1;vec4 acc=vec4(0);
  for(int i=0;i<9;i++){
    float w=max(1.,ap*t);vec3 p=o+d*t+ORG+.5;
    vec3 e=max(-p,p-DIM);float edge=clamp(1.-max(e.x,max(e.y,e.z))/w,0.,1.);
    vec4 s=textureLod(vol,p/DIM,log2(w))*edge;
    acc+=(1.-acc.a)*s;t+=w*.85;
    if(acc.a>.96||t>far)break;
  }
  return acc;
}
float shadow(vec3 p,vec3 n,vec2 fc){
  vec4 q=shadowM*vec4(p+n*.35,1.);vec3 s=q.xyz*.5+.5;
  if(any(lessThan(s,vec3(0)))||any(greaterThan(s,vec3(1))))return 1.;
  float a=ign(fc)*6.2831853,bz=0.,bn=0.;
  for(int i=0;i<12;i++){float r=sqrt((float(i)+.5)/12.)*.016;vec2 o=r*vec2(cos(a),sin(a));a+=2.399963;
    float z=texture(shadowTex,s.xy+o).r;if(z<s.z-.0008){bz+=z;bn++;}}
  if(bn<.5)return 1.;
  float pen=clamp((s.z-bz/bn)*.16,.0007,.017),v=0.;
  for(int i=0;i<24;i++){float r=sqrt((float(i)+.5)/24.)*pen;vec2 o=r*vec2(cos(a),sin(a));a+=2.399963;
    v+=texture(shadowTex,s.xy+o).r<s.z-.0008?0.:1.;}
  return v/24.;
}
float potDist(vec3 p){vec2 q=abs(p.xz)-vec2(${POT.a - 2.5},${POT.b - 2.5});return length(max(q,0.))+min(max(q.x,q.y),0.)-1.5;}
vec3 lit(vec3 alb,vec3 p,vec3 n,vec3 g,float rough,float spec,float leaf,vec2 fc){
  vec3 up=abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0),t=normalize(cross(up,n)),b=cross(n,t);
  vec3 amb=vec3(0);float r0=ign(fc+17.)*1.05;vec3 o=p+n*.6;
  for(int i=0;i<6;i++){
    vec3 d;float w;
    if(i==0){d=n;w=.25;}else{float a=float(i)*1.2566+r0;d=normalize(n*.55+(t*cos(a)+b*sin(a))*.85);w=.15;}
    vec4 c=cone(o,d,.72,34.);
    float y=d.y*.5+.5;
    vec3 env=mix(bg*.62,sky,smoothstep(.1,.95,y));
    if(d.y<0.&&p.y>${(GROUND + 1).toFixed(1)}){float under=smoothstep(9.,0.,p.y-(${GROUND.toFixed(1)}));env*=1.-.35*under;}
    amb+=w*(env*(1.-c.a)+c.rgb*.55);
  }
  if(p.y<2.){float pd=potDist(p);amb*=mix(1.,smoothstep(-1.,9.,pd)*.65+.35,step(p.y,${(GROUND+1.6).toFixed(1)})*step(.0,n.y));}
  float nl=dot(n,sun),sh=shadow(p,n,fc);
  float wrap=mix(max(nl,0.),max((nl+.35)/1.35,0.),leaf);
  vec3 c=alb*(amb+sunCol*wrap*sh);
  if(leaf>0.){ // light arriving through thin foliage
    vec4 th=cone(p-n*.4,sun,.35,16.);
    c+=alb*sqrt(max(alb,0.))*sunCol*.5*leaf*exp(-th.a*4.2);
  }
  vec3 v=normalize(eye-p),h=normalize(v+sun);
  float a2=rough*rough;a2*=a2;float nh=max(dot(n,h),0.),k=nh*nh*(a2-1.)+1.;
  float F=spec+(1.-spec)*(rough<.45?1.:.22)*pow(1.-max(dot(n,v),0.),5.);
  c+=sunCol*sh*max(nl,0.)*min(a2/(k*k*3.1416),6.)*(spec+(1.-spec)*pow(1.-max(dot(h,v),0.),5.))*.8;
  if(spec>.03){vec3 r=reflect(-v,n);vec4 rc=cone(o,r,.25,40.);vec3 env=mix(bg*.75,sky*1.35,smoothstep(-.1,.7,r.y));
    env+=sunCol*.9*smoothstep(.72,.95,dot(r,normalize(sun+vec3(-.5,.2,.4))));c+=F*mix(env,rc.rgb,rc.a)*.85;}
  return c;
}
uniform float focus,aperture;
float coc(float d){return clamp((d-focus)/d*aperture,-1.,1.);}
`;
const VOX_VS = `
layout(location=0) in vec3 vp;layout(location=1) in vec3 vn;
layout(location=2) in vec4 ip;layout(location=3) in vec4 ic;layout(location=4) in vec4 iq;
uniform mat4 VP;out vec3 wp,wn,lp;out vec4 col;flat out float vr;
vec3 rot(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void main(){
  lp=vp;wn=rot(iq,vn);wp=ip.xyz+rot(iq,vp*ip.w);col=ic;
  vr=fract(sin(dot(floor(ic.w<.5||ic.w>1.5?ip.xyz:ic.rgb*999.),vec3(12.9898,78.233,37.719)))*43758.5453);
  gl_Position=VP*vec4(wp,1.);
}`;
const VOX_FS = LIGHT_GLSL + `
in vec3 wp,wn,lp;in vec4 col;flat in float vr;uniform float glow;out vec4 o;
void main(){
  vec3 n=normalize(wn),alb=max(col.rgb,0.);
  alb*=.93+.14*vr;
  float l=dot(alb,vec3(.3,.6,.1)),sat=max(alb.r,max(alb.g,alb.b))-min(alb.r,min(alb.g,alb.b));
  float leaf=smoothstep(.05,.16,l)*step(col.w,1.5);
  vec3 c=lit(alb,wp,n,wn,.5,.035*(1.-glow),leaf*(1.-glow*.6),gl_FragCoord.xy);
  c=mix(c,alb*1.15*(.55+.45*max(dot(n,normalize(eye-wp)),0.))+c*.35,glow);
  o=vec4(c,coc(distance(eye,wp)));
}`;
const DEPTH_FS = "void main(){}";
const MESH_VS = `layout(location=0) in vec3 vp;layout(location=1) in vec3 vn;uniform mat4 VP;out vec3 wp,wn;void main(){wp=vp;wn=vn;gl_Position=VP*vec4(vp,1.);}`;
const POT_FS = LIGHT_GLSL + `
in vec3 wp,wn;uniform vec3 glaze;out vec4 o;
float h3(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float ns(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);
  return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}
void main(){
  vec3 n=normalize(wn);
  // glaze thins to bare clay at the foot and the lip; fine iron speckle
  float drip=wp.y+5.2+.9*(ns(vec3(wp.x*.5,0.,wp.z*.5)))+.5*ns(wp*1.7);
  float g=smoothstep(-.12,.12,drip)*(1.-.55*smoothstep(.25,.55,wp.y+.25*ns(wp*1.3)));
  float sp=smoothstep(.8,.86,ns(wp*7.5))*.5*smoothstep(.35,.6,ns(wp*.9));
  vec3 clay=vec3(.24,.125,.075)*(.85+.3*ns(wp*4.));
  vec3 alb=mix(clay,glaze*(.94+.1*ns(wp*.6))*(1.-sp),g);
  vec3 c=lit(alb,wp,n,wn,mix(.8,.22,g),mix(.02,.05,g),0.,gl_FragCoord.xy);
  o=vec4(c,coc(distance(eye,wp)));
}`;
const STAGE_FS = LIGHT_GLSL + `
uniform mat4 invVP;uniform vec2 res;out vec4 o;
void main(){
  vec2 uv=gl_FragCoord.xy/res*2.-1.;vec4 f=invVP*vec4(uv,1.,1.);vec3 d=normalize(f.xyz/f.w-eye);
  float t=(${GROUND.toFixed(1)}-eye.y)/d.y;float wall=1.;vec3 c=bg;float dist=400.;
  float halo=exp(-dot(uv*vec2(.8,1.)-vec2(-.1,.12),uv*vec2(.8,1.)-vec2(-.1,.12))*.9);
  vec3 back=bg*mix(.80,1.10,halo);
  if(d.y<0.&&t<600.){
    vec3 p=eye+d*t,n=vec3(0,1,0);dist=t;
    float sh=shadow(p,n,gl_FragCoord.xy);
    vec4 a=cone(p+n*.6,n,1.1,50.);
    vec4 a2=cone(p+n*.6,normalize(vec3(.8,.5,.3)),.9,40.),a3=cone(p+n*.6,normalize(vec3(-.8,.5,.3)),.9,40.),a4=cone(p+n*.6,normalize(vec3(0.,.5,-.9)),.9,40.);
    vec4 oc=a*.4+(a2+a3+a4)*.2;
    float pot=smoothstep(-.5,10.,potDist(p));pot=.42+.58*sqrt(pot);
    vec3 am=(1.-oc.a*.75)*pot*vec3(1)+oc.rgb*.22;
    vec3 g=bg*(am*.56+sh*.50*vec3(1.03,1.,.95));
    wall=smoothstep(70.,190.,length(p));
    c=mix(g*mix(1.,1.04,halo),back,wall);
  }else c=back;
  o=vec4(c,coc(min(dist,260.)));
}`;
const POST_FS = `
uniform sampler2D src;uniform vec2 res;uniform float seed,radius,fade;uniform vec3 trail[32];uniform int trailN;uniform vec3 trailCol;out vec4 o;
float ign(vec2 p){return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));}
float h2(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
vec3 neutral(vec3 c){ // Khronos PBR Neutral: keeps saturated colours saturated
  float x=min(c.r,min(c.g,c.b)),off=x<.08?x-6.25*x*x:.04;c-=off;float p=max(c.r,max(c.g,c.b));
  if(p<.76)return c;float d=.24,np=1.-d*d/(p+d-.76);c*=np/p;return mix(c,vec3(np),1.-1./(.15*(p-np)+1.));}
void main(){
  vec2 fc=gl_FragCoord.xy,uv=fc/res;vec4 c0=texture(src,uv);
  vec3 acc=c0.rgb;float tot=1.,a=ign(fc)*6.2831853;
  for(int i=0;i<44;i++){
    float r=sqrt((float(i)+.5)/44.)*radius;vec2 q=uv+vec2(cos(a),sin(a))*r/res;a+=2.399963;
    vec4 s=textureLod(src,q,0.);
    float reach=abs(s.a)*radius;if(s.a>c0.a)reach=min(reach,abs(c0.a)*radius*1.6); // background never bleeds over what is in focus
    float w=smoothstep(r-1.,r+1.,reach);acc+=mix(acc/tot,s.rgb,w);tot+=1.;
  }
  vec3 c=acc/tot;
  float cut=0.;
  for(int i=0;i+1<trailN;i++){vec3 A=trail[i],B=trail[i+1];vec2 pa=fc-A.xy,ba=B.xy-A.xy;float h=clamp(dot(pa,ba)/max(dot(ba,ba),1e-3),0.,1.);
    float w=mix(A.z,B.z,h);cut=max(cut,smoothstep(w+.8,w-.8,length(pa-ba*h))*step(.05,w));}
  c=neutral(c);
  c=pow(max(c,0.),vec3(1./2.2));
  c=mix(c,trailCol,cut);
  c+=(h2(fc+seed)-.5)*.018;
  o=vec4(c,1.);
}`;

function roundedCube(b = .2) {
  const c = [-.5, -.5 + b, .5 - b, .5], v = [], h = .5 - b;
  for (let ax = 0; ax < 3; ax++) for (const s of [-1, 1]) {
    const at = (i, j) => {
      const p = [0, 0, 0]; p[ax] = s * .5; p[(ax + 1) % 3] = c[i]; p[(ax + 2) % 3] = c[j];
      const q = p.map(t => clamp(t, -h, h)), n = V.norm(V.sub(p, q));
      return [...V.add(q, n, b).map(t => t * .985), ...n];
    };
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const A = at(i, j), B = at(i + 1, j), C = at(i + 1, j + 1), D = at(i, j + 1);
      v.push(...(s > 0 ? [A, B, C, A, C, D] : [A, C, B, A, D, C]).flat());
    }
  }
  return new Float32Array(v);
}
function potMesh() {
  // offsets from the rim outline and heights, foot to inner wall
  const prof = [[-4.0, -6.1], [-3.3, -6.15], [-2.8, -5.85], [-2.1, -5.1], [-1.3, -4.0], [-.75, -2.8], [-.45, -1.8], [-.4, -1.3], [.15, -1.1], [.38, -.75], [.38, -.2], [.2, .12], [-.25, .28], [-.7, .22], [-.95, -.05], [-1.05, -1.2], [-1.1, -2.4]];
  const seg = 160, pt = (k, i) => {
    const t = i / seg * Math.PI * 2, n = 2 / 4.2, c = Math.cos(t), s = Math.sin(t), [d, y] = prof[clamp(k, 0, prof.length - 1)];
    return [Math.sign(c) * Math.abs(c) ** n * (POT.a + d), y, Math.sign(s) * Math.abs(s) ** n * (POT.b + d)];
  };
  const nrm = (k, i) => {
    const e = .25, a = V.sub(pt(k, i + e), pt(k, i - e)), b = V.sub(pt(Math.min(k + 1, prof.length - 1), i), pt(Math.max(k - 1, 0), i));
    return V.norm(V.cross(b, a));
  };
  const v = [], quad = (A, B, C, D) => v.push(...A, ...B, ...C, ...A, ...C, ...D);
  for (let k = 0; k + 1 < prof.length; k++) for (let i = 0; i < seg; i++) {
    const f = (a, b) => [...pt(a, b), ...nrm(a, b)]; quad(f(k, i), f(k + 1, i), f(k + 1, i + 1), f(k, i + 1));
  }
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) { // four cloud feet
    const cx = sx * (POT.a - 6.2), cz = sz * (POT.b - 5), R = 20, ring = [[1.7, GROUND], [1.95, GROUND + .35], [1.75, GROUND + .9], [1.6, GROUND + 1.6]];
    const g = (k, i) => { const t = i / R * 6.28318530718, n = V.norm([Math.cos(t), [-.2, 0, .1, 0][k], Math.sin(t)]); return [cx + Math.cos(t) * ring[k][0] * 1.35, ring[k][1], cz + Math.sin(t) * ring[k][0], ...n]; };
    for (let k = 0; k < 3; k++) for (let i = 0; i < R; i++) quad(g(k, i), g(k + 1, i), g(k + 1, i + 1), g(k, i + 1));
  }
  return new Float32Array(v);
}

class Renderer {
  constructor() {
    this.vox = program(VOX_VS, VOX_FS, "voxel"); this.voxD = program(VOX_VS, DEPTH_FS, "voxel depth");
    this.pot = program(MESH_VS, POT_FS, "pot"); this.potD = program(MESH_VS, DEPTH_FS, "pot depth");
    this.stage = program(TRI, STAGE_FS, "stage"); this.post = program(TRI, POST_FS, "post");
    this.vol = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, this.vol);
    gl.texStorage3D(gl.TEXTURE_3D, 6, gl.RGBA8, GW, GH, GD);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.CLAMP_TO_EDGE);
    this.SH = 2048; this.shTex = texture(this.SH, this.SH, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT); this.shFbo = framebuffer([], this.shTex);
    this.inst = new Float32Array((MAXB + 16000) * 12); this.instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf); gl.bufferData(gl.ARRAY_BUFFER, this.inst.byteLength, gl.DYNAMIC_DRAW);
    const cube = roundedCube(); this.cubeN = cube.length / 6; this.voxVAO = this.vao(cube, true);
    const pot = potMesh(); this.potN = pot.length / 6; this.potVAO = this.vao(pot, false);
    this.moss = this.bed(); this.w = 0; this.trail = []; this.frame = 0;
    this.maxS = FLOAT_OK ? Math.min(4, ...[gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES)[0] || 0]) : 0;
  }
  vao(data, instanced) {
    const v = gl.createVertexArray(); gl.bindVertexArray(v); const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, i * 12); }
    if (instanced) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
      for (let i = 0; i < 3; i++) { gl.enableVertexAttribArray(2 + i); gl.vertexAttribPointer(2 + i, 4, gl.FLOAT, false, 48, i * 16); gl.vertexAttribDivisor(2 + i, 1); }
    }
    return v;
  }
  bed() { // moss and grit, laid on the same grid as the tree
    const out = [], h = (x, z, k) => { const s = Math.sin(x * 127.1 + z * 311.7 + k * 74.7) * 43758.5453; return s - Math.floor(s); };
    for (let z = -12; z <= 12; z++) for (let x = -17; x <= 17; x++) {
      const e = (Math.abs(x) / (POT.a - 1.3)) ** 4.2 + (Math.abs(z) / (POT.b - 1.3)) ** 4.2; if (e > 1) continue;
      const wave = Math.sin(x * .45 + 1) * Math.cos(z * .5) + h(x, z, 1) * .9 + (Math.hypot(x + 2, z) < 8 ? .7 : 0), moss = wave > .15;
      const y = -.5 - (e > .72 ? .55 : 0) - (moss ? 0 : .35), t = h(x, z, 2);
      const col = moss ? [mix(.055, .15, t), mix(.10, .205, t), mix(.028, .036, t)] : [mix(.06, .15, t), mix(.042, .10, t), mix(.03, .065, t)];
      out.push({ x, y, z, col, s: h(x, z, 3), r: moss ? 1 : .9 });
    }
    return out;
  }
  resize(w, h) {
    if (w === this.w && h === this.h) return; this.w = w; this.h = h;
    for (const k of ["tex"]) if (this[k]) gl.deleteTexture(this[k]);
    if (this.rc) { gl.deleteRenderbuffer(this.rc); gl.deleteRenderbuffer(this.rd); gl.deleteFramebuffer(this.ms); gl.deleteFramebuffer(this.fbo); }
    const f = FLOAT_OK ? [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT] : [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE];
    this.tex = texture(w, h, ...f, gl.LINEAR); this.fbo = framebuffer([this.tex]);
    this.ms = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms);
    const rb = (fmt, at) => { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.maxS, fmt, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, r); return r; };
    this.rc = rb(f[0], gl.COLOR_ATTACHMENT0); this.rd = rb(gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT);
  }
  light(P, cam, look) {
    gl.useProgram(P.p); const u = P.u;
    bindTex(0, this.vol, u.vol, gl.TEXTURE_3D); bindTex(1, this.shTex, u.shadowTex);
    gl.uniformMatrix4fv(u.shadowM, false, this.shM); gl.uniformMatrix4fv(u.VP, false, cam.VP);
    gl.uniform3fv(u.sun, this.sun); gl.uniform3fv(u.sunCol, look.sunCol); gl.uniform3fv(u.sky, look.sky); gl.uniform3fv(u.bg, look.bg);
    gl.uniform3fv(u.eye, cam.eye); gl.uniform1f(u.focus, cam.focus); gl.uniform1f(u.aperture, cam.aperture);
  }
  draw(tree, debris, cam, look, time) {
    const { w, h } = this; let n = tree.instances(this.inst, 0);
    for (const m of this.moss) { // snow settles on the moss in winter
      const s = smooth(m.s * .8, m.s * .8 + .2, look.snow), o = n * 12, I = this.inst;
      I[o] = m.x; I[o + 1] = m.y; I[o + 2] = m.z; I[o + 3] = m.r;
      for (let k = 0; k < 3; k++) I[o + 4 + k] = mix(m.col[k] * mix(1, look.moss[k], .8), [.78, .85, .95][k], s);
      I[o + 7] = 2; I[o + 8] = I[o + 9] = I[o + 10] = 0; I[o + 11] = 1; n++;
    }
    n = debris.instances(this.inst, n); this.drawn = n;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.inst, 0, n * 12);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, this.vol);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, GW, GH, GD, gl.RGBA, gl.UNSIGNED_BYTE, tree.volume); gl.generateMipmap(gl.TEXTURE_3D);

    this.sun = V.norm(look.sun); const c = [0, 6, 0];
    this.shM = M.mul(M.ortho(56, 1, 220), M.look(V.add(c, this.sun, 110), c, [0, 1, 0]));
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.enable(gl.CULL_FACE); gl.depthMask(true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shFbo); gl.viewport(0, 0, this.SH, this.SH); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.voxD.p); gl.uniformMatrix4fv(this.voxD.u.VP, false, this.shM); gl.bindVertexArray(this.voxVAO); gl.drawArraysInstanced(gl.TRIANGLES, 0, this.cubeN, n);
    gl.disable(gl.CULL_FACE); gl.useProgram(this.potD.p); gl.uniformMatrix4fv(this.potD.u.VP, false, this.shM); gl.bindVertexArray(this.potVAO); gl.drawArrays(gl.TRIANGLES, 0, this.potN);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms); gl.viewport(0, 0, w, h); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); this.light(this.stage, cam, look); gl.uniformMatrix4fv(this.stage.u.invVP, false, cam.inv); gl.uniform2f(this.stage.u.res, w, h); fullscreen();
    gl.enable(gl.DEPTH_TEST);
    this.light(this.pot, cam, look); gl.uniform3fv(this.pot.u.glaze, look.glaze); gl.bindVertexArray(this.potVAO); gl.drawArrays(gl.TRIANGLES, 0, this.potN);
    gl.enable(gl.CULL_FACE); this.light(this.vox, cam, look); gl.uniform1f(this.vox.u.glow, look.glow); gl.bindVertexArray(this.voxVAO); gl.drawArraysInstanced(gl.TRIANGLES, 0, this.cubeN, n);
    gl.disable(gl.CULL_FACE); gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.fbo);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); const p = this.post; gl.useProgram(p.p);
    bindTex(0, this.tex, p.u.src); gl.uniform2f(p.u.res, w, h); gl.uniform1f(p.u.seed, (this.frame++ % 64) * 3.7); gl.uniform1f(p.u.radius, h * .017);
    const t = this.trail.slice(-32), d = new Float32Array(96); t.forEach((q, i) => d.set(q, i * 3));
    gl.uniform3fv(p.u.trail, d); gl.uniform1i(p.u.trailN, t.length); gl.uniform3fv(p.u.trailCol, look.trail || [1, 1, 1]); fullscreen();
  }
}
