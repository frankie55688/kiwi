// 球場環境：藍調時刻的夜間球場。地板的線是解析計算的（怎麼縮放都銳利），反光是真的鏡射。
import * as THREE from "three";
import { FT, netHeight, clamp } from "./replay.js";

const HW = 10 * FT, HL = 22 * FT, NVZ = 7 * FT, POST = 11 * FT;
const C = (c) => new THREE.Color(c);
const NOISE = `
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 p) { float a = .5, s = 0.; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 17.; a *= .5; } return s; }`;

function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

function textTexture(w, h, draw) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
const FONT = "'Barlow Condensed','Arial Narrow',sans-serif";

function sky() {
  const m = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { uTime: { value: 0 } },
    vertexShader: "varying vec3 vD; void main() { vD = position; gl_Position = (projectionMatrix * mat4(mat3(modelViewMatrix)) * vec4(position, 1.)).xyww; }",
    fragmentShader: `${NOISE} varying vec3 vD; uniform float uTime;
      void main() {
        vec3 d = normalize(vD); float az = atan(d.x, -d.z), e = d.y;
        float west = .5 + .5 * cos(az - .55);
        vec3 zen = vec3(.0035, .0075, .021), mid = vec3(.013, .036, .085), low = mix(vec3(.05, .085, .16), vec3(.62, .2, .1), pow(west, 3.));
        vec3 c = mix(mid, zen, smoothstep(.12, .75, e)); c = mix(low, c, smoothstep(-.02, .17 + .13 * west, e));
        c += vec3(.95, .32, .1) * pow(west, 7.) * exp(-max(e, 0.) * 17.) * .55;
        float cl = fbm(vec2(az * 2.2, e * 11.) + vec2(uTime * .004, 0.)); c = mix(c, c * .5 + vec3(.05, .025, .035) * west, smoothstep(.5, .8, cl) * smoothstep(.02, .1, e) * smoothstep(.5, .15, e) * .7);
        vec2 g = vec2(az, e) * 150.; float st = hash(floor(g)); c += vec3(.8, .9, 1.) * step(.9965, st) * smoothstep(.5, .1, length(fract(g) - .5)) * smoothstep(.2, .5, e) * .8;
        for (int k = 0; k < 2; k++) { // 遠方城市的剪影與燈火
          float n = k == 0 ? 46. : 74., u = az * n / 6.2832 + float(k) * 9.7, b = floor(u), h = (k == 0 ? .035 : .02) + .055 * pow(hash(vec2(b, 3. + float(k))), 3.) * (.6 + .6 * noise(vec2(u * .13, 1.)));
          float in_ = step(e, h) * step(.06, fract(u)); vec3 wall = k == 0 ? vec3(.012, .02, .042) : vec3(.007, .012, .026);
          vec2 w = vec2(fract(u) * 15., e * 620.); float lit = step(.86, hash(floor(w) + b * 7.)) * step(.35, fract(w.x)) * step(.4, fract(w.y));
          c = mix(c, wall + lit * mix(vec3(.5, .28, .1), vec3(.22, .32, .5), hash(floor(w))) * .3, in_);
        }
        gl_FragColor = vec4(c, 1.);
      }` });
  const s = new THREE.Mesh(new THREE.SphereGeometry(80, 48, 32), m);
  s.renderOrder = -10; s.frustumCulled = false;
  return s;
}

function floor(uniforms) {
  const logo = textTexture(1024, 160, (x, w, h) => {
    x.clearRect(0, 0, w, h); x.fillStyle = "#fff"; x.textAlign = "center"; x.textBaseline = "middle"; x.font = `600 132px ${FONT}`; x.fillText("pickle.replay", w / 2, h / 2 + 6);
  });
  const m = new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0 });
  Object.assign(uniforms, { uMirror: { value: null }, uMirrorM: { value: new THREE.Matrix4() }, uReflect: { value: 1 }, uLogo: { value: logo }, uPulse: { value: new THREE.Vector4() } });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vW; varying vec4 vM; uniform mat4 uMirrorM;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvec4 wp = modelMatrix * vec4(position, 1.); vW = wp.xyz; vM = uMirrorM * wp;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>
      varying vec3 vW; varying vec4 vM; uniform sampler2D uMirror, uLogo; uniform float uReflect; ${NOISE}
      float band(float d, float a, float b) { float w = max(fwidth(d) * .75, 1e-5); return (smoothstep(a - w, a + w, d) - smoothstep(b - w, b + w, d)); }
      float inside(float d, float a) { float w = max(fwidth(d) * .75, 1e-5); return 1. - smoothstep(a - w, a + w, d); }
      float line; float gloss;
      vec3 court(vec2 p) {
        vec2 q = abs(p); const float LW = .0508;
        float in_ = inside(q.x, ${HW.toFixed(4)}) * inside(q.y, ${HL.toFixed(4)}), kit = in_ * inside(q.y, ${NVZ.toFixed(4)});
        vec3 c = mix(vec3(.012, .036, .078), vec3(.018, .115, .34), in_); c = mix(c, vec3(.045, .235, .43), kit);
        float far_ = clamp(1. - fwidth(p.x) * 26., 0., 1.);
        c *= 1. + (noise(p * 210.) - .5) * .16 * far_ + (fbm(p * 1.3) - .47) * .22;
        float lx = inside(q.x, ${HW.toFixed(4)}), lz = inside(q.y, ${HL.toFixed(4)});
        line = max(max(band(q.x, ${(HW - 0.0508).toFixed(4)}, ${HW.toFixed(4)}) * lz, band(q.y, ${(HL - 0.0508).toFixed(4)}, ${HL.toFixed(4)}) * lx),
          max(band(q.y, ${(NVZ - 0.0508).toFixed(4)}, ${NVZ.toFixed(4)}) * lx, band(p.x, -LW * .5, LW * .5) * lz * (1. - inside(q.y, ${NVZ.toFixed(4)}))));
        vec2 l = vec2(p.x / 5.4 + .5, (abs(p.y) - ${(HL + 1.55).toFixed(3)}) * (p.y > 0. ? -1. : 1.) / .84 + .5);
        if (l.x > 0. && l.x < 1. && l.y > 0. && l.y < 1.) c = mix(c, vec3(.05, .13, .25), texture2D(uLogo, l).a * .9);
        c = mix(c, vec3(.86, .89, .92) * (.94 + .08 * noise(p * 60.)), line);
        gloss = mix(.55, .8, line) + .1 * (noise(p * 9.) - .5);
        return c;
      }`)
      .replace("#include <color_fragment>", "diffuseColor.rgb = court(vW.xz);")
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = gloss;")
      .replace("#include <opaque_fragment>", `{
        vec3 V = normalize(cameraPosition - vW); float f = .035 + .965 * pow(1. - saturate(V.y), 5.);
        vec2 uv = vM.xy / vM.w + (vec2(noise(vW.xz * 38.), noise(vW.zx * 38. + 9.)) - .5) * .0022; float r = .0035;
        vec3 s = texture2D(uMirror, uv).rgb * .3;
        s += (texture2D(uMirror, uv + vec2(r, r * 2.4)).rgb + texture2D(uMirror, uv + vec2(-r, r * 3.2)).rgb + texture2D(uMirror, uv + vec2(r, -r * 3.2)).rgb + texture2D(uMirror, uv + vec2(-r, -r * 2.4)).rgb) * .175;
        outgoingLight += min(s, vec3(2.2)) * f * uReflect * (1. - .5 * line);
        float d = length(vW.xz * vec2(.075, .05)); outgoingLight *= 1. - .55 * smoothstep(.55, 1.5, d);
      }
      #include <opaque_fragment>`);
  };
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(70, 80), m);
  mesh.rotation.x = -Math.PI / 2; mesh.receiveShadow = true;
  return mesh;
}

function net() {
  const g = new THREE.Group(), N = 72, uni = { uHit: { value: new THREE.Vector4(0, 0.6, 0, 9) } }; // x, y, 強度（帶方向）, 經過秒數
  const top = (x) => netHeight(x / FT + 10) * FT;
  const bulge = "uniform vec4 uHit; float bulge(vec2 p) { float d = length((p - uHit.xy) * vec2(1., 1.3)), a = uHit.w; return uHit.z * exp(-d * d * 3.2) * exp(-a * 3.) * cos(a * 17. - d * 3.) * step(0., a); }";
  const mesh = new THREE.PlaneGeometry(2 * POST, 1, N, 10), p = mesh.attributes.position;
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), v = p.getY(i) + 0.5; p.setY(i, 0.03 + v * (top(x) - 0.05)); }
  const net_ = new THREE.Mesh(mesh, new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, depthWrite: false, uniforms: uni,
    vertexShader: `${bulge} varying vec2 vP; void main() { vP = position.xy; vec3 q = position; q.z += bulge(q.xy) * smoothstep(0., .2, q.y); gl_Position = projectionMatrix * modelViewMatrix * vec4(q, 1.); }`,
    fragmentShader: `varying vec2 vP; void main() {
      vec2 g = vP / .041, w = fwidth(g), d = abs(fract(g) - .5); float t = .075;
      vec2 l = smoothstep(vec2(.5) - t - w, vec2(.5) - t + w * .5, d); vec2 a2 = mix(l, vec2(t * 2.), clamp(w * 1.6 - .35, 0., 1.));
      float a = 1. - (1. - a2.x) * (1. - a2.y); a = max(a, smoothstep(.05, .035, vP.y) * .8);
      gl_FragColor = vec4(vec3(.012, .017, .028) + .05 * smoothstep(.4, .9, vP.y), a * .92);
      #include <colorspace_fragment>
    }` }));
  net_.renderOrder = 4;
  const shape = []; // 白色帆布邊：沿著下垂的曲線
  const tape = new THREE.BoxGeometry(2 * POST, 0.052, 0.022, N, 1, 1), q = tape.attributes.position;
  for (let i = 0; i < q.count; i++) q.setY(i, q.getY(i) + top(q.getX(i)) - 0.026);
  const white = new THREE.MeshStandardMaterial({ color: 0xf4f7fa, roughness: 0.75, emissive: 0xdfe9f5, emissiveIntensity: 0.1 });
  white.onBeforeCompile = (sh) => { sh.uniforms.uHit = uni.uHit; sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\n" + bulge).replace("#include <begin_vertex>", "#include <begin_vertex>\ntransformed.z += bulge(position.xy) * .55;"); };
  const tape_ = new THREE.Mesh(tape, white); tape_.castShadow = true;
  g.add(net_, tape_);
  const metal = new THREE.MeshStandardMaterial({ color: 0x1a2233, roughness: 0.4, metalness: 0.7 });
  for (const s of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.04, 0.95, 20), metal); post.position.set(s * (POST + 0.03), 0.475, 0); post.castShadow = true;
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.03, 28), metal); foot.position.set(s * (POST + 0.03), 0.015, 0);
    const knob = new THREE.Mesh(new THREE.SphereGeometry(0.045, 18, 12), white); knob.position.set(s * (POST + 0.03), 0.965, 0);
    g.add(post, foot, knob);
  }
  // 網子的影子（網眼太細，陰影貼圖畫不出來）
  const sh = new THREE.Mesh(new THREE.PlaneGeometry(2 * POST, 0.55), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2,
    vertexShader: "varying vec2 vU; void main() { vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: "varying vec2 vU; void main() { float d = abs(vU.y - .5) * 2.; gl_FragColor = vec4(0., .008, .02, .34 * exp(-d * d * 5.) * smoothstep(0., .03, vU.x) * smoothstep(1., .97, vU.x)); }" }));
  sh.rotation.x = -Math.PI / 2; sh.position.y = 0.002;
  g.add(sh);
  g.userData.uni = uni; g.userData.veil = [net_, sh]; g.userData.solid = [white, metal]; // veil：疊在原影片上時不用畫；solid：只留遮擋的作用
  return g;
}

/** 場邊 LED 看板：文字繞場一圈接續不斷，其中兩格即時顯示這一拍的球速與拍數 */
function boards(uni) {
  const tex = textTexture(2048, 128, () => 0), x = tex.image.getContext("2d"), w = tex.image.width, h = tex.image.height; let last = "";
  const show = (speed, count, color) => {
    const items = [["pickle.replay", "#eaf6ff", 700], [count, "#5fe0d0", 600], ["pickle.replay", "#eaf6ff", 700], [speed, color, 700]], key = items.join(); if (key === last) return; last = key;
    x.fillStyle = "#04101f"; x.fillRect(0, 0, w, h); x.textBaseline = "middle"; x.textAlign = "center";
    items.forEach(([s, c, wt], i) => {
      const big = i === 1 ? 74 : 92; x.font = `${wt} ${big}px ${FONT}`; const k = Math.min(1, (w / 4 - 70) / x.measureText(s).width); x.font = `${wt} ${Math.floor(big * k)}px ${FONT}`;
      x.fillStyle = c; x.fillText(s, (i + 0.5) * (w / 4), h / 2 + 4); x.fillStyle = "#12395f"; x.fillRect(i * (w / 4) - 3, 30, 6, h - 60);
    });
    tex.needsUpdate = true;
  };
  show("3D REPLAY", "RALLY", "#ff8a73"); tex.wrapS = THREE.RepeatWrapping; uni.uBoard = { value: tex };
  const mat = new THREE.ShaderMaterial({ uniforms: uni,
    vertexShader: "varying vec2 vU; void main() { vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: `uniform sampler2D uBoard; uniform float uTime, uExcite; varying vec2 vU; void main() {
      vec3 c = texture2D(uBoard, vec2(vU.x - uTime * .012, vU.y)).rgb;
      vec2 px = vec2(vU.x * 620., vU.y * 38.); float led = mix(.82, 1.12, smoothstep(.45, .15, length(fract(px) - .5))); led = mix(led, 1., clamp(max(fwidth(px.x), fwidth(px.y)) * 1.4, 0., 1.));
      vec3 wave = vec3(1., .42, .3) * smoothstep(.12, 0., abs(fract(vU.x * 2. - uTime * .9) - .5) - .1) * uExcite;
      float frame = smoothstep(.03, .07, vU.y) * smoothstep(.97, .93, vU.y);
      gl_FragColor = vec4((c * 1.7 * led + wave * .8) * frame + vec3(.003, .008, .016), 1.); }` });
  const g = new THREE.Group(), H = 0.78, X = 6.5, Z = 11.3, gap = 1.1, back = new THREE.MeshStandardMaterial({ color: 0x0a1220, roughness: 0.9 }), per = (4 * X + 4 * Z) / 6; // 一圈剛好重複六次
  /** at：這塊看板左端是繞場第幾公尺 */
  const add = (len, px, pz, ry, at) => {
    const p = new THREE.PlaneGeometry(len, H), uv = p.attributes.uv; for (let i = 0; i < 4; i++) uv.setX(i, (at + uv.getX(i) * len) / per);
    const m = new THREE.Mesh(p, mat); m.position.set(px, H / 2 + 0.03, pz); m.rotation.y = ry; g.add(m);
    const b = new THREE.Mesh(new THREE.BoxGeometry(len, H + 0.04, 0.1), back); b.position.copy(m.position); b.rotation.y = ry; b.translateZ(-0.06); g.add(b);
  };
  const side = Z - gap, mid = (Z + gap) / 2, R = 2 * X, F = R + 2 * Z, L = F + 2 * X;
  add(2 * X, 0, -Z, 0, 0); add(side, X, -mid, -Math.PI / 2, R); add(side, X, mid, -Math.PI / 2, R + Z + gap);
  add(2 * X, 0, Z, Math.PI, F); add(side, -X, mid, Math.PI / 2, L); add(side, -X, -mid, Math.PI / 2, L + Z + gap);
  g.show = show; return g;
}

/** 看台與觀眾：一個繪製呼叫畫完所有人；得分時起立舉手 */
function crowd(uni, density) {
  const g = new THREE.Group(), R = rng(7), seats = [], step = new THREE.MeshStandardMaterial({ color: 0x0b1424, roughness: 0.95 });
  const tiers = (n, along, x0, z0, dx, dz, ry, y0, rise, run) => {
    for (let k = 0; k < n; k++) {
      const y = y0 + k * rise, cx = x0 + dx * k * run, cz = z0 + dz * k * run;
      const b = new THREE.Mesh(new THREE.BoxGeometry(along, y, run), step); b.position.set(cx, y / 2, cz); b.rotation.y = ry; b.receiveShadow = false; g.add(b);
      for (let u = -along / 2 + 0.3; u < along / 2 - 0.2; u += 0.56) {
        if (R() > density) continue;
        const v = u + (R() - 0.5) * 0.14;
        seats.push([cx + Math.cos(ry) * v, y, cz - Math.sin(ry) * v, ry + (R() - 0.5) * 0.5, 0.92 + R() * 0.2]);
      }
    }
  };
  tiers(8, 26, 0, -13.1, 0, -1, 0, 0.75, 0.52, 0.92);
  for (const s of [-1, 1]) tiers(7, 21, s * 8.6, 0, s, 0, s < 0 ? Math.PI / 2 : -Math.PI / 2, 0.62, 0.5, 0.92);
  tiers(3, 24, 0, 13.4, 0, 1, Math.PI, 0.4, 0.34, 0.95);
  // 一位觀眾：身體、頭、兩隻手臂（平常收在身體裡）
  const parts = [], tag = (geo, part) => { const n = geo.index ? geo.toNonIndexed() : geo; n.setAttribute("aPart", new THREE.BufferAttribute(new Float32Array(n.attributes.position.count).fill(part), 1)); parts.push(n); };
  const body = new THREE.LatheGeometry([[0.13, 0], [0.14, 0.14], [0.168, 0.36], [0.16, 0.46], [0.1, 0.53], [0.05, 0.56], [0.048, 0.62]].map(([a, b]) => new THREE.Vector2(a, b)), 10); body.scale(1.42, 1, 0.8); body.computeVertexNormals(); tag(body, 0);
  const lap = new THREE.BoxGeometry(0.34, 0.15, 0.42); lap.translate(0, 0.07, 0.2); tag(lap, 3);
  const head = new THREE.IcosahedronGeometry(0.118, 1); head.scale(0.9, 1.1, 1); head.translate(0, 0.715, 0.025); tag(head, 1);
  for (const s of [-1, 1]) { const a = new THREE.CylinderGeometry(0.036, 0.05, 0.36, 5, 1); a.rotateZ(s * 0.16); a.rotateX(-0.35); a.translate(s * 0.235, 0.29, 0.075); tag(a, 4); }
  for (const s of [-1, 1]) { const a = new THREE.CylinderGeometry(0.035, 0.045, 0.52, 5, 1); a.translate(0, 0.26, 0); a.rotateZ(-s * 0.3); a.translate(s * 0.17, 0.5, 0.02); tag(a, 2); }
  const count = parts.reduce((n, p) => n + p.attributes.position.count, 0), geo = new THREE.InstancedBufferGeometry();
  for (const [name, size] of [["position", 3], ["normal", 3], ["aPart", 1]]) { const a = new Float32Array(count * size); let o = 0; for (const p of parts) { a.set(p.attributes[name].array, o); o += p.attributes[name].array.length; } geo.setAttribute(name, new THREE.BufferAttribute(a, size)); }
  const seat = new Float32Array(seats.length * 4), look = new Float32Array(seats.length * 4), col = new Float32Array(seats.length * 3), c = new THREE.Color();
  const shirts = ["#b9c6d6", "#28405f", "#1a2a44", "#23364f", "#101a2b", "#8fa1b8", "#2f5585", "#46586f", "#5a6b80", "#5b2f3b", "#d5dee8", "#1d4a58", "#c4574b", "#1f8f88", "#39485c", "#6b5a45"], skins = ["#d9a883", "#8d5a3c", "#e8c1a0", "#5f3b28", "#c58a63"];
  seats.forEach((s, i) => { seat.set([s[0], s[1], s[2], s[3]], 4 * i); c.set(skins[(R() * skins.length) | 0]); look.set([R(), s[4], 0, 0], 4 * i); look[4 * i + 2] = c.r * 0.6 + c.g * 0.3; c.set(shirts[(R() * shirts.length) | 0]); col.set([c.r, c.g, c.b], 3 * i); });
  geo.setAttribute("aSeat", new THREE.InstancedBufferAttribute(seat, 4)); geo.setAttribute("aLook", new THREE.InstancedBufferAttribute(look, 4)); geo.setAttribute("aCol", new THREE.InstancedBufferAttribute(col, 3));
  geo.instanceCount = seats.length;
  const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({ uniforms: uni,
    vertexShader: `attribute vec4 aSeat, aLook; attribute vec3 aCol; attribute float aPart; uniform float uTime, uExcite; varying vec3 vC, vN; varying float vH;
      void main() {
        float ph = aLook.x * 6.2832, e = clamp(uExcite * 1.5 - aLook.x * .5, 0., 1.); vec3 p = position;
        if (aPart > 1.5 && aPart < 2.5) p = mix(vec3(0., .4, 0.), p + vec3(0., 0., .06 * sin(uTime * 9. + ph)), e);
        p *= aLook.y; p.y += e * (.16 + .09 * abs(sin(uTime * (6. + 2. * aLook.x) + ph))) + .006 * sin(uTime * 1.7 + ph); p.x += .02 * sin(uTime * .7 + ph * 3.);
        float s = sin(aSeat.w), c = cos(aSeat.w); vec3 q = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z) + aSeat.xyz; vN = vec3(c * normal.x + s * normal.z, normal.y, -s * normal.x + c * normal.z);
        vec3 sk = mix(vec3(.3, .15, .08), vec3(.62, .38, .26), aLook.z * 1.6), hr = mix(vec3(.01, .008, .007), vec3(.09, .05, .025), fract(aLook.x * 5.1));
        vC = aPart < .5 ? (position.y > .55 ? sk : aCol) : aPart > 3.5 ? aCol * .82 : aPart > 2.5 ? vec3(.012, .018, .03) + aCol * .12 : aPart > 1.5 ? mix(aCol, sk, step(.62, position.y)) : mix(sk, hr, step(.715 + position.z * .5, position.y)); vH = position.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(q, 1.); vN = normalize(vN); vC *= .75 + .5 * fract(aLook.x * 7.3);
        float back = length(aSeat.xz * vec2(.075, .05)); vC *= mix(1., .38, smoothstep(.75, 1.35, back));
      }`,
    fragmentShader: `varying vec3 vC, vN; varying float vH; void main() { vec3 n = normalize(vN); float d = .07 + .3 * max(dot(n, normalize(vec3(.35, .8, .5))), 0.) + .1 * max(n.y, 0.); gl_FragColor = vec4(vC * d * vec3(.72, .84, 1.) * smoothstep(-.05, .35, vH + .1), 1.);\n#include <colorspace_fragment>\n}` }));
  m.frustumCulled = false; g.add(m);
  // 觀眾席的閃光燈
  const pts = new Float32Array(150), P = new THREE.BufferGeometry();
  for (let i = 0; i < 50; i++) { const s = seats[(R() * seats.length) | 0]; pts.set([s[0], s[1] + 0.85, s[2]], 3 * i); }
  P.setAttribute("position", new THREE.BufferAttribute(pts, 3)); P.setAttribute("aK", new THREE.BufferAttribute(Float32Array.from({ length: 50 }, () => R() * 100), 1));
  const flash = new THREE.Points(P, new THREE.ShaderMaterial({ uniforms: uni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: "attribute float aK; uniform float uTime, uExcite; varying float vA; void main() { float per = mix(9., 2.2, uExcite), k = floor(uTime / per + aK), f = fract(uTime / per + aK) * per; vA = step(fract(sin(k * 91.7 + aK) * 4375.5), .25 + .5 * uExcite) * exp(-f * 16.); vec4 v = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * v; gl_PointSize = 240. / -v.z; }",
    fragmentShader: "varying float vA; void main() { vec2 p = gl_PointCoord - .5; float d = length(p); float s = exp(-d * d * 60.) + .5 * exp(-abs(p.x) * 60.) * exp(-abs(p.y) * 9.) + .5 * exp(-abs(p.y) * 60.) * exp(-abs(p.x) * 9.); gl_FragColor = vec4(vec3(1.5, 1.6, 1.8) * s * vA, s * vA); }" }));
  flash.frustumCulled = false; g.add(flash);
  return g;
}

function towers(uni) {
  const g = new THREE.Group(), steel = new THREE.MeshStandardMaterial({ color: 0x141d2e, roughness: 0.6, metalness: 0.5 }), lamp = new THREE.MeshBasicMaterial({ color: C("#f3f8ff").multiplyScalar(6) });
  const glowT = textTexture(128, 128, (x) => { const r = x.createRadialGradient(64, 64, 0, 64, 64, 64); r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.12, "rgba(210,232,255,.5)"); r.addColorStop(0.4, "rgba(120,170,255,.1)"); r.addColorStop(1, "rgba(60,110,255,0)"); x.fillStyle = r; x.fillRect(0, 0, 128, 128); });
  const beam = new THREE.ShaderMaterial({ uniforms: uni, transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    vertexShader: "varying vec2 vU; varying vec3 vN, vV; void main() { vU = uv; vec4 p = modelViewMatrix * vec4(position, 1.); vN = normalMatrix * normal; vV = -p.xyz; gl_Position = projectionMatrix * p; }",
    fragmentShader: `${NOISE} uniform float uTime; varying vec2 vU; varying vec3 vN, vV; void main() { float f = pow(abs(dot(normalize(vN), normalize(vV))), 2.2), a = vU.y * vU.y * f * (.7 + .5 * noise(vec2(vU.x * 14. + uTime * .05, vU.y * 4. - uTime * .06))); gl_FragColor = vec4(vec3(.42, .6, 1.) * a * .075, 1.); }` });
  for (const [x, z] of [[-13.5, -15], [13.5, -15], [-15.5, 9], [15.5, 9]]) {
    const H = 12.5, t = new THREE.Group(); t.position.set(x, 0, z);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.22, H, 10), steel); pole.position.y = H / 2; t.add(pole);
    const hd = new THREE.Group(); hd.position.y = H; hd.lookAt(new THREE.Vector3(-x * 0.9, -H * 1.0, -z * 0.9)); t.add(hd);
    hd.add(new THREE.Mesh(new THREE.BoxGeometry(3, 1.5, 0.18), steel));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 2; j++) { const l = new THREE.Mesh(new THREE.CircleGeometry(0.23, 20), lamp); l.position.set((i - 2) * 0.57, (j - 0.5) * 0.62, 0.1); hd.add(l); }
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowT, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.75, fog: false })); s.scale.setScalar(9); s.position.set(0, 0, 0.4); hd.add(s);
    const L = 18, cone = new THREE.CylinderGeometry(0.9, 5.2, L, 40, 1, true); cone.translate(0, -L / 2, 0); cone.rotateX(-Math.PI / 2);
    const b = new THREE.Mesh(cone, beam); b.position.z = 0.2; b.renderOrder = 8; hd.add(b);
    g.add(t);
  }
  return g;
}

export class Arena {
  constructor(scene, renderer, { crowdDensity = 0.86 } = {}) {
    this.scene = scene; this.renderer = renderer;
    this.uni = { uTime: { value: 0 }, uExcite: { value: 0 } }; this.floorUni = {};
    scene.fog = new THREE.FogExp2(0x0a1628, 0.0085);
    this.sky = sky(); this.floor = floor(this.floorUni); this.net = net(); this.boards = boards(this.uni); this.crowd = crowd(this.uni, crowdDensity); this.towers = towers(this.uni);
    scene.add(this.sky, this.floor, this.net, this.boards, this.crowd, this.towers);
    scene.add(new THREE.HemisphereLight(0x9cc4ff, 0x1b3a66, 0.85));
    this.lights = [];
    for (const [col, k, x, y, z, sh] of [[0xfff3e2, 2.3, -6.5, 11, 6.5, 1], [0xd8e8ff, 1.7, 7, 11, -6, 1], [0xffb59a, 0.5, 9, 4, -12, 0]]) {
      const l = new THREE.DirectionalLight(col, k); l.position.set(x, y, z);
      if (sh) { l.castShadow = true; l.shadow.mapSize.set(2048, 2048); const c = l.shadow.camera; c.left = -7.5; c.right = 7.5; c.top = 9.5; c.bottom = -9.5; c.near = 2; c.far = 30; l.shadow.bias = -0.0004; l.shadow.normalBias = 0.018; l.shadow.radius = 3.5; }
      scene.add(l, l.target); this.lights.push(l);
    }
    this.env();
    this.mirror = new THREE.WebGLRenderTarget(16, 16, { type: THREE.HalfFloatType, generateMipmaps: false });
    this.soft = new THREE.WebGLRenderTarget(16, 16, { type: THREE.HalfFloatType, generateMipmaps: false, depthBuffer: false });
    this.floorUni.uMirror.value = this.soft.texture; this.mcam = new THREE.PerspectiveCamera(); this.reflect = true;
    this.excite = 0;
  }

  /** 環境反射：夜空加幾片燈箱 */
  env() {
    const s = new THREE.Scene(); s.add(sky());
    for (const [x, y, z, w, h, k] of [[-6, 9, 6, 5, 2.5, 26], [6, 9, -6, 5, 2.5, 22], [-9, 2, 0, 0.6, 12, 5], [9, 2, 0, 0.6, 12, 5], [0, 1.4, -12, 14, 0.8, 3]]) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: C("#e6f0ff").multiplyScalar(k), side: THREE.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m);
    }
    const g = new THREE.PMREMGenerator(this.renderer); this.scene.environment = g.fromScene(s, 0.02).texture; this.scene.environmentIntensity = 0.55; g.dispose();
  }

  resize(w, h) { this.mirror.setSize(Math.max(8, Math.round(w)), Math.max(8, Math.round(h))); this.soft.setSize(Math.max(8, Math.round(w / 2)), Math.max(8, Math.round(h / 2))); }

  netHit(xFt, zFt, dir) { this.hitAt = { x: (xFt - 10) * FT, y: clamp(zFt * FT, 0.15, 0.85), dir }; }

  update(t, dt, excite) {
    this.uni.uTime.value = t; this.sky.material.uniforms.uTime.value = t;
    this.excite += (excite - this.excite) * Math.min(1, dt * (excite > this.excite ? 5 : 1.6)); this.uni.uExcite.value = this.excite;
  }

  /** 把場景從地板下面往上看再畫一次（觀眾與地板除外） */
  renderMirror(camera, hide) {
    this.floorUni.uReflect.value = this.reflect ? 1 : 0;
    if (!this.reflect) return;
    const c = this.mcam, e = camera.matrixWorld.elements, eye = new THREE.Vector3(e[12], -e[13], e[14]);
    c.position.copy(eye); c.up.set(e[4], -e[5], e[6]); c.lookAt(eye.x - e[8], eye.y + e[9], eye.z - e[10]); c.near = camera.near; c.far = camera.far;
    c.updateMatrixWorld(); c.projectionMatrix.copy(camera.projectionMatrix); c.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    this.floorUni.uMirrorM.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(c.projectionMatrix).multiply(c.matrixWorldInverse);
    const off = [this.floor, this.crowd, ...hide].filter((o) => o.visible); off.forEach((o) => { o.visible = false; });
    const r = this.renderer, old = r.getRenderTarget(), auto = r.shadowMap.autoUpdate; r.shadowMap.autoUpdate = false;
    r.setRenderTarget(this.mirror); r.clear(); r.render(this.scene, c); r.setRenderTarget(old); r.shadowMap.autoUpdate = auto;
    off.forEach((o) => { o.visible = true; });
  }
}
