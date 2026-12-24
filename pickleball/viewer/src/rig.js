// 球員：蒙皮人偶 + 球拍，由追蹤到的 3D 關節驅動。
// 手腕、腳踝用反向運動學放到追蹤到的位置，手肘、膝蓋朝追蹤到的方向彎；身材照這個人的骨頭長度拉長縮短。
// 擊球前後只補上「球拍離球還差多少」，揮拍的快慢照真人的動作。舊的紀錄（骨頭長度不固定）改用關節的方向。
import * as THREE from "three";
import { JOINTS as REST, BONES, GRIP, LINES, PARTS, VERTS, FACES, DATA } from "./mannequin.js";
import { FT, JOINT as J, NJ, clamp, smooth, toScene } from "./replay.js";

const V3 = THREE.Vector3, Q4 = THREE.Quaternion, M4 = THREE.Matrix4;
const B = Object.fromEntries(BONES.map((b, i) => [b, i]));
const rest = {};
for (const [k, p] of Object.entries(REST)) rest[k] = new V3(...p);
const mirror = (v) => new V3(-v.x, v.y, v.z);
const boneRest = [rest.hips, rest.spine, rest.chest, rest.neck, rest.head, rest.shoulder, rest.elbow, rest.wrist, mirror(rest.shoulder), mirror(rest.elbow),
  mirror(rest.wrist), rest.thigh, rest.knee, rest.ankle, mirror(rest.thigh), mirror(rest.knee), mirror(rest.ankle)];
const len = (a, b) => a.distanceTo(b);
const L = { upper: len(rest.shoulder, rest.elbow), fore: len(rest.elbow, rest.wrist), thigh: len(rest.thigh, rest.knee), shin: len(rest.knee, rest.ankle) };
// 握拍（左手，靜止姿勢，從手腕算起）：握把穿過拳頭；拍面和掌心平行
const GRIP_AT = new V3(...GRIP.at), GRIP_AXIS = new V3(...GRIP.axis), PALM = new V3(...GRIP.palm), SWEET = GRIP_AT.clone().addScaledVector(GRIP_AXIS, 0.222); // SWEET：拍面中心
const REACH = SWEET.clone().addScaledVector(PALM, -SWEET.dot(PALM)).length(); // 手腕 → 拍面中心（公尺，沿著拍面）
const TRUNK = rest.shoulder.y - rest.thigh.y; // 髖關節 → 肩關節的高度
const UP = new V3(0, 1, 0);

const RIGHT = BONES.map((b) => B[b.replace(/L$/, "R")]), CAP = 2;
/** 解開 mannequin.js：手臂、腿、鞋襪只存左邊，右邊由鏡射得到。帽子放在最後，沒戴帽子的人就不畫那一段 */
let shapes = null;
function bodyGeometry(cap) {
  if (shapes) return shapes[+cap];
  const bin = Uint8Array.from(atob(DATA), (c) => c.charCodeAt(0)); let o = 0;
  const take = (T, n) => { const a = new T(bin.buffer.slice(o, o + n * T.BYTES_PER_ELEMENT)); o += n * T.BYTES_PER_ELEMENT; return a; };
  const q = take(Uint16Array, VERTS * 3), n = take(Int8Array, VERTS * 3), si = take(Uint8Array, VERTS * 4), sw = take(Uint8Array, VERTS * 4), idx = take(Uint16Array, FACES * 3);
  const sum = (k) => PARTS.reduce((v, p) => v + p[k] * (1 + p[5]), 0), N = sum(2), F = sum(4), pos = new Float32Array(N * 3), nor = new Int8Array(N * 3), kind = new Uint8Array(N), bone = new Uint8Array(N * 4), weight = new Uint8Array(N * 4), tri = new Uint16Array(F * 3);
  let v = 0, f = 0, bare = 0;
  for (const [k, v0, nv, f0, nf, both] of PARTS) for (let m = 0; m <= both; m++) {
    if (k === CAP) bare = bare || f * 3;
    const x = m ? -1 : 1;
    for (let i = 0; i < nv; i++) {
      const a = 3 * (v0 + i), b = 3 * (v + i); kind[v + i] = k;
      pos[b] = ((q[a] / 65535) * 2 - 1) * x; pos[b + 1] = (q[a + 1] / 65535) * 2 - 0.1; pos[b + 2] = (q[a + 2] / 65535) * 2 - 1;
      nor[b] = n[a] * x; nor[b + 1] = n[a + 1]; nor[b + 2] = n[a + 2];
      for (let j = 0; j < 4; j++) { const w = si[4 * (v0 + i) + j]; bone[4 * (v + i) + j] = m ? RIGHT[w] : w; weight[4 * (v + i) + j] = sw[4 * (v0 + i) + j]; }
    }
    for (let i = 0; i < nf; i++) for (let j = 0; j < 3; j++) tri[3 * (f + i) + (m && j ? 3 - j : j)] = idx[3 * (f0 + i) + j] - v0 + v;
    v += nv; f += nf;
  }
  const A = { position: new THREE.BufferAttribute(pos, 3), normal: new THREE.BufferAttribute(nor, 3, true), aPart: new THREE.BufferAttribute(kind, 1), skinIndex: new THREE.BufferAttribute(bone, 4), skinWeight: new THREE.BufferAttribute(weight, 4, true) }, I = new THREE.BufferAttribute(tri, 1);
  shapes = [0, 1].map((c) => { const g = new THREE.BufferGeometry(); for (const [k, a] of Object.entries(A)) g.setAttribute(k, a); g.setIndex(I); if (!c) g.setDrawRange(0, bare); return g; });
  return shapes[+cap];
}

/** 背號：畫在小張的畫布上，由著色器貼到背後與胸前 */
function numberTexture(n) {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const x = c.getContext("2d");
  x.fillStyle = "#fff"; x.textAlign = "center"; x.textBaseline = "middle"; x.font = "700 128px 'Barlow Condensed','Arial Narrow',sans-serif";
  x.fillText(String(n), 64, 70);
  const t = new THREE.CanvasTexture(c); t.anisotropy = 4;
  return t;
}

// 顏色與花樣用靜止姿勢的座標逐像素計算：再近看也不會有鋸齒；遠看時，比一個像素還細的線會按比例變淡
const BODY_GLSL = `
uniform vec3 uSkin, uShirt, uTrim, uShorts, uCap, uHair, uShoe; uniform float uHat, uSide; uniform sampler2D uNumber; varying vec3 vRest; varying float vPart;
float edge(float d) { float w = max(fwidth(d), 1e-5); return clamp(d / w + .5, 0., 1.); }
float area(float d, float h) { float w = max(fwidth(d), 1e-5); return clamp(d / w + .5, 0., 1.) * min(1., 2. * h / w); } // 裡面為正，h：最寬處的一半
float line(float d, float h) { return area(h - abs(d), h); }
float grain(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); vec4 h = fract(sin(vec4(dot(i, vec2(127.1, 311.7)), dot(i + vec2(1., 0.), vec2(127.1, 311.7)), dot(i + vec2(0., 1.), vec2(127.1, 311.7)), dot(i + 1., vec2(127.1, 311.7)))) * 43758.5453); return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y); }
vec4 wear(vec3 r) { // rgb, 粗糙度
  float x = abs(r.x), y = r.y, z = r.z, rough = .56, ao = 1.; int part = int(vPart + .5); vec3 c = uSkin;
  float s = dot(vec3(x, y, z) - vec3(.172, 1.432, -.012), vec3(.7068, -.7068, -.0283)); // 沿著手臂離肩膀多遠
  if (part == 0) {
    if (y > 1.44 && x < .13) { // 臉
      float front = smoothstep(.035, .06, z);
      c = mix(c, c * vec3(1.1, .8, .74), .38 * front * smoothstep(.030, .0, length(vec2(x - .040, y - 1.664))) + .5 * smoothstep(.016, .004, length(vec2(x, y - 1.663))) * front + .35 * smoothstep(.070, .078, x));
      float mouth = 1.6290 + 5. * x * x; vec2 lip = vec2(x / .0225, (y - 1.6288) / .0088);
      c = mix(c, c * vec3(.92, .60, .58), .75 * area(1. - length(lip), 1.) * front); c = mix(c, c * .28, .85 * line(y - mouth, .0009) * step(x, .0205) * front);
      c = mix(c, c * .35, .8 * area(1. - length(vec2(x - .0068, y - 1.6535) / vec2(.0034, .0020)), 1.) * step(.085, z));
      vec2 e = vec2(x - .0315, y - 1.6925); float lid = .0060 - 20. * e.x * e.x, low = -.0044 + 13. * e.x * e.x, open = area(min(min(lid - e.y, e.y - low), .0142 - abs(e.x)), .005) * front;
      c = mix(c, c * .74, .55 * smoothstep(.017, .004, length(e * vec2(.75, 1.3))) * front);
      vec3 eye = mix(vec3(.78, .77, .76), vec3(.10, .055, .032), area(1. - length(e) / .0062, 1.)); eye = mix(eye, vec3(.006), area(1. - length(e) / .0028, 1.)); eye = mix(eye, vec3(1.), .9 * area(1. - length(e - vec2(.0018, .0022)) / .0011, 1.));
      c = mix(c, eye, open); rough = mix(rough, .18, open); c = mix(c, uHair * .35, .9 * line(e.y - lid, .0011) * step(abs(e.x), .0150) * front);
      float b = (x - .013) / .036, brow = 1.7105 + .0065 * sin(1.9 * b) ; c = mix(c, uHair * .7, .8 * line(y - brow, .0030 - .0018 * clamp(b, 0., 1.)) * step(0., b) * step(b, 1.) * front);
      ao *= mix(.62, 1., smoothstep(1.50, 1.605, y + .35 * max(.03 - z, 0.))) * mix(1., mix(.58, 1., smoothstep(1.752, 1.705, y)), uHat * smoothstep(.02, .06, z));
      ao *= mix(.7, 1., smoothstep(.004, .012, length(vec2(z + .004, (y - 1.683) * .6)) + step(x, .074)));
    } else if (y > .82 && x > .15) { // 手臂
      ao *= mix(.45, 1., smoothstep(${LINES.sleeve - 0.012}, ${LINES.sleeve + 0.035}, s)); c = mix(c, c * vec3(1.08, .84, .78), .35 * smoothstep(.56, .62, s));
      float band = uSide * r.x > 0. ? line(s - .490, .021) : 0.; c = mix(c, mix(vec3(.93), uShirt, line(s - .490, .005)), band); rough = mix(rough, .95, band);
    } else { // 腿
      ao *= mix(.42, 1., smoothstep(-.006, .055, ${LINES.short} - y)); c = mix(c, c * vec3(1.07, .86, .80), .4 * smoothstep(.05, .01, length(vec2(x - .112, y - .505))) * step(0., z));
    }
  } else if (part == 1) { // 頭髮
    float g = grain(vec2(atan(r.x, r.z + .02) * 34., y * 26. + z * 30.)) * .6 + grain(vec2(r.x * 420., z * 60. + y * 90.)) * .4; c = uHair * (.62 + .76 * g); rough = .5; ao *= mix(.7, 1., smoothstep(1.60, 1.66, y)) * mix(1., .72, uHat * smoothstep(1.67, 1.73, y));
  } else if (part == 2) { // 帽子
    float brim = smoothstep(.092, .104, z) * step(y, 1.766), seam = atan(r.x, z + .010); c = uCap; rough = .8;
    c = mix(c, c * .72, (1. - brim) * line(abs(fract(seam / 1.0472 + .5) - .5) * 1.0472 * length(vec2(x, z + .01)), .0011) * step(y, 1.818));
    c = mix(c, c * .55, brim * step(y, 1.7535 - 2.4 * x * x - .15 * (z - .09)));
    vec2 l = vec2(r.x, y - 1.7875) / .0135; float ball = area(1. - length(l), 1.) * step(.05, z); vec2 hole = l * 2.3; c = mix(c, mix(vec3(.80, .93, .04), vec3(.18, .24, .02), min(1., area(1. - length(hole) / .42, 1.) + area(1. - length(vec2(abs(hole.x) - 1.25, hole.y)) / .42, 1.) + area(1. - length(vec2(abs(hole.x) - .62, abs(hole.y) - 1.08)) / .42, 1.))), ball);
  } else if (part == 3) { // 上衣
    float arm = smoothstep(.0, .02, s - .055) * step(.165, x), col = length((vec3(x, y, z) - vec3(0., 1.512, .020)) / vec3(1., .60, 1.)) - .078; c = uShirt; rough = .86;
    float side = x - .118 - .16 * smoothstep(1.16, 1.40, y) - .35 * max(HEMY + .11 - y, 0.); side = min(side, .30 - x + arm * -1.); c = mix(c, c * .60, edge(side) * (1. - arm)); c = mix(c, uTrim, line(side, .0026) * (1. - arm) * step(y, 1.38));
    c = mix(c, uTrim, .95 * area(.0115 - col, .006)); c = mix(c, uTrim, .95 * line(s - ${LINES.sleeve - 0.008}, .0075) * step(.215, x));
    c *= 1. - .35 * line(y - ${LINES.hem + 0.021}, .0011) - .06 * (grain(r.xy * 900.) - .5);
    vec2 bk = vec2(-r.x, y - 1.235) / .235 + .5, fr = vec2(r.x + .066, y - 1.345) / .078 + .5; vec2 at = z < 0. ? bk : fr; c = mix(c, uTrim, texture2D(uNumber, at).a * step(abs(at.x - .5), .49) * step(abs(at.y - .5), .49) * (1. - arm));
    ao *= mix(.55, 1., smoothstep(.0, .075, length(vec2(x - .196, y - 1.325)))) * mix(.7, 1., smoothstep(-.004, .03, y - ${LINES.hem}));
  } else if (part == 4) { // 短褲：側邊一條滾邊
    c = uShorts; rough = .84; c = mix(c, uTrim, line(z - .001, .0095) * step(.13, x)); c *= 1. - .3 * line(y - ${LINES.short + 0.022}, .0011) - .06 * (grain(r.xy * 900.) - .5);
    ao *= mix(.45, 1., smoothstep(.0, .085, length(vec2(x, max(y - .80, 0.) * .9)))) * mix(1., .5, smoothstep(${LINES.hem - 0.04}, ${LINES.hem + 0.004}, y));
  } else { // 鞋襪
    float top = .1045 - .13 * clamp(z, 0., .2) + .012 * exp(-pow((z + .063) / .03, 2.)), tongue = step(.010, z) * step(y, .134), sock = edge(y - top) * (1. - tongue);
    c = mix(uShoe, vec3(.70, .75, .80), edge(.0265 - y) * step(length(uShoe), 1.45)); c = mix(c, vec3(.93), edge(.0265 - y) * step(1.45, length(uShoe)) * 0.); rough = .62;
    float strap = line(y - .060 - .55 * (z - .012), .0065) * step(-.028, z) * step(z, .05); c = mix(c, uShirt, strap * edge(y - .030)); c = mix(c, uShirt, line(y - .0275, .0022));
    float lace = line(abs(fract((z - .018) / .0135) - .5) * .0135, .0022) * step(.02, z) * step(z, .088) * step(.058, y) * step(abs(x - .126), .020); c = mix(c, mix(vec3(.95), vec3(.12), step(1.1, length(uShoe))), lace * .85);
    float stripe = min(1., line(y - .184, .0045) + line(y - .168, .0045)); c = mix(c, mix(vec3(.93, .94, .96), uShirt, stripe * .95), sock); rough = mix(rough, .95, sock); ao *= mix(.6, 1., smoothstep(.0, .018, abs(y - top) + tongue)) ;
  }
  return vec4(c * ao, rough);
}`.replace("HEMY", LINES.hem.toFixed(3));
function bodyMaterial(u) {
  const m = new THREE.MeshStandardMaterial({ roughness: 0.72, metalness: 0 });
  m.onBeforeCompile = (sh) => {
    for (const [k, v] of Object.entries(u)) sh.uniforms[k] = { value: v };
    sh.uniforms.uRim = { value: new THREE.Color("#a8d4ff").multiplyScalar(0.5) };
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float aPart; varying float vPart; varying vec3 vRest;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position; vPart = aPart;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec3 uRim;" + BODY_GLSL)
      .replace("#include <color_fragment>", "vec4 worn = wear(vRest); diffuseColor.rgb = worn.rgb;")
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = worn.a;")
      .replace("#include <opaque_fragment>", RIM);
  };
  return m;
}

// 邊緣光：讓人物從夜色中浮出來
const RIM = `float rim = pow(1. - saturate(dot(normal, normalize(vViewPosition))), 3.2);
  outgoingLight += uRim * rim * (.35 + .65 * saturate(inverseTransformDirection(normal, viewMatrix).y + .35));\n#include <opaque_fragment>`;

function paddleMesh(color) {
  const g = new THREE.Group();
  const s = new THREE.Shape(), w = 0.0965, h = 0.14, r = 0.045;
  s.moveTo(-w + r, h); s.lineTo(w - r, h); s.quadraticCurveTo(w, h, w, h - r); s.lineTo(w, -h + 0.05); s.quadraticCurveTo(w, -h, 0.03, -h - 0.012);
  s.lineTo(-0.03, -h - 0.012); s.quadraticCurveTo(-w, -h, -w, -h + 0.05); s.lineTo(-w, h - r); s.quadraticCurveTo(-w, h, -w + r, h);
  const face = new THREE.ExtrudeGeometry(s, { depth: 0.008, bevelEnabled: true, bevelThickness: 0.003, bevelSize: 0.003, bevelSegments: 1, curveSegments: 8 });
  face.translate(0, 0, -0.004);
  const c = document.createElement("canvas"); c.width = 128; c.height = 192; const x = c.getContext("2d"), team = "#" + new THREE.Color(color).getHexString(), g2 = x.createLinearGradient(0, 0, 0, 192); // 拍面：深灰碳纖維，斜斜一道隊色
  g2.addColorStop(0, "#3a424f"); g2.addColorStop(1, "#1d222b"); x.fillStyle = g2; x.fillRect(0, 0, 128, 192); x.globalAlpha = 0.9; x.fillStyle = team; x.beginPath(); x.moveTo(0, 150); x.lineTo(128, 96); x.lineTo(128, 116); x.lineTo(0, 170); x.fill(); x.globalAlpha = 0.35; x.beginPath(); x.moveTo(0, 176); x.lineTo(128, 122); x.lineTo(128, 128); x.lineTo(0, 182); x.fill();
  x.globalAlpha = 0.05; x.fillStyle = "#fff"; for (let i = 0; i < 192; i += 3) x.fillRect(0, i, 128, 1);
  const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 4; map.repeat.set(1 / 0.2, 1 / 0.3); map.offset.set(0.5, 0.5);
  const dark = new THREE.MeshStandardMaterial({ map, roughness: 0.46, metalness: 0.05 });
  const edge = new THREE.MeshStandardMaterial({ color, roughness: 0.35 });
  g.add(new THREE.Mesh(face, [dark, edge]));
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.0165, 0.0185, 0.135, 10), new THREE.MeshStandardMaterial({ color: 0xe9edf2, roughness: 0.8 }));
  grip.position.y = -h - 0.07;
  g.add(grip);
  g.traverse((m) => { m.castShadow = true; m.frustumCulled = false; });
  g.matrixAutoUpdate = false;
  return g;
}

// ---- 向量工具（重複使用，避免每幀產生垃圾）
const t1 = new V3(), t2 = new V3(), t3 = new V3(), t4 = new V3(), mA = new M4(), mB = new M4(), qA = new Q4();
const jv = (a, k, out) => out.set(a[3 * k], a[3 * k + 1], a[3 * k + 2]);
function basis(x, y, z, out) { mA.makeBasis(x, y, z); return out.setFromRotationMatrix(mA); }
/** 骨頭方向 + 彎曲平面的法線 → 旋轉（相對於靜止姿勢） */
function aim(axis, normal, axis0, normal0, out) {
  const n = t1.copy(normal).addScaledVector(axis, -normal.dot(axis)).normalize(), c = t2.crossVectors(axis, n);
  mA.makeBasis(axis, n, c);
  const n0 = t3.copy(normal0).addScaledVector(axis0, -normal0.dot(axis0)).normalize(), c0 = t4.crossVectors(axis0, n0);
  mB.makeBasis(axis0, n0, c0).transpose();
  return out.setFromRotationMatrix(mA.multiply(mB));
}
/** 把靜止姿勢的兩個方向 (a0, n0) 轉到 (a, n) */
const pair = (a, n, a0, n0, out) => aim(a, n, a0, n0, out), R_ = (p, s) => p.R[s === "l" ? B.handL : B.handR];
/** 兩節骨頭的反向運動學：A 到目標 T，往 hint 的方向彎。寫入 K（中間關節）與 E（末端） */
const d_ = new V3(), p_ = new V3();
function twoBone(A, T, hint, l1, l2, K, E) {
  d_.subVectors(T, A);
  const D = clamp(d_.length(), Math.abs(l1 - l2) * 1.05 + 1e-3, (l1 + l2) * 0.9985);
  d_.normalize();
  const a = (l1 * l1 - l2 * l2 + D * D) / (2 * D), h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  p_.subVectors(hint, A);
  p_.addScaledVector(d_, -p_.dot(d_));
  if (p_.lengthSq() < 1e-8) p_.set(0, 0, 1).addScaledVector(d_, -d_.z);
  p_.normalize();
  K.copy(A).addScaledVector(d_, a).addScaledVector(p_, h);
  E.copy(A).addScaledVector(d_, D);
}

const armDir = rest.elbow.clone().sub(rest.shoulder).normalize(), foreDir = rest.wrist.clone().sub(rest.elbow).normalize(), handDir = rest.hand.clone().sub(rest.wrist).normalize();
const legDir = rest.knee.clone().sub(rest.thigh).normalize(), shinDir = rest.ankle.clone().sub(rest.knee).normalize();
const footDir = rest.toe.clone().sub(rest.ankle).setY(0).normalize();
const REST_DIR = { l: { arm: armDir, fore: foreDir, hand: handDir, leg: legDir, shin: shinDir, foot: footDir }, r: {} };
for (const [k, v] of Object.entries(REST_DIR.l)) REST_DIR.r[k] = mirror(v);
const HOLD = { l: { axis: GRIP_AXIS, palm: PALM, sweet: SWEET, aim: SWEET.clone().addScaledVector(PALM, -SWEET.dot(PALM)).normalize() } }; HOLD.r = Object.fromEntries(Object.entries(HOLD.l).map(([k, v]) => [k, mirror(v)]));
const armN = { l: new V3().crossVectors(armDir, new V3(0, 0, 1)).normalize(), r: new V3().crossVectors(REST_DIR.r.arm, new V3(0, 0, 1)).normalize() };
const legN = new V3(1, 0, 0);

/** 影片裡量到的衣服顏色 → 3D 用的顏色：接近黑白灰的去掉偏色，整體提亮到「最亮的那件是白的」 */
function cloth(hex, gain) {
  const c = new THREE.Color(hex), q = {}; c.getHSL(q, THREE.SRGBColorSpace); const grey = q.s < 0.2 || q.l < 0.16 || q.l > 0.9; return c.setHSL(q.h, q.s * (grey ? 0.25 : 1.1), clamp(q.l * gain, 0.09, 0.95), THREE.SRGBColorSpace);
}
const light = (hex) => { const c = new THREE.Color(hex), q = {}; return c.getHSL(q, THREE.SRGBColorSpace).l; };

/** 這位球員的身材：骨架每一段的長度（取中位數）和人偶比。S 是整體大小，其他是那一段要再拉長幾倍。舊的紀錄回傳 null */
function physique(replay, id) {
  const parts = replay.pose[id]?.parts; if (!replay.fitted || !parts?.length) return null;
  const a = new Float32Array(NJ * 3), got = { trunk: [], sho: [], hip: [], upper: [], fore: [], thigh: [], shin: [] }, p = (k, o) => jv(a, k, o), u = new V3(), v = new V3(), d = (i, j) => p(i, u).distanceTo(p(j, v));
  for (const q of parts) for (let i = 0; i < 24; i++) {
    if (!replay.joints(id, q.t0 + (((i + 0.5) / 24) * (q.n - 1)) / replay.hz, a)) continue;
    const sho = d(J.lSho, J.rSho), hip = d(J.lHip, J.rHip), side = (d(J.lSho, J.lHip) + d(J.rSho, J.rHip)) / 2; got.sho.push(sho / (2 * rest.shoulder.x)); got.hip.push(hip / (2 * rest.thigh.x)); got.trunk.push(Math.sqrt(Math.max(0, side * side - ((sho - hip) / 2) ** 2)) / TRUNK);
    got.upper.push((d(J.lSho, J.lElb) + d(J.rSho, J.rElb)) / 2 / L.upper); got.fore.push((d(J.lElb, J.lWri) + d(J.rElb, J.rWri)) / 2 / L.fore); got.thigh.push((d(J.lHip, J.lKne) + d(J.rHip, J.rKne)) / 2 / L.thigh); got.shin.push((d(J.lKne, J.lAnk) + d(J.rKne, J.rAnk)) / 2 / L.shin);
  }
  if (!got.trunk.length) return null;
  const mid = (l) => l.sort((x, y) => x - y)[l.length >> 1], k = Object.fromEntries(Object.entries(got).map(([n, l]) => [n, mid(l)])), S = clamp((k.trunk + k.thigh + k.shin + (k.upper + k.fore) / 2) / 4, 0.86, 1.2);
  for (const n in k) k[n] = clamp(k[n] / S, 0.86, 1.16); return { S, ...k };
}
/** 沿著 axis 拉長 k 倍 */
const stretch = (axis, k) => { const { x, y, z } = axis, m = k - 1; return new M4().set(1 + m * x * x, m * x * y, m * x * z, 0, m * x * y, 1 + m * y * y, m * y * z, 0, m * x * z, m * y * z, 1 + m * z * z, 0, 0, 0, 0, 1); };

/** 頭上量到的顏色是頭髮（黑、棕、金）還是帽子 */
function isHair(hex) { const q = new THREE.Color(hex).getHSL({}, THREE.SRGBColorSpace), h = q.h * 360; return q.l < 0.17 || (h < 48 || h > 345) && (q.l < 0.34 && q.s > 0.14 || q.l < 0.62 && q.s > 0.27 && h > 18); }
export const SKIN = "#e4b08a", HAIRS = ["#2a1d16", "#4a3020", "#1b1512", "#3b2a1e"];

export class Player {
  constructor(info, k, replay, colors) {
    this.info = info; this.id = info.id; this.replay = replay; this.near = info.team === "near";
    const team = colors[info.team], C = (c) => new THREE.Color(c), top = Math.max(...replay.players.flatMap((p) => (p.wear || []).filter(Boolean).map(light)), 0.5), real = (i, other) => (info.wear && info.wear[i] ? cloth(info.wear[i], clamp(0.94 / top, 1, 1.5)) : C(other)); // 上衣用隊伍的顏色，帽子、褲子、鞋子照影片裡的
    const own = info.wear && info.wear[0], hat = own ? !isHair(own) : k % 2 === 0;
    this.bones = BONES.map(() => { const b = new THREE.Bone(); b.matrixAutoUpdate = false; b.matrixWorldAutoUpdate = false; return b; });
    const inv = boneRest.map((p) => new M4().makeTranslation(-p.x, -p.y, -p.z));
    this.mat = bodyMaterial({ uSkin: C(SKIN), uShirt: C(team), uTrim: C("#ffffff"), uShorts: real(2, this.near ? "#1a2130" : "#e9eef3"), uCap: hat ? real(0, "#f4f6f8") : C("#f4f6f8"), uShoe: real(3, "#f6f8fa"),
      uHair: own && !hat ? cloth(own, 1) : C(HAIRS[k % 4]), uHat: +hat, uSide: replay.pose[this.id]?.hand === "l" ? 1 : -1, uNumber: numberTexture(this.id) });
    this.mesh = new THREE.SkinnedMesh(bodyGeometry(hat), this.mat);
    this.mesh.bindMode = THREE.DetachedBindMode;
    this.mesh.bind(new THREE.Skeleton(this.bones, inv), new M4());
    this.mesh.frustumCulled = false; this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    this.paddle = paddleMesh(team);
    this.group = new THREE.Group();
    this.group.add(this.mesh, this.paddle);
    this.raw = new Float32Array(NJ * 3); this.shots = replay.shots.filter((s) => s.player === this.id);
    const k_ = (this.build = physique(replay, this.id)) || { trunk: 1, sho: 1, hip: 1, upper: 1, fore: 1, thigh: 1, shin: 1 };
    this.scale = this.build ? this.build.S : clamp((replay.pose[this.id] ? replay.pose[this.id].scale : 1) * 0.985, 0.9, 1.12);
    this.len = { upper: L.upper * k_.upper * this.scale, fore: L.fore * k_.fore * this.scale, thigh: L.thigh * k_.thigh * this.scale, shin: L.shin * k_.shin * this.scale };
    const wide = { hips: k_.hip, spine: (k_.hip + k_.sho) / 2, chest: k_.sho }; this.wide = wide; this.tall = k_.trunk; this.shape = BONES.map((b) => (wide[b] ? new M4().makeScale(wide[b], k_.trunk, 1) : null));
    for (const s of ["l", "r"]) for (const [b, d, k] of [["arm", "arm", k_.upper], ["fore", "fore", k_.fore], ["leg", "leg", k_.thigh], ["shin", "shin", k_.shin]]) this.shape[B[b + s.toUpperCase()]] = stretch(REST_DIR[s][d], k);
    this.hand = replay.pose[this.id] ? replay.pose[this.id].hand : "r";
    this.P = BONES.map(() => new V3()); this.R = BONES.map(() => new Q4());
    this.head = new V3(); this.eye = new V3(); this.look = new V3(0, 0, this.near ? -1 : 1); this.root = new V3(); this.sweet = new V3(); this.face = new V3();
    this.toe = { l: new V3(), r: new V3() }; this.fixes = new Map(); this.visible = false; this.phase = k * 1.7;
  }

  /** 沒有骨架資料時：由腳的位置與速度合成一個合理的準備姿勢與步伐 */
  synth(t, out) {
    const r = this.replay, p = r.feet(this.id, t);
    if (!p) return false;
    const a = r.feet(this.id, t - 0.12) || p, b = r.feet(this.id, t + 0.12) || p, fz = this.near ? -1 : 1, S = this.scale;
    const x = (p[0] - 10) * FT, z = (p[1] - 22) * FT, vx = ((b[0] - a[0]) * FT) / 0.24, vz = ((b[1] - a[1]) * FT) / 0.24, v = Math.hypot(vx, vz);
    const w = clamp(v / 2.2, 0, 1), ph = 2 * Math.PI * (t * (1.5 + 0.5 * w) + this.phase), hit = r.contactNear(this.id, t, 0.5, 0.45);
    const sw = hit ? smooth(-0.45, -0.08, hit.dt) * (1 - smooth(0.12, 0.42, hit.dt)) : 0;
    const set = (k, X, Y, Z) => { out[3 * k] = x + X * S * -fz; out[3 * k + 1] = Y * S; out[3 * k + 2] = z + Z * S * fz; }; // X：人物的左邊為正
    const breath = 0.008 * Math.sin(t * 2.1 + this.phase), dip = 0.05 * w * Math.abs(Math.sin(ph));
    const hipY = 0.84 - dip, lean = 0.13, stance = 0.24;
    const foot = (side, s) => {
      const u = Math.sin(ph + (side > 0 ? 0 : Math.PI)), up = Math.max(0, u) * 0.1 * w, dx = (vx / Math.max(v, 0.01)) * u * 0.16 * w * -fz, dz = (vz / Math.max(v, 0.01)) * u * 0.16 * w * fz;
      const X = side * stance + dx, Z = -0.02 + dz;
      set(s === "l" ? J.lAnk : J.rAnk, X, 0.085 + up, Z); set(s === "l" ? J.lHeel : J.rHeel, X, 0.03 + up, Z - 0.06); set(s === "l" ? J.lToe : J.rToe, X + side * 0.03, 0.02 + up, Z + 0.19);
      set(s === "l" ? J.lKne : J.rKne, X * 1.02, 0.46 + up * 0.7, Z + 0.2);
    };
    foot(1, "l"); foot(-1, "r");
    set(J.lHip, 0.1, hipY, -0.03); set(J.rHip, -0.1, hipY, -0.03);
    const turn = hit ? sw * 0.25 * Math.sign(hit.shot.contact[0] - p[0] || 1) * fz : 0;
    set(J.lSho, 0.18, 1.3 - dip + breath, lean + turn); set(J.rSho, -0.18, 1.3 - dip + breath, lean - turn);
    set(J.nose, 0, 1.55 - dip, lean + 0.17); set(J.lEar, 0.075, 1.57 - dip, lean + 0.05); set(J.rEar, -0.075, 1.57 - dip, lean + 0.05);
    set(J.lElb, 0.27, 1.06 - dip, lean + 0.16); set(J.rElb, -0.27, 1.06 - dip, lean + 0.16);
    set(J.lWri, 0.1, 1.05 - dip, lean + 0.38); set(J.rWri, -0.1, 1.07 - dip, lean + 0.4);
    set(J.lHand, 0.06, 1.08 - dip, lean + 0.45); set(J.rHand, -0.06, 1.14 - dip, lean + 0.46);
    return true;
  }

  sample(t, out) { return this.replay.joints(this.id, t, out) || this.synth(t, out); }

  /** 擊球瞬間：球拍要碰到球、拍面要朝著球速改變的方向。q：手從骨架的姿勢再轉多少（相對於手），d：手腕還要移動多少；算一次就記住 */
  fix(shot) {
    let f = this.fixes.get(shot);
    if (f) return f;
    f = { d: new V3(), q: null };
    this.fixes.set(shot, f); let n = null; const ball = toScene(shot.contact, new V3());
    const v = this.replay.velocities(shot);
    if (v.out) {
      const a = v.in || [0, 0, 0];
      n = new V3(v.out[0] - a[0], v.out[2] - a[2], v.out[1] - a[1]);
      if (n.lengthSq() < 1) n = null; else n.normalize();
    }
    const raw = new Float32Array(NJ * 3); if (!this.sample(shot.t, raw)) return f;
    this.solve(raw, [], null); const s = this.hand === "l" ? "l" : "r", h = s === "l" ? B.handL : B.handR, W = this.P[h].clone(), R0 = this.R[h].clone(), G = HOLD[s], u = ball.clone().sub(W);
    if (u.length() > 0.12) u.normalize(); else u.copy(G.aim).applyQuaternion(R0);
    if (!n) n = this.face.clone(); n.addScaledVector(u, -0.6 * n.dot(u)).normalize(); u.addScaledVector(n, -u.dot(n)).normalize(); // 拍子從手腕指向球，拍面跟它垂直
    let best = -9; const q = new Q4(); for (const k of [1, -1]) { const c = pair(u, t1.copy(n).multiplyScalar(k), G.aim, G.palm, new Q4()), m = Math.abs(c.dot(R0)); if (m > best) { best = m; q.copy(c); } } // 正拍或反拍：手腕轉得比較少的那一面
    f.q = R0.clone().invert().multiply(q); const an = 2 * Math.acos(clamp(Math.abs(f.q.w), 0, 1)); if (an > 1.9) f.q.slerp(new Q4(), 1 - 1.9 / an); q.copy(R0).multiply(f.q); // 手腕轉不了那麼多
    f.d.copy(ball).sub(W).addScaledVector(n, -0.03).sub(t1.copy(G.sweet).multiplyScalar(this.scale).applyQuaternion(q)).clampLength(0, 0.75); // 球在拍面前面一點
    return f;
  }

  update(t, ball) {
    const hits = []; // 前後的擊球。w：補上多少距離；turn：拍面照擊球時的方向轉多少
    for (const s of this.shots) { const d = t - s.t; if (d < -0.4) break; if (d < 0.42) hits.push({ f: this.fix(s), w: d < 0 ? smooth(-0.3, -0.03, d) : 1 - smooth(0.03, 0.32, d), turn: d < 0 ? smooth(-0.4, -0.06, d) : 1 - smooth(0.14, 0.42, d) }); }
    this.visible = this.sample(t, this.raw);
    this.group.visible = this.visible;
    if (!this.visible) return;
    this.solve(this.raw, hits, ball);
    const S = this.scale;
    for (let i = 0; i < BONES.length; i++) { const m = this.bones[i].matrixWorld.compose(this.P[i], this.R[i], t1.set(S, S, S)); if (this.shape[i]) m.multiply(this.shape[i]); }
    // 球拍握在手上：y 是拍頭的方向，z 是拍面的法線
    const s = this.hand === "l" ? "l" : "r"; t1.copy(HOLD[s].axis).applyQuaternion(R_(this, s)); t3.copy(this.face); t2.crossVectors(t1, t3);
    this.paddle.matrix.makeBasis(t2, t1, t3).setPosition(this.sweet);
    this.paddle.matrixWorldNeedsUpdate = true;
  }

  solve(a, hits, ball) {
    const S = this.scale, P = this.P, R = this.R, H = this.len, real = !!this.build, hipL = jv(a, J.lHip, new V3()), hipR = jv(a, J.rHip, new V3()), shL = jv(a, J.lSho, new V3()), shR = jv(a, J.rSho, new V3());
    const midHip = hipL.clone().add(hipR).multiplyScalar(0.5), midSho = shL.clone().add(shR).multiplyScalar(0.5);
    const up = midSho.clone().sub(midHip).normalize(), hx = hipL.clone().sub(hipR).normalize(), cx = shL.clone().sub(shR).normalize();
    // 骨盆比軀幹直一點；胸口跟著肩線
    const py = up.clone().lerp(UP, 0.45).normalize(), pz = new V3().crossVectors(hx, py).normalize(), px = new V3().crossVectors(py, pz);
    basis(px, py, pz, R[B.hips]);
    const cz = new V3().crossVectors(cx, up).normalize(), cxx = new V3().crossVectors(up, cz);
    basis(cxx, up, cz, R[B.chest]);
    R[B.spine].slerpQuaternions(R[B.hips], R[B.chest], 0.55);
    const root = midHip.addScaledVector(py, 0.04 * S * this.tall);
    // 腳：追蹤到的腳踝；鞋底不能陷進地板
    const foot = {};
    for (const s of ["l", "r"]) {
      const ank = jv(a, s === "l" ? J.lAnk : J.rAnk, new V3()), heel = jv(a, s === "l" ? J.lHeel : J.rHeel, new V3()), toe = jv(a, s === "l" ? J.lToe : J.rToe, new V3());
      const fwd = toe.clone().sub(heel);
      const low = Math.min(heel.y, toe.y), flat = real ? 0 : 1 - smooth(0.03, 0.12, low); // 舊的紀錄腳會懸空、陷下去：貼地的時候擺平
      fwd.y *= 1 - 0.85 * flat;
      if (fwd.lengthSq() < 1e-6) fwd.copy(pz);
      fwd.normalize();
      const fx = new V3().crossVectors(UP, fwd).normalize(), fy = new V3().crossVectors(fwd, fx), q = basis(fx, fy, fwd, new Q4());
      q.multiply(qA.setFromUnitVectors(REST_DIR[s].foot, new V3(0, 0, 1)));
      const sole = Math.min(t1.set(0, -0.085, -0.06).applyQuaternion(q).y, t1.set(0, -0.085, 0.16).applyQuaternion(q).y) * S;
      ank.y = Math.max(ank.y - 0.5 * low * flat, -sole);
      ank.y += (-sole - ank.y) * flat;
      foot[s] = { ank, q, fwd };
      this.toe[s].copy(ank).addScaledVector(fwd, 0.2 * S).setY(0);
    }
    const reach = (H.thigh + H.shin) * 0.995;
    const arm = this.hand === "l" ? "l" : "r";
    const off = (b, from, q, k = this.tall) => { t4.copy(b).sub(from).multiplyScalar(S); t4.y *= k; return t4.applyQuaternion(q); };
    const chain = () => {
      P[B.hips].copy(root);
      P[B.spine].copy(root).add(off(rest.spine, rest.hips, R[B.hips]));
      P[B.chest].copy(P[B.spine]).add(off(rest.chest, rest.spine, R[B.spine]));
      P[B.neck].copy(P[B.chest]).add(off(rest.neck, rest.chest, R[B.chest]));
    };
    const shoulder = (s, out) => { out.copy(rest.shoulder).sub(rest.chest).multiplyScalar(S); out.y *= this.tall; out.x *= (s === "r" ? -1 : 1) * this.wide.chest; return out.applyQuaternion(R[B.chest]).add(P[B.chest]); };
    chain();
    if (real) for (let i = 0; i < 2; i++) { // 骨盆比較直，肩膀就會偏掉一點：把上半身轉回來，讓兩肩的中點落在追蹤到的位置
      const m = shoulder("l", new V3()).add(shoulder("r", new V3())).multiplyScalar(0.5).sub(P[B.spine]).normalize(); qA.setFromUnitVectors(m, t1.copy(midSho).sub(P[B.spine]).normalize()); R[B.chest].premultiply(qA); R[B.spine].premultiply(qA); chain();
    }
    // 持拍手：手臂方向來自骨架；擊球瞬間拍面中心要在球上
    const k = arm === "l" ? [J.lSho, J.lElb, J.lWri, J.lHand] : [J.rSho, J.rElb, J.rWri, J.rHand];
    const sho = jv(a, k[0], new V3()), elb = jv(a, k[1], new V3()), wri = jv(a, k[2], new V3()), hand = jv(a, k[3], new V3());
    const uDir = elb.clone().sub(sho).normalize(), fDir = wri.clone().sub(elb).normalize(), q = hand.sub(wri);
    if (q.lengthSq() > 1e-6) q.normalize(); else q.copy(fDir);
    q.multiplyScalar(0.45).addScaledVector(fDir, 0.55).normalize();
    const wrist = new V3(), A0 = new V3(), g = new V3(), hold = (A, out) => (real ? out.copy(wri) : out.copy(A).addScaledVector(uDir, H.upper).addScaledVector(fDir, H.fore)); // 照骨架擺的話，手腕在哪裡
    const push = new V3(), sum = Math.max(1, hits.reduce((v, h) => v + h.w, 0)); for (const h of hits) push.addScaledVector(h.f.d, h.w / sum);
    if (push.lengthSq() > 1e-8) {
      const armLen = (H.upper + H.fore) * (real ? 0.998 : 0.965);
      for (let i = 0; i < 4; i++) {
        hold(shoulder(arm, A0), wrist).add(push);
        g.subVectors(wrist, A0);
        const D = g.length();
        if (D <= armLen + 1e-3) break;
        g.multiplyScalar(1 - armLen / D); // 手臂還差這麼多
        const hor = Math.hypot(g.x, g.z);
        if (i === 0 && hor > 0.01) { // 傾身
          t1.set(g.z, 0, -g.x).normalize();
          const th = Math.min(0.5, hor / (0.42 * S));
          qA.setFromAxisAngle(t1, th); R[B.chest].premultiply(qA); qA.setFromAxisAngle(t1, th * 0.6); R[B.spine].premultiply(qA); qA.setFromAxisAngle(t1, th * 0.2); R[B.hips].premultiply(qA);
        } else if (i === 1) { // 重心移過去、蹲低
          const m = Math.min(0.16, hor) / Math.max(hor, 1e-6);
          root.x += g.x * m; root.z += g.z * m; root.y += clamp(g.y, -0.24, 0.06);
        } else { root.add(t1.set(g.x, 0, g.z)); for (const s of ["l", "r"]) { foot[s].ank.x += g.x; foot[s].ank.z += g.z; } } // 還是不夠：整個人移過去
        chain();
      }
    }
    // 腿搆得到地板；身體太低時把腳收回來，而不是坐到地上
    for (const s of ["l", "r"]) {
      t1.copy(rest.thigh).sub(rest.hips).multiplyScalar(S); t1.y *= this.tall; t1.x *= (s === "r" ? -1 : 1) * this.wide.hips;
      t1.applyQuaternion(R[B.hips]).add(root);
      const f = foot[s].ank, hx_ = f.x - t1.x, hz_ = f.z - t1.z, hor = Math.hypot(hx_, hz_), far = (real ? 0.98 : 0.78) * reach;
      if (hor > far) { f.x = t1.x + (hx_ * far) / hor; f.z = t1.z + (hz_ * far) / hor; }
      const max = f.y + Math.sqrt(reach * reach - Math.min(hor, far) ** 2);
      if (t1.y > max) root.y -= t1.y - max;
    }
    chain();
    // 頭：耳朵與鼻子的方向，再往球看過去
    const eL = jv(a, J.lEar, new V3()), eR = jv(a, J.rEar, new V3()), nose = jv(a, J.nose, new V3());
    const hf = nose.sub(eL.clone().add(eR).multiplyScalar(0.5)); hf.y += 0.025; hf.normalize();
    if (!Number.isFinite(hf.x) || hf.lengthSq() < 0.5) hf.copy(cz);
    if (ball) { t1.copy(ball).sub(P[B.neck]).normalize(); if (t1.dot(cz) > 0.05) hf.lerp(t1, 0.55).normalize(); }
    if (hf.dot(cz) < 0.2) hf.addScaledVector(cz, 0.6).normalize();
    const hxx = new V3().crossVectors(UP, hf).normalize(), hyy = new V3().crossVectors(hf, hxx);
    basis(hxx, hyy, hf, R[B.head]);
    R[B.neck].slerpQuaternions(R[B.chest], R[B.head], 0.45);
    P[B.head].copy(P[B.neck]).add(off(rest.head, rest.neck, R[B.neck], 1));
    this.head.copy(P[B.head]).addScaledVector(hyy, 0.24 * S);
    this.eye.copy(P[B.head]).addScaledVector(hyy, 0.1 * S).addScaledVector(hf, 0.12 * S);
    this.look.copy(hf); this.root.copy(root);
    // 腿
    for (const s of ["l", "r"]) {
      const I = s === "l" ? [B.legL, B.shinL, B.footL] : [B.legR, B.shinR, B.footR];
      t1.copy(rest.thigh).sub(rest.hips).multiplyScalar(S); t1.y *= this.tall; t1.x *= (s === "r" ? -1 : 1) * this.wide.hips;
      const A = P[I[0]].copy(root).add(t1.applyQuaternion(R[B.hips]));
      const knee = jv(a, s === "l" ? J.lKne : J.rKne, new V3()).addScaledVector(foot[s].fwd, 0.1).addScaledVector(pz, 0.06), K = P[I[1]], E = P[I[2]];
      twoBone(A, foot[s].ank, knee, H.thigh, H.shin, K, E);
      const th = K.clone().sub(A).normalize(), sh = E.clone().sub(K).normalize(), n = new V3().crossVectors(th, sh).addScaledVector(px, 0.12);
      aim(th, n, REST_DIR[s].leg, legN, R[I[0]]); aim(sh, n, REST_DIR[s].shin, legN, R[I[1]]);
      R[I[2]].copy(foot[s].q);
    }
    // 手臂
    for (const s of ["l", "r"]) {
      const I = s === "l" ? [B.armL, B.foreL, B.handL] : [B.armR, B.foreR, B.handR], A = shoulder(s, P[I[0]]), K = P[I[1]], E = P[I[2]], main = s === arm;
      let ud = uDir, fd = fDir, hd = q, at = wri, bend = elb;
      if (!main) {
        const j = s === "l" ? [J.lSho, J.lElb, J.lWri, J.lHand] : [J.rSho, J.rElb, J.rWri, J.rHand];
        const p0 = jv(a, j[0], new V3()), p1 = jv(a, j[1], new V3()), p2 = jv(a, j[2], new V3()), p3 = jv(a, j[3], new V3());
        ud = p1.clone().sub(p0).normalize(); fd = p2.clone().sub(p1).normalize(); hd = p3.sub(p2); at = p2; bend = p1;
        if (hd.lengthSq() > 1e-6) hd.normalize(); else hd.copy(fd);
        hd.multiplyScalar(0.45).addScaledVector(fd, 0.55).normalize();
      }
      const T = real ? at.clone() : A.clone().addScaledVector(ud, H.upper).addScaledVector(fd, H.fore);
      if (main) T.add(push);
      twoBone(A, T, real ? bend : A.clone().addScaledVector(ud, H.upper).addScaledVector(UP, -0.05), H.upper, H.fore, K, E);
      const ua = K.clone().sub(A).normalize(), fa = E.clone().sub(K).normalize(), n = new V3().crossVectors(ua, fa);
      n.addScaledVector(t1.crossVectors(ua, cz), 0.15);
      aim(ua, n, REST_DIR[s].arm, armN[s], R[I[0]]); aim(fa, n, REST_DIR[s].fore, armN[s], R[I[1]]);
      // 手掌：掌心朝內、稍微朝後（準備姿勢）；擊球前後再轉到拍面該有的方向，前臂跟著轉一半
      const m = s === "r" ? 1 : -1, palm = t4.crossVectors(ua, fa).multiplyScalar(-0.8 * m).addScaledVector(cxx, 0.8 * m).addScaledVector(cz, -0.45).clone(), hr = pair(hd, palm, REST_DIR[s].hand, HOLD[s].palm, R[I[2]]);
      if (main) {
        for (const h of hits) if (h.f.q && h.turn > 0) hr.multiply(qA.identity().slerp(h.f.q, h.turn));
        this.face.copy(HOLD[s].palm).applyQuaternion(hr); this.sweet.copy(HOLD[s].sweet).multiplyScalar(S).applyQuaternion(hr).add(E);
      }
      qA.copy(R[I[1]]).invert().multiply(hr); const ax = REST_DIR[s].fore, tw = 2 * Math.atan2(qA.x * ax.x + qA.y * ax.y + qA.z * ax.z, qA.w), roll = tw - 2 * Math.PI * Math.round(tw / (2 * Math.PI)); R[I[1]].multiply(qA.setFromAxisAngle(ax, 0.5 * roll));
    }
  }
}
