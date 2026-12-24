// 球員：蒙皮人偶 + 球拍，由追蹤到的 3D 關節驅動。
// 關節方向用真實資料；骨頭長度用人偶自己的；腳用反向運動學釘在追蹤到的位置；擊球瞬間讓拍面真的碰到球。
import * as THREE from "three";
import { JOINTS as REST, BONES, VERTS, FACES, DATA } from "./mannequin.js";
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
const GRIP = 0.075, REACH = 0.285; // 手腕 → 握把中心、手腕 → 拍面中心（公尺）
const UP = new V3(0, 1, 0);

function decode() {
  const bin = Uint8Array.from(atob(DATA), (c) => c.charCodeAt(0));
  let o = 0;
  const take = (T, n) => { const a = new T(bin.buffer.slice(o, o + n * T.BYTES_PER_ELEMENT)); o += n * T.BYTES_PER_ELEMENT; return a; };
  const q = take(Uint16Array, VERTS * 3), n = take(Int8Array, VERTS * 3), mat = take(Uint8Array, VERTS), si = take(Uint8Array, VERTS * 4),
    sw = take(Uint8Array, VERTS * 4), idx = take(Uint16Array, FACES * 3);
  const pos = new Float32Array(VERTS * 3);
  for (let i = 0; i < VERTS; i++) { pos[3 * i] = (q[3 * i] / 65535) * 2 - 1; pos[3 * i + 1] = (q[3 * i + 1] / 65535) * 2 - 0.1; pos[3 * i + 2] = (q[3 * i + 2] / 65535) * 2 - 1; }
  return { pos, n, mat, si, sw, idx };
}
let shared = null;

let geometry = null;
function bodyGeometry() {
  if (geometry) return geometry;
  shared = decode();
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(shared.pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(shared.n, 3, true));
  g.setAttribute("skinIndex", new THREE.BufferAttribute(shared.si, 4));
  g.setAttribute("skinWeight", new THREE.BufferAttribute(shared.sw, 4, true));
  g.setIndex(new THREE.BufferAttribute(shared.idx, 1));
  return (geometry = g);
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

// 衣服、皮膚、鞋襪的界線用靜止姿勢的座標逐像素計算：再近看也不會有鋸齒
const BODY_GLSL = `
uniform vec3 uSkin, uShirt, uTrim, uShorts, uCap, uHair, uShoe; uniform sampler2D uNumber; varying vec3 vRest;
float edge(float d) { float w = max(fwidth(d), 1e-5); return smoothstep(-w, w, d); }
vec4 wear(vec3 r) { // rgb, 粗糙度
  float x = abs(r.x), y = r.y, z = r.z;
  vec3 a = vec3(x, y, z) - vec3(.172, 1.432, -.012);
  vec3 ax = vec3(.7068, -.7068, -.0283); float s = dot(a, ax), arm = step(.05, s) * step(length(a - ax * s), .1) * step(.165, x);
  vec3 c = uSkin; float rough = .62;
  // 小腿、襪子、鞋
  float sock = edge(.2 - y), stripe = edge(.007 - abs(y - .178)) + edge(.007 - abs(y - .156));
  c = mix(c, vec3(.92, .94, .96), sock); c = mix(c, uShirt, sock * min(stripe, 1.) * .9); rough = mix(rough, .9, sock);
  float shoe = edge(.092 - y + .25 * max(z - .02, 0.)) * edge(.125 - y);
  float swoosh = edge(.011 - abs(y - .052 - .16 * (z - .03))) * edge(z + .03) * edge(.085 - z);
  vec3 sc = mix(uShoe, uShirt, swoosh); sc = mix(sc, vec3(.72, .77, .82), edge(.0245 - y));
  c = mix(c, sc, shoe); rough = mix(rough, .55, shoe);
  // 短褲：側邊滾一條隊色
  float sh = edge(y - .567) * edge(1.02 - y) * (1. - arm);
  vec3 shc = mix(uShorts, uTrim, edge(.011 - abs(z + .004)) * step(.12, x));
  c = mix(c, shc, sh); rough = mix(rough, .8, sh);
  // 上衣
  float collar = length((vec3(x, y, z) - vec3(0., 1.505, .012)) / vec3(1., .62, 1.)) - .074;
  float hem = y - .897, sleeve = .185 - s;
  float top = edge(hem) * edge(1.56 - y) * edge(collar) * mix(1., edge(sleeve), arm);
  vec3 tc = uShirt;
  tc = mix(tc, uTrim, edge(.0075 - abs(collar - .0075)) * .9);
  tc = mix(tc, uTrim, arm * edge(.012 - abs(sleeve - .012)) * .9);
  float yoke = edge(y - 1.392 - .35 * max(.0, x - .03)); tc = mix(tc, uShirt * .72, yoke * (1. - arm) * step(z, -.0));
  vec2 bk = vec2(-r.x, y - 1.235) / .235 + .5, fr = vec2(r.x + .062, y - 1.335) / .085 + .5;
  float num = z < 0. ? texture2D(uNumber, bk).a * step(abs(bk.x - .5), .49) * step(abs(bk.y - .5), .49) : texture2D(uNumber, fr).a * step(abs(fr.x - .5), .49) * step(abs(fr.y - .5), .49);
  tc = mix(tc, uTrim, num * (1. - arm)); c = mix(c, tc, top); rough = mix(rough, .82, top);
  // 護腕
  float w = arm * edge(.022 - abs(s - .5)); c = mix(c, vec3(.94), w); rough = mix(rough, .9, w);
  // 頭：帽子、頭髮、運動眼鏡
  float head = step(1.56, y);
  float hair = head * edge(.035 - .5 * max(1.7 - y, 0.) - z) * edge(y - 1.6);
  c = mix(c, uHair, hair); rough = mix(rough, .5, hair);
  float glass = head * edge(.0155 + .006 * smoothstep(.0, .05, x) - abs(y - 1.678)) * edge(z - .012) * (1. - hair);
  c = mix(c, vec3(.015, .02, .03), glass); rough = mix(rough, .12, glass);
  float hat = head * max(edge(y + .16 * (z - .05) - 1.703), edge(z - .106) * edge(y - 1.694));
  c = mix(c, uCap, hat); rough = mix(rough, .7, hat);
  // 縫隙的環境遮蔽
  float ao = mix(.6, 1., smoothstep(0., .11, length(vec2(x, (y - .85) * .8)))) * mix(.72, 1., smoothstep(0., .07, length(vec2(x - .19, y - 1.33))));
  ao *= 1. - .3 * smoothstep(.05, .0, abs(y - 1.53)) * step(x, .09); ao *= 1. - .25 * smoothstep(.05, 0., .567 - y) * step(y, .567);
  return vec4(c * ao, rough);
}`;
function bodyMaterial(u) {
  const m = new THREE.MeshStandardMaterial({ roughness: 0.72, metalness: 0 });
  m.onBeforeCompile = (sh) => {
    for (const [k, v] of Object.entries(u)) sh.uniforms[k] = { value: v };
    sh.uniforms.uRim = { value: new THREE.Color("#a8d4ff").multiplyScalar(0.5) };
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vRest;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position;");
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
  const dark = new THREE.MeshStandardMaterial({ color: 0x14181f, roughness: 0.42, metalness: 0.1 });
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
const armN = { l: new V3().crossVectors(armDir, new V3(0, 0, 1)).normalize(), r: new V3().crossVectors(REST_DIR.r.arm, new V3(0, 0, 1)).normalize() };
const legN = new V3(1, 0, 0);

/** 影片裡量到的衣服顏色 → 3D 用的顏色：接近黑白灰的去掉偏色，整體提亮到「最亮的那件是白的」 */
function cloth(hex, gain) {
  const c = new THREE.Color(hex), q = {}; c.getHSL(q, THREE.SRGBColorSpace); const grey = q.s < 0.2 || q.l < 0.16 || q.l > 0.9; return c.setHSL(q.h, q.s * (grey ? 0.25 : 1.1), clamp(q.l * gain, 0.09, 0.95), THREE.SRGBColorSpace);
}
const light = (hex) => { const c = new THREE.Color(hex), q = {}; return c.getHSL(q, THREE.SRGBColorSpace).l; };

export const SKINS = ["#c98f68", "#e2b48f", "#8d5a3c", "#d8a37c"], HAIRS = ["#2a1d16", "#5a3a22", "#15110f", "#3b2a1e"];

export class Player {
  constructor(info, k, replay, colors) {
    this.info = info; this.id = info.id; this.replay = replay; this.near = info.team === "near";
    const team = colors[info.team], C = (c) => new THREE.Color(c), top = Math.max(...replay.players.flatMap((p) => (p.wear || []).filter(Boolean).map(light)), 0.5), real = (i, other) => (info.wear && info.wear[i] ? cloth(info.wear[i], clamp(0.94 / top, 1, 1.5)) : C(other)); // 上衣用隊伍的顏色，帽子、褲子、鞋子照影片裡的
    this.bones = BONES.map(() => { const b = new THREE.Bone(); b.matrixAutoUpdate = false; b.matrixWorldAutoUpdate = false; return b; });
    const inv = boneRest.map((p) => new M4().makeTranslation(-p.x, -p.y, -p.z));
    this.mat = bodyMaterial({ uSkin: C(SKINS[k % 4]), uShirt: C(team), uTrim: C("#ffffff"), uShorts: real(2, this.near ? "#1a2130" : "#e9eef3"), uCap: real(0, k % 2 ? "#f4f6f8" : team), uShoe: real(3, "#f6f8fa"),
      uHair: C(HAIRS[k % 4]), uNumber: numberTexture(this.id) });
    this.mesh = new THREE.SkinnedMesh(bodyGeometry(), this.mat);
    this.mesh.bindMode = THREE.DetachedBindMode;
    this.mesh.bind(new THREE.Skeleton(this.bones, inv), new M4());
    this.mesh.frustumCulled = false; this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    this.paddle = paddleMesh(team);
    this.group = new THREE.Group();
    this.group.add(this.mesh, this.paddle);
    this.raw = new Float32Array(NJ * 3); this.prev = new Float32Array(NJ * 3);
    this.scale = clamp((replay.pose[this.id] ? replay.pose[this.id].scale : 1) * 0.985, 0.9, 1.12);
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

  /** 擊球瞬間的球與拍面方向；算一次就記住 */
  fix(shot) {
    let f = this.fixes.get(shot);
    if (f) return f;
    f = { n: null, ball: toScene(shot.contact, new V3()) };
    this.fixes.set(shot, f);
    const v = this.replay.velocities(shot);
    if (v.out) {
      const a = v.in || [0, 0, 0];
      f.n = new V3(v.out[0] - a[0], v.out[2] - a[2], v.out[1] - a[1]);
      if (f.n.lengthSq() < 1) f.n = null; else f.n.normalize();
    }
    return f;
  }

  update(t, ball) {
    const near = this.replay.contactNear(this.id, t, 0.34, 0.42);
    let f = null, w = 0;
    if (near) { f = this.fix(near.shot); w = near.dt < 0 ? smooth(-0.3, -0.03, near.dt) : 1 - smooth(0.05, 0.4, near.dt); }
    this.visible = this.sample(t, this.raw);
    this.group.visible = this.visible;
    if (!this.visible) return;
    this.solve(this.raw, t, f, w, ball);
    const S = this.scale;
    for (let i = 0; i < BONES.length; i++) {
      this.bones[i].matrixWorld.compose(this.P[i], this.R[i], t1.set(S, S, S));
    }
    // 球拍：從手腕沿著 hand 方向伸出去
    const h = this.hand === "l" ? "l" : "r", W = this.P[h === "l" ? B.handL : B.handR];
    t1.subVectors(this.sweet, W).normalize();
    t2.crossVectors(t1, this.face).normalize(); t3.crossVectors(t2, t1);
    mA.makeBasis(t2, t1, t3.negate()); // y：拍頭方向，z：拍面法線
    if (mA.determinant() < 0) mA.makeBasis(t2.negate(), t1, t3);
    this.paddle.matrix.copy(mA).setPosition(this.sweet);
    this.paddle.matrixWorldNeedsUpdate = true;
  }

  solve(a, t, fix, w, ball) {
    const S = this.scale, P = this.P, R = this.R, hipL = jv(a, J.lHip, new V3()), hipR = jv(a, J.rHip, new V3()), shL = jv(a, J.lSho, new V3()), shR = jv(a, J.rSho, new V3());
    const midHip = hipL.clone().add(hipR).multiplyScalar(0.5), midSho = shL.clone().add(shR).multiplyScalar(0.5);
    const up = midSho.clone().sub(midHip).normalize(), hx = hipL.clone().sub(hipR).normalize(), cx = shL.clone().sub(shR).normalize();
    // 骨盆比軀幹直一點；胸口跟著肩線
    const py = up.clone().lerp(UP, 0.45).normalize(), pz = new V3().crossVectors(hx, py).normalize(), px = new V3().crossVectors(py, pz);
    basis(px, py, pz, R[B.hips]);
    const cz = new V3().crossVectors(cx, up).normalize(), cxx = new V3().crossVectors(up, cz);
    basis(cxx, up, cz, R[B.chest]);
    R[B.spine].slerpQuaternions(R[B.hips], R[B.chest], 0.55);
    const root = midHip.addScaledVector(py, 0.04 * S);
    // 腳：追蹤到的腳踝；鞋底不能陷進地板
    const foot = {};
    for (const s of ["l", "r"]) {
      const ank = jv(a, s === "l" ? J.lAnk : J.rAnk, new V3()), heel = jv(a, s === "l" ? J.lHeel : J.rHeel, new V3()), toe = jv(a, s === "l" ? J.lToe : J.rToe, new V3());
      const fwd = toe.clone().sub(heel);
      const low = Math.min(heel.y, toe.y), flat = 1 - smooth(0.03, 0.12, low);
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
    const reach = (L.thigh + L.shin) * S * 0.995;
    const arm = this.hand === "l" ? "l" : "r";
    const off = (b, from, q) => t4.copy(b).sub(from).multiplyScalar(S).applyQuaternion(q);
    const chain = () => {
      P[B.hips].copy(root);
      P[B.spine].copy(root).add(off(rest.spine, rest.hips, R[B.hips]));
      P[B.chest].copy(P[B.spine]).add(off(rest.chest, rest.spine, R[B.spine]));
      P[B.neck].copy(P[B.chest]).add(off(rest.neck, rest.chest, R[B.chest]));
    };
    const shoulder = (s, out) => { out.copy(rest.shoulder).sub(rest.chest).multiplyScalar(S); if (s === "r") out.x *= -1; return out.applyQuaternion(R[B.chest]).add(P[B.chest]); };
    chain();
    // 持拍手：手臂方向來自骨架；擊球瞬間拍面中心要在球上
    const k = arm === "l" ? [J.lSho, J.lElb, J.lWri, J.lHand] : [J.rSho, J.rElb, J.rWri, J.rHand];
    const sho = jv(a, k[0], new V3()), elb = jv(a, k[1], new V3()), wri = jv(a, k[2], new V3()), hand = jv(a, k[3], new V3());
    const uDir = elb.clone().sub(sho).normalize(), fDir = wri.clone().sub(elb).normalize(), q = hand.sub(wri);
    if (q.lengthSq() > 1e-6) q.normalize(); else q.copy(fDir);
    q.multiplyScalar(0.45).addScaledVector(fDir, 0.55).normalize();
    const nrm = new V3(0, 0.12, this.near ? -1 : 1).addScaledVector(cz, 0.8).normalize(); // 拍面預設朝向對面
    const wrist = new V3(), want = new V3(), A0 = new V3(), g = new V3();
    if (fix && w > 0) {
      if (fix.n) { nrm.lerp(fix.n, w).normalize(); q.addScaledVector(fix.n, -q.dot(fix.n) * w).normalize(); } // 擊球時拍面朝向球速改變的方向
      want.copy(fix.ball).addScaledVector(q, -REACH * S); if (fix.n) want.addScaledVector(fix.n, -0.045);
      const armLen = (L.upper + L.fore) * S * 0.965;
      for (let i = 0; i < 4; i++) {
        shoulder(arm, A0);
        wrist.copy(A0).addScaledVector(uDir, L.upper * S).addScaledVector(fDir, L.fore * S).lerp(want, w);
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
      t1.copy(rest.thigh).sub(rest.hips).multiplyScalar(S); if (s === "r") t1.x *= -1;
      t1.applyQuaternion(R[B.hips]).add(root);
      const f = foot[s].ank, hx_ = f.x - t1.x, hz_ = f.z - t1.z, hor = Math.hypot(hx_, hz_), far = 0.78 * reach;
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
    P[B.head].copy(P[B.neck]).add(off(rest.head, rest.neck, R[B.neck]));
    this.head.copy(P[B.head]).addScaledVector(hyy, 0.24 * S);
    this.eye.copy(P[B.head]).addScaledVector(hyy, 0.1 * S).addScaledVector(hf, 0.12 * S);
    this.look.copy(hf); this.root.copy(root);
    // 腿
    for (const s of ["l", "r"]) {
      const I = s === "l" ? [B.legL, B.shinL, B.footL] : [B.legR, B.shinR, B.footR];
      t1.copy(rest.thigh).sub(rest.hips).multiplyScalar(S); if (s === "r") t1.x *= -1;
      const A = P[I[0]].copy(root).add(t1.applyQuaternion(R[B.hips]));
      const knee = jv(a, s === "l" ? J.lKne : J.rKne, new V3()).addScaledVector(foot[s].fwd, 0.1).addScaledVector(pz, 0.06), K = P[I[1]], E = P[I[2]];
      twoBone(A, foot[s].ank, knee, L.thigh * S, L.shin * S, K, E);
      const th = K.clone().sub(A).normalize(), sh = E.clone().sub(K).normalize(), n = new V3().crossVectors(th, sh).addScaledVector(px, 0.12);
      aim(th, n, REST_DIR[s].leg, legN, R[I[0]]); aim(sh, n, REST_DIR[s].shin, legN, R[I[1]]);
      R[I[2]].copy(foot[s].q);
    }
    // 手臂
    for (const s of ["l", "r"]) {
      const I = s === "l" ? [B.armL, B.foreL, B.handL] : [B.armR, B.foreR, B.handR], A = shoulder(s, P[I[0]]), K = P[I[1]], E = P[I[2]], main = s === arm;
      let ud = uDir, fd = fDir, hd = q;
      if (!main) {
        const j = s === "l" ? [J.lSho, J.lElb, J.lWri, J.lHand] : [J.rSho, J.rElb, J.rWri, J.rHand];
        const p0 = jv(a, j[0], new V3()), p1 = jv(a, j[1], new V3()), p2 = jv(a, j[2], new V3()), p3 = jv(a, j[3], new V3());
        ud = p1.clone().sub(p0).normalize(); fd = p2.clone().sub(p1).normalize(); hd = p3.sub(p2);
        if (hd.lengthSq() > 1e-6) hd.normalize(); else hd.copy(fd);
        hd.multiplyScalar(0.45).addScaledVector(fd, 0.55).normalize();
      }
      const T = t1.copy(A).addScaledVector(ud, L.upper * S).addScaledVector(fd, L.fore * S).clone();
      if (main && fix && w > 0) T.lerp(want, w);
      twoBone(A, T, A.clone().addScaledVector(ud, L.upper * S).addScaledVector(UP, -0.05), L.upper * S, L.fore * S, K, E);
      const ua = K.clone().sub(A).normalize(), fa = E.clone().sub(K).normalize(), n = new V3().crossVectors(ua, fa);
      n.addScaledVector(t1.crossVectors(ua, cz), 0.15);
      aim(ua, n, REST_DIR[s].arm, armN[s], R[I[0]]); aim(fa, n, REST_DIR[s].fore, armN[s], R[I[1]]);
      if (main) {
        nrm.addScaledVector(q, -nrm.dot(q)).normalize(); this.face.copy(nrm);
        aim(q, new V3().crossVectors(q, nrm).normalize(), REST_DIR[s].hand, armN[s], R[I[2]]);
        this.sweet.copy(E).addScaledVector(q, REACH * S);
      } else aim(hd, n, REST_DIR[s].hand, armN[s], R[I[2]]);
    }
  }
}
