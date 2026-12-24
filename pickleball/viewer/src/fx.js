// 球與特效：球、速度拖尾、整拍弧線、彈跳環、擊球火花、量測線。
import * as THREE from "three";
import { FT, clamp, lerp, netHeight, smooth, toScene } from "./replay.js";

const V3 = THREE.Vector3;
export const BALL_R = 0.054; // 比真球（3.7 公分）大一點，手機上才看得清楚
const HEAT = [[0, "#e8ff3c"], [22, "#e8ff3c"], [36, "#ffc93a"], [52, "#ff6a3d"], [70, "#ff3d6e"]].map(([m, c]) => [m, new THREE.Color(c)]);
export function heat(mph, out = new THREE.Color()) {
  for (let i = 1; i < HEAT.length; i++) if (mph <= HEAT[i][0]) return out.lerpColors(HEAT[i - 1][1], HEAT[i][1], clamp((mph - HEAT[i - 1][0]) / (HEAT[i][0] - HEAT[i - 1][0]), 0, 1));
  return out.copy(HEAT[HEAT.length - 1][1]);
}

function ballMesh() {
  const pts = [];
  for (let i = 0; i < 32; i++) { const y = 1 - (2 * i + 1) / 32, r = Math.sqrt(1 - y * y), a = i * 2.39996; pts.push(new V3(Math.cos(a) * r, y, Math.sin(a) * r)); }
  const m = new THREE.MeshStandardMaterial({ color: "#dcff2e", roughness: 0.45, emissive: "#c8f000", emissiveIntensity: 0.62 });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uHoles = { value: pts };
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vO;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvO = position;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vO; uniform vec3 uHoles[32]; float hole;")
      .replace("#include <color_fragment>", "vec3 o = normalize(vO); float h = 0.; for (int i = 0; i < 32; i++) h = max(h, dot(o, uHoles[i])); float w = max(fwidth(h), .002); hole = smoothstep(.9815 - w, .9815 + w, h); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.05, .09, .005), hole * .92);")
      .replace("#include <emissivemap_fragment>", "totalEmissiveRadiance *= 1. - hole * .97;");
  };
  const b = new THREE.Mesh(new THREE.SphereGeometry(BALL_R, 32, 24), m); b.castShadow = true;
  return b;
}

/** 永遠面向鏡頭的帶子。點：場景座標；u：0–1 沿線的位置 */
class Ribbon {
  constructor(max, { width = 0.03, additive = true, order = 5 } = {}) {
    this.max = max;
    const g = this.geo = new THREE.BufferGeometry(), n = max * 2, idx = [];
    this.pos = new Float32Array(n * 3); this.tan = new Float32Array(n * 3); this.side = new Float32Array(n); this.u = new Float32Array(n); this.col = new Float32Array(n * 3);
    for (let i = 0; i < max; i++) { this.side[2 * i] = 1; this.side[2 * i + 1] = -1; if (i < max - 1) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2); }
    for (const [k, a, s] of [["position", this.pos, 3], ["aTan", this.tan, 3], ["aSide", this.side, 1], ["aU", this.u, 1], ["aCol", this.col, 3]]) g.setAttribute(k, new THREE.BufferAttribute(a, s).setUsage(THREE.DynamicDrawUsage));
    g.setIndex(idx);
    this.uni = { uWidth: { value: width }, uOpacity: { value: 1 }, uHead: { value: 1 }, uTaper: { value: 0 }, uDash: { value: 0 }, uGain: { value: 1 } };
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      uniforms: this.uni, transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      vertexShader: `attribute vec3 aTan, aCol; attribute float aSide, aU; uniform float uWidth, uTaper; varying vec3 vC; varying float vS, vA; varying float vL;
        void main() { vec4 p = modelViewMatrix * vec4(position, 1.); vec3 t = mat3(modelViewMatrix) * aTan, s = normalize(cross(p.xyz, t) + 1e-6);
          float w = uWidth * mix(1., aU, uTaper); w = max(w, -p.z * .0011); p.xyz += s * aSide * w; vS = aSide; vA = aU; vC = aCol; vL = aU; gl_Position = projectionMatrix * p; }`,
      fragmentShader: `uniform float uOpacity, uHead, uTaper, uDash, uGain; varying vec3 vC; varying float vS, vA, vL;
        void main() { float e = 1. - vS * vS; float core = smoothstep(.55, 1., e); float a = (.35 * e + .75 * core) * uOpacity;
          a *= mix(1., vA * vA, uTaper); float past = step(vL, uHead); a *= mix(uDash > 0. ? step(.5, fract(vL * uDash)) * .55 : 0., 1., past); gl_FragColor = vec4(vC * uGain * (1. + core * .6), a); }`,
    }));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = order; this.n = 0;
  }

  /** pts：V3 陣列；colors：Color 或陣列 */
  set(pts, colors, us) {
    const n = this.n = Math.min(pts.length, this.max);
    for (let i = 0; i < n; i++) {
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(n - 1, i + 1)], p = pts[i], c = Array.isArray(colors) ? colors[i] : colors, u = us ? us[i] : i / Math.max(1, n - 1);
      for (const j of [2 * i, 2 * i + 1]) {
        this.pos[3 * j] = p.x; this.pos[3 * j + 1] = p.y; this.pos[3 * j + 2] = p.z;
        this.tan[3 * j] = b.x - a.x; this.tan[3 * j + 1] = b.y - a.y; this.tan[3 * j + 2] = b.z - a.z;
        this.u[j] = u; this.col[3 * j] = c.r; this.col[3 * j + 1] = c.g; this.col[3 * j + 2] = c.b;
      }
    }
    for (const k of ["position", "aTan", "aU", "aCol"]) this.geo.attributes[k].needsUpdate = true;
    this.geo.setDrawRange(0, Math.max(0, n - 1) * 6);
    return this;
  }
}

const decal = (frag, uniforms, additive = false) => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, uniforms, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
    vertexShader: "varying vec2 vP; void main() { vP = uv * 2. - 1.; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }", fragmentShader: "varying vec2 vP; " + frag }));
  m.rotation.x = -Math.PI / 2; m.visible = false; m.renderOrder = 3;
  return m;
};

export class Effects {
  constructor(scene, replay, colors) {
    this.replay = replay; this.colors = { near: new THREE.Color(colors.near), far: new THREE.Color(colors.far) };
    this.group = new THREE.Group(); scene.add(this.group);
    this.ball = ballMesh(); this.glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.halo(), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true })); this.glow.renderOrder = 6;
    this.blob = decal("uniform float uA; void main() { float d = length(vP); gl_FragColor = vec4(0., .004, .012, uA * exp(-d * d * 4.)); }", { uA: { value: 0.6 } });
    this.trail = new Ribbon(72, { width: 0.052 }); this.trail.uni.uTaper.value = 1; this.trail.uni.uGain.value = 1.25;
    this.arc = new Ribbon(110, { width: 0.014 }); this.arc.uni.uGain.value = 0.9; this.arc.uni.uDash.value = 26;
    this.group.add(this.ball, this.glow, this.blob, this.trail.mesh, this.arc.mesh);
    this.arcFor = null; this.pos = new V3(); this.vel = new V3(); this.live = false; this.spin = new THREE.Quaternion(); this.b = { p: [0, 0, 0], v: [0, 0, 0] };
    const ring = () => decal(`uniform float uAge, uOut; uniform vec3 uC; void main() { float d = length(vP), w = .05 + .02 * uAge; float r = 1. - exp(-uAge * 4.2);
      float a = smoothstep(w, 0., abs(d - r * .9)) * exp(-uAge * 2.6) * 1.4; float r2 = 1. - exp(-max(uAge - .09, 0.) * 4.2); a += .5 * smoothstep(w, 0., abs(d - r2 * .55)) * exp(-uAge * 2.6);
      float m = smoothstep(.115, .1, d) * exp(-uAge * .55) * .95; gl_FragColor = vec4(uC * (1. + a), clamp(a + m, 0., 1.)); }`, { uAge: { value: 0 }, uOut: { value: 0 }, uC: { value: new THREE.Color() } });
    this.rings = Array.from({ length: 5 }, ring); this.bursts = Array.from({ length: 3 }, () => this.burst());
    this.group.add(...this.rings, ...this.bursts);
    this.marks = new THREE.Group(); this.group.add(this.marks); // 整回合的落點與軌跡（可開關）
    this.tracers = []; this.measure = new THREE.Group(); this.group.add(this.measure);
    this.events = replay.rallies.map((r) => r.bounces.map((b) => ({ t: b.t, p: b.pos, in: b.in, zone: b.zone })));
  }

  halo() {
    const c = document.createElement("canvas"); c.width = c.height = 64; const x = c.getContext("2d"), r = x.createRadialGradient(32, 32, 0, 32, 32, 32);
    r.addColorStop(0, "rgba(255,255,255,.9)"); r.addColorStop(0.25, "rgba(255,255,255,.28)"); r.addColorStop(1, "rgba(255,255,255,0)"); x.fillStyle = r; x.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }

  burst() {
    const n = 22, g = new THREE.BufferGeometry(), a = new Float32Array(n * 6 * 3), d = new Float32Array(n * 6 * 4);
    for (let i = 0; i < n; i++) {
      const th = Math.acos(1 - 2 * ((i + 0.5) / n)), ph = i * 2.39996, v = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)], k = 0.55 + 0.45 * ((i * 0.618) % 1);
      [[0, -1], [0, 1], [1, -1], [1, -1], [0, 1], [1, 1]].forEach(([e, s], j) => { d.set([v[0] * k, v[1] * k, v[2] * k, e], 4 * (6 * i + j)); a[3 * (6 * i + j)] = s; });
    }
    g.setAttribute("position", new THREE.BufferAttribute(a, 3)); g.setAttribute("aDir", new THREE.BufferAttribute(d, 4));
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, uniforms: { uAge: { value: 9 }, uC: { value: new THREE.Color() }, uK: { value: 1 } },
      vertexShader: "attribute vec4 aDir; uniform float uAge, uK; varying float vA; void main() { float r = (1. - exp(-uAge * 9.)) * .5 * uK, l = .16 * uK * exp(-uAge * 7.); vec3 c = aDir.xyz * (r + aDir.w * l) + vec3(0., -1.2 * uAge * uAge, 0.); vec4 p = modelViewMatrix * vec4(c, 1.); vec3 t = mat3(modelViewMatrix) * aDir.xyz; p.xyz += normalize(cross(p.xyz, t) + 1e-6) * position.x * .0055 * uK; vA = exp(-uAge * 6.) * (.3 + .7 * aDir.w); gl_Position = projectionMatrix * p; }",
      fragmentShader: "uniform vec3 uC; varying float vA; void main() { gl_FragColor = vec4(mix(uC, vec3(1.), .45) * 2.2, vA); }" }));
    m.frustumCulled = false; m.visible = false; m.renderOrder = 7;
    return m;
  }

  /** 從擊球到落地（或下一拍）的取樣點 */
  path(t0, t1, n) {
    const pts = [], cs = [];
    for (let i = 0; i < n; i++) { const b = this.replay.ball(lerp(t0, t1, i / (n - 1)), this.b); if (!b) break; pts.push(toScene(b.p, new V3())); cs.push(heat(b.mph)); }
    return [pts, cs];
  }

  shotEnd(s) { // 這一拍的球飛到什麼時候
    const r = this.replay.rallies[s.rally], next = r.shots[r.shots.indexOf(s) + 1];
    return next ? next.t : s.landing_t ? Math.min(r.end_t, s.landing_t + 0.5) : r.end_t;
  }

  /** big：疊在原影片上時畫大一點 */
  update(t, dt, camera, { slow = 0, big = false } = {}) {
    const R = this.replay, b = R.ball(t, this.b), r = R.rallyAt(t);
    this.live = !!b && r && t >= r.start_t - 0.3 && t <= r.end_t + 0.4;
    this.ball.visible = this.glow.visible = this.blob.visible = this.trail.mesh.visible = this.arc.mesh.visible = this.live;
    if (this.live) {
      toScene(b.p, this.pos); this.vel.set(b.v[0], b.v[2], b.v[1]).multiplyScalar(FT);
      this.pos.y = Math.max(this.pos.y, BALL_R); this.ball.position.copy(this.pos);
      const v = this.vel.length(); this.axis = this.axis || new V3(); this.axis.set(this.vel.z, 0.15 * v, -this.vel.x).normalize();
      this.ball.quaternion.setFromAxisAngle(this.axis, t * 11);
      const c = heat(b.mph); this.glow.position.copy(this.pos); this.glow.material.color.copy(c); this.glow.scale.setScalar((0.34 + 0.012 * b.mph) * (big ? 1.6 : 1)); this.glow.material.opacity = (0.32 + 0.3 * smooth(20, 55, b.mph)) * (big ? 1.35 : 1); this.trail.uni.uWidth.value = big ? 0.085 : 0.052;
      this.blob.position.set(this.pos.x, 0.004, this.pos.z); this.blob.scale.setScalar(0.17 + 0.16 * this.pos.y); this.blob.material.uniforms.uA.value = 0.75 / (1 + 1.1 * this.pos.y);
      const s0 = r.start_t, n = 60, span = 0.42, pts = [], cs = [], us = [];
      for (let i = 0; i < n; i++) { const q = t - span * (1 - i / (n - 1)); if (q < s0) continue; const k = R.ball(q, { p: [0, 0, 0], v: [0, 0, 0] }); if (!k) continue; pts.push(toScene(k.p, new V3())); cs.push(heat(k.mph)); us.push(i / (n - 1)); }
      this.trail.set(pts, cs, us);
      const s = R.shotAt(t);
      if (s && s.rally === r.i) {
        const e = this.shotEnd(s);
        if (this.arcFor !== s) { this.arcFor = s; const [p, c2] = this.path(s.t, e, 110); this.arc.set(p, c2); }
        this.arc.uni.uHead.value = clamp((t - s.t) / (e - s.t), 0, 1); this.arc.uni.uOpacity.value = 0.5 + 0.35 * slow + (big ? 0.2 : 0); this.arc.uni.uWidth.value = (0.012 + 0.004 * slow) * (big ? 2 : 1);
      } else this.arc.mesh.visible = false;
    }
    // 彈跳環：由時間直接算，倒轉、拖曳都正確
    const ev = r ? this.events[r.i].filter((q) => q.t <= t && t - q.t < 2.6).slice(-this.rings.length) : [];
    this.rings.forEach((m, i) => {
      const q = ev[i]; m.visible = !!q; if (!q) return;
      m.position.set((q.p[0] - 10) * FT, 0.006 + 0.0006 * i, (q.p[1] - 22) * FT); m.scale.setScalar(1.05); const u = m.material.uniforms; u.uAge.value = t - q.t; u.uC.value.set(q.in === false ? "#ff4a4a" : "#f3ff9a");
    });
    const hits = r ? r.shots.filter((q) => q.t <= t && t - q.t < 0.6).slice(-this.bursts.length) : [];
    this.bursts.forEach((m, i) => { const q = hits[i]; m.visible = !!q; if (!q) return; toScene(q.contact, m.position); const u = m.material.uniforms; u.uAge.value = t - q.t; u.uK.value = 0.55 + 0.013 * (q.speed_mph || 15); u.uC.value.copy(this.colors[q.side]); });
  }

  /** 整回合的軌跡與落點 */
  overview(r, on) {
    for (const o of this.tracers) { this.marks.remove(o); o.geometry.dispose(); }
    this.tracers = [];
    if (!on || !r) return;
    r.shots.forEach((s) => {
      const q = new Ribbon(48, { width: 0.009, order: 4 }), [p] = this.path(s.t, Math.min(this.shotEnd(s), s.landing_t || 1e9), 48);
      q.set(p, this.colors[s.side]); q.uni.uOpacity.value = 0.34; this.marks.add(q.mesh); this.tracers.push(q.mesh);
    });
  }
}

/** 量測線：虛線或實線 + 兩端的小刻度，永遠面向鏡頭 */
export class Ruler {
  constructor(parent, color) {
    this.line = new Ribbon(2, { width: 0.0075, additive: false, order: 9 }); this.color = new THREE.Color(color); this.a = new V3(); this.b = new V3();
    this.line.mesh.material.depthTest = false; this.line.uni.uGain.value = 1.4;
    this.dots = [0, 1].map(() => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.017, 14, 10), new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true })); m.renderOrder = 10; return m; });
    this.group = new THREE.Group(); this.group.add(this.line.mesh, ...this.dots); this.group.visible = false; parent.add(this.group);
  }

  show(a, b, grow) {
    this.group.visible = grow > 0.01; if (!this.group.visible) return;
    this.a.copy(a); this.b.copy(a).lerp(b, grow); this.line.set([this.a, this.b], this.color); this.line.uni.uOpacity.value = Math.min(1, grow * 1.6); this.dots[0].position.copy(this.a); this.dots[1].position.copy(this.b);
  }

  hide() { this.group.visible = false; }
}
export const netTop = (x) => netHeight(x) * FT;
