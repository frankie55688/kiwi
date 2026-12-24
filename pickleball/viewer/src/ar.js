// 疊在原影片上的圖：腳下光圈、頭上號碼、開場的球場線掃描，以及精彩球定格時「3D 世界從擊球點擴散開來」的時間安排。
import * as THREE from "three";
import { FT, clamp, smooth } from "./replay.js";

const V3 = THREE.Vector3;
const flat = (w, h, frag, uniforms) => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, uniforms,
    vertexShader: "varying vec2 vP; void main() { vP = uv * 2. - 1.; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }", fragmentShader: "varying vec2 vP; " + frag }));
  m.rotation.x = -Math.PI / 2; m.renderOrder = 2; return m;
};

/** 頭上的號碼牌 */
function badge(n, color) {
  const c = document.createElement("canvas"); c.width = 96; c.height = 128; const x = c.getContext("2d");
  x.shadowColor = "rgba(0,0,0,.55)"; x.shadowBlur = 8; x.shadowOffsetY = 2; x.fillStyle = color; x.beginPath(); x.roundRect(12, 10, 72, 76, 16); x.fill(); x.beginPath(); x.moveTo(32, 84); x.lineTo(64, 84); x.lineTo(48, 106); x.fill(); x.shadowColor = "transparent";
  x.fillStyle = "#06101c"; x.font = '700 66px "Barlow Condensed","Arial Narrow",sans-serif'; x.textAlign = "center"; x.fillText(n, 48, 71);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, depthWrite: false, transparent: true, toneMapped: false })); s.center.set(0.5, 0.17); s.renderOrder = 8; return s;
}

export class Overlay {
  constructor(replay, players, colors) {
    this.R = replay; this.players = players; this.group = new THREE.Group(); this.group.visible = false; this.v = new V3();
    this.rings = players.map((p) => { // 腳下的光圈：擊球時往外擴一圈
      const m = flat(1.9, 1.9, `uniform vec3 uC; uniform float uT, uHit, uK; void main() { float d = length(vP), an = atan(vP.y, vP.x), w = fwidth(d) * 1.2;
        float ring = smoothstep(.055 + w, .035, abs(d - .6)), arc = smoothstep(.2, .9, sin(an * 2. + uT * 2.6)) * smoothstep(.03 + w, .015, abs(d - .72)), fill = smoothstep(.62, .1, d) * .22 + smoothstep(.3, .6, d) * smoothstep(.62, .58, d) * .28;
        float r = .6 + .4 * (1. - exp(-uHit * 5.)), wave = smoothstep(.07, 0., abs(d - r)) * exp(-uHit * 4.);
        float a = max(max(ring, arc * .8), max(fill, wave)); gl_FragColor = vec4(uC * (1. + .9 * ring + 1.4 * wave), a * uK * smoothstep(1., .96, d)); }`, { uC: { value: new THREE.Color(colors[p.info.team]) }, uT: { value: 0 }, uHit: { value: 9 }, uK: { value: 1 } });
      this.group.add(m); return m;
    });
    this.tags = players.map((p) => { const s = badge(p.id, p.near ? "#ff7a66" : "#35d3c2"); this.group.add(s); return s; });
    const L = 44 * FT, W = 20 * FT; // 球場線：從近端往遠端亮起來，讓人看見程式認得這個球場
    this.lines = flat(W + 0.6, L + 0.6, `uniform float uT; void main() { vec2 p = vP * vec2(${(W / 2 + 0.3).toFixed(4)}, ${(L / 2 + 0.3).toFixed(4)}), q = abs(p); float hw = ${(W / 2).toFixed(4)}, hl = ${(L / 2).toFixed(4)}, k = ${(7 * FT).toFixed(4)}, t = .03;
        float w = fwidth(p.y) + .012, in_ = step(q.x, hw + t) * step(q.y, hl + t);
        float l = max(max(smoothstep(t + w, t, abs(q.x - hw)), smoothstep(t + w, t, abs(q.y - hl))), max(smoothstep(t + w, t, abs(q.y - k)), smoothstep(t + w, t, q.x) * step(k, q.y))) * in_;
        float s = p.y / hl * .5 + .5, head = uT * 1.25, on = smoothstep(head, head - .04, s), beam = exp(-pow((s - head) / .012, 2.)), veil = smoothstep(head - .3, head, s) * step(s, head);
        float fade = 1. - smoothstep(.45, .8, uT - s * .35), go = step(uT, .9); vec3 c = mix(vec3(.86, 1., .3), vec3(1.), .45 * beam); float a = l * on * fade * .85 + (beam * .55 + veil * .1) * in_ * go; gl_FragColor = vec4(c * (.8 + .9 * beam), clamp(a, 0., 1.)); }`, { uT: { value: 9 } });
    this.lines.position.y = 0.004; this.group.add(this.lines);
  }

  /** t：比賽時間；clock：畫面時間；scan：開場掃描的進度（0–2）；px：號碼牌的高度（像素）；H：畫面高度（像素） */
  update(t, clock, scan, camera, px, H) {
    const r = this.R.rallyAt(t), k = r ? 1 - smooth(0.4, 0.9, t - r.end_t) : 0, P = camera.projectionMatrix.elements[5];
    this.players.forEach((p, i) => {
      const ring = this.rings[i], tag = this.tags[i], f = this.R.feet(p.id, t), on = p.visible && k > 0; ring.visible = tag.visible = on; if (!on) return;
      const s = r && r.shots.filter((q) => q.player === p.id && q.t <= t).pop(), age = s ? t - s.t : 9, late = smooth(0.12, 0.5, scan - 0.35 - 0.12 * i);
      ring.position.set(f ? (f[0] - 10) * FT : p.root.x, 0.006 + 0.0005 * i, f ? (f[1] - 22) * FT : p.root.z); ring.scale.setScalar(1.5 - 0.5 * late); const u = ring.material.uniforms; u.uT.value = clock + i; u.uHit.value = age; u.uK.value = k * late * (0.8 + 0.5 * Math.exp(-age * 3));
      const h = p.head, z = -this.v.copy(h).applyMatrix4(camera.matrixWorldInverse).z, unit = (2 * z) / (P * H), pop = 1 + 0.35 * Math.exp(-age * 6); // 一個像素等於多少公尺
      tag.position.set(h.x, h.y + 0.16, h.z); tag.scale.set(unit * px * 0.75 * pop, unit * px * pop, 1); tag.material.opacity = k * late;
    });
    this.lines.visible = scan < 1.5; this.lines.material.uniforms.uT.value = scan;
  }
}

/** 一次定格怎麼走（x：過了幾秒；h：{T 總長, inn 進來時 3D 世界已經開著, out 出去時不收回}）：世界擴散開 → 鏡頭飛進去環繞 → 飛回原機位 → 收回影片。
 *  hole：擴散程度；w：離開原機位多遠；u：環繞的進度；g：量測標籤的濃度 */
export function beat(x, { T, inn, out }) {
  const a = inn ? 0 : 0.9, b = out ? 0 : 1.2, shut = (p, q) => (out ? 1 : 1 - smooth(T - p, T - q, x));
  return { hole: Math.min(inn ? 1 : smooth(0.1, 0.75, x), shut(0.6, 0.03)), w: (inn ? 1 : smooth(0.5, 1.45, x)) * shut(1.5, 0.6), u: clamp((x - a) / (T - a - b), 0, 1), g: smooth(a + 0.1, a + 0.5, x) * (1 - smooth(T - b - 0.35, T - b, x)) };
}
/** 停在真實的那一格上：往擊球點推近一點，量測的線和數字畫在影片上，再退回來。各種定格停幾秒 */
export const FLAT = { hit: 2.5, cross: 2.4, land: 2.5, net: 2 };
export const freeze = (x, T) => ({ g: smooth(0.12, 0.5, x) * (1 - smooth(T - 0.4, T - 0.1, x)), punch: smooth(0, 0.55, x) * (1 - smooth(T - 0.5, T, x)) });
/** 定格總長：dur 是單純 3D 定格的長度，加上打開和收回 */
export const span = (dur, inn, out) => dur - 0.6 + (inn ? 0 : 0.9) + (out ? 0 : 1.2);
