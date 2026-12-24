// 渲染管線：HDR + 多重取樣 → 泛光 → 色調映射。依實際幀率自動調整畫質。
import * as THREE from "three";
import { Arena } from "./arena.js";

const QUAD = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
const VERT = "varying vec2 vU; void main() { vU = position.xy * .5 + .5; gl_Position = vec4(position.xy, 0., 1.); }";
const pass = (frag, uniforms, over = false) => new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: "varying vec2 vU; " + frag, uniforms, depthTest: false, depthWrite: false, transparent: over, premultipliedAlpha: over }); // over：疊在已經畫好的東西上
const TONE = `vec3 aces(vec3 v) { v = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777) * v; vec3 a = v * (v + .0245786) - .000090537, b = v * (.983729 * v + .432951) + .238081;
        return clamp(mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602) * (a / b), 0., 1.); }
      vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, 1e-5), vec3(1. / 2.4)) - .055, step(.0031308, c)); }
      `;

export class Stage {
  constructor(canvas, { reduced = false, preserve = false } = {}) {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: "high-performance", preserveDrawingBuffer: preserve }); // alpha：疊在原影片上時要透明
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.info.autoReset = false;
    this.scene = new THREE.Scene(); this.camera = new THREE.PerspectiveCamera(40, 1, 0.08, 160);
    this.small = Math.min(screen.width, screen.height) < 820;
    this.arena = new Arena(this.scene, r, { crowdDensity: this.small ? 0.72 : 0.88 });
    this.reduced = reduced; this.hideInMirror = [];
    this.level = this.small ? 1 : 2; this.scale = 1; this.slow = 0; this.good = 0;
    this.fsq = new THREE.Mesh(QUAD); this.fsq.frustumCulled = false; this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1); this.fs = new THREE.Scene(); this.fs.add(this.fsq);
    this.main = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
    this.chain = [0, 1, 2, 3, 4].map(() => new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: false }));
    this.down = pass(`uniform sampler2D tex; uniform vec2 px; uniform float cut; void main() {
      vec3 a = texture2D(tex, vU + px * vec2(-1., -1.)).rgb, b = texture2D(tex, vU + px * vec2(1., -1.)).rgb, c = texture2D(tex, vU + px * vec2(-1., 1.)).rgb, d = texture2D(tex, vU + px).rgb, e = texture2D(tex, vU).rgb;
      if (cut > 0.) { a = min(a, vec3(12.)); b = min(b, vec3(12.)); c = min(c, vec3(12.)); d = min(d, vec3(12.)); e = min(e, vec3(12.)); }
      vec3 s = (a + b + c + d) * .125 + e * .5; float l = max(s.r, max(s.g, s.b)); if (cut > 0.) s *= smoothstep(cut, cut * 2.2, l); gl_FragColor = vec4(s, 1.); }`, { tex: { value: null }, px: { value: new THREE.Vector2() }, cut: { value: 0 } });
    this.up = pass(`uniform sampler2D tex; uniform vec2 px; uniform float k; void main() { vec3 s = vec3(0.);
      s += texture2D(tex, vU + px * vec2(-2., 0.)).rgb + texture2D(tex, vU + px * vec2(2., 0.)).rgb + texture2D(tex, vU + px * vec2(0., -2.)).rgb + texture2D(tex, vU + px * vec2(0., 2.)).rgb;
      s += 2. * (texture2D(tex, vU + px * vec2(-1., 1.)).rgb + texture2D(tex, vU + px).rgb + texture2D(tex, vU + px * vec2(1., -1.)).rgb + texture2D(tex, vU - px).rgb); gl_FragColor = vec4(s / 12. * k, 1.); }`, { tex: { value: null }, px: { value: new THREE.Vector2() }, k: { value: 1 } });
    this.up.blending = THREE.AdditiveBlending; this.up.transparent = true;
    const LOOK = { tex: { value: null }, glow: { value: null }, uTime: { value: 0 }, uBloom: { value: 0.5 }, uExpo: { value: 1.12 }, uSlow: { value: 0 }, uAspect: { value: 1 }, uHole: { value: new THREE.Vector3(0.5, 0.5, 9) } };
    const look = `uniform sampler2D tex, glow; uniform float uTime, uBloom, uExpo, uSlow, uAspect; uniform vec3 uHole; ${TONE}
      float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
      vec3 shade() {
        vec2 d = vU - .5; float r2 = dot(d * vec2(min(uAspect, 1.), min(1. / uAspect, 1.)), d * vec2(min(uAspect, 1.), min(1. / uAspect, 1.)));
        vec2 ca = d * r2 * .012 * uSlow; vec3 c = vec3(texture2D(tex, vU + ca).r, texture2D(tex, vU).g, texture2D(tex, vU - ca).b);
        c += texture2D(glow, vU).rgb * uBloom; c *= uExpo * (1. - r2 * (.75 + .9 * uSlow));
        c = aces(c); float l = dot(c, vec3(.2126, .7152, .0722)); c = srgb(mix(vec3(l), c, 1.12 - .22 * uSlow));
        return c + (hash(gl_FragCoord.xy + fract(uTime) * 61.) - .5) * .014;
      }
      `;
    this.out = pass(look + "void main() { gl_FragColor = vec4(shade(), 1.); }", LOOK);
    // ---- 疊在原影片上時用的三層：影片外圍的虛化球場、球路與標記、從擊球點擴散開來的 3D 世界（uHole：中心 x、y 與半徑）
    this.portal = pass(look + `void main() { vec2 q = (vU - uHole.xy) * vec2(uAspect, 1.); float R = uHole.z, d = length(q), an = atan(q.y, q.x), on = smoothstep(0., .05, R), e = d - R + (.0035 + .006 * R) * (sin(an * 9. + uTime * 7.) * .6 + sin(an * 23. - uTime * 11.) * .4);
        float a = smoothstep(.004, -.012, e), core = exp(-pow(e / .0045, 2.)), glow = .5 * exp(-abs(e) / .018) + .22 * exp(-max(e, 0.) / .07) * (1. - a), echo = .35 * exp(-pow((e + .06 + .05 * R) / .008, 2.));
        float lit = .55 + .45 * sin(an * 2. - uTime * 6.); vec3 c = shade() * a + (vec3(1., 1., .88) * core + vec3(.86, 1., .25) * (glow + echo * a) * lit) * on; float k = (core + glow * lit) * on; gl_FragColor = vec4(min(c, vec3(1.)), clamp(max(a, k), 0., 1.)); }`, LOOK, true);
    this.lay = pass(`uniform sampler2D tex, glow; uniform float uBloom, uK; ${TONE} void main() { vec4 m = texture2D(tex, vU); vec3 c = srgb(aces((m.rgb + texture2D(glow, vU).rgb * uBloom) * 1.1)); gl_FragColor = vec4(c, clamp(max(m.a, max(c.r, max(c.g, c.b))), 0., 1.)) * uK; }`, { tex: { value: null }, glow: { value: null }, uBloom: { value: 0.7 }, uK: { value: 1 } }, true);
    this.around = pass("uniform sampler2D tex; uniform vec4 uRect; uniform vec3 uCrop; uniform vec2 uSoft; void main() { vec2 a = smoothstep(vec2(0.), uSoft, vU - uRect.xy) * smoothstep(vec2(0.), uSoft, uRect.zw - vU); float k = 1. - a.x * a.y; gl_FragColor = vec4(texture2D(tex, uCrop.xy + vU * uCrop.z).rgb * k, k); }", { tex: { value: null }, uCrop: { value: new THREE.Vector3(0, 0, 1) }, uRect: { value: new THREE.Vector4() }, uSoft: { value: new THREE.Vector2() } }, true);
    this.soft = pass(`uniform sampler2D tex; ${TONE} void main() { float d = length(vU - .5); gl_FragColor = vec4(srgb(aces(texture2D(tex, vU).rgb * 1.05)) * (.8 - .45 * d), 1.); }`, { tex: { value: null } });
    this.bg = new THREE.WebGLRenderTarget(4, 4, { depthBuffer: false }); this.bgKey = null;
  }

  /** w, h：CSS 像素；exact：[寬, 高]，指定畫布剛好多少像素（輸出影片用） */
  resize(w, h, exact) {
    this.w = w; this.h = h;
    const dpr = Math.min(window.devicePixelRatio || 1, this.level >= 2 ? 2 : this.level === 1 ? 1.75 : 1.25) * this.scale;
    this.renderer.setPixelRatio(1); this.renderer.setSize(...(exact || [Math.round(w * dpr), Math.round(h * dpr)]), false);
    const W = this.renderer.domElement.width, H = this.renderer.domElement.height;
    if (this.main.samples !== (this.level ? 4 : 2)) { this.main.dispose(); this.main.samples = this.level ? 4 : 2; }
    this.main.setSize(W, H);
    this.chain.forEach((t, i) => t.setSize(Math.max(2, W >> (i + 1)), Math.max(2, H >> (i + 1)))); this.bg.setSize(Math.max(2, W >> 2), Math.max(2, H >> 2)); this.bgKey = null;
    this.arena.reflect = this.level > 0; const k = this.level >= 2 ? 0.5 : 0.36; this.arena.resize(W * k, H * k);
    const sm = [1024, 1536, 2048][this.level];
    for (const l of this.arena.lights) if (l.castShadow && l.shadow.mapSize.x !== sm) { l.shadow.mapSize.set(sm, sm); if (l.shadow.map) { l.shadow.map.dispose(); l.shadow.map = null; } }
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.out.uniforms.uAspect.value = w / h; this.fresh = true;
  }

  /** 連續太慢就降一級；不會來回跳動 */
  adapt(dt) {
    if (dt <= 0 || dt > 0.25) return;
    this.slow = dt > 1 / 38 ? this.slow + dt : Math.max(0, this.slow - dt * 0.6);
    if (this.slow < 1.4) return;
    this.slow = 0;
    if (this.level > 0) this.level--; else if (this.scale > 0.6) this.scale *= 0.85; else return;
    this.resize(this.w, this.h);
  }

  quad(mat, target) { this.fsq.material = mat; this.renderer.setRenderTarget(target); this.renderer.render(this.fs, this.ortho); }

  /** 球場、球員、球 → main，再做出泛光 */
  world(cut = 0.95) {
    const r = this.renderer; r.setRenderTarget(this.main); r.shadowMap.autoUpdate = true;
    this.arena.renderMirror(this.camera, this.hideInMirror);
    if (this.arena.reflect) { const u = this.down.uniforms, m = this.arena.mirror; r.autoClear = false; u.tex.value = m.texture; u.px.value.set(1.5 / m.width, 1.5 / m.height); u.cut.value = 0; this.quad(this.down, this.arena.soft); r.autoClear = true; }
    r.setRenderTarget(this.main); r.clear(); r.render(this.scene, this.camera); this.bloom(cut);
  }

  bloom(cut) {
    const r = this.renderer, c = this.chain; r.autoClear = false;
    let src = this.main;
    c.forEach((t_, i) => { const u = this.down.uniforms; u.tex.value = src.texture; u.px.value.set(1 / src.width, 1 / src.height); u.cut.value = i ? 0 : cut; this.quad(this.down, t_); src = t_; });
    if (cut) for (let i = c.length - 1; i > 0; i--) { const u = this.up.uniforms; u.tex.value = c[i].texture; u.px.value.set(0.5 / c[i].width, 0.5 / c[i].height); u.k.value = 0.85; this.quad(this.up, c[i - 1]); }
    r.autoClear = true;
  }

  /** 告訴場景哪些東西是會動的（actors）、哪些材質只需要遮擋（solid）、哪些只在疊圖時出現（extra） */
  know({ actors, solid, extra }) { this.actors = [...actors, extra]; this.solid = [...solid, ...this.arena.net.userData.solid]; this.extra = extra; }

  /** 只留下要疊在影片上的東西：球路、標記照畫；球員和網頂只擋住後面的東西，本身看不見 */
  sheer(on) {
    const A = this.arena; for (const o of [A.sky, A.floor, A.boards, A.crowd, A.towers, ...A.net.userData.veil]) o.visible = !on;
    for (const m of this.solid) m.colorWrite = !on; this.extra.visible = on;
  }

  /** ar：疊在原影片上的狀態 {hole: [x, y, 半徑]（3D 世界擴散到哪裡，0–1）, rect: [x0, y0, x1, y1]（原影片的範圍，0–1）, key（外圍要不要重畫）, k（標記的濃度）}；沒有就是整個 3D 場景 */
  render(t, slow = 0, ar = null) {
    const r = this.renderer, u = this.out.uniforms;
    r.info.reset(); this.camera.updateMatrixWorld(); u.uTime.value = t; u.uSlow.value = slow; u.tex.value = this.main.texture; u.glow.value = this.chain[0].texture;
    if (!ar || ar.hole[2] >= 9) { this.world(); r.autoClear = false; this.quad(this.out, null); r.autoClear = true; return; }
    const [x0, y0, x1, y1] = ar.rect, out = x0 > 0.002 || y0 > 0.002 || x1 < 0.998 || y1 < 0.998;
    if (out && this.bgKey !== ar.key) { this.bgKey = ar.key; const was = this.actors.map((o) => o.visible), c = this.camera, v = c.view; for (const o of this.actors) o.visible = false; c.view = null; c.updateProjectionMatrix(); this.world(0); c.view = v; c.updateProjectionMatrix(); this.actors.forEach((o, i) => { o.visible = was[i]; }); this.soft.uniforms.tex.value = this.chain[1].texture; r.autoClear = false; this.quad(this.soft, this.bg); r.autoClear = true; } // 影片外圍：同一個機位看出去的 3D 球場，虛化
    this.sheer(true); r.shadowMap.autoUpdate = false; r.setRenderTarget(this.main); r.clear(); r.render(this.scene, this.camera); this.bloom(0.55); this.sheer(false);
    r.setRenderTarget(null); r.clear(); r.autoClear = false;
    if (out) { const q = this.around.uniforms; q.tex.value = this.bg.texture; q.uCrop.value.set(...ar.crop); q.uRect.value.set(x0 > 0.002 ? x0 : -1, y0 > 0.002 ? y0 : -1, x1 < 0.998 ? x1 : 2, y1 < 0.998 ? y1 : 2); q.uSoft.value.set(0.05, 0.05 * Math.max(0.4, this.w / this.h)); this.quad(this.around, null); }
    const q = this.lay.uniforms; q.tex.value = this.main.texture; q.glow.value = this.chain[0].texture; q.uK.value = ar.k ?? 1; this.quad(this.lay, null); r.autoClear = true;
    if (ar.hole[2] > 0) { this.world(); u.uHole.value.set(...ar.hole); r.autoClear = false; this.quad(this.portal, null); r.autoClear = true; }
  }
}
