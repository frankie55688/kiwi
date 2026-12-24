// 主迴圈：時間、慢動作定格、量測標註、輸入。
import * as THREE from "three";
import { FT, Replay, clamp, lerp, netHeight, smooth, toScene } from "./replay.js";
import { Stage } from "./stage.js";
import { Player } from "./rig.js";
import { Effects, Ruler } from "./fx.js";
import { Director, MODES } from "./camera.js";
import { UI } from "./ui.js";
import { Sound } from "./sound.js";
import { TYPE, WHY, dist, num, pmDist, pmSmall, small, speed, pm, unit } from "./labels.js";

const COLORS = { near: "#ff6b57", far: "#21c7b7" }, V3 = THREE.Vector3;
const RATES = [1, 0.5, 0.25];

export async function start(data, opts = {}) {
  const root = document.getElementById("app"), R = new Replay(data), reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!R.rallies.length) { root.innerHTML = '<p style="padding:24px">這支影片裡沒有找到完整的來回。請確認畫面看得到整個球場，而且球有在打。</p>'; return null; }
  if (document.fonts && document.fonts.load) await Promise.race([Promise.all(["700 40px 'Barlow Condensed'", "600 40px 'Barlow Condensed'"].map((f) => document.fonts.load(f))), new Promise((r) => setTimeout(r, 1500))]).catch(() => 0);
  const S = { t: R.rallies[0].start_t, r: null, play: false, rate: 1, hold: null, done: new Set(), shot: undefined, ended: 0, wait: 0, wipe: 0.5, video: false, paths: false, resume: false };
  const act = {
    play: () => (S.play ? pause() : play()), prev: () => step(-1), next: () => step(1), rate: () => { S.rate = RATES[(RATES.indexOf(S.rate) + 1) % 3]; ui.text("rate", S.rate === 1 ? "1×" : S.rate === 0.5 ? "½×" : "¼×"); },
    unit: () => { unit.metric = !unit.metric; ui.text("unit", unit.metric ? "km/h" : "mph"); const s = S.shot; ui.show(ui.tab); S.shot = undefined; ui.shot(s); fresh = true; },
    paths: () => { S.paths = !S.paths; ui.set("paths", S.paths); fx.overview(S.r, S.paths); }, sound: () => { const on = sound.toggle(); ui.set("sound", on, on ? "sound" : "mute"); },
    camera: (k) => { if (k === "video") return compare(opts.video); uncompare(); if (k === "pov" && dir.mode === "pov" && !dir.free) { const i = players.findIndex((p) => p.id === dir.pov); dir.pov = players[(i + 1) % players.length].id; } dir.set(k); S.hold = null; ui.camera(k); if (k === "pov") ui.tag.textContent = `球員 ${dir.pov} 的視角`; fresh = true; },
    rally: (i) => { go(R.rallies[i].start_t); play(); }, shot: (i) => { const s = R.shots[i]; pause(); go(s.t, true); },
    back: () => parent.postMessage({ close: 1 }, "*"),
    seek: (u, live) => { if (live && S.play) { S.resume = true; pause(true); } go(lerp(S.r.start_t, S.r.end_t, u)); }, release: () => { if (S.resume) { S.resume = false; play(); } }, video: (f) => compare(f),
  };
  const ui = new UI(root, R, act, opts), stage = new Stage(ui.gl, { reduced, preserve: !!opts.preserve }), sound = new Sound();
  const players = R.players.map((p, i) => new Player(p, i, R, COLORS)); players.forEach((p) => stage.scene.add(p.group));
  const fx = new Effects(stage.scene, R, COLORS), dir = new Director(stage.camera, R, players), rulers = ["#ffffff", "#ffffff", "#ffffff"].map((c) => new Ruler(fx.group, c));
  stage.hideInMirror.push(stage.arena.towers, fx.arc.mesh, ...fx.rings); let fresh = true;
  const H = R.rallies.map((r) => highlights(R, r));

  function play() { if (S.r && S.t >= S.r.end_t - 0.02) go(S.r.i + 1 < R.rallies.length ? R.rallies[S.r.i + 1].start_t : S.r.start_t); S.play = true; ui.playing(true); sound.wake(); }
  function pause(quiet) { S.play = false; ui.playing(false); if (!quiet) S.resume = false; if (S.video) ui.vid.pause(); }
  function go(t, exact) { S.t = clamp(t, R.t0, R.t1); S.hold = null; S.ended = 0; S.wait = 0; for (const h of S.done) if (h.t >= S.t - 0.01) S.done.delete(h); if (exact) S.done.clear(); S.exact = !!exact; fresh = true; }
  function step(d) {
    const i = R.shots.findIndex((s) => s.t > S.t + 0.02), n = R.shots.length, now = i < 0 ? n : i; pause();
    const k = d > 0 ? Math.min(now, n - 1) : Math.max(0, R.shots.filter((s) => s.t < S.t - 0.02).length - 1); go(R.shots[k].t, true);
  }

  /** 時間前進；精彩球前放慢，到了擊球瞬間定格 */
  function advance(dt) {
    const r = S.r, show = dir.mode === "auto" && !dir.free && !dir.flight && !S.video && !reduced; let rate = S.rate;
    if (S.hold) { S.hold.u += dt / S.hold.dur; if (S.hold.u >= 1) { S.hold.h.after = 1; S.hold = null; } return; }
    if (show) for (const h of H[r.i]) {
      const d = h.t - S.t;
      if (!S.done.has(h)) { if (d > 0 && d < h.pre) rate *= lerp(0.16, 1, smooth(0, h.pre, d)); if (d <= rate * dt && d > -0.05) { S.t = h.t; S.done.add(h); S.hold = { h, u: 0, dur: h.dur }; h.az0 = dir.azimuthTo(h.at); h.side = h.at.x > 0 ? -1 : 1; if (Math.abs(h.az0) > 2) h.side *= -1; h.side = dir.openSide(h, h.s.player); return; } }
      else if (d <= 0 && d > -0.3) rate *= lerp(0.2, 1, smooth(0, 0.3, -d));
    }
    S.t += dt * rate;
    if (S.t >= r.end_t) { S.t = r.end_t; S.wait += dt; if (S.wait > 4.2) { const n = R.rallies[r.i + 1] || (S.hero && R.rallies[0]); if (n) go(n.start_t); else { pause(); S.wait = 0; } } }
  }

  /** 目前的定格狀態（給鏡頭用） */
  function focus() {
    if (dir.mode !== "auto" || dir.free || dir.flight || S.video) return null;
    if (S.hold) return { ...S.hold.h, u: S.hold.u, w: 1 };
    for (const h of H[S.r.i]) { const d = h.t - S.t; if (!S.done.has(h) && d > 0 && d < h.pre && S.play) { if (h.az0 == null || h.stamp !== S.r.i) { h.az0 = dir.azimuthTo(h.at); h.stamp = S.r.i; h.side = 1; } return { ...h, u: 0, w: 1 - d / h.pre }; } if (S.done.has(h) && d <= 0 && d > -0.22 && S.play) return { ...h, u: 1, w: 1 + d / 0.22 }; }
    return null;
  }

  /** 把原影片墊在 3D 畫面底下，用同一個機位疊著看。src：使用者選的檔案，或影片網址 */
  function compare(src) {
    if (S.url) URL.revokeObjectURL(S.url); S.url = src instanceof Blob ? URL.createObjectURL(src) : null;
    if (S.url || !ui.vid.getAttribute("src")) ui.vid.src = S.url || src; ui.vid.hidden = false; S.video = true; ui.wipe.hidden = false; dir.set("origin"); S.hold = null; ui.camera("video"); layout();
  }
  function uncompare() { if (!S.video) return; S.video = false; ui.vid.pause(); ui.vid.hidden = ui.wipe.hidden = true; wipeTo(S.wipe); }
  function wipeTo(u) { S.wipe = clamp(u, 0.02, 0.98); ui.wipe.style.left = `${S.wipe * 100}%`; ui.gl.style.clipPath = S.video && dir.mode === "origin" && !dir.free ? `inset(0 0 0 ${S.wipe * 100}%)` : ""; }

  const ready = () => { if (opts.embed) parent.postMessage({ ready: 1 }, "*"); }; // 有畫面可以看了
  /** 開場：原影片播放中，3D 重建從右往左蓋過去，然後鏡頭離開原機位飛起來 */
  function intro() {
    const c = R.meta.cameras && R.meta.cameras[0]; if (!opts.video || !c || !c.P || reduced) { ready(); return play(); }
    go(R.rallies[0].start_t); compare(opts.video); wipeTo(0.98); ui.stage.classList.add("intro"); S.intro = 0; let gone = false;
    const begin = () => { if (gone) return; gone = true; ready(); play(); }, skip = () => { if (!gone && ui.vid.readyState < 2) { S.intro = null; uncompare(); ui.stage.classList.remove("intro"); act.camera("auto"); } begin(); };
    ui.vid.addEventListener("seeked", begin, { once: true }); ui.vid.addEventListener("error", skip, { once: true }); setTimeout(skip, 3000); // 影片播不出來就直接看 3D
    ui.vid.currentTime = S.t + (c.delay_s || 0) + ((R.meta.source && R.meta.source.start_s) || 0);
  }
  function unveil(dt) {
    if (S.intro == null || !S.play) return; if (!S.video) return endIntro(); // 使用者自己動了鏡頭
    S.intro += dt; wipeTo(lerp(0.98, 0.02, smooth(0.9, 3.5, S.intro))); if (S.intro > 3.9) { endIntro(); dir.depart(2.6); uncompare(); dir.mode = "auto"; ui.camera("auto"); }
  }
  function endIntro() { S.intro = null; ui.stage.classList.remove("intro"); }

  // ---- 量測標註
  const P = new V3(), project = (p) => { P.copy(p).project(stage.camera); return P.z > 1 ? null : { x: (P.x * 0.5 + 0.5) * stage.w, y: (-P.y * 0.5 + 0.5) * stage.h }; };
  function annotate() {
    let list = [], g = 0, m = null;
    if (S.hold) { m = S.hold.h; g = smooth(0.04, 0.26, S.hold.u) * (1 - smooth(0.9, 1, S.hold.u)); }
    else if (!S.play && S.exact && !ui.scrub) { const s = R.shots.find((q) => Math.abs(q.t - S.t) < 0.03); if (s) { m = { s, kind: "hit" }; g = 1; } }
    if (m) list = measures(R, m).map((q) => ({ ...q, w: g }));
    let k = 0; const out = [];
    for (const q of list) {
      if (q.a) { rulers[k].show(q.a, q.b, g); k++; }
      const c = project(q.at); if (!c || c.x < -20 || c.x > stage.w + 20 || c.y < 0 || c.y > stage.h) { if (q.a) rulers[k - 1].hide(); continue; }
      out.push({ ...c, html: q.html, big: q.big, side: q.side || (c.x < stage.w * 0.5 ? -1 : 1), dy: q.dy || 0, w: g });
    }
    for (; k < rulers.length; k++) rulers[k].hide();
    ui.callouts(out, stage.w, stage.h);
  }

  /** 讓原影片裡分析的範圍（黑邊以內）剛好對上 3D 的原機位 */
  function placeVideo() {
    const [W, H] = R.meta.image_size || [16, 9], q = R.meta.source || { size: [W, H] }, k = Math.min(stage.w / W, stage.h / H), [x0, y0, x1] = q.crop || [0, 0, q.size[0]], z = (k * W) / (x1 - x0), px = (v) => `${v.toFixed(2)}px`;
    Object.assign(ui.vid.style, { left: px((stage.w - W * k) / 2 - x0 * z), top: px((stage.h - H * k) / 2 - y0 * z), width: px(q.size[0] * z), height: px(q.size[1] * z) });
  }
  function layout() { const r = ui.stage.getBoundingClientRect(); if (r.width < 2) return; stage.resize(r.width, r.height); placeVideo(); dir.aspect = r.width / r.height; dir.first = true; ui.lineKey = null; wipeTo(S.wipe); fresh = true; }
  new ResizeObserver(layout).observe(ui.stage); layout();

  /** 場邊看板跟著這一拍變 */
  function led() { const s = S.shot, v = s && s.speed_mph != null ? speed(s.speed_mph) : null; stage.arena.boards.show(v ? v.join(" ").toUpperCase() : "3D REPLAY", s ? `RALLY ${s.n}` : "RALLY", s ? (s.side === "near" ? "#ff8a73" : "#4fe6d2") : "#ff8a73"); }
  function frame(dt) {
    if (S.play) advance(dt);
    const r = R.rallyAt(S.t); if (r !== S.r) { S.r = r; ui.rally(r); fx.overview(r, S.paths); S.shot = undefined; }
    const s = R.shotAt(S.t), cur = s && s.rally === r.i ? s : null; if (cur !== S.shot) { if (cur && S.play && S.shot !== undefined) sound.hit(cur.speed_mph || 15); S.shot = cur; ui.shot(cur); led(); }
    const nb = r.bounces.filter((b) => b.t <= S.t).length; if (nb !== S.nb) { if (S.play && nb === S.nb + 1) sound.bounce(); S.nb = nb; }
    for (const n of r.nets) if (S.t >= n.t && S.t - n.t < 0.1 && S.net !== n) { S.net = n; stage.arena.netHit(n.pos[0], n.pos[2], r.shots[r.shots.length - 1].side === "near" ? -1 : 1); }
    const nh = stage.arena.hitAt, uh = stage.arena.net.userData.uni.uHit.value, nt = S.net && S.net.t <= S.t ? S.t - S.net.t : 9; if (nh) uh.set(nh.x, nh.y, 0.16 * nh.dir, nt);
    const over = !S.hold && S.t >= r.decided_t && (S.t >= r.end_t - 0.005 || S.t >= r.decided_t + 0.12); if (over !== S.over) { S.over = over; ui.result(over ? r : null); if (!over) ui.shot(S.shot); if (over && S.play && r.winner) sound.cheer(); }
    stage.arena.update(performance.now() / 1000, dt, over && r.winner && S.t - r.decided_t < 6 ? 1 : 0);
    const b = R.ball(S.t), bp = b ? toScene(b.p, new V3()) : null;
    for (const p of players) p.update(S.t, bp);
    const f = focus(); dir.outro = S.wait > 0 || (over && !S.play && S.t >= r.end_t - 0.005) ? { r, u: (dir.outro ? dir.outro.u : 0) + dt } : null; let slow = f ? f.w : 0; if (f) f.root = f.kind === "hit" && f.s.player ? (players.find((p) => p.id === f.s.player) || players[0]).root : f.at;
    S.slow = lerp(S.slow || 0, slow, 0.2); fx.update(S.t, dt, stage.camera, { slow: S.slow }); dir.update(S.t, dt, f);
    if (S.video) { const k = Math.max(0, R.cameraAt(S.t)), c = R.meta.cameras[k], vt = S.t + ((c && c.delay_s) || 0) + ((R.meta.source && R.meta.source.start_s) || 0); if (Math.abs(ui.vid.currentTime - vt) > (S.play ? 0.09 : 0.008) && !ui.vid.seeking) ui.vid.currentTime = vt; if (S.play && ui.vid.paused) { ui.vid.playbackRate = S.rate; ui.vid.play().catch(() => 0); } wipeTo(S.wipe); }
    unveil(dt); annotate(); ui.timeline(S.t, r); ui.telemetry(S.t, b); stage.render(performance.now() / 1000, S.slow);
  }

  // ---- 手勢：單指環繞、兩指縮放平移、點兩下回導播
  const pts = new Map(); let moved = 0, tap = 0;
  ui.stage.addEventListener("pointerdown", (e) => { if (e.target.closest("a,button,#wipe")) return; ui.stage.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; });
  ui.stage.addEventListener("pointermove", (e) => {
    const p = pts.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; moved += Math.abs(dx) + Math.abs(dy); if (moved < 7) return;
    if (!dir.free) { uncompare(); dir.grab(); S.hold = null; ui.camera(null); }
    if (pts.size === 1) dir.drag(dx, dy);
    else { const o = [...pts.entries()].find(([k]) => k !== e.pointerId)[1], a = Math.hypot(p[0] - o[0], p[1] - o[1]), b = Math.hypot(e.clientX - o[0], e.clientY - o[1]); if (a > 1 && b > 1) dir.zoom(a / b); dir.pan(dx / 2, dy / 2); }
    p[0] = e.clientX; p[1] = e.clientY; fresh = true;
  });
  const lift = (e) => { if (!pts.delete(e.pointerId) || moved >= 7 || e.type === "pointercancel") return; const n = performance.now(); if (n - tap < 320) { tap = 0; act.camera("auto"); } else { tap = n; } };
  ui.stage.addEventListener("pointerup", lift); ui.stage.addEventListener("pointercancel", lift);
  ui.stage.addEventListener("wheel", (e) => { e.preventDefault(); if (!dir.free) { uncompare(); dir.grab(); ui.camera(null); } dir.zoom(Math.exp(e.deltaY * 0.0012)); fresh = true; }, { passive: false });
  const wm = (e) => { const r = ui.stage.getBoundingClientRect(); wipeTo((e.clientX - r.left) / r.width); fresh = true; };
  ui.wipe.addEventListener("pointerdown", (e) => { ui.wipe.setPointerCapture(e.pointerId); wm(e); }); ui.wipe.addEventListener("pointermove", (e) => { if (e.buttons) wm(e); });
  addEventListener("keydown", (e) => {
    if (e.target.matches("input,textarea")) return; const k = e.key;
    if (k === " ") { if (e.target.matches("button")) return; e.preventDefault(); act.play(); } else if (k === "ArrowLeft" || k === "ArrowRight") { e.preventDefault(); if (e.target === ui.wipe) { wipeTo(S.wipe + (k === "ArrowLeft" ? -0.02 : 0.02)); fresh = true; } else step(k === "ArrowLeft" ? -1 : 1); }
    else if (/^[1-8]$/.test(k)) { const m = MODES[+k - 1] || ["origin"]; if (root.querySelector(`[data-cam=${m[0]}]`)) act.camera(m[0]); }
  });

  let last = performance.now(), idle = 0;
  function loop(n) {
    requestAnimationFrame(loop); const dt = Math.min(0.1, (n - last) / 1000); last = n;
    if (document.hidden) return; idle = S.play || pts.size || ui.scrub || fresh ? 0 : idle + 1; fresh = false;
    if (idle > 90 && idle % 3) return; // 暫停時不必全速重畫
    if (S.play) stage.adapt(dt); frame(dt);
  }
  ui.camera("auto"); ui.playing(false); setTimeout(() => { if (dir.mode === "auto" && !dir.free) ui.tag.style.opacity = 0; }, 2600); frame(0); ui.boot.style.opacity = 0; setTimeout(() => ui.boot.remove(), 500);
  if (opts.embed) { // 嵌在別的網頁裡（瀏覽器版）：hero = 只留 3D 畫面，bare = 連下方的數字卡也不要
    const hero = (on) => { S.hero = on; document.body.classList.toggle("hero", on); layout(); };
    addEventListener("message", ({ data: d }) => { if (!d) return; if (d.hero != null) hero(d.hero); if (d.play != null) d.play ? play() : pause(); if (d.rally != null) act.rally(d.rally); if (d.intro) intro(); });
    if (opts.hero) hero(true); if (opts.bare) document.body.classList.add("bare"); if (!opts.intro) requestAnimationFrame(ready);
  }
  if (opts.intro) intro(); else if (opts.auto !== false) play();
  requestAnimationFrame(loop);
  return { S, R, act, ui, stage, dir, fx, players, frame, go, play, pause, H, layout };
}

/** 每回合的定格：最快、最驚險、最快反應的擊球，以及決定勝負的那一瞬間 */
function highlights(R, r) {
  const list = R.highlights(r).filter((h) => h.why !== r.reason || !["winner", "ace"].includes(r.reason)).map(({ s, why }) => {
    const x = why === "tight" ? R.crossing(s) : null; // 驚險過網：定格在球越過網子的那一刻
    return x ? { t: x.t, s, x, why, kind: "cross", at: toScene(x.pos, new V3()), pre: 0.3, dur: 3, r: 2.5 } : { t: s.t, s, why, kind: "hit", at: toScene(s.contact, new V3()), pre: 0.42, dur: 3.4 };
  });
  const d = r.shots.find((s) => s.n === r.decided_by), b = d && r.bounces.find((q) => q.t > d.t);
  if (d && b && ["winner", "ace", "out", "serve_fault"].includes(r.reason)) {
    if (r.reason === "winner" && !list.some((h) => Math.abs(h.t - d.t) < 1.2)) list.push({ t: d.t, s: d, why: "winner", kind: "hit", at: toScene(d.contact, new V3()), pre: 0.42, dur: 3 });
    list.push({ t: b.t, s: d, b, why: r.reason, kind: "land", at: toScene([b.pos[0], b.pos[1], 0], new V3()), pre: 0.24, dur: 3.2 });
  } else if (d && r.reason === "net" && r.nets.length) { const n = r.nets[r.nets.length - 1]; list.push({ t: n.t, s: d, n, why: "net", kind: "net", at: toScene(n.pos, new V3()), pre: 0.3, dur: 2.6, r: 2.7 }); }
  return list.sort((a, b_) => a.t - b_.t).filter((h, i, a) => !i || h.t - a[i - 1].t > 0.3);
}

/** 一個瞬間可以量的東西 → 標籤與量測線 */
function measures(R, m) {
  const s = m.s, out = [], c = s.contact ? toScene(s.contact, new V3()) : null;
  if (m.kind === "land") {
    const [x, y] = m.b.pos, near = y > 22, d = [[x, "邊線", [0, y]], [20 - x, "邊線", [20, y]], [near ? 44 - y : y, "底線", [x, near ? 44 : 0]]].sort((a, b) => Math.abs(a[0]) - Math.abs(b[0])), bad = d.find((q) => q[0] < 0) || d[0], ok = bad[0] >= 0;
    out.push({ a: toScene([x, y, 0.05], new V3()), b: toScene([...bad[2], 0.05], new V3()), at: toScene([(x + bad[2][0]) / 2, (y + bad[2][1]) / 2, 0.05], new V3()), dy: -46, html: `${ok ? "界內" : "出界"} · ${ok ? "離" : "超出"}${bad[1]} ${num(dist(Math.abs(bad[0])))}${pmDist(m.b.sd_ft)}` });
    const v = s.speed_mph != null ? num(speed(s.speed_mph)) : ""; if (v) out.push({ at: toScene([x, y, 0.2], new V3()), dy: 34, html: `${TYPE[s.type] || ""} ${v}` });
    return out;
  }
  if (m.kind === "cross") {
    const p = toScene(m.x.pos, new V3()), top = new V3(p.x, netHeight(m.x.pos[0]) * FT, 0); out.push({ a: top, b: new V3(p.x, Math.max(p.y, top.y + 0.012), 0), at: top.clone().lerp(p, 0.5), dy: -44, html: s.net_cord ? "擦網而過" : `過網 ${num(small(s.net_clearance_in))}${pmSmall(s.net_clearance_sd_in)}<br>${WHY.tight}` });
    out.push({ at: p, dy: 40, html: `${TYPE[s.type] || ""} ${num(speed(s.speed_mph))}` }); return out;
  }
  if (m.kind === "net") { const p = toScene(m.n.pos, new V3()), top = p.clone(); top.y = netHeight(m.n.pos[0]) * FT; out.push({ a: p, b: top, at: p.clone().lerp(top, 0.5), html: `低於網頂 ${num(dist(Math.max(0, netHeight(m.n.pos[0]) - m.n.pos[2])))}` }); return out; }
  if (s.speed_mph != null) out.push({ at: c, big: true, dy: -40, html: `${num(speed(s.speed_mph))}${unit.metric ? pm((s.speed_sd_mph || 0) * 1.609, 0) : pm(s.speed_sd_mph, 1)}${m.why && WHY[m.why] ? `<br>${WHY[m.why]}` : ""}` });
  if (c) out.push({ a: new V3(c.x, 0.01, c.z), b: c, at: new V3(c.x, c.y * 0.45, c.z), html: `擊球高 ${num(dist(s.contact[2]))}` });
  if (s.net_clearance_in != null && s.net_clearance_in > -1 && s.net_clearance_in < 26 && s.net_x != null) { const top = netHeight(s.net_x) * FT, X = (s.net_x - 10) * FT; out.push({ a: new V3(X, top, 0), b: new V3(X, top + Math.max(0.02, s.net_clearance_in * 0.0254), 0), at: new V3(X, top + s.net_clearance_in * 0.0127, 0), html: s.net_cord ? "擦網而過" : `過網 ${num(small(s.net_clearance_in))}${pmSmall(s.net_clearance_sd_in)}` }); }
  if (s.off_kitchen_ft != null && s.off_kitchen_ft < 5 && s.foot) { const sg = s.side === "near" ? 1 : -1, z0 = sg * 7 * FT, z1 = sg * (7 + s.off_kitchen_ft) * FT, X = (s.foot[0] - 10) * FT; out.push({ a: new V3(X, 0.02, z0), b: new V3(X, 0.02, z1), at: new V3(X, 0.02, (z0 + z1) / 2), dy: 26, html: `${s.off_kitchen_ft >= 0 ? "離廚房線" : "踩進廚房區"} ${num(dist(Math.abs(s.off_kitchen_ft)))}${pmDist(s.foot_sd_ft)}` }); }
  return out;
}
