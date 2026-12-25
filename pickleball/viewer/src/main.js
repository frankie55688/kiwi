// 主迴圈：時間、慢動作定格、量測標註、輸入。
import * as THREE from "three";
import { FT, Replay, clamp, lerp, netHeight, smooth, toScene } from "./replay.js";
import { Stage } from "./stage.js";
import { Player } from "./rig.js";
import { Effects, Ruler, heat } from "./fx.js";
import { Director, MODES } from "./camera.js";
import { UI } from "./ui.js";
import { Sound } from "./sound.js";
import { Studio } from "./studio.js";
import { Painter } from "./reel.js";
import { montage } from "./match.js";
import { FLAT, Overlay, beat, freeze, span } from "./ar.js";
import { THIRD } from "./record.js";
import { Films } from "./films.js";
import { Flat } from "./flat.js";
import { Projector } from "./projector.js";
import { caption, tactics, third } from "../../pickleball_analyzer/web/tactics.js";
import { css, homography } from "./warp.js";
import { REASON, TYPE, WHY, dist, num, pmDist, pmSmall, small, speed, pm, unit } from "./labels.js";

const COLORS = { near: "#ff6b57", far: "#21c7b7" }, V3 = THREE.Vector3;
const RATES = [1, 0.5, 0.25];

export async function start(data, opts = {}) {
  const root = document.getElementById("app"), R = new Replay(data), reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!R.rallies.length) { root.innerHTML = '<p style="padding:24px">這支影片裡沒有找到完整的來回。請確認畫面看得到整個球場，而且球有在打。</p>'; return null; }
  if (document.fonts && document.fonts.load) await Promise.race([Promise.all(["700 40px 'Barlow Condensed'", "600 40px 'Barlow Condensed'"].map((f) => document.fonts.load(f))), new Promise((r) => setTimeout(r, 1500))]).catch(() => 0);
  const films = new Films(R, opts, opts.embed ? (k) => parent.postMessage({ need: "clip", k }, "*") : null), eye = () => Math.max(0, dir.eye ?? R.cameraAt(S.t)); let src = films.source(R.rallies[0]); // films：每個回合的實際影片；src：這一回合在那支影片的哪裡
  const S = { t: R.rallies[0].start_t, r: null, play: false, rate: 1, speed: 1, at: null, hold: null, done: new Set(), shot: undefined, ended: 0, wait: 0, wipe: 0.5, video: false, ar: null, seen: null, count: 0, paths: false, resume: false, stop: false, bones: false, lite: false, rule: [], deep: false, full: true, view: "film", cam: "auto" }; // ar：在原影片上疊圖（主要的看法）；stop：精彩球要不要定格；bones：畫不畫骨架；lite：現在用平面疊圖，3D 場景休息；deep：定格時打開成 3D；full：看完整的畫面，不推近；view：想看實際影片（film）還是 3D 動畫（3d）；cam：3D 動畫用哪個鏡頭
  const act = {
    play: () => (S.play ? pause() : play()), prev: () => step(-1), next: () => step(1), rate: () => { S.rate = RATES[(RATES.indexOf(S.rate) + 1) % 3]; ui.text("rate", S.rate === 1 ? "1×" : S.rate === 0.5 ? "½×" : "¼×"); },
    unit: () => { unit.metric = !unit.metric; ui.text("unit", unit.metric ? "km/h" : "mph"); const s = S.shot; ui.show(ui.tab); S.shot = undefined; ui.shot(s); ui.renote(); ui.board.rally(S.r); fresh = true; },
    looks: () => ui.looks(),
    /** 看實際影片或 3D 動畫 */
    see: (k) => { S.view = k; if (k === "3d") return act.camera(S.cam); if (!films.can(S.r)) return ui.choose(); if (!S.ar) act.camera("ar"); },
    /** 畫面的選項：bones、paths、stop、deep、full */
    flip: (k) => { if (k === "near") k = "full"; S[k] = !S[k]; if (k === "deep" && S.deep) S.stop = true; if (k === "stop" && !S.stop) { S.deep = false; if (S.hold) S.hold = null, S.play && roll(); } ui.flips(S); fresh = true; }, sound: () => { const on = sound.toggle(); ui.set("sound", on, on ? "sound" : "mute"); ui.vid.muted = !on; if (lit()) on && S.ar && S.play && !S.hold && !S.wait ? hum() : ui.vid.pause(); },
    camera: (k) => { S.view = k === "video" || k === "ar" ? "film" : "3d"; if (k === "video") return compare(); if (k === "ar") return overlay(); uncompare(); S.cam = k; if (k === "pov" && dir.mode === "pov" && !dir.free) { const i = players.findIndex((p) => p.id === dir.pov); dir.pov = players[(i + 1) % players.length].id; } dir.set(k); S.hold = null; ui.camera(k); if (k === "pov") ui.tag.textContent = `球員 ${dir.pov} 的視角`; fresh = true; },
    rally: (i) => { go(R.rallies[i].start_t); play(); }, shot: (i) => { const s = R.shots[i]; pause(); go(s.t, true); }, spot, /** 從第 i 拍前面一點開始播 */ from: (i) => { const s = R.shots[i], r = R.rallies[s.rally]; go(Math.max(r.start_t, s.t - 0.9)); play(); },
    back: () => parent.postMessage({ close: 1 }, "*"), over: () => !!S.over,
    /** 整場又分析好幾個回合：換成新的一份，回到現在這一刻 */
    more: () => { const at = +S.t.toFixed(2); if (opts.embed) return parent.postMessage({ more: at }, "*"); location.hash = `t=${at}`; location.reload(); },
    film: () => { pause(); studio.open(); }, montage: () => { pause(); studio.open(false, true); },
    seek: (u, live) => { if (live && S.play) { S.resume = true; pause(true); } go(lerp(S.r.start_t, S.r.end_t, u)); }, release: () => { if (S.resume) { S.resume = false; play(); } },
    /** 使用者自己選了原影片（單一網頁檔、以前的分析紀錄）：直接疊上去 */
    video: (f) => { uncompare(); films.choose(f); S.view = "film"; tune(S.r); studio.tracks.clear(); studio.style = undefined; ui.own(); act.camera("ar"); if (matchMedia("(max-width: 899px)").matches) scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" }); },
  };
  const ui = new UI(root, R, act, opts), stage = new Stage(ui.gl, { reduced, preserve: !!opts.preserve }), sound = new Sound();
  const players = R.players.map((p, i) => new Player(p, i, R, COLORS)); players.forEach((p) => stage.scene.add(p.group));
  const fx = new Effects(stage.scene, R, COLORS), dir = new Director(stage.camera, R, players), rulers = ["#ffffff", "#ffffff", "#ffffff"].map((c) => new Ruler(fx.group, c));
  stage.hideInMirror.push(stage.arena.towers, fx.arc.mesh, ...fx.rings); let fresh = true;
  const over = new Overlay(R, players, COLORS); stage.scene.add(over.group); stage.know({ actors: [...players.map((p) => p.group), fx.group], extra: over.group, solid: players.flatMap((p) => { const m = [p.mat]; p.paddle.traverse((o) => o.material && m.push(...[o.material].flat())); return m; }) });
  const H = R.rallies.map((r) => highlights(R, r)); let clock = () => performance.now() / 1000; // 輸出影片時換成影片自己的時間

  // 逐格放映（projector.js）。lit：畫面由它負責，時間也由我們自己走（S.at：影片的第幾秒；S.speed：走多快），<video> 只負責聲音
  const inline = document.getElementById("player"), decoder = opts.player ?? (inline && URL.createObjectURL(new Blob([inline.textContent], { type: "text/javascript" }))); // 存成單一網頁檔的時候，解碼端也放在同一個檔案裡
  const proj = decoder && window.VideoDecoder ? new Projector(ui.pic, decoder, () => { fresh = true; if (proj?.dead && S.ar && !S.film && !S.relay) S.relay = true, aim(), S.play && !S.hold && !S.ar.open && roll(); }) : null, lit = () => !!proj && !proj.dead;
  /** 把第 r 回合的影片檔拿給它；檔案在外面的網頁手上就跟外面要 */
  function feed(r) {
    if (!lit()) return; const f = films.file(r), file = f instanceof Blob ? f : S.file ?? (opts.embed || !f ? null : new URL(f, location.href).href); if (file) return proj.load(file);
    if (f && !S.begged) S.begged = true, parent.postMessage({ need: "file" }, "*"), setTimeout(() => S.file || proj.file || proj.quit(), 4000);
  }
  /** 走到影片的第幾秒了。開著聲音就慢慢靠過去，聽到的和看到的才會一樣 */
  function walk(dt) {
    S.at ??= videoTime(); if (proj.first) return S.at; let t = Math.min(S.at + dt * S.speed, Math.max(S.at, proj.reach)); const v = ui.vid;
    if (!v.muted && !v.paused && !v.seeking && v.readyState > 2) { const e = v.currentTime - t; t += Math.abs(e) > 0.3 ? e : e * Math.min(1, dt * 4); } return (S.at = t);
  }
  /** 開著聲音的時候，讓 <video> 從現在這一刻開始放 */
  function hum() { const v = ui.vid; if (v.muted || !v.getAttribute("src")) return; if (Math.abs(v.currentTime - S.at) > 0.12) v.currentTime = S.at; if (v.paused) v.play().catch(() => 0); }

  function play() { if (S.r && (S.t >= S.r.end_t - 0.02 || S.wait > 4)) go(S.r.i + 1 < R.rallies.length ? R.rallies[S.r.i + 1].start_t : S.r.start_t); S.play = true; ui.playing(true); sound.wake(); if (S.ar && !S.film && !S.hold && !S.ar.open) roll(); }
  function pause(quiet) { S.play = false; ui.playing(false); if (!quiet) S.resume = false; if (S.video) ui.vid.pause(); if (S.ar && !S.film) aim(); }
  /** 換到這一回合的影片；下一個回合的也先拿好，接過去才不會停頓 */
  function tune(r) {
    src = films.source(r); R.crop = src.crop; films.want(r); if (!S.film) films.want(R.rallies[r.i + 1]); feed(r); const f = films.url(r), v = ui.vid, now = v.getAttribute("src"); if (!now || now === f) return;
    if (f) v.src = f; else v.removeAttribute("src"), v.load(); S.seen = null; if (S.video && !S.film) placeVideo();
  }
  /** 跟外面的網頁要的影片送到了 */
  function given(k, file) { films.give(k, file); if (S.r && (S.r.part ?? 0) === k) feed(S.r); if (S.r && (S.r.part ?? 0) === k && S.video && !S.film) { if (!films.can(S.r)) return without(); const f = films.url(S.r); if (f && !ui.vid.getAttribute("src")) ui.vid.src = f, (S.seen = null), S.ar && (aim(), S.play && !S.hold && !S.ar.open && roll()); } }
  /** 這個回合沒有影片可以看，先換成 3D */
  function without() { uncompare(); dir.set(S.cam); ui.camera(S.cam); }
  function enter(r) {
    if (r === S.r) return; const first = !S.r; S.r = r; tune(r); ui.rally(r); S.shot = undefined; if (first || S.film || S.view !== "film") return;
    if (S.video && !films.can(r)) without(); else if (!S.video && films.can(r)) overlay(); // 這個回合沒有留下影片：先看 3D，下一個有影片的回合再換回來
  }
  function go(t, exact) { S.t = clamp(t, R.t0, R.t1); enter(R.rallyAt(S.t)); S.hold = S.back = null; S.ended = 0; S.wait = 0; for (const h of S.done) if (h.t >= S.t - 0.01) S.done.delete(h); if (exact) S.done.clear(); for (const h of H[S.r.i]) if (h.t < S.t - 0.02 && !S.done.has(h)) S.done.add(h), (h.az0 = null); S.exact = !!exact; fresh = true; if (S.ar) { S.ar.hole = 0; S.ar.open = null; dir.flight = null; S.ar.scan = reduced || S.t > S.r.start_t + 0.05 ? 9 : 0; if (!S.film) aim(), S.play && roll(); } }
  function step(d) {
    const i = R.shots.findIndex((s) => s.t > S.t + 0.02), n = R.shots.length, now = i < 0 ? n : i; pause();
    const k = d > 0 ? Math.min(now, n - 1) : Math.max(0, R.shots.filter((s) => s.t < S.t - 0.02).length - 1); go(R.shots[k].t, true);
  }

  /** 點名一拍（別的網頁叫我看）：倒回去一點，慢動作打到擊球瞬間定格 */
  function spot(i, n) {
    const r = R.rallies[i], s = r && r.shots.find((q) => q.n === n); if (!s) return; if (reduced) return act.shot(R.shots.indexOf(s));
    const list = H[r.i], old = list.findIndex((h) => h.asked); if (old >= 0) list.splice(old, 1); let h = list.find((q) => q.s === s && q.kind === "hit");
    if (!h) { h = { t: s.t, s, kind: "hit", at: toScene(s.contact, new V3()), pre: 0.42, dur: 3.4, asked: true }; list.push(h); list.sort((a, b) => a.t - b.t); }
    if (!S.ar && films.can(r)) act.camera("ar"); else if (!S.ar) S.cam = "auto", without(); const from = Math.max(r.start_t, s.t - 1.5); go(from, true); S.exact = false; h.az0 = h.stamp = null; for (const q of list) if (q !== h && q.t > from - 0.1 && q.t < s.t + 0.6) S.done.add(q), (q.az0 = null); play(); // 附近別的定格這次先略過（az0 = null：沒有看過，鏡頭不必從那裡退出來）
  }

  /** 時間前進；精彩球前放慢，到了擊球瞬間定格 */
  function advance(dt) {
    if (S.ar && !S.hold) S.ar.scan += dt * 0.8;
    if (S.back) { const b = S.back; b.u = Math.min(1, b.u + dt / b.dur); S.t = lerp(b.from, b.to, smooth(0, 1, b.u)); if (b.u >= 1) S.back = null; return; }
    const r = S.r, wish = (h) => h.asked || h.made, show = (S.ar ? S.stop || H[S.r.i].some((h) => wish(h) && !S.done.has(h)) : dir.mode === "auto" && !dir.free && !dir.flight && !S.video) && (!reduced || S.film), live = S.ar && !S.film && !S.ar.open; let rate = S.rate; // live：時間跟著影片走；3D 世界開著的時候自己走
    if (S.hold) { S.hold.u += dt / S.hold.dur; if (S.hold.u >= 1) { const { h, out } = S.hold; h.after = 1; h.asked = false; S.hold = null; if (out) stay(h); else if (S.ar) { S.ar.open = null; if (!S.film) roll(); } } return; }
    if (live && !S.wait && !chase(dt)) return;
    if (show) for (const h of H[r.i]) {
      if (S.ar && !S.stop && !wish(h)) continue; const d = h.t - S.t;
      if (!S.done.has(h)) { if (d > 0 && d < h.pre) rate *= lerp(0.16, 1, smooth(0, h.pre, d)); if (d <= (live ? 0 : rate * dt) && d > (live ? -0.25 : -0.05)) { S.t = h.t; S.done.add(h); S.hold = halt(h); if (S.ar && !S.film) ui.vid.pause(), aim(); sound.play("slow"); h.az0 = dir.azimuthTo(h.at); h.side = h.at.x > 0 ? -1 : 1; if (Math.abs(h.az0) > 2) h.side *= -1; h.side = dir.openSide(h, h.s.player); return; } }
      else if (h.az0 != null && d <= 0 && d > -0.3) rate *= lerp(0.2, 1, smooth(0, 0.3, -d));
    }
    if (live && !S.wait) { const v = ui.vid, k = S.rough ? S.rate : [1, 0.6, 0.35, 0.2].find((q) => rate >= q * 0.82) || 0.12; S.speed = v.muted ? rate : k; if (Math.abs(v.playbackRate - k) > 0.02) try { v.playbackRate = k; } catch { /* 不能放這麼慢就照原速 */ } } else S.t += dt * rate;
    const end = S.ar && !S.deep && r.winner ? Math.min(r.end_t, r.decided_t + 0.9) : r.end_t; // 看實際影片時，分出勝負就停下來回顧，不必等到大家去撿球
    if (S.t >= end) { S.t = end; S.wait += dt; if (live && !ui.vid.paused) ui.vid.pause(); if (S.wait > 4.2 && !S.film) { const n = R.rallies[r.i + 1] || (S.hero && R.rallies[0]); if (n) go(n.start_t); else { pause(); if (!S.ar) S.wait = 0; } } }
  }

  /** 這一次定格多長。看實際影片時就停在真實的那一格上量（flat）。要打開成 3D 的話，下一個精彩球（或這一分的結尾）就在眼前的話，3D 世界不收回，直接接下去 */
  function halt(h) { if (!S.ar) return { h, u: 0, dur: h.dur }; if (!S.deep) return { h, u: 0, dur: FLAT[h.kind] + (h.asked ? 0.8 : 0), flat: true }; const n = H[S.r.i].find((q) => q.t > h.t + 0.01 && !S.done.has(q)), inn = !!S.ar.open, out = n ? n.t - h.t < 1.4 : S.r.end_t - h.t < 1.6, dur = span(h.dur, inn, out); return { h, u: 0, dur, T: dur, inn, out }; }
  /** 3D 世界留著：鏡頭飛向下一個精彩球；沒有了就停在這裡，等結束的特寫 */
  function stay(h) { const n = H[S.r.i].find((q) => q.t > h.t + 0.01 && !S.done.has(q)); S.ar.open = { h, n }; S.now = null; if (n) { n.az0 = dir.approach(n); n.side = 1; dir.depart(clamp((n.t - h.t) * 2.2, 0.7, 1.5)); } }

  /** 目前的定格狀態（給鏡頭用） */
  function focus() {
    if (S.ar) { const o = S.ar.open; return S.hold ? S.hold.flat ? { ...S.hold.h, hole: 0, w: 0, u: S.hold.u, ...freeze(S.hold.u * S.hold.dur, S.hold.dur) } : { ...S.hold.h, ...beat(S.hold.u * S.hold.dur, S.hold) } : !o ? null : o.n ? { ...o.n, hole: 1, w: 1, u: 0, g: 0 } : { ...o.h, hole: 1, w: 1, u: 1, g: 0 }; }
    if (dir.mode !== "auto" || dir.free || dir.flight || S.video) return null;
    if (S.hold) return { ...S.hold.h, u: S.hold.u, w: 1 };
    for (const h of H[S.r.i]) { const d = h.t - S.t; if (!S.done.has(h) && d > 0 && d < h.pre && S.play) { if (h.az0 == null || h.stamp !== S.r.i) { h.az0 = dir.azimuthTo(h.at); h.stamp = S.r.i; h.side = 1; } return { ...h, u: 0, w: 1 - d / h.pre }; } if (S.done.has(h) && h.az0 != null && d <= 0 && d > -0.22 && S.play) return { ...h, u: 1, w: 1 + d / 0.22 }; }
    return null;
  }

  /** 原影片墊在 3D 畫面底下，用同一個機位疊著看 */
  function under() {
    uncompare(); S.crop = null; stage.camera.clearViewOffset(); const r = S.r ?? R.rallyAt(S.t), f = films.url(r); if (f && ui.vid.getAttribute("src") !== f) ui.vid.src = f, (S.seen = null); films.want(r); ui.vid.hidden = lit(); ui.pic.hidden = !lit(); S.video = true; S.hold = null; feed(r); dir.set("origin");
  }
  /** 左右對照：中間一條可以拖的分界 */
  function compare() { under(); ui.wipe.hidden = false; ui.camera("video"); layout(); }
  /** 實際影片：影片照播，球路、落點、號碼貼在上面 */
  function overlay() { under(); S.ar = { scan: reduced ? 9 : 0, hole: 0, at: [0.5, 0.5], k: 0, vt: null, open: null }; ui.camera("ar"); layout(); if (!S.film) aim(), S.play && roll(); }
  function uncompare() { if (!S.video) return; S.video = false; S.ar = dir.eye = S.now = null; S.hold = null; ui.vid.pause(); ui.vid.playbackRate = 1; ui.vid.hidden = ui.wipe.hidden = ui.pic.hidden = true; wipeTo(S.wipe); }
  /** 讓影片跳到現在這一刻 */
  function aim() { const t = videoTime(); S.ar.vt = dir.eye = S.now = null; if (lit()) { S.at = t; proj.rest(t); if (ui.vid.muted) return; } else (ui.vid.hidden = false), (ui.pic.hidden = true); if (Math.abs(ui.vid.currentTime - t) > 0.004) ui.vid.currentTime = t; }
  function roll() { const v = ui.vid; if (lit()) return hum(); if (v.paused) v.play().catch((e) => { if (e.name === "NotAllowedError") setTimeout(() => { if (v.paused && S.ar && S.play && !S.hold && !S.ar.open && !S.film) pause(); }, 250); }); } // 省電模式會擋自動播放：停在播放鍵，按了就能播。有的瀏覽器嘴上說不行其實在播，所以等一下再看
  /** 疊圖播放時影片是主人：時間跟著真正顯示出來的那一格走，圖才貼得住。還沒有新的一格就回傳 false */
  /** 影片現在真正顯示的是第幾秒。瀏覽器每顯示一格會通知一次，最準；但手機忙不過來時通知會越積越多（iPhone 可以晚十幾秒），跟影片自己的時間差太多就不能信 */
  function shown() { const c = ui.vid.currentTime, m = S.ar.vt; return m != null && Math.abs(c - m) < 0.07 * Math.max(1, ui.vid.playbackRate) ? m : c; }
  function chase(dt) {
    const v = ui.vid; let at; if (lit()) { // 逐格放映：畫面上是哪一格，就算到哪一刻。那一格還沒解好就先不畫標記
      at = proj.play(walk(dt)); if (at == null) { S.ar.off = true; return false; } if (proj.over && !proj.line.length && S.at > at + proj.d) { S.t = S.r.end_t; return true; } if (!v.muted && v.paused) hum();
    } else { if (v.seeking || v.readyState < 2) return false; if (v.ended) { S.t = S.r.end_t; return true; } if (v.paused) roll(); at = shown(); }
    const q = R.atVideo(at - src.start); S.ar.off = q.k < 0; if (q.k >= 0) dir.eye = q.k; S.now = q.t; S.t = Math.max(S.t, q.t); return true; // 換機位時影片會倒退一點點（慢的那一台），時間不跟著倒退
  }
  ui.vid.addEventListener("error", () => { // 有的播放器在放慢的時候會壞掉：重新載入，從同一刻繼續，之後不再放慢；還是不行就看 3D
    const v = ui.vid; if (lit() || !S.ar || S.film || !v.getAttribute("src")) return; if (S.rough) return act.camera("auto"); S.rough = true; v.load(); v.addEventListener("loadeddata", () => { if (S.ar && !S.film) aim(), S.play && !S.hold && !S.ar.open && roll(); }, { once: true });
  });
  for (const k of ["preservesPitch", "webkitPreservesPitch"]) if (k in ui.vid) ui.vid[k] = false; // 慢動作時聲音跟著變低
  if (ui.vid.requestVideoFrameCallback) { const seen = (_, m) => { S.seen = m.mediaTime; S.count++; if (S.ar) S.ar.vt = m.mediaTime, (fresh = true); ui.vid.requestVideoFrameCallback(seen); }; ui.vid.requestVideoFrameCallback(seen); }
  const quiet = () => S.ar && !S.film && !S.ar.open && !S.hold && (R.match ? src.lag != null : R.meta.sound !== null); // 原影片自己有聲音，就不配合成的
  function wipeTo(u) { S.wipe = clamp(u, 0.02, 0.98); ui.wipe.style.left = `${S.wipe * 100}%`; ui.gl.style.clipPath = S.video && !S.ar && dir.mode === "origin" && !dir.free ? `inset(0 0 0 ${S.wipe * 100}%)` : ""; }

  const real = () => films.can(S.r ?? R.rallies[0]); // 這個回合有實際影片可以看
  const ready = () => { if (opts.embed) parent.postMessage({ ready: 1 }, "*"); }; // 有畫面可以看了
  /** 開場：直接在原影片上疊圖（先掃出球場線，再開打）；影片播不出來就看 3D */
  function intro() {
    if (!real()) { ready(); return play(); } if (!(S.t > R.rallies[0].start_t)) go(R.rallies[0].start_t); if (!S.r) enter(R.rallyAt(S.t)); overlay(); let gone = false;
    const begin = (ok) => { if (gone) return; gone = true; if (!ok && S.ar) act.camera("auto"); ready(); if (S.ar) S.ar.scan = reduced ? 9 : 0; if (!S.film && !reduced && opts.auto !== false) play(); }; // 不想看動態的人，先停在第一格
    const v = ui.vid, wait = (n) => { if (gone) return; if (lit() && proj.on) return begin(true); if (lit() && n < 160) return setTimeout(wait, 50, n + 1); if (lit()) proj.quit(); v.addEventListener("seeked", () => begin(true), { once: true }); v.addEventListener("loadeddata", () => !v.seeking && begin(true), { once: true }); setTimeout(() => begin(v.readyState > 1), 4000); }; wait(0); // 等第一格畫出來
  }
  /** 影片裡的開場（3D 動畫）：原影片播放中，3D 重建從右往左蓋過去，然後鏡頭離開原機位飛起來 */
  function unveil(dt) {
    if (S.intro == null || !S.play) return; if (!S.video) return endIntro(); // 使用者自己動了鏡頭
    S.intro += dt; wipeTo(lerp(0.98, 0.02, smooth(0.9, 3.5, S.intro))); if (S.intro > 3.9) { endIntro(); const back = H[S.r.i].some((h) => h.t - h.pre < S.t + 2.6); if (back) rewind(S.r.start_t, 1.15); dir.depart(back ? 1.15 : 2.6); uncompare(); dir.mode = "auto"; ui.camera("auto"); }
  }
  /** 倒帶：開場時錯過了精彩球，飛出去的同時把時間倒回去 */
  function rewind(to, dur) { sound.play("rewind", dur); S.back = { from: S.t, to, u: 0, dur }; }
  function endIntro() { S.intro = null; }

  // ---- 量測標註
  const paths = new Map(), P = new V3(), P2 = new V3(), project = (p) => { P.copy(p).project(stage.camera); return P.z > 1 ? null : { x: (P.x * 0.5 + 0.5) * stage.w, y: (-P.y * 0.5 + 0.5) * stage.h }; };
  const flat = new Flat(ui.flat, R, project);
  function annotate(f) {
    let list = [], g = 0, m = null; S.rule = []; const now = S.now ?? S.t;
    if (S.hold) { m = S.hold.h; g = f && f.g != null ? f.g : smooth(0.04, 0.26, S.hold.u) * (1 - smooth(0.9, 1, S.hold.u)); }
    else if (!S.play && S.exact && !ui.scrub) { const s = R.shots.find((q) => Math.abs(q.t - S.t) < 0.03); if (s) { m = { s, kind: "hit" }; g = 1; } }
    if (m) list = measures(R, m, S.film).map((q) => ({ ...q, w: g }));
    let k = 0; const out = [];
    for (const q of list) {
      if (q.a) { if (S.lite) S.rule.push([q.a, q.b, g]); else rulers[k++].show(q.a, q.b, g); }
      const c = project(q.at); if (!c || c.x < -20 || c.x > stage.w + 20 || c.y < 0 || c.y > stage.h) { if (q.a) S.lite ? S.rule.pop() : rulers[k - 1].hide(); continue; }
      out.push({ ...c, html: q.html, big: q.big, same: q.same, side: q.side || (c.x < stage.w * 0.5 ? -1 : 1), dy: q.dy || 0, w: g });
    }
    for (; k < rulers.length; k++) rulers[k].hide();
    if (S.ar && !S.lite && !m && !S.wait && !S.ar.open) for (const s of S.r.shots) { // 疊圖：每一拍打出去，球速就從擊球點冒出來
      // 下一拍打出來，上一拍的數字就讓開
      const a = now - s.t, gone = clamp((S.r.shots[s.n]?.t ?? 1e9) - s.t + 0.35, 0.5, 1.15), w = smooth(0, 0.09, a) * (1 - smooth(gone - 0.3, gone, a)) * S.ar.k; if (!(w > 0) || !s.contact || s.speed_mph == null) continue; const c = project(toScene(s.contact, P2)), p = players.find((q) => q.id === s.player); if (!c) continue;
      const [v, u] = speed(s.speed_mph), side = p && p.visible ? Math.sign(P2.x - p.root.x) || 1 : c.x < stage.w / 2 ? -1 : 1; out.push({ ...c, hit: true, side, age: a, w, v, u, tint: `#${heat(s.speed_mph).getHexString()}`, html: `<span class="n" style="color:#${heat(s.speed_mph).getHexString()}">${v}</span><i>${u}</i>` });
    }
    S.marks = out; if (!S.film) ui.callouts(out, stage.w, stage.h);
  }

  /** 讓原影片裡分析的範圍（黑邊以內）剛好對上 3D 的原機位 */
  function videoRect() {
    const { size: [W, H], full, crop: [x0, y0, x1] } = R.picture(eye()), k = Math.min(stage.w / W, stage.h / H), z = (k * W) / (x1 - x0);
    return { x: (stage.w - W * k) / 2 - x0 * z, y: (stage.h - H * k) / 2 - y0 * z, w: full[0] * z, h: full[1] * z, inner: [(stage.w - W * k) / 2, (stage.h - H * k) / 2, W * k, H * k] };
  }
  /** 影片和 3D 一起推近之後，影片在畫面上的位置 */
  function zoomed() { const q = videoRect(), { x, y, z } = S.crop || { x: 0, y: 0, z: 1 }, [a, b, w, h] = q.inner; return { x: (q.x - x) * z, y: (q.y - y) * z, w: q.w * z, h: q.h * z, inner: [(a - x) * z, (b - y) * z, w * z, h * z] }; }
  function placeVideo() { const q = videoRect(), r = zoomed(), z = r.w / q.w, at = steady(); for (const e of [ui.vid, ui.pic]) Object.assign(e.style, { width: `${q.w.toFixed(2)}px`, height: `${q.h.toFixed(2)}px`, transform: at ? css(homography([[0, 0], [q.w, 0], [q.w, q.h], [0, q.h]], at.at)) : `translate(${r.x.toFixed(2)}px,${r.y.toFixed(2)}px) scale(${z.toFixed(5)})` }); }
  /** 相機會動時，影片該怎麼放，球場才會停在參考畫面的位置（順便把手持的晃動消掉）：at 是影片的四個角，box 是分析範圍一定有畫面的部分 [x0, y0, x1, y1]。相機沒動就是 null */
  function steady() {
    const d = S.video && R.shake((lit() && proj.on ? proj.t : S.film || !S.play || !S.ar || S.ar.vt == null ? videoTime() + tail() : S.ar.vt) - src.start); if (!d) return null; const { x, y, w, h, inner: [a, b, iw, ih] } = zoomed(), W = R.picture(eye()).size, k = iw / W[0], from = [[a, b], [a + iw, b], [a + iw, b + ih], [a, b + ih]], m = homography(from, from.map(([p, q], i) => [p + d[2 * i] * k, q + d[2 * i + 1] * k]));
    const go = ([p, q]) => { const s = m[6] * p + m[7] * q + 1; return [(m[0] * p + m[1] * q + m[2]) / s, (m[3] * p + m[4] * q + m[5]) / s]; }, c = from.map(go); return { at: [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map(go), box: [Math.max(c[0][0], c[3][0]), Math.max(c[0][1], c[1][1]), Math.min(c[1][0], c[2][0]), Math.min(c[2][1], c[3][1])] };
  }
  const tail = () => (S.ar && !S.deep ? 0 : S.wait); // 分出勝負之後，畫面要不要繼續播：看實際影片時停在最後一格，把整回合的球路補回來
  const videoTime = () => { const c = R.meta.cameras[Math.max(0, R.cameraAt(S.t))]; return S.t + ((c && c.delay_s) || 0) + src.start; }; // 3D 的時間 → 原影片的時間
  function layout() { const r = ui.stage.getBoundingClientRect(); if (r.width < 2 || S.film) return; stage.resize(r.width, r.height); flat.resize(r.width, r.height); placeVideo(); dir.aspect = r.width / r.height; dir.first = true; ui.lineKey = null; wipeTo(S.wipe); fresh = true; }
  new ResizeObserver(layout).observe(ui.stage); layout();

  /** 場邊看板跟著這一拍變 */
  function led() { const s = S.shot, v = s && s.speed_mph != null ? speed(s.speed_mph) : null; stage.arena.boards.show(v ? v.join(" ").toUpperCase() : "3D REPLAY", s ? `RALLY ${s.n}` : "RALLY", s ? (s.side === "near" ? "#ff8a73" : "#4fe6d2") : "#ff8a73"); }
  /** still：時間已經推進過了，只要重畫 */
  function frame(dt, still) {
    if (S.play && !still) advance(dt); else if (S.ar && !S.film) S.ar.scan += dt * 0.8; // 暫停時球場線也要掃出來
    const r = R.rallyAt(S.t); enter(r);
    const s = R.shotAt(S.t), cur = s && s.rally === r.i ? s : null; if (cur !== S.shot) { if (cur && S.play && !S.back && S.shot !== undefined && !quiet()) sound.play("hit", cur.speed_mph || 15); S.shot = cur; ui.shot(cur); led(); }
    const nb = r.bounces.filter((b) => b.t <= S.t).length; if (nb !== S.nb) { if (S.play && nb === S.nb + 1 && !quiet()) sound.play("bounce"); S.nb = nb; }
    for (const n of r.nets) if (S.t >= n.t && S.t - n.t < 0.1 && S.net !== n) { S.net = n; stage.arena.netHit(n.pos[0], n.pos[2], r.shots[r.shots.length - 1].side === "near" ? -1 : 1); }
    const nh = stage.arena.hitAt, uh = stage.arena.net.userData.uni.uHit.value, nt = S.net && S.net.t <= S.t ? S.t - S.net.t : 9; if (nh) uh.set(nh.x, nh.y, 0.16 * nh.dir, nt);
    const over = !S.hold && S.t >= r.decided_t && (S.t >= r.end_t - 0.005 || S.t >= r.decided_t + 0.12); if (over !== S.over) { S.over = over; ui.result(over ? r : null); if (!over) ui.shot(S.shot); if (over && S.play && r.winner && !quiet()) sound.play("cheer"); }
    if (S.ar && S.now == null && lit() && proj.covers(videoTime() + tail())) { const q = R.atVideo(proj.t - src.start); if (q.k >= 0) S.now = q.t, (dir.eye = q.k); } // 停著的時候也一樣：照畫面上那一格的時間畫
    const now = S.now ?? S.t, b = R.ball(now), bp = b ? toScene(b.p, new V3()) : null, film = !!S.ar && !(S.ar.hole >= 1); // now：疊圖時影片真正顯示的那一刻；film：現在看到的是實際影片
    const lite = !!S.ar && !S.film && !S.bones && !S.ar.open && !(S.hold && !S.hold.flat) && !(S.wait && S.deep); if (lite !== S.lite) { S.lite = lite; ui.gl.style.visibility = lite ? "hidden" : ""; ui.flat.hidden = !lite; }
    if (!lite) { stage.arena.update(clock(), dt, over && r.winner && S.t - r.decided_t < 6 ? 1 : 0); for (const p of players) p.update(now, bp); }
    const f = focus(); dir.outro = (S.ar ? S.deep && S.wait > (S.ar.open ? 0 : 0.3) : S.wait > 0 || (over && !S.play && S.t >= r.end_t - 0.005)) ? { r, u: (dir.outro ? dir.outro.u : 0) + dt, force: !!S.ar } : null; let slow = S.back ? 1 : f ? f.w : 0; if (f) f.root = f.kind === "hit" && f.s.player ? (players.find((p) => p.id === f.s.player) || players[0]).root : f.at;
    S.slow = lerp(S.slow || 0, slow, 0.2); dir.update(now, dt, f); crop(dir.outro ? 1 : f ? f.w : 0, f?.punch); const unit = 2 / (stage.camera.projectionMatrix.elements[5] * stage.h);
    if (lite) stage.camera.updateMatrixWorld(); else fx.update(now, dt, stage.camera, { slow: S.slow, big: film, unit }), fx.history(r, now, { show: film || S.paths, all: S.paths, unit, reveal: S.ar && !S.deep ? S.wait : 0, focus: S.hold && film ? S.hold.h.s : null, camera: stage.camera });
    if (S.video && !S.film && !(S.ar && S.play)) { const vt = videoTime(), v = ui.vid; if (lit()) S.play && !S.hold ? proj.play(vt) : proj.rest(vt); if (!lit() || !v.muted) { if (Math.abs(v.currentTime - vt) > (S.play ? 0.09 : 0.008) && !v.seeking) v.currentTime = vt; if (S.play && v.paused) { v.playbackRate = S.rate; v.play().catch(() => 0); } } wipeTo(S.wipe); if (R.meta.moves || S.lens !== R.picture(eye()).size) S.lens = R.picture(eye()).size, placeVideo(); }
    unveil(dt); const ar = lite ? void dim(dt) : S.ar && blend(f, dt); annotate(f); S.note = S.back ? null : over ? { kind: "end", s: S.shot, e: tactics(r).end } : caption(r, now); if (!S.film) ui.caption(S.ar ? null : S.note), ui.timeline(S.t, r), ui.telemetry(S.t, b), ui.live(now, r, b, over);
    if (lite) flat.draw(now, r, S.ar.k, { all: S.paths, past: S.wait && smooth(0, 1.2, S.wait), rule: S.rule }); else stage.render(clock(), S.slow, ar);
  }

  /** 標記多濃：影片還沒跳到這一刻、或正在播重播和特寫，就先不畫 */
  function dim(dt) { const A = S.ar, late = !S.film && !S.play && (lit() ? !proj.covers(videoTime()) : Math.abs(shown() - videoTime()) > 0.06), want = A.off || late ? 0 : 1; A.k += (want - A.k) * (S.film ? 1 : Math.min(1, dt * 16 + 0.05)); }
  /** 疊圖這一格怎麼合成：3D 世界擴散到哪裡、標記多濃 */
  function blend(f, dt) {
    const A = S.ar, W = stage.w, H_ = stage.h, asp = W / H_, [x, y, w, h] = zoomed().inner, [x0, y0, x1, y1] = steady()?.box || [x, y, x + w, y + h]; 
    A.hole = f ? f.hole : A.open ? 1 : S.wait && S.deep ? smooth(0.3, 1.15, S.wait) : 0; const from = f ? S.hold && S.hold.h : S.wait ? S.r : null; if (from && (A.hole < 0.2 || A.from !== from)) { A.from = from; const d = !f && S.r.shots.find((q) => q.n === S.r.decided_by), p = d && players.find((q) => q.id === d.player && q.visible), c = project(f ? f.at : p ? p.root : fx.pos); if (c) A.at = [clamp(c.x / W, 0, 1), clamp(1 - c.y / H_, 0, 1)]; }
    dim(dt);
    over.update(S.now ?? S.t, clock(), A.scan, stage.camera, clamp(W * 0.05, 19, 30), W, H_, S.bones);
    const far = Math.hypot(Math.max(A.at[0], 1 - A.at[0]) * asp, Math.max(A.at[1], 1 - A.at[1])) * 1.12 + 0.04;
    return { hole: [...A.at, A.hole >= 1 ? 9 : A.hole * far], rect: [x0 / W, 1 - y1 / H_, x1 / W, 1 - y0 / H_], key: [eye(), W, H_].map((v) => Math.round(v)).join(), crop: [S.crop.x / W, 1 - S.crop.y / H_ - 1 / S.crop.z, 1 / S.crop.z], k: A.k * (1 - smooth(0.25, 0.7, A.hole)) * (A.open || !S.deep ? 1 : 1 - smooth(0, 0.28, S.wait)) };
  }

  // ---- 手勢。實際影片：點一下播放或暫停，左右拖快轉，點兩下看完整畫面。3D：單指環繞、兩指縮放平移、點兩下回導播
  const pts = new Map(); let moved = 0, tap = 0, drag = null; const reel = () => S.video && !dir.free;
  ui.stage.addEventListener("pointerdown", (e) => { if (e.target.closest("a,button,#wipe")) return; ui.stage.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; drag = S.ar ? { x: e.clientX, y: e.clientY, t: S.t } : null; });
  ui.stage.addEventListener("pointermove", (e) => {
    const p = pts.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; moved += Math.abs(dx) + Math.abs(dy); if (moved < 7) return;
    if (reel()) { p[0] = e.clientX; p[1] = e.clientY; if (!drag) return; const x = e.clientX - drag.x; if (!drag.on) { if (Math.abs(x) < 12 || Math.abs(x) < Math.abs(e.clientY - drag.y)) return; drag.on = true; S.resume = S.play; pause(true); } return void go(clamp(drag.t + (x / stage.w) * 6, S.r.start_t, S.r.end_t), true); }
    if (!dir.free) { dir.grab(); uncompare(); S.hold = null; ui.camera(null); }
    if (pts.size === 1) dir.drag(dx, dy);
    else { const o = [...pts.entries()].find(([k]) => k !== e.pointerId)[1], a = Math.hypot(p[0] - o[0], p[1] - o[1]), b = Math.hypot(e.clientX - o[0], e.clientY - o[1]); if (a > 1 && b > 1) dir.zoom(a / b); dir.pan(dx / 2, dy / 2); }
    p[0] = e.clientX; p[1] = e.clientY; fresh = true;
  });
  const lift = (e) => { if (!pts.delete(e.pointerId)) return; if (drag?.on) { drag = null; if (S.resume) S.resume = false, play(); return; } if (moved >= 7 || e.type === "pointercancel") return; const n = performance.now(), twice = n - tap < 320; tap = twice ? 0 : n; if (S.ar) { act.play(); if (twice) act.flip("full"); } else if (twice) act.camera(S.video ? "ar" : "auto"); };
  ui.stage.addEventListener("pointerup", lift); ui.stage.addEventListener("pointercancel", lift);
  ui.stage.addEventListener("wheel", (e) => { if (reel()) return; e.preventDefault(); if (!dir.free) { dir.grab(); uncompare(); S.hold = null; ui.camera(null); } dir.zoom(Math.exp(e.deltaY * 0.0012)); fresh = true; }, { passive: false });
  const wm = (e) => { const r = ui.stage.getBoundingClientRect(); wipeTo((e.clientX - r.left) / r.width); fresh = true; };
  ui.wipe.addEventListener("pointerdown", (e) => { ui.wipe.setPointerCapture(e.pointerId); wm(e); }); ui.wipe.addEventListener("pointermove", (e) => { if (e.buttons) wm(e); });
  addEventListener("keydown", (e) => {
    if (e.target.matches("input,textarea")) return; const k = e.key;
    if (k === " ") { if (e.target.matches("button")) return; e.preventDefault(); act.play(); } else if (k === "ArrowLeft" || k === "ArrowRight") { e.preventDefault(); if (e.target === ui.wipe) { wipeTo(S.wipe + (k === "ArrowLeft" ? -0.02 : 0.02)); fresh = true; } else step(k === "ArrowLeft" ? -1 : 1); }
    else if (k === "v") act.see(S.ar ? "3d" : "film"); else if (/^[1-8]$/.test(k)) { const m = MODES[+k - 1] || ["origin"]; if (root.querySelector(`[data-cam=${m[0]}]`)) act.camera(m[0]); }
  });

  // ---- 輸出影片：同一套畫面，但時間由 film() 一格一格推進
  /** 疊圖的取景：四位球員和球都留在安全範圍裡，能推多近就推多近。整個回合怎麼走事先就知道，所以推拉平順、不會追著跑。
   *  回傳每 0.1 秒一組 [x, y, 倍率]；k：哪一台攝影機 */
  function path(r, k) {
    const W = stage.w, H_ = stage.h, id = [r.i, k, W, H_, S.film ? 1 : S.hero ? 2 : 0].join(); if (paths.has(id)) return paths.get(id); if (paths.size > 40) paths.clear();
    const m = R.meta.cameras[k].P, [iw, ih] = R.picture(k).size, [a, b, w, h] = videoRect().inner, n = Math.ceil((r.end_t - r.start_t) * 10) + 2, box = [], at = ([x, y, z]) => { const [u, v, d] = m.map((q) => q[0] * x + q[1] * y + q[2] * z + q[3]); return [a + (u / d / iw) * w, b + (v / d / ih) * h]; };
    for (let i = 0; i < n; i++) {
      const t = r.start_t + i / 10, q = [], g = R.ball(clamp(t, r.start_t, r.end_t)); for (const p of players) { const f = R.feet(p.id, t); if (f) for (const [dx, z] of [[-1.3, 0], [1.3, 0], [-1.3, 6.6], [1.3, 6.6]]) q.push(at([f[0] + dx, f[1] + (z ? 0 : p.near ? 0.8 : -0.4), z])); } if (g) q.push(at([g.p[0], g.p[1], Math.min(g.p[2], 11)]));
      const xs = q.map((v) => v[0]), ys = q.map((v) => v[1]); box.push(q.length ? [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] : box[i - 1] || [a, b, a + w, b + h]);
    }
    const blur = (list, sd) => { const e = Math.ceil(sd * 3), g = Array.from({ length: 2 * e + 1 }, (_, j) => Math.exp(-0.5 * ((j - e) / sd) ** 2)), sum = g.reduce((p, q) => p + q); return list.map((_, i) => list[i].map((_, c) => g.reduce((p, q, j) => p + q * list[clamp(i + j - e, 0, n - 1)][c], 0) / sum)); };
    const wide = box.map((_, i) => [0, 1, 2, 3].map((c) => { let v = box[i][c]; for (let j = Math.max(0, i - 11); j <= Math.min(n - 1, i + 11); j++) v = c < 2 ? Math.min(v, box[j][c]) : Math.max(v, box[j][c]); return v; }));
    const [up, foot] = ui.margins(W), [sx0, sy0, sx1, sy1] = S.film ? [0.035, 0.165, 0.965, 0.55] : [0.025, Math.min(0.36, up / H_), 0.975, 1 - Math.min(0.3, foot / H_)], top = clamp(iw / (stage.renderer.domElement.width * 0.42), 1.4, 2.6); // 太近會糊：每個輸出像素至少要有 0.42 個原始像素
    const list = blur(blur(wide, 6).map(([x0, y0, x1, y1]) => {
      const z = clamp(Math.min(((sx1 - sx0) * W) / (x1 - x0), ((sy1 - sy0) * H_) / (y1 - y0)), 1, top), cw = W / z, ch = H_ / z, fit = (v, lo, len, size) => (len >= size ? clamp(v, lo, lo + len - size) : lo + len / 2 - size / 2);
      const y = (y0 + y1) / 2 - ((sy0 + sy1) / 2) * ch; return [fit((x0 + x1) / 2 - cw / 2, a, w, cw), H_ > W * 1.2 ? y : clamp(y, Math.min(b, b + h - ch), Math.max(b, b + h - ch)), z]; // 上下有空的時候，整個畫面往下（往上）靠，讓開字幕
    }), 3); paths.set(id, list); return list;
  }
  /** 疊圖和影片的開場：把原影片和 3D 一起推近；鏡頭離開原機位時再退回全景。away：離開多遠（0–1）；punch：定格時往擊球點再推近多少（0–1） */
  function crop(away = 0, punch = 0) {
    const cam = stage.camera, on = S.video && (S.film || S.ar); if (!on && !(S.crop && dir.flight)) { if (S.crop) S.crop = null, cam.clearViewOffset(); return; } const W = stage.w, H_ = stage.h, k = eye();
    if (S.ar) {
      const list = path(S.r, k), i = clamp(((S.now ?? S.t) - S.r.start_t) * 10, 0, list.length - 1.001), j = Math.floor(i), all = videoRect().inner; let [x, y, z] = S.full && !S.film ? [0, 0, 1] : list[j].map((v, c) => lerp(v, list[j + 1][c], i - j)); // 畫面最近只推到原始像素的 0.42 倍，再近就糊了
      if (punch > 0) { const [a, b, w, h] = all, { P: m } = R.meta.cameras[k], [iw, ih] = R.picture(k).size, q = S.hold.h.at, [u, v, d] = m.map((g) => g[0] * (q.x / FT + 10) + g[1] * (q.z / FT + 22) + g[2] * (q.y / FT) + g[3]), z2 = z * lerp(1, S.film ? 1.3 : 1.4, punch), cw = W / z2, ch = H_ / z2, go = 0.75 * punch, X = lerp(x + W / z / 2, a + (u / d / iw) * w, go), Y = lerp(y + H_ / z / 2, b + (v / d / ih) * h, go), fit = (g, lo, len, size) => (len >= size ? clamp(g, lo, lo + len - size) : lo + len / 2 - size / 2); if (d) (x = fit(X - cw / 2, a, w, cw)), (y = H_ > W * 1.2 ? Y - ch / 2 : clamp(Y - ch / 2, Math.min(b, b + h - ch), Math.max(b, b + h - ch))), (z = z2); }
      S.crop = { x, y, z }; if (!S.film) placeVideo();
    } else if (on) {
      const { P: m } = R.meta.cameras[k], [iw, ih] = R.picture(k).size, [a, b, w, h] = videoRect().inner, xs = [], ys = [];
      for (const [x, y, z] of [[0, 0, 6], [20, 0, 6], [0, 44, 0], [20, 44, 0]]) { const [u, v, d] = m.map((r) => r[0] * x + r[1] * y + r[2] * z + r[3]); if (d) xs.push(a + (u / d / iw) * w), ys.push(b + (v / d / ih) * h); }
      const x0 = Math.min(...xs), x1 = Math.max(...xs), z = clamp((W * 0.93) / (x1 - x0), 1, 2), cw = W / z, ch = H_ / z; S.crop = { z, x: clamp((x0 + x1) / 2 - cw / 2, a, a + w - cw), y: clamp((Math.min(...ys) + Math.max(...ys)) / 2 - ch * 0.48, 0, H_ - ch) };
    }
    const c = S.crop, f = dir.flight, u = on ? away : clamp(f.u, 0, 1), e = u < 0.5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2; if (e >= 1) cam.clearViewOffset(); else cam.setViewOffset(W, H_, lerp(c.x, 0, e), lerp(c.y, 0, e), lerp(W / c.z, W, e), lerp(H_ / c.z, H_, e));
  }
  let cut = {}; const wall = clock, ended = () => S.wait >= (cut.tail ?? 3.4) || (cut.to != null && S.t >= cut.to && !S.hold && !S.back), app = {
    S, R, stage, ui, headline: (h) => headline(R, h), get rally() { return S.r; }, get original() { return films.can(S.r); }, can: (r) => films.can(r), have: (r) => films.have(r),
    enter(f) { pause(); S.film = { paths: S.paths, rate: S.rate, t: S.r.start_t, level: stage.level, home: S.ar ? "ar" : "auto", deep: S.deep, stop: S.stop, view: S.view }; stage.level = Math.max(1, stage.level); uncompare(); endIntro(); S.paths = false; S.rate = 1; stage.resize(390, (390 * f.height) / f.width, [f.width, f.height]); dir.aspect = f.width / f.height; dir.set("auto"); },
    /** 原影片在這裡播得出來嗎 */
    set deep(on) { S.deep = on; }, set stop(on) { S.stop = on; },
    async probe(r) { if (!(await films.have(r))) return false; S.t = r.start_t; tune(r); if (lit() && (await app.sync(8000))) return true; if (!ui.vid.getAttribute("src")) ui.vid.src = films.url(r); ui.vid.hidden = false; return app.sync(4000); },
    /** 等原影片真的顯示出 S.t 這一刻的那一格。只聽 seeked 不夠：顯示卡忙的時候，跳到了但畫面還是舊的 */
    async sync(ms = 2500) {
      if (lit()) { const ok = await proj.exact(Math.max(0, videoTime() + tail()), ms); if (lit()) return ok; }
      const v = ui.vid, t = Math.min(videoTime() + tail(), (v.duration || 1e9) - 0.02), right = () => S.seen != null && t - S.seen > -0.004 && t - S.seen < 1 / R.fps + 0.002, able = !!v.requestVideoFrameCallback && !S.shy;
      if (v.readyState > 1 && !v.seeking && (able && S.seen != null ? right() : Math.abs(v.currentTime - t) < 0.004)) return true;
      const ok = await new Promise((done) => { const end = (e) => { if (e && e.type === "seeked" && v.seeking) return; clearTimeout(k); v.removeEventListener("seeked", end); v.removeEventListener("error", end); done(!!e && e.type === "seeked" && v.readyState > 1); }, k = setTimeout(end, ms); v.addEventListener("seeked", end); v.addEventListener("error", end); v.currentTime = t; });
      if (!ok || !able) return ok; const n = S.count, t0 = performance.now(); while (!right() && performance.now() - t0 < (S.count > n ? 90 : 700)) await new Promise((r) => setTimeout(r, 4));
      if (S.count === n && (S.quiet = (S.quiet || 0) + 1) > 4) S.shy = true; else if (S.count > n) S.quiet = 0; return true; // 有的瀏覽器暫停時不會回報，就不再等
    },
    /** 倒回這一段的開頭；先只跑時間，數出總共幾格。c：{r（哪一回合）, from、to（只要中間一段）, hold（一定要定格的那一拍）, name, value, unit（定格時的大字）, tail（結束後再留幾秒）} */
    begin(c, dt, how, log) {
      const r = c.r, list = H[r.i], at = c.from ?? r.start_t; cut = c; for (const h of list.filter((q) => q.made)) list.splice(list.indexOf(h), 1);
      const s = how === "ar" && !S.stop ? null : c.hold, x = s && c.name === "過網最驚險" ? R.crossing(s) : null, main = s && { t: x ? x.t : s.t, s, x, kind: x ? "cross" : "hit", name: c.name, value: c.value, unit: c.unit, at: toScene(x ? x.pos : s.contact, new V3()), pre: x ? 0.3 : 0.42, dur: 3.2, r: x ? 2.5 : undefined, made: true }; if (main) list.push(main), list.sort((a, b) => a.t - b.t);
      const reset = () => { S.play = S.video = false; S.ar = S.intro = dir.eye = S.now = null; dir.set("auto"); go(at, true); for (const h of list) { h.az0 = h.stamp = null; if (main && h !== main && Math.abs(h.t - main.t) < 1.6) S.done.add(h); } S.r = null; S.over = undefined; dir.outro = null; sound.log = []; frame(0); S.play = true; if (how) S.video = true, dir.set("origin"); if (how === "intro") S.intro = 0, wipeTo(0.98); if (how === "ar") S.ar = { scan: 0, hole: 0, at: [0.5, 0.5], k: 1, vt: null, open: null }; if (how) frame(0); }; let n = 0; reset();
      for (; !ended() && n < 36000; n++) app.skip(dt); reset(); sound.log = log; return n;
    },
    holds: (r) => (S.stop ? H[r.i].length : 0), best: () => montage(R),
    skip(dt) { advance(dt); const f = dir.flight; if (f && (f.u += dt / f.dur) >= 1) dir.flight = null; unveil(dt); },
    tick(dt, t) { clock = () => t; sound.at = t; frame(dt); return ended(); },
    /** 疊圖：先把時間推進，等影片跳到那一格，再畫 */
    move(dt, t) { clock = () => t; sound.at = t; if (lit()) S.now = dir.eye = null; advance(dt); return ended(); },
    /** 原影片的這一格：畫在哪個元素上、畫好了沒 */
    get pic() { return lit() ? ui.pic : ui.vid; }, get seen() { return lit() ? proj.on : ui.vid.readyState > 1; },
    draw(dt) { frame(dt, true); },
    rect: zoomed, steady, /** 這一格該配錄音的第幾秒：聽得出擊球聲就用它對時（轉播裡每台攝影機的畫面會晚一點，聲音不會），不然就跟著畫面 */
    time: () => (src.lag != null ? S.t + src.start + src.lag : videoTime()) + S.wait, hits: (r) => (src.lag != null ? r.shots.filter((s) => s.sound_ms != null).map((s) => s.t + src.start + src.lag + s.sound_ms / 1000) : []), source: (r) => S.file || films.file(r),
    leave() { const k = S.film; if (!k) return; for (const l of H) for (const h of l.filter((q) => q.made)) l.splice(l.indexOf(h), 1); sound.log = null; clock = wall; S.play = false; S.intro = null; uncompare(); ui.vid.hidden = true; S.film = S.crop = null; stage.camera.clearViewOffset(); stage.level = k.level; S.paths = k.paths; S.rate = k.rate; S.deep = k.deep; S.stop = k.stop; dir.flight = null; dir.outro = null; act.camera("auto"); go(k.t); S.r = null; S.over = undefined; layout(); if (k.home === "ar" && films.can(R.rallyAt(S.t))) act.camera("ar"); S.view = k.view; frame(0); },
  }, studio = new Studio(app, ui, opts);

  let last = performance.now(), idle = 0;
  function loop(n) {
    requestAnimationFrame(loop); const dt = Math.min(0.1, (n - last) / 1000); last = n;
    if (document.hidden || S.film) return; idle = S.play || pts.size || ui.scrub || fresh ? 0 : idle + 1; fresh = false;
    if (idle > 90 && idle % 3) return; // 暫停時不必全速重畫
    if (S.play) stage.adapt(dt); frame(dt);
  }
  ui.camera("auto"); ui.flips(S); ui.playing(false); setTimeout(() => { if (dir.mode === "auto" && !dir.free) ui.tag.style.opacity = 0; }, 2600); frame(0); ui.boot.style.opacity = 0; setTimeout(() => ui.boot.remove(), 500);
  if (opts.embed) { // 嵌在別的網頁裡（瀏覽器版）：hero = 只留 3D 畫面，bare = 連下方的數字卡也不要
    const hero = (on) => { S.hero = on; document.body.classList.toggle("hero", on); layout(); };
    addEventListener("message", ({ data: d }) => { if (!d) return; if (d.hero != null) hero(d.hero); if (d.grown != null) ui.match?.grown(d.grown); if (d.play != null) d.play ? play() : pause(); if (d.rally != null) act.rally(d.rally); if (d.list != null) ui.list(d.list); if (d.spot) spot(...d.spot); if (d.intro && !S.ar) intro(); if (d.film) pause(), studio.open(true, d.film === "best"); if (d.saved) ui.match?.book.busy ? ui.match.book.filed(d.saved) : studio.saved(d.saved); /* 誰要存的就告訴誰 */ if (d.file && d.clip == null) S.file = d.file, S.given?.(), S.r && feed(S.r); if (d.clip != null) given(d.clip, d.file); });
    if (opts.hero) hero(true); if (opts.bare) document.body.classList.add("bare"); if (!real()) requestAnimationFrame(ready);
  }
  const at = opts.at ?? +(location.hash.match(/^#t=([\d.]+)$/)?.[1] ?? NaN); // 換成新的一份之後，接著看剛才那一刻
  if (Number.isFinite(at)) go(at, true), opts.embed || history.replaceState(null, "", location.pathname + location.search);
  if (real()) intro(); else if (!Number.isFinite(at) && opts.auto !== false) play(); // 有原影片就從實際影片看起
  if (opts.more && ui.match) { // 整場還在分析：每隔一會兒問一次有沒有新的
    const look = async () => { let on = true; try { const j = await (await fetch(opts.more.url)).json(); ui.match.grown(Math.max(0, j.parts.filter((p) => p.state === "done" && p.rallies).length - opts.more.have)); on = j.whole || j.parts.some((p) => ["queued", "running"].includes(p.state)); } catch { /* 分析程式關掉了 */ } if (on) setTimeout(look, 10000); };
    look();
  }
  requestAnimationFrame(loop);
  return { S, R, act, ui, stage, dir, fx, players, proj, frame, go, play, pause, spot, H, layout, app, studio, Painter };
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
  } else if (d && r.reason === "net" && r.nets.length) { const n = r.nets[r.nets.length - 1]; for (const h of list.filter((q) => q.s === d && n.t - q.t < 1.4)) list.splice(list.indexOf(h), 1); list.push({ t: n.t, s: d, n, why: "net", kind: "net", at: toScene(n.pos, new V3()), pre: 0.3, dur: 2.6, r: 2.7 }); }
  return list.sort((a, b_) => a.t - b_.t).filter((h, i, a) => !i || h.t - a[i - 1].t > 0.3);
}

/** 落點離最近（或出去最多）的線：[呎，負的是界外；哪一條；線上最近的點] */
function lines([x, y]) {
  const near = y > 22, d = [[x, "邊線", [0, y]], [20 - x, "邊線", [20, y]], [near ? 44 - y : y, "底線", [x, near ? 44 : 0]]].sort((a, b) => Math.abs(a[0]) - Math.abs(b[0])); return d.find((q) => q[0] < 0) || d[0];
}

/** 定格時最想讓人記住的一個數字（輸出影片用） */
function headline(R, m) {
  const s = m.s, V = ([v, u]) => ({ value: Number.isFinite(+v) ? +v : null, digits: (v.split(".")[1] || "").length, unit: u }), what = `${TYPE[s.type] || ""} ${speed(s.speed_mph).join(" ")}`;
  if (m.name) return { label: m.name, ...V([String(m.value), m.unit]), sub: `${m.unit === speed(1)[1] ? TYPE[s.type] || "" : what}${s.player ? `，球員 ${s.player}` : ""}` };
  if (m.kind === "land") { const [d, name] = lines(m.b.pos); return { label: d >= 0 ? "界內" : "出界", ...V(dist(Math.abs(d))), sub: `${d >= 0 ? "離" : "超出"}${name}` }; }
  if (m.kind === "cross") return { label: s.net_cord ? "擦網而過" : WHY.tight, ...V(small(s.net_clearance_in)), sub: what };
  if (m.kind === "net") return tape(m) ? { label: "掛網", value: null, sub: "打在網子上緣的白帶" } : { label: "掛網", ...V(dist(netHeight(m.n.pos[0]) - m.n.pos[2])), sub: "低於網頂" };
  if (m.why === "hands") return { label: WHY.hands, value: s.reaction_s, digits: 2, unit: "秒", sub: what };
  return { label: m.why === "third" ? `第三拍${THIRD[third(s)]}` : WHY[m.why] || REASON[m.why] || TYPE[s.type], ...V(speed(s.speed_mph)), pm: s.speed_sd_mph > 0 ? `±${Math.max(1, s.speed_sd_mph * (unit.metric ? 1.609 : 1)).toFixed(0)}` : "", sub: `${TYPE[s.type] || ""}${s.player ? `，球員 ${s.player}` : ""}` };
}

/** 掛網的球是不是打在白帶上（網子最上面 2 吋） */
const tape = (m) => netHeight(m.n.pos[0]) - m.n.pos[2] < 0.17;

const SAID = ["broke", "third"]; // 畫面上的戰術字幕已經寫了，標籤就不用再寫一次
/** 一個瞬間可以量的東西 → 標籤與量測線 */
function measures(R, m, film) {
  const s = m.s, out = [], c = s.contact ? toScene(s.contact, new V3()) : null;
  if (m.kind === "land") {
    const [x, y] = m.b.pos, bad = lines(m.b.pos), ok = bad[0] >= 0;
    out.push({ a: toScene([x, y, 0.05], new V3()), b: toScene([...bad[2], 0.05], new V3()), at: toScene([(x + bad[2][0]) / 2, (y + bad[2][1]) / 2, 0.05], new V3()), dy: -46, html: `${ok ? "界內" : "出界"} · ${ok ? "離" : "超出"}${bad[1]} ${num(dist(Math.abs(bad[0])))}${pmDist(m.b.sd_ft)}` });
    const v = s.speed_mph != null ? num(speed(s.speed_mph)) : ""; if (v) out.push({ same: true, at: toScene([x, y, 0.2], new V3()), dy: 34, html: `${TYPE[s.type] || ""} ${v}` });
    return out;
  }
  if (m.kind === "cross") {
    const p = toScene(m.x.pos, new V3()), top = new V3(p.x, netHeight(m.x.pos[0]) * FT, 0); out.push({ a: top, b: new V3(p.x, Math.max(p.y, top.y + 0.012), 0), at: top.clone().lerp(p, 0.5), dy: -44, html: s.net_cord ? "擦網而過" : `過網 ${num(small(s.net_clearance_in))}${pmSmall(s.net_clearance_sd_in)}${film ? "" : `<br>${WHY.tight}`}` });
    out.push({ same: true, at: p, dy: 40, html: `${TYPE[s.type] || ""} ${num(speed(s.speed_mph))}` }); return out;
  }
  if (m.kind === "net") { const p = toScene(m.n.pos, new V3()), top = p.clone(); top.y = netHeight(m.n.pos[0]) * FT; out.push({ a: p, b: top, at: p.clone().lerp(top, 0.5), html: tape(m) ? "打在白帶上" : `低於網頂 ${num(dist(netHeight(m.n.pos[0]) - m.n.pos[2]))}` }); return out; }
  if (s.speed_mph != null) out.push({ at: c, big: true, dy: -40, html: `${num(speed(s.speed_mph))}${unit.metric ? pm((s.speed_sd_mph || 0) * 1.609, 0) : pm(s.speed_sd_mph, 1)}${m.why && WHY[m.why] && (film || !SAID.includes(m.why)) ? `<br>${WHY[m.why]}` : ""}` });
  if (c) out.push({ a: new V3(c.x, 0.01, c.z), b: c, at: new V3(c.x, c.y * 0.45, c.z), html: `擊球高 ${num(dist(s.contact[2]))}` });
  if (s.net_clearance_in != null && s.net_clearance_in > -1 && s.net_clearance_in < 26 && s.net_x != null) { const top = netHeight(s.net_x) * FT, X = (s.net_x - 10) * FT; out.push({ a: new V3(X, top, 0), b: new V3(X, top + Math.max(0.02, s.net_clearance_in * 0.0254), 0), at: new V3(X, top + s.net_clearance_in * 0.0127, 0), html: s.net_cord ? "擦網而過" : `過網 ${num(small(s.net_clearance_in))}${pmSmall(s.net_clearance_sd_in)}` }); }
  if (s.off_kitchen_ft != null && s.off_kitchen_ft < 5 && s.foot) { const sg = s.side === "near" ? 1 : -1, z0 = sg * 7 * FT, z1 = sg * (7 + s.off_kitchen_ft) * FT, X = (s.foot[0] - 10) * FT; out.push({ a: new V3(X, 0.02, z0), b: new V3(X, 0.02, z1), at: new V3(X, 0.02, (z0 + z1) / 2), dy: 26, html: `${s.off_kitchen_ft >= 0 ? "離廚房線" : "踩進廚房區"} ${num(dist(Math.abs(s.off_kitchen_ft)))}${pmDist(s.foot_sd_ft)}` }); }
  return out;
}
