// 用 WebAudio 合成：擊球「啵」、落地「叩」、觀眾歡呼、慢動作的低鳴。播放時預設關閉；輸出影片時整段算成一條音軌。
// 擊球聲照真實比賽錄音的平均頻譜調：主體在 500–1000 Hz，加一點 4–8 kHz 的脆響，8 毫秒內就掉到一成。
const LOW = 0.0008;
const noise = (c, sec, shape = () => 1, ch = 1) => { const n = Math.round(c.sampleRate * sec), b = c.createBuffer(ch, n, c.sampleRate); for (let k = 0; k < ch; k++) { const d = b.getChannelData(k); for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * shape(i / c.sampleRate); } return b; };

/** 在 c 的時間 t 發出一個聲音，接到 out；room：場館的殘響 */
class Voice {
  constructor(c, out) { this.c = c; this.out = out; this.noise = noise(c, 2); const v = c.createConvolver(), g = c.createGain(), dry = (this.dry = c.createGain()); v.normalize = false; v.buffer = noise(c, 0.9, (t) => (t < 0.024 ? 0 : 0.024 * Math.exp(-t / 0.15)), 2); g.gain.value = 0.9; dry.connect(out); dry.connect(v).connect(g).connect(out); }
  tone(t, f, dur, g, type = "sine", bend = 0.6, to = this.out) { const c = this.c, o = c.createOscillator(), a = c.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f * bend, t + dur); a.gain.setValueAtTime(g, t); a.gain.exponentialRampToValueAtTime(LOW, t + dur); o.connect(a).connect(to); o.start(t); o.stop(t + dur + 0.02); }
  hiss(t, f, q, dur, g, attack = 0.001, end = f, to = this.out) { const c = this.c, s = c.createBufferSource(), b = c.createBiquadFilter(), a = c.createGain(); s.buffer = this.noise; s.loop = true; b.type = "bandpass"; b.frequency.setValueAtTime(f, t); if (end !== f) b.frequency.exponentialRampToValueAtTime(end, t + Math.max(attack, attack + dur * 0.7)); b.Q.value = q; a.gain.setValueAtTime(LOW, t); a.gain.exponentialRampToValueAtTime(g, t + attack); a.gain.exponentialRampToValueAtTime(LOW, t + attack + dur); s.connect(b).connect(a).connect(to); s.start(t, Math.random()); s.stop(t + attack + dur + 0.05); }
  hit(t, mph) { const k = Math.min(1, 0.55 + mph / 90), d = this.dry, f = 640 + 2.5 * mph; this.tone(t, f, 0.045, 0.95 * k, "triangle", 0.82, d); this.tone(t, f * 1.52, 0.032, 0.6 * k, "sine", 0.88, d); this.tone(t, 300, 0.05, 0.35 * k, "sine", 0.7, d); this.hiss(t, 5600, 0.7, 0.014, 1.1 * k, 0.0006, 5600, d); }
  bounce(t) { const d = this.dry; this.tone(t, 430, 0.04, 0.42, "triangle", 0.75, d); this.tone(t, 860, 0.022, 0.16, "sine", 0.85, d); this.hiss(t, 1900, 0.8, 0.014, 0.3, 0.0008, 1900, d); }
  cheer(t) { this.hiss(t, 950, 0.5, 2.6, 0.5, 0.35); this.hiss(t, 2100, 0.7, 2.1, 0.24, 0.25); this.hiss(t, 480, 0.6, 2.4, 0.3, 0.4); }
  /** 倒帶：越捲越快，尾巴收乾淨 */
  rewind(t, dur) { this.hiss(t, 420, 1.4, 0.12, 0.34, dur - 0.12, 3400); for (let i = 0, d = 0; d < dur - 0.1; i++) this.tone(t + d, 520 + 90 * i, 0.03, 0.16, "triangle", 1.5), (d += Math.max(0.045, 0.13 - 0.012 * i)); }
  /** 進入定格：由高往低掃過去，下面墊一聲低音（手機喇叭放不出 100 Hz 以下，所以再疊高八度） */
  slow(t) { this.hiss(t, 2600, 0.8, 0.75, 0.3, 0.05, 240); this.tone(t, 96, 1.1, 0.4, "sine", 0.5); this.tone(t, 192, 0.8, 0.2, "triangle", 0.5); }
}

export class Sound {
  constructor() { this.on = false; this.ctx = null; this.log = null; }
  toggle() { this.on = !this.on; this.wake(); return this.on; }
  wake() {
    if (!this.on) return; const A = window.AudioContext || window.webkitAudioContext; if (!A) return;
    if (!this.ctx) { this.ctx = new A(); const out = this.ctx.createGain(); out.gain.value = 0.7; out.connect(this.ctx.destination); this.voice = new Voice(this.ctx, out); }
    if (this.ctx.state === "suspended") this.ctx.resume();
  }
  /** name：hit、bounce、cheer、slow、rewind。輸出影片時只記下時間 */
  play(name, x) { if (this.log) return void this.log.push([this.at, name, x]); if (this.on && this.ctx && !["slow", "rewind"].includes(name)) this.voice[name](this.ctx.currentTime, x); }
}

/** 影片原本的聲音，照畫面的快慢播。map[i]：第 i 格配的是錄音的第幾秒；慢動作時聲音跟著變慢變低，進定格時讓那一聲「啪」正常響完，再只留餘音。
 *  hits：錄音裡每一聲擊球在第幾秒（會稍微提亮）。start：這一段從成品的第幾秒開始。shift：整段提早多少 */
function original(c, out, { buffer, t0, map, dt, hits = [], start = 0 }, late) {
  const shift = late - start;
  const N = map.length, rate = (i) => (i + 1 < N ? (map[i + 1] - map[i]) / dt : i ? (map[i] - map[i - 1]) / dt : 1), run = (i) => rate(i) > 0.05 && rate(i) < 2.2, at = (i) => Math.max(0, i * dt - shift);
  const low = c.createBiquadFilter(), room = c.createConvolver(), send = c.createGain(), vol = c.createGain(), lift = c.createGain(), tail = c.createGain(), d = buffer.getChannelData(0), sr = buffer.sampleRate;
  // 音量：安靜的來回和分出勝負後的歡呼可以差十倍，用每一段自己的大小聲來調，擊球聲才聽得清楚
  const loud = (a, b, p) => { const q = []; for (let i = Math.max(0, a); i < Math.min(d.length, b); i += 5) q.push(Math.abs(d[i])); q.sort((x, y) => x - y); return q[Math.floor(q.length * p)] || 0; }, base = 0.4 / Math.max(0.02, loud(0, d.length, 0.997)), STEP = 0.25, gains = []; for (let v = 0; v < buffer.duration + STEP; v += STEP) gains.push(Math.min(base * 6, Math.max(base, 0.34 / Math.max(0.004, loud(Math.round((v - 1.1) * sr), Math.round((v + 1.1) * sr), 0.99)))));
  const gain = (t) => { const x = Math.min(gains.length - 1.001, Math.max(0, (t - t0) / STEP)), k = Math.floor(x); return gains[k] + (gains[k + 1] - gains[k]) * (x - k); };
  low.type = "lowpass"; low.Q.value = 0.4; room.normalize = false; room.buffer = noise(c, 2.2, (t) => (t < 0.03 ? 0 : 0.02 * Math.exp(-t / 0.55)), 2); send.gain.value = 0; low.connect(lift).connect(vol).connect(out); tail.connect(vol); vol.connect(send).connect(room).connect(out);
  for (let i = 0; i < N; i++) { vol.gain[i ? "linearRampToValueAtTime" : "setValueAtTime"](gain(map[i]), at(i)); if (run(i)) low.frequency.setValueAtTime(900 * (20000 / 900) ** Math.min(1, rate(i)), at(i)), send.gain.setValueAtTime(rate(i) < 0.9 ? 0.5 * (1 - rate(i)) : 0, at(i)); }
  const film = (h) => { for (let i = 0; i < N - 1; i++) if (run(i) && map[i] <= h && h < map[i + 1]) return Math.max(0, i * dt + (h - map[i]) / rate(i) - shift); return null; };
  for (const h of hits) { const t = film(h); if (t == null) continue; lift.gain.setValueAtTime(1, Math.max(0, t - 0.02)); lift.gain.linearRampToValueAtTime(1.7, Math.max(0.001, t - 0.008)); lift.gain.setTargetAtTime(1, t + 0.04, 0.03); }
  for (let i = 0; i < N;) {
    if (!run(i)) { i++; continue; } let j = i + 1; while (j < N && run(j)) j++; const s = c.createBufferSource(), g = c.createGain(), a = at(i), b = Math.max(a + 0.01, at(j)), held = i > 0 && Math.abs(rate(i - 1)) <= 0.05, from = map[i] - t0 + (a - i * dt + shift) * rate(i); s.buffer = buffer;
    for (let k = i; k < j; k++) s.playbackRate.setValueAtTime(rate(k), at(k)); g.gain.setValueAtTime(0, a); g.gain.linearRampToValueAtTime(1, a + Math.min(held ? 0.3 : 0.012, (b - a) / 3)); g.gain.setValueAtTime(1, Math.max(a + (b - a) / 3, b - 0.025)); g.gain.linearRampToValueAtTime(0, b); s.connect(g).connect(low); if (from >= 0 && from < buffer.duration) s.start(a, from), s.stop(b);
    if (j < N - 2 && Math.abs(rate(j)) <= 0.05 && map[j] - t0 > 0.02 && map[j] - t0 < buffer.duration) { const q = c.createBufferSource(), e = c.createGain(); q.buffer = buffer; e.gain.setValueAtTime(0, Math.max(0, b - 0.012)); e.gain.linearRampToValueAtTime(1.5, b); e.gain.setValueAtTime(1.5, b + 0.07); e.gain.setTargetAtTime(0, b + 0.07, 0.07); q.connect(e).connect(tail); q.start(Math.max(0, b - 0.012), map[j] - t0 - 0.012); q.stop(b + 0.5); }
    i = j;
  }
  /** 這個聲音要不要再疊上合成的：慢動作裡的落地、錄音裡聽不到的那一拍才要 */
  return ([t, name]) => { const i = Math.min(N - 1, Math.max(0, Math.round((t - start) / dt))), slow = !run(i) || rate(i) < 0.6 || (i > 0 && rate(i - 1) < 0.6); if (name === "slow" || name === "rewind") return true; if (name === "cheer") return map[N - 1] > t0 + buffer.duration + 1.5; return slow && !(name === "hit" && hits.some((h) => Math.abs(h - map[i]) < 0.09)); };
}

/** [[秒, 名稱, 參數]…] → 混好的 AudioBuffer（雙聲道 48 kHz）。own：影片原本的聲音 [{buffer, t0, map, dt, hits, start}…]，一段一個；沒有就 null */
export async function mix(events, seconds, own, shift = 0) {
  const rate = 48000, c = new OfflineAudioContext(2, Math.ceil(seconds * rate), rate), out = c.createGain(), v = new Voice(c, out); out.connect(c.destination);
  const hum = c.createBufferSource(), low = c.createBiquadFilter(), vol = c.createGain(), fade = Math.max(0.6, seconds - 0.5); hum.buffer = v.noise; hum.loop = true; low.type = "lowpass"; low.frequency.value = 420; // 場館的底噪
  const base = own ? 0.006 : 0.03; vol.gain.setValueAtTime(LOW, 0); vol.gain.linearRampToValueAtTime(base, 0.6); vol.gain.setValueAtTime(base, fade); vol.gain.linearRampToValueAtTime(LOW, seconds); hum.connect(low).connect(vol).connect(out); hum.start(0);
  const list = own || [], each = list.map((o) => original(c, out, o, shift)), need = (e) => { const k = list.findIndex((o) => e[0] >= o.start - 1e-6 && e[0] < o.start + o.map.length * o.dt - 1e-6); return k < 0 || each[k](e); }; for (const e of events) if (need(e) && e[0] - shift < seconds - 0.05) v[e[1]](Math.max(0, e[0] - shift), e[2]);
  const pcm = await c.startRendering(); for (let k = 0; k < 2; k++) { const d = pcm.getChannelData(k); for (let i = 0; i < d.length; i++) d[i] = 0.86 * Math.tanh(1.9 * d[i]); } // 推到社群影片常見的響度，尖峰用軟限幅收住
  return pcm;
}

/** 混音並編碼（own：見 mix）→ {codec, rate, channels, bitrate, config, samples}；這個瀏覽器不能編音訊就是 null */
export async function render(events, seconds, own) {
  const rate = 48000, channels = 2, bitrate = 128000, samples = []; if (!window.AudioEncoder || !window.OfflineAudioContext) return null;
  let kind = null, config = null, broken = null; for (const [codec, name] of [["mp4a.40.2", "aac"], ["opus", "opus"]]) if (!kind && (await AudioEncoder.isConfigSupported({ codec, sampleRate: rate, numberOfChannels: channels, bitrate })).supported) kind = [codec, name];
  if (!kind) return null; const pcm = await mix(events, seconds, own, kind[1] === "aac" ? 0.03 : 0); // AAC 開頭會多出一小段空白，先把聲音提早
  const size = kind[1] === "aac" ? 1024 : 960; // 這兩種編碼每一包的取樣數是固定的
  const enc = new AudioEncoder({ error: (e) => { broken = e; }, output: (q, m) => {
    const d = new Uint8Array(q.byteLength), s = m?.decoderConfig?.description; q.copyTo(d); samples.push({ data: d, size }); // WebKit 回報的長度是整塊輸入的長度，不能用
    if (s) config = s instanceof ArrayBuffer ? new Uint8Array(s.slice(0)) : new Uint8Array(s.buffer.slice(s.byteOffset, s.byteOffset + s.byteLength));
  } });
  enc.configure({ codec: kind[0], sampleRate: rate, numberOfChannels: channels, bitrate });
  for (let i = 0; i < pcm.length; i += 9600) {
    const n = Math.min(9600, pcm.length - i), data = new Float32Array(n * channels); for (let k = 0; k < channels; k++) data.set(pcm.getChannelData(k).subarray(i, i + n), k * n);
    const a = new AudioData({ format: "f32-planar", sampleRate: rate, numberOfFrames: n, numberOfChannels: channels, timestamp: Math.round((i * 1e6) / rate), data }); enc.encode(a); a.close();
  }
  await enc.flush(); enc.close(); return broken || (kind[1] === "aac" && !config) ? null : { codec: kind[1], rate, channels, bitrate, config, samples };
}
