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

/** [[秒, 名稱, 參數]…] → 混好的 AudioBuffer（雙聲道 48 kHz） */
export async function mix(events, seconds) {
  const rate = 48000, c = new OfflineAudioContext(2, Math.ceil(seconds * rate), rate), out = c.createGain(), v = new Voice(c, out); out.connect(c.destination);
  const hum = c.createBufferSource(), low = c.createBiquadFilter(), vol = c.createGain(), fade = Math.max(0.6, seconds - 0.5); hum.buffer = v.noise; hum.loop = true; low.type = "lowpass"; low.frequency.value = 420; // 場館的底噪
  vol.gain.setValueAtTime(LOW, 0); vol.gain.linearRampToValueAtTime(0.03, 0.6); vol.gain.setValueAtTime(0.03, fade); vol.gain.linearRampToValueAtTime(LOW, seconds); hum.connect(low).connect(vol).connect(out); hum.start(0);
  for (const [t, name, x] of events) if (t < seconds - 0.05) v[name](Math.max(0, t), x);
  const pcm = await c.startRendering(); for (let k = 0; k < 2; k++) { const d = pcm.getChannelData(k); for (let i = 0; i < d.length; i++) d[i] = 0.86 * Math.tanh(1.9 * d[i]); } // 推到社群影片常見的響度，尖峰用軟限幅收住
  return pcm;
}

/** 混音並編碼 → {codec, rate, channels, bitrate, config, samples}；這個瀏覽器不能編音訊就是 null */
export async function render(events, seconds) {
  const rate = 48000, channels = 2, bitrate = 128000, samples = []; if (!window.AudioEncoder || !window.OfflineAudioContext) return null;
  let kind = null, config = null, broken = null; for (const [codec, name] of [["mp4a.40.2", "aac"], ["opus", "opus"]]) if (!kind && (await AudioEncoder.isConfigSupported({ codec, sampleRate: rate, numberOfChannels: channels, bitrate })).supported) kind = [codec, name];
  if (!kind) return null; const pcm = await mix(kind[1] === "aac" ? events.map(([t, ...x]) => [t - 0.03, ...x]) : events, seconds); // AAC 開頭會多出一小段空白，先把聲音提早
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
