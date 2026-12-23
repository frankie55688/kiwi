// 用 WebAudio 即時合成：擊球「啵」、落地「叩」、觀眾歡呼。預設關閉。
export class Sound {
  constructor() { this.on = false; this.ctx = null; }
  toggle() { this.on = !this.on; this.wake(); return this.on; }
  wake() {
    if (!this.on) return; const A = window.AudioContext || window.webkitAudioContext; if (!A) return;
    if (!this.ctx) { this.ctx = new A(); this.out = this.ctx.createGain(); this.out.gain.value = 0.7; this.out.connect(this.ctx.destination); const n = this.ctx.sampleRate * 2, b = (this.noise = this.ctx.createBuffer(1, n, this.ctx.sampleRate)), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1; }
    if (this.ctx.state === "suspended") this.ctx.resume();
  }
  tone(f, dur, g, type = "sine", bend = 0.6) { const c = this.ctx, t = c.currentTime, o = c.createOscillator(), a = c.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f * bend, t + dur); a.gain.setValueAtTime(g, t); a.gain.exponentialRampToValueAtTime(0.0008, t + dur); o.connect(a).connect(this.out); o.start(t); o.stop(t + dur + 0.02); }
  hiss(f, q, dur, g, attack = 0.001) { const c = this.ctx, t = c.currentTime, s = c.createBufferSource(), b = c.createBiquadFilter(), a = c.createGain(); s.buffer = this.noise; s.loop = true; b.type = "bandpass"; b.frequency.value = f; b.Q.value = q; a.gain.setValueAtTime(0.0008, t); a.gain.exponentialRampToValueAtTime(g, t + attack); a.gain.exponentialRampToValueAtTime(0.0008, t + attack + dur); s.connect(b).connect(a).connect(this.out); s.start(t, Math.random()); s.stop(t + attack + dur + 0.05); }
  hit(mph) { if (!this.on || !this.ctx) return; const k = Math.min(1, 0.35 + mph / 70); this.tone(1180 + 7 * mph, 0.075, 0.55 * k, "triangle", 0.72); this.tone(2350, 0.03, 0.2 * k, "sine", 0.8); this.hiss(1900, 1.1, 0.03, 0.5 * k); }
  bounce() { if (!this.on || !this.ctx) return; this.tone(620, 0.055, 0.22, "triangle", 0.6); this.hiss(900, 1.2, 0.025, 0.14); }
  cheer() { if (!this.on || !this.ctx) return; this.hiss(950, 0.5, 2.6, 0.32, 0.35); this.hiss(2100, 0.7, 2.1, 0.13, 0.25); }
}
