// 一組 worker：一個跑分析（engine.js：Python），幾個跑神經網路（net.js）。
const here = (f) => new URL(f, import.meta.url);

export class Crew {
  /** nets：神經網路 worker 的數量；越多越快，也越吃記憶體 */
  constructor(nets) {
    const cores = navigator.hardwareConcurrency || 4, ports = [], code = {}; this.all = []; this.hear = () => {}; this.ready = false; this.broken = null;
    const bad = (e) => this.say({ kind: "failed", stage: "boot", why: `分析程式載入失敗。請確認網路連線，再試一次。${e.message ? `（${e.message}）` : ""}` });
    this.eng = new Worker(here("engine.js"), { type: "module" }); this.eng.onmessage = ({ data }) => this.say(data); this.all.push(this.eng);
    for (let i = nets ?? (cores >= 8 ? 3 : cores >= 4 ? 2 : 1); i > 0; i--) {
      const w = new Worker(here("net.js")), ch = new MessageChannel(); ports.push(ch.port2); this.all.push(w);
      // 執行核心只編譯一次，大家共用：省時間也省記憶體
      w.onmessage = async ({ data: { need } }) => { const module = await (code[need] ??= WebAssembly.compileStreaming(fetch(here(need))).catch(() => null)); w.postMessage({ need, module }); };
      w.postMessage({ port: ch.port1 }, [ch.port1]);
    }
    for (const w of this.all) w.onerror = bad;
    this.eng.postMessage({ ports }, ports);
  }

  say(d) { if (d.kind === "decode") return void this.decode(d.mp4); if (d.kind === "merged") return void this.joined?.(d); if (d.kind === "ready") this.ready = true; if (d.kind === "failed" && d.stage === "boot") this.broken = d, this.joined?.(d); this.hear(d); }
  /** 分析程式沒辦法自己解碼聲音的時候，在這裡解（16 kHz、單聲道） */
  async decode(mp4) {
    try {
      const b = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(mp4), n = Math.min(2, b.numberOfChannels), x = new Float32Array(b.length);
      for (let c = 0; c < n; c++) { const y = b.getChannelData(c); for (let i = 0; i < x.length; i++) x[i] += y[i] / n; }
      this.eng.postMessage({ decoded: { rate: b.sampleRate, x } }, [x.buffer]);
    } catch (e) { this.eng.postMessage({ decoded: { error: String(e?.message || e) } }); }
  }
  /** 打開影片，之後會回報 opened */
  open(file) { this.eng.postMessage({ open: file }); }
  /** 選範圍時：要幾張小圖 */
  peek(ask) { this.eng.postMessage({ peek: ask }); }
  /** 長影片：聽擊球聲找回合，邊找邊回報 rallies 事件 */
  scout(file) { this.eng.postMessage({ scout: file }); }
  /** 開始分析；之後的事件都交給 hear */
  run(file, options, hear) { this.hear = hear; if (this.broken) return hear(this.broken); if (this.ready) hear({ kind: "ready" }); this.eng.postMessage({ file, options }); }
  /** 把每個回合的結果（JSON 文字）合併成一場 → JSON 文字 */
  merge(texts, options) { return new Promise((ok, no) => { this.joined = (d) => { this.joined = null; d.text ? ok(d.text) : no(new Error(d.why)); }; if (this.broken) this.joined(this.broken); else this.eng.postMessage({ merge: { texts, options } }); }); }
  drawn() { this.eng.postMessage({ drawn: 1 }); }
  /** 回答分析程式的問題（球場的四個角） */
  reply(answer) { this.eng.postMessage({ reply: answer }); }
  stop() { this.hear = () => {}; this.all.forEach((w) => w.terminate()); }
}
