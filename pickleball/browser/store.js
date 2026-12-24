// 分析紀錄：只存在這台裝置的瀏覽器裡（IndexedDB）。存不了的時候（例如無痕視窗）就先放在記憶體。
const wait = (r) => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
// 圖片轉成 ArrayBuffer 再存：Safari 的無痕視窗不能把 Blob 放進 IndexedDB。以前存的 Blob 照樣讀得到
const flat = async (q) => (q instanceof Blob ? { type: q.type, buf: await q.arrayBuffer() } : q), full = (q) => (q?.buf ? new Blob([q.buf], { type: q.type }) : q);

const MOST = 800e6; // 留下來的實際影片總共最多幾個位元組

export class Store {
  runs = new Map(); data = new Map(); db = null;

  async open() {
    try {
      const r = indexedDB.open("pickle.replay", 1);
      r.onupgradeneeded = () => { r.result.createObjectStore("runs", { keyPath: "id" }); r.result.createObjectStore("data"); r.result.createObjectStore("kv"); };
      this.db = await wait(r);
      for (const run of await wait(this.box("runs").getAll())) this.runs.set(run.id, { ...run, thumb: full(run.thumb) });
    } catch { this.db = null; }
    return this;
  }

  box(name, mode = "readonly") { return this.db.transaction(name, mode).objectStore(name); }
  list() { return [...this.runs.values()].sort((a, b) => b.made - a.made); }

  /** run：清單上要顯示的東西；text：完整結果（JSON 文字）；big：光繪照片 */
  async add(run, text, big) { this.runs.set(run.id, run); await this.save(run.id, [text, big]); await this.put(run); }

  /** 存一份大的資料。長影片的每個回合各存一份，名字是「紀錄的 id/回合的 id」 */
  async save(key, value) { this.data.set(key, value); if (this.db) try { const v = await Promise.all(value.map(flat)); if (this.data.get(key) !== value) return; await wait(this.box("data", "readwrite").put(v, key)); this.data.delete(key); } catch { /* 空間不夠：這次先留在記憶體 */ } }

  /** 只更新清單上的那一筆（例如多了教練的講評、多了一個回合） */
  async put(run) { if (!this.runs.has(run.id)) return; if (this.db && !this.data.has(run.id)) try { const thumb = await flat(run.thumb); if (this.runs.has(run.id)) await wait(this.box("runs", "readwrite").put({ ...run, thumb })); } catch { /* 下次打開就沒有這次的更新 */ } }

  async read(key) { return this.data.get(key) ?? (this.db ? await wait(this.box("data").get(key)) : null)?.map(full) ?? []; }

  async drop(...keys) { for (const key of keys) { this.data.delete(key); if (this.db) try { await wait(this.box("data", "readwrite").delete(key)); } catch { /* 刪掉整筆的時候會再清一次 */ } } }

  /** 留一段實際影片（mp4 的 ArrayBuffer），名字是「紀錄/clip」。放不下就先丟掉最舊的幾段；真的存不了就回傳 false */
  async film(key, buf) {
    if (!this.db) return false; let most = MOST; try { most = Math.min(MOST, 0.6 * (await navigator.storage.estimate()).quota || MOST); } catch { /* 問不到就用預設的 */ }
    const old = this.list().flatMap((r) => (r.parts ?? [r]).filter((p) => p.clip).map((p) => ({ r, p, key: r.parts ? `${r.id}/${p.id}` : r.id }))).sort((a, b) => a.p.made - b.p.made); let sum = old.reduce((n, q) => n + q.p.clip.size, buf.byteLength);
    const toss = async () => { const q = old.shift(); if (!q) return false; sum -= q.p.clip.size; delete q.p.clip; await this.drop(`${q.key}/clip`); await this.put(q.r); return true; };
    while (sum > most) if (!(await toss())) return false;
    for (let i = 0; i < 5; i++) try {
      await new Promise((ok, no) => { const t = this.db.transaction("data", "readwrite"); t.objectStore("data").put([{ type: "video/mp4", buf }], `${key}/clip`); t.oncomplete = ok; t.onabort = t.onerror = () => no(t.error); }); return true;
    } catch { if (!(await toss())) return false; }
    return false;
  }

  /** 連同裡面的每個回合一起刪掉 */
  async remove(id) {
    this.runs.delete(id); for (const k of [...this.data.keys()]) if (k === id || k.startsWith(`${id}/`)) this.data.delete(k);
    if (this.db) try { await wait(this.box("runs", "readwrite").delete(id)); await wait(this.box("data", "readwrite").delete(id)); await wait(this.box("data", "readwrite").delete(IDBKeyRange.bound(`${id}/`, `${id}/\uffff`))); } catch { /* 下次再清 */ }
  }

  /** 正在分析到哪裡。網頁如果中途被系統關掉，這個記號會留著，下次打開就知道 */
  mark(v) { try { v ? localStorage.setItem("pickle.busy", JSON.stringify(v)) : localStorage.removeItem("pickle.busy"); } catch { /* 這裡不能用 */ } return this.set("busy", v); }
  async marked() { try { const s = localStorage.getItem("pickle.busy"); if (s) return JSON.parse(s); } catch { /* 同上 */ } return this.get("busy", null); }

  async get(key, or) { try { return (this.db && (await wait(this.box("kv").get(key)))) ?? or; } catch { return or; } }
  async set(key, value) { try { if (this.db) await wait(this.box("kv", "readwrite").put(value, key)); } catch { /* 不重要 */ } }
}
