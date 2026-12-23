// 在記憶體裡把一堆文字檔包成（不壓縮的）zip，給 Python 當標準函式庫讀。
const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
const crc = (b) => { let c = ~0; for (let i = 0; i < b.length; i++) c = TABLE[(c ^ b[i]) & 255] ^ (c >>> 8); return ~c >>> 0; };

export function zip(files) {
  const enc = new TextEncoder(), parts = [], index = [];
  let at = 0;
  const head = (sig, size, set) => { const d = new DataView(new ArrayBuffer(size)); d.setUint32(0, sig, true); set(d); return new Uint8Array(d.buffer); };
  for (const [path, text] of Object.entries(files)) {
    const name = enc.encode(path), data = enc.encode(text), sum = crc(data);
    const common = (d, o) => { d.setUint16(o, 20, true); d.setUint16(o + 2, 0x800, true); d.setUint32(o + 6, 0x5a210000, true); d.setUint32(o + 10, sum, true); d.setUint32(o + 14, data.length, true); d.setUint32(o + 18, data.length, true); d.setUint16(o + 22, name.length, true); };
    parts.push(head(0x04034b50, 30, (d) => common(d, 4)), name, data);
    index.push(head(0x02014b50, 46, (d) => { d.setUint16(4, 20, true); common(d, 6); d.setUint32(42, at, true); }), name);
    at += 30 + name.length + data.length;
  }
  const size = index.reduce((n, p) => n + p.length, 0), count = index.length / 2;
  const end = head(0x06054b50, 22, (d) => { d.setUint16(8, count, true); d.setUint16(10, count, true); d.setUint32(12, size, true); d.setUint32(16, at, true); });
  const out = new Uint8Array(at + size + 22);
  let o = 0;
  for (const p of [...parts, ...index, end]) out.set(p, o), (o += p.length);
  return out;
}
