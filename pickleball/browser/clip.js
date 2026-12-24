// 把一個回合的實際影片剪下來，留在這台裝置裡：之後從分析紀錄打開，看到的也是實際影片。
// 1080p 以內、流量不大的，原封不動剪下來（畫質不變，也幾乎不用等）；更大的檔案重新壓成 720p，只留有在分析的那一塊畫面。
import { ALL_FORMATS, BlobSource, BufferTarget, CanvasSource, EncodedAudioPacketSource, EncodedPacketSink, EncodedVideoPacketSource, Input, Mp4OutputFormat, Output, VideoSampleSink, canEncodeVideo } from "./mediabunny.mjs";

const SIDE = 720, RATE = 4e6, KEEP = 10e6, BACK = 6; // 重新壓縮時：短邊最多幾點、每秒幾位元。原封不動：每秒最多幾位元、最多從前面幾秒的關鍵幀開始

/** 第 a 到 b 秒 → { buf, at：這段從原影片的第幾秒開始, crop：只留了哪一塊（原影片的像素；null = 整個畫面） }。crop：分析用的那一塊 */
async function cut(file, a, b, crop) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS }), track = await input.getPrimaryVideoTrack(), voice = await input.getPrimaryAudioTrack();
  const [W, H, rate, first, codec, config] = await Promise.all([track.getDisplayWidth(), track.getDisplayHeight(), track.computePacketStats(300).then((s) => s.averageBitrate), track.getFirstTimestamp(), track.getCodec(), track.getDecoderConfig()]);
  const [x0, y0, x1, y1] = crop ?? [0, 0, W, H], cw = x1 - x0, ch = y1 - y0, k = Math.min(1, SIDE / Math.min(cw, ch)), w = 2 * Math.round((cw * k) / 2), h = 2 * Math.round((ch * k) / 2);
  const small = Math.min(W, H) <= 1080 && rate < KEEP && ["avc", "hevc"].includes(codec) && a - ((await new EncodedPacketSink(track).getKeyPacket(Math.max(a, first)))?.timestamp ?? first) < BACK, make = !small && (await canEncodeVideo("avc", { width: w, height: h, bitrate: RATE }).catch(() => false));
  const out = new Output({ format: new Mp4OutputFormat({ fastStart: "in-memory" }), target: new BufferTarget() }), sink = new EncodedPacketSink(track), jobs = []; let at = Math.max(a, first);
  if (make) {
    const c = new OffscreenCanvas(w, h), pen = c.getContext("2d", { alpha: false }), src = new CanvasSource(c, { codec: "avc", bitrate: RATE, keyFrameInterval: 1 }), sx = w / cw, sy = h / ch; pen.imageSmoothingQuality = "high"; out.addVideoTrack(src);
    jobs.push(async () => { for await (const s of new VideoSampleSink(track).samples(at, b)) { const t = s.timestamp - at, d = s.duration; if (t < 0) { s.close(); continue; } s.draw(pen, -x0 * sx, -y0 * sy, W * sx, H * sy); s.close(); await src.add(t, d); } src.close(); });
  } else { // 從前面最近的關鍵幀開始，整包搬過去
    const src = new EncodedVideoPacketSource(codec), head = (await sink.getKeyPacket(at)) ?? (await sink.getFirstPacket()); at = head.timestamp; out.addVideoTrack(src, { rotation: await track.getRotation() });
    jobs.push(async () => { for (let p = head, over = 0; p && over < 12; p = await sink.getNextPacket(p)) { if (p.timestamp >= b) { over++; if (p.type === "key") break; } if (p.timestamp >= at) await src.add(p.clone({ timestamp: p.timestamp - at }), { decoderConfig: config }); } src.close(); });
  }
  const kind = voice && (await voice.getCodec()); if (kind && ["aac", "mp3", "opus"].includes(kind)) { // 聲音不用重壓
    const src = new EncodedAudioPacketSource(kind), ears = new EncodedPacketSink(voice), decoderConfig = await voice.getDecoderConfig(); out.addAudioTrack(src);
    jobs.push(async () => { for (let p = (await ears.getPacket(at)) ?? (await ears.getFirstPacket()); p && p.timestamp < b; p = await ears.getNextPacket(p)) if (p.timestamp >= at) await src.add(p.clone({ timestamp: p.timestamp - at }), { decoderConfig }); src.close(); });
  }
  await out.start(); await Promise.all(jobs.map((f) => f())); await out.finalize();
  return { buf: out.target.buffer, at, crop: make && crop ? [x0, y0, x1, y1] : null };
}

let line = Promise.resolve(); // 一次剪一段
self.onmessage = ({ data: { id, file, a, b, crop } }) => { line = line.then(() => cut(file, a, b, crop)).then((d) => postMessage({ id, ...d }, [d.buf]), (e) => postMessage({ id, why: String(e?.stack || e) })); };
