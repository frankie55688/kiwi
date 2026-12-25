// 逐格放映的解碼端（在 worker 裡）：把影片一格一格解出來，連同每一格自己的時間交給畫面（projector.js）。
// 用的是和分析時同一個解碼器、同一份時間，所以「畫面上是哪一格」和「數據算到哪一刻」不會是兩回事。
import { BlobSource, Input, MATROSKA, MP4, MPEG_TS, QTFF, UrlSource, VideoSampleSink, WEBM } from "mediabunny";

const HDR = ["hlg", "arib-std-b67", "pq", "smpte2084", "smpte-st-2084"];
let sink = null, run = 0, room = 0, clock = -Infinity, wake = null, line = Promise.resolve();

async function open(file, id) {
  sink = null; const track = await new Input({ source: typeof file === "string" ? new UrlSource(file) : new BlobSource(file), formats: [MP4, QTFF, MATROSKA, WEBM, MPEG_TS] }).getPrimaryVideoTrack();
  if (!track || !(await track.canDecode())) throw new Error("這支影片不能逐格解碼");
  sink = new VideoSampleSink(track); postMessage({ ready: id });
}

/** 從第 from 秒那一格開始，一格一格送出去；最多先送 room 格，用掉了再補 */
async function feed(from, id) {
  if (id !== run || !sink) return;
  for await (const s of sink.samples(from)) {
    if (id !== run) return void s.close();
    if (s.timestamp + s.duration < clock) { s.close(); continue; } // 播放器已經走過去了，就不必畫
    const f = s.toVideoFrame(), c = s.colorSpace, hdr = c?.primaries === "bt2020" && HDR.includes(c.transfer) ? c.transfer : null;
    postMessage({ run: id, t: s.timestamp, d: s.duration, turn: (s.rotation - (f.rotation ?? 0) + 360) % 360, hdr, f }, [f]); /* 有的瀏覽器畫的時候會自己轉正 */ s.close(); room--;
    while (room <= 0 && id === run) await new Promise((ok) => (wake = ok));
    if (id !== run) return;
  }
  postMessage({ run: id, end: true });
}

const bad = (e) => postMessage({ bad: String(e?.message || e) });
self.onmessage = ({ data: d }) => {
  if (d.file) run = 0, wake?.(), (line = line.then(() => open(d.file, d.id)).catch(bad));
  else if (d.from != null) (run = d.run), (room = d.room), (clock = -Infinity), wake?.(), (line = line.then(() => feed(d.from, d.run)).catch(bad));
  else if (d.more) (room += d.more), (clock = d.clock ?? clock), wake?.();
};
