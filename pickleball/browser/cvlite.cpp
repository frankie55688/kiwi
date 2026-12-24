// OpenCV 裡這個專案用到的那幾十個函式，編譯成 WebAssembly 給瀏覽器版使用。
//
// 呼叫方式：把每個輸入矩陣寫成 (位址, 列, 行, 型別) 放進 in_desc()，數值參數放進 params()，然後 call(編號, 輸入個數)。
// 回傳輸出矩陣的個數（位址等資訊在 out_desc()，數值結果在 results()）；−1 表示失敗，訊息在 error_text()。
#include <emscripten/emscripten.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>
#include <vector>

using namespace cv;

namespace {
constexpr int MAX = 8;
int32_t IN[MAX * 4], OUT[MAX * 4];
double P[32], R[32];
char ERR[512];
std::vector<Mat> outs;
std::vector<uint8_t> arena;

Mat in(int k) { return Mat(IN[4 * k + 1], IN[4 * k + 2], IN[4 * k + 3], reinterpret_cast<void*>(IN[4 * k])); }
int I(int k) { return static_cast<int>(P[k]); }
Scalar S(int k) { return Scalar(P[k], P[k + 1], P[k + 2], P[k + 3]); }
void put(const Mat& m) { outs.push_back(m.isContinuous() ? m : m.clone()); }
TermCriteria crit(int k) { return TermCriteria(I(k), I(k + 1), P[k + 2]); }

// 每個像素到最近一個代表色的距離平方（代表色：K×3 float）
void nearest(const Mat& img, const Mat& centers, Mat& out) {
  out.create(img.size(), CV_32F);
  const int K = centers.rows;
  for (int y = 0; y < img.rows; y++) {
    const uint8_t* p = img.ptr<uint8_t>(y);
    float* o = out.ptr<float>(y);
    for (int x = 0; x < img.cols; x++) o[x] = 1e12f;
    for (int k = 0; k < K; k++) {
      const float a = centers.at<float>(k, 0), b = centers.at<float>(k, 1), c = centers.at<float>(k, 2);
      for (int x = 0; x < img.cols; x++) {
        const float u = p[3 * x] - a, v = p[3 * x + 1] - b, w = p[3 * x + 2] - c, d = u * u + v * v + w * w;
        o[x] = d < o[x] ? d : o[x];
      }
    }
  }
}

// 三個通道裡最大的差異：max(|a − b|)
void differ(const Mat& a, const Mat& b, Mat& out) {
  out.create(a.size(), CV_8U);
  for (int y = 0; y < a.rows; y++) {
    const uint8_t *p = a.ptr<uint8_t>(y), *q = b.ptr<uint8_t>(y);
    uint8_t* o = out.ptr<uint8_t>(y);
    int x = 0;
    for (; x <= a.cols - 16; x += 16) {
      v_uint8x16 a0, a1, a2, b0, b1, b2;
      v_load_deinterleave(p + 3 * x, a0, a1, a2);
      v_load_deinterleave(q + 3 * x, b0, b1, b2);
      v_store(o + x, v_max(v_max(v_absdiff(a0, b0), v_absdiff(a1, b1)), v_absdiff(a2, b2)));
    }
    for (; x < a.cols; x++) {
      const int u = std::abs(p[3 * x] - q[3 * x]), v = std::abs(p[3 * x + 1] - q[3 * x + 1]), w = std::abs(p[3 * x + 2] - q[3 * x + 2]);
      o[x] = static_cast<uint8_t>(std::max(u, std::max(v, w)));
    }
  }
}

// ---------------------------------------------------------------- 找球：和 ball.py 的 BallFinder 相同的計算，整張影像只掃一次
constexpr int FEATS = 13;
template <class T> inline T& px(const Mat& m, int y, int x) { return reinterpret_cast<T*>(m.data + m.step.p[0] * y)[x]; }  // 不檢查範圍的 Mat::at
template <class T> inline T& px(const Mat& m, const Point& p) { return px<T>(m, p.y, p.x); }

struct Spot { int x, y, w, h; std::vector<uint8_t> m; };  // 外框與裡面的遮罩

// 遮罩裡 8 連通的區塊。labels 只會動到遮罩內的像素，用完會清乾淨
struct Regions {
  Mat labels;
  std::vector<Rect> box;
  std::vector<int> area;
  std::vector<Point> stack, touched;

  void find(const Mat& mask, const std::vector<Point>& seeds) {
    if (labels.size() != mask.size()) labels = Mat::zeros(mask.size(), CV_32S), touched.clear();
    for (const Point& p : touched) px<int>(labels, p) = 0;
    touched.clear(), box.clear(), area.clear();
    for (const Point& s : seeds) {
      if (px<int>(labels, s)) continue;
      const int id = static_cast<int>(box.size()) + 1;
      int x0 = s.x, x1 = s.x, y0 = s.y, y1 = s.y, n = 0;
      px<int>(labels, s) = id, stack.assign(1, s);
      while (!stack.empty()) {
        const Point p = stack.back();
        stack.pop_back(), touched.push_back(p), n++;
        x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            const Point q(p.x + dx, p.y + dy);
            if (q.x < 0 || q.y < 0 || q.x >= mask.cols || q.y >= mask.rows || !px<uint8_t>(mask, q) || px<int>(labels, q)) continue;
            px<int>(labels, q) = id, stack.push_back(q);
          }
      }
      box.emplace_back(x0, y0, x1 - x0 + 1, y1 - y0 + 1), area.push_back(n);
    }
  }
};

// mask 裡的斑點 → 特徵。weight、lab 只有遮罩內的像素有值；toward：場地色 → 球色的方向（nullptr = 不用）
void spots(const Mat& mask, const std::vector<Point>& on, const Mat& weight, const Mat& lab, const Mat& fg, int max_side, int limit, double big, const float* toward, Mat& out) {
  static Regions all, part;
  all.find(mask, on);
  const int n = static_cast<int>(all.box.size());
  std::vector<int> ok;
  for (int i = 0; i < n; i++)
    if (all.area[i] >= 2 && std::max(all.box[i].width, all.box[i].height) <= max_side) ok.push_back(i);
  auto first = [](const Regions& r, int i, int j) {  // 大的優先，一樣大就由上到下、由左到右
    const Rect &p = r.box[i], &q = r.box[j];
    return std::make_tuple(-r.area[i], p.y, p.x) < std::make_tuple(-r.area[j], q.y, q.x);
  };
  if (static_cast<int>(ok.size()) > limit) {  // 雜訊太多時只留最明顯的
    std::vector<std::pair<double, int>> peak;
    for (int i : ok) { double v; minMaxLoc(weight(all.box[i]), nullptr, &v); peak.emplace_back(v, i); }
    std::sort(peak.begin(), peak.end(), [&](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : first(all, a.second, b.second); });
    ok.clear();
    for (int k = 0; k < limit; k++) ok.push_back(peak[k].second);
  }
  std::vector<Spot> todo;
  auto take = [&](const Mat& labels, const Rect& r, int id, int dx, int dy) {
    Spot s{r.x + dx, r.y + dy, r.width, r.height, std::vector<uint8_t>(r.area())};
    for (int y = 0; y < r.height; y++)
      for (int x = 0; x < r.width; x++) s.m[y * r.width + x] = px<int>(labels, r.y + y, r.x + x) == id;
    todo.push_back(std::move(s));
  };
  for (int i : ok) take(all.labels, all.box[i], i + 1, 0, 0);
  std::vector<int> wide;  // 比球大的斑點：用更高的門檻再切開
  for (int i = 0; i < n; i++) {
    const int side = std::max(all.box[i].width, all.box[i].height), thin = std::min(all.box[i].width, all.box[i].height);
    if (((all.area[i] >= 2 && thin > big) || side > 2 * big) && side <= 5 * max_side) wide.push_back(i);
  }
  std::sort(wide.begin(), wide.end(), [&](int a, int b) { return first(all, a, b); });
  if (wide.size() > 12) wide.resize(12);
  for (int i : wide) {
    const Rect r = all.box[i];
    float top = 0;
    for (int y = r.y; y < r.br().y; y++)
      for (int x = r.x; x < r.br().x; x++)
        if (px<int>(all.labels, y, x) == i + 1) top = std::max(top, px<float>(weight, y, x));
    Mat m2 = Mat::zeros(r.size(), CV_8U);
    std::vector<Point> on2;
    for (int y = 0; y < r.height; y++)
      for (int x = 0; x < r.width; x++)
        if (px<int>(all.labels, r.y + y, r.x + x) == i + 1 && px<float>(weight, r.y + y, r.x + x) > 0.72f * top) px<uint8_t>(m2, y, x) = 1, on2.emplace_back(x, y);
    part.find(m2, on2);
    std::vector<int> order(part.box.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = static_cast<int>(k);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return first(part, a, b); });
    for (size_t k = 0; k < std::min<size_t>(4, order.size()); k++) {
      const int j = order[k];
      if (part.area[j] >= 3 && std::max(part.box[j].width, part.box[j].height) <= max_side) take(part.labels, part.box[j], j + 1, r.x, r.y);
    }
  }
  out.create(static_cast<int>(todo.size()), FEATS, CV_32F);
  for (size_t k = 0; k < todo.size(); k++) {
    const Spot& s = todo[k];
    double tot = 1e-6, cx = 0, cy = 0;
    float top = 0;
    int area = 0;
    for (int y = 0; y < s.h; y++)
      for (int x = 0; x < s.w; x++) {
        if (!s.m[y * s.w + x]) continue;
        const float w = px<float>(weight, s.y + y, s.x + x);
        area++, tot += w, cx += w * x, cy += w * y, top = std::max(top, w);
      }
    double core[3] = {0, 0, 0}, front = 0;
    int cores = 0;
    std::vector<std::pair<float, Vec3b>> vivid;
    for (int y = 0; y < s.h; y++)
      for (int x = 0; x < s.w; x++) {
        const float w = s.m[y * s.w + x] ? px<float>(weight, s.y + y, s.x + x) : 0.f;
        if (w >= 0.6f * top) {
          const Vec3b c = px<Vec3b>(lab, s.y + y, s.x + x);
          for (int q = 0; q < 3; q++) core[q] += c[q];
          front += px<uint8_t>(fg, s.y + y, s.x + x), cores++;
        }
        if (toward && s.m[y * s.w + x]) {
          const Vec3b c = px<Vec3b>(lab, s.y + y, s.x + x);
          vivid.emplace_back(c[0] * toward[0] + c[1] * toward[1] + c[2] * toward[2], c);
        }
      }
    float* o = out.ptr<float>(static_cast<int>(k));
    const int p = std::max(2, static_cast<int>(0.6 * std::max(s.w, s.h)));
    const int x0 = std::max(0, s.x - p), y0 = std::max(0, s.y - p), x1 = std::min(mask.cols, s.x + s.w + p), y1 = std::min(mask.rows, s.y + s.h + p);
    int around = 0, inner = 0;
    for (int y = y0; y < y1; y++)
      for (int x = x0; x < x1; x++)
        if (px<uint8_t>(fg, y, x) > 24) around++, inner += x >= s.x && x < s.x + s.w && y >= s.y && y < s.y + s.h;
    const double f[FEATS] = {s.x + cx / tot, s.y + cy / tot, double(area), double(s.w), double(s.h), core[0] / cores, core[1] / cores, core[2] / cores, front / cores,
                             double(around - inner) / std::max(1, (x1 - x0) * (y1 - y0) - s.w * s.h), core[0] / cores, core[1] / cores, core[2] / cores};
    for (int q = 0; q < FEATS; q++) o[q] = static_cast<float>(f[q]);
    if (toward) {
      std::stable_sort(vivid.begin(), vivid.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      const size_t from = vivid.size() > 4 ? vivid.size() - 4 : 0;
      for (int q = 0; q < 3; q++) {
        double v = 0;
        for (size_t j = from; j < vivid.size(); j++) v += vivid[j].second[q];
        o[10 + q] = static_cast<float>(v / (vivid.size() - from));
      }
    }
  }
}

// 只轉換用得到的像素：BGR → Lab
void lab_of(const Mat& frame, const std::vector<Point>& at, Mat& lab) {
  lab.create(1, static_cast<int>(at.size()), CV_8UC3);
  if (at.empty()) return;
  static Mat list;
  list.create(1, static_cast<int>(at.size()), CV_8UC3);
  Vec3b* p = list.ptr<Vec3b>();
  for (const Point& q : at) *p++ = px<Vec3b>(frame, q);
  cvtColor(list, lab, COLOR_BGR2Lab);
}

// 需要的欄位重複使用同一塊記憶體；用完把寫過的像素歸零
struct Sheet {
  Mat mask, weight, lab;
  std::vector<Point> on;
  void begin(Size size) {
    if (mask.size() != size) mask = Mat::zeros(size, CV_8U), weight = Mat::zeros(size, CV_32F), lab = Mat::zeros(size, CV_8UC3), on.clear(), drawn.clear();
    for (const Point& p : on) px<uint8_t>(mask, p) = 0;
    for (const Point& p : drawn) px<float>(weight, p) = 0;
    on.clear(), drawn.clear();
  }
  std::vector<Point> drawn;
  void add(const Point& p, float w, const Vec3b& c, bool in) {
    px<float>(weight, p) = w, drawn.push_back(p);
    if (in) px<uint8_t>(mask, p) = 1, px<Vec3b>(lab, p) = c, on.push_back(p);
  }
};

// 門檻以上的像素
void above(const Mat& m, int level, std::vector<Point>& out) {
  out.clear();
  const v_uint8x16 t = v_setall_u8(static_cast<uint8_t>(level));
  for (int y = 0; y < m.rows; y++) {
    const uint8_t* p = m.ptr<uint8_t>(y);
    int x = 0;
    for (; x <= m.cols - 16; x += 16) {
      if (!v_check_any(v_gt(v_load(p + x), t))) continue;
      for (int k = x; k < x + 16; k++) if (p[k] > level) out.emplace_back(k, y);
    }
    for (; x < m.cols; x++) if (p[x] > level) out.emplace_back(x, y);
  }
}

// 顏色像球、而且和背景不同的小斑點。P：0–2 球色、3–5 標準差、6–8 場地色（P[15] = 0 表示沒有）、9 最鮮豔幾倍、10 最大邊長、11 最多幾個、12 比球大的界線
void find_ball(const Mat& frame, const Mat& background, Mat& out) {
  static Mat fg, lab;
  static Sheet sheet;
  static std::vector<Point> at;
  const double *mean = P, *sd = P + 3, *floor = P + 6, far = P[9];
  const bool has = P[15] != 0;
  differ(frame, background, fg);
  above(fg, 9, at);
  lab_of(frame, at, lab);
  sheet.begin(frame.size());
  double lo[3], hi[3], u[3], uu = 0;
  float toward[3];
  for (int q = 0; q < 3; q++) {
    const double end = has ? floor[q] + far * (mean[q] - floor[q]) : mean[q];
    lo[q] = std::min(255., std::max(0., std::min(mean[q], end) - 3.2 * sd[q])), hi[q] = std::min(255., std::max(0., std::max(mean[q], end) + 3.2 * sd[q]));
    u[q] = has ? (mean[q] - floor[q]) / sd[q] : 0, uu += u[q] * u[q], toward[q] = static_cast<float>(has ? (mean[q] - floor[q]) / (sd[q] * sd[q]) : 0);
  }
  const Vec3b* c = lab.ptr<Vec3b>();
  // cv::inRange 對 8 位元影像會先把範圍四捨五入
  int a[3], b[3];
  for (int q = 0; q < 3; q++) a[q] = cvRound(lo[q]), b[q] = cvRound(hi[q]);
  for (size_t k = 0; k < at.size(); k++) {
    const Vec3b v = c[k];
    if (v[0] < a[0] || v[0] > b[0] || v[1] < a[1] || v[1] > b[1] || v[2] < a[2] || v[2] > b[2]) continue;
    double q[3], dot = 0, d = 0;
    for (int j = 0; j < 3; j++) q[j] = (v[j] - mean[j]) / sd[j], dot += q[j] * u[j];
    const double t = has ? std::min(far - 1.0, std::max(0.0, dot / uu)) : 0;
    for (int j = 0; j < 3; j++) d += (q[j] - t * u[j]) * (q[j] - t * u[j]);
    const float w = static_cast<float>(std::exp(-0.5 * d / (1.6 * 1.6)));
    sheet.add(at[k], w, v, w > 0.18f);
  }
  spots(sheet.mask, sheet.on, sheet.weight, sheet.lab, fg, I(10), I(11), P[12], has ? toward : nullptr, out);
}

// 任何顏色、只在這一刻出現在這裡的獨立小亮點（和背景、前後幀都不同）。P：10 最大邊長、11 最多幾個
void find_moving(const Mat& frame, const Mat& background, const Mat& before, const Mat& after, const Mat& kernel, Mat& out) {
  static Mat d0, d1, d2, m, hat, lab;
  static Sheet sheet;
  static std::vector<Point> at;
  differ(frame, background, d0), differ(frame, before, d1), differ(frame, after, d2);
  min(d0, d1, m), min(m, d2, m);
  morphologyEx(m, hat, MORPH_TOPHAT, kernel);
  above(hat, 18, at);
  lab_of(frame, at, lab);
  sheet.begin(frame.size());
  // 挑最明顯的斑點時會看整個外框裡的最大值，那裡也可能有沒過門檻的像素，但它們一定比較小
  for (size_t k = 0; k < at.size(); k++) sheet.add(at[k], px<uint8_t>(hat, at[k]), lab.ptr<Vec3b>()[k], true);
  spots(sheet.mask, sheet.on, sheet.weight, sheet.lab, d0, I(10), I(11), 1e9, nullptr, out);
}

// 每一欄（同一個像素在 N 張畫面裡的值）的中位數；偶數張時取中間兩個的平均（無條件捨去，和 numpy 轉 uint8 相同）
void median(const Mat& stack, Mat& out) {
  const int n = stack.rows, w = stack.cols;
  out.create(1, w, CV_8U);
  uint8_t* o = out.ptr<uint8_t>();
  constexpr int B = 64;
  for (int x = 0; x < w; x += B) {
    const int m = std::min(B, w - x);
    uint8_t mid[2][B];
    for (int side = 0; side < 2; side++) {
      const int k = side ? n / 2 : (n - 1) / 2;
      if (side && n % 2) { std::memcpy(mid[1], mid[0], B); break; }
      uint8_t v[B] = {0}, t[B], below[B];
      for (int bit = 128; bit; bit >>= 1) {
        for (int i = 0; i < m; i++) t[i] = v[i] | bit, below[i] = 0;
        for (int r = 0; r < n; r++) {
          const uint8_t* p = stack.ptr<uint8_t>(r) + x;
          for (int i = 0; i < m; i++) below[i] += p[i] < t[i];
        }
        for (int i = 0; i < m; i++) v[i] = below[i] <= k ? t[i] : v[i];
      }
      std::memcpy(mid[side], v, B);
    }
    for (int i = 0; i < m; i++) o[x + i] = static_cast<uint8_t>((mid[0][i] + mid[1][i]) >> 1);
  }
}

// 全範圍（0–255）的亮度或色度 → 一般影片的範圍（16–235、16–240）。手機的螢幕錄影是全範圍
void narrow(Mat& m, int gain, int add) {
  const v_uint16x8 g = v_setall_u16(static_cast<uint16_t>(gain)), k = v_setall_u16(static_cast<uint16_t>(add));
  const int w = m.cols * m.channels();
  for (int y = 0; y < m.rows; y++) {
    uint8_t* p = m.ptr<uint8_t>(y);
    int x = 0;
    for (; x <= w - 16; x += 16) {
      v_uint16x8 lo, hi;
      v_expand(v_load(p + x), lo, hi);
      v_store(p + x, v_pack(v_shr<8>(v_add(v_mul_wrap(lo, g), k)), v_shr<8>(v_add(v_mul_wrap(hi, g), k))));
    }
    for (; x < w; x++) p[x] = static_cast<uint8_t>((p[x] * gain + add) >> 8);
  }
}

// 還沒轉換過的 HDR（BT.2020；kind：1 = HLG、2 = PQ）→ 一般影像，不然顏色又灰又偏紫，認不出球。
// 每個顏色查一次表，再乘一個 3 × 3（在 gamma 之後的數值上近似色域轉換，灰色維持灰色）。coded：是用 BT.601 的係數從 YUV 解出來的
void flatten(Mat& m, int kind, bool coded) {
  static Mat table[3];
  static const Matx33f fix(1.0547f, -0.0362f, -0.0185f, 0.0782f, 0.8807f, 0.0411f, -0.0059f, -0.0304f, 1.0363f), gamut(1.1699f, -0.1206f, -0.0493f, -0.0136f, 1.2080f, -0.1944f, -0.0923f, -0.6201f, 1.7124f);
  Mat& t = table[kind];
  if (t.empty()) {
    t.create(1, 256, CV_8U);
    for (int i = 0; i < 256; i++) {
      const double v = i / 255.0;
      double e;  // 場景的亮度，一般的白色 = 1
      if (kind == 1) {
        e = (v <= 0.5 ? v * v / 3 : (std::exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12) / 0.26496;
      } else {
        const double p = std::pow(v, 1 / 78.84375);
        e = std::pow(10000 / 203.0 * std::pow(std::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1 / 0.1593017578125), 1 / 1.2);
      }
      const double s = std::sqrt(e);
      t.at<uint8_t>(i) = saturate_cast<uint8_t>(255 * (s > 0.85 ? 0.85 + 0.15 * (1 - std::exp((0.85 - s) / 0.15)) : s));
    }
  }
  if (coded) transform(m, m, fix);
  LUT(m, t, m);
  transform(m, m, gamut);
}

// 解碼出來的一幀（YUV 或 RGBA）→ 分析用的 BGR：裁掉黑邊、縮放、轉色彩、轉正。
// P：0 色彩編號、1 順時針轉幾度、2–5 範圍（轉正之後的比例）、6–7 輸出大小、10 是不是全範圍、12 HDR 的種類
void film(const Mat& raw, Mat& out) {
  static Mat bgr, y, u, v, uv;  // 每幀重複使用，不用一直配置記憶體
  const bool yuv = raw.channels() == 1, planar = I(0) == COLOR_YUV2BGR_I420;
  const int quarter = I(1) / 90, w = raw.cols, h = yuv ? raw.rows * 2 / 3 : raw.rows;
  const double fx[2] = {P[2], P[4]}, fy[2] = {P[3], P[5]};
  // 轉正之前的範圍
  double x[2], z[2];
  for (int k = 0; k < 2; k++) {
    x[k] = quarter == 0 ? fx[k] : quarter == 1 ? fy[k] : quarter == 2 ? 1 - fx[1 - k] : 1 - fy[1 - k];
    z[k] = quarter == 0 ? fy[k] : quarter == 1 ? 1 - fx[1 - k] : quarter == 2 ? 1 - fy[1 - k] : fx[k];
  }
  Rect r(cvRound(x[0] * w), cvRound(z[0] * h), 0, 0);
  r.width = cvRound(x[1] * w) - r.x, r.height = cvRound(z[1] * h) - r.y;
  const Size size = quarter % 2 ? Size(I(7), I(6)) : Size(I(6), I(7));
  const int how = size.width < r.width ? INTER_AREA : INTER_LINEAR;
  Mat* f = &bgr;
  if (yuv) {
    r.x &= ~1, r.y &= ~1, r.width &= ~1, r.height &= ~1;
    const Size half(w / 2, h / 2);
    const Rect c(r.x / 2, r.y / 2, r.width / 2, r.height / 2);
    uint8_t* tail = raw.data + size_t(w) * h;
    const bool scale = size != r.size(), even = size.width % 2 == 0 && size.height % 2 == 0;
    const Size to = scale && even ? size : r.size();  // 先縮小再轉色彩比較快
    auto part = [&](const Mat& m, Mat& o, Size s) { if (m.size() == s) m.copyTo(o); else resize(m, o, s, 0, 0, how); };
    part(Mat(h, w, CV_8U, raw.data)(r), y, to);
    if (planar) {
      part(Mat(half, CV_8U, tail)(c), u, to / 2), part(Mat(half, CV_8U, tail + half.area())(c), v, to / 2);
      merge(std::vector<Mat>{u, v}, uv);
    } else part(Mat(half, CV_8UC2, tail)(c), uv, to / 2);
    if (I(10)) narrow(y, 220, 16 * 256 + 128), narrow(uv, 225, 128 * 256 - 128 * 225 + 128);
    cvtColorTwoPlane(y, uv, bgr, COLOR_YUV2BGR_NV12);
    static Mat fit;
    if (bgr.size() != size) resize(bgr, fit, size, 0, 0, how), f = &fit;
  } else {
    const Mat c = raw(r);
    static Mat fit;
    if (r.size() != size) resize(c, fit, size, 0, 0, how), cvtColor(fit, bgr, I(0));
    else cvtColor(c, bgr, I(0));
  }
  if (I(12)) flatten(*f, I(12), yuv);
  if (quarter) rotate(*f, out, quarter == 1 ? ROTATE_90_CLOCKWISE : quarter == 2 ? ROTATE_180 : ROTATE_90_COUNTERCLOCKWISE);
  else f->copyTo(out);
}

// = ball._grow：每個候選接在前面哪個節點後面，總分最高。cand：[幀, x, y, 分數]，照幀的順序；clock：真正經過的幀數
// → nodes：[x, y, 總分, 第幾個候選, 前一節點]；idle：到每一幀為止 [最好的總分, 它的節點]
void grow(const Mat& cand, const Mat& clock, Mat& nodes, Mat& idle) {
  struct Node { double x, y, vx, vy, s, t; int c, from; };
  const double start = P[0], sa = P[1], vmax = P[2], gap = P[3], turn = P[4], miss = P[5];
  const int n = clock.rows, beam = I(6), rows = cand.rows;
  const double *T = clock.ptr<double>(), *C = cand.ptr<double>();
  std::vector<Node> all;
  std::vector<int> ptr(n + 1, 0);
  std::vector<std::pair<double, int>> top;
  idle.create(n + 1, 2, CV_64F);
  double* D = idle.ptr<double>();
  D[0] = 0, D[1] = -1;
  for (int f = 0, q = 0; f < n; f++) {
    double best = D[2 * f], node = D[2 * f + 1];
    const double pass = best - start - 4;
    int e = q, f0 = f;
    while (e < rows && C[4 * e] == f) e++;
    while (f0 > 0 && T[f] - T[f0 - 1] <= gap) f0--;
    const int a = ptr[f0], b = ptr[f];
    double most = best, who = node;
    auto add = [&](const Node& v) {
      if (v.s > most) most = v.s, who = double(all.size());
      all.push_back(v);
    };
    for (int c = q; c < e; c++) {
      const double s = best - start + C[4 * c + 3];
      if (s > pass) add({C[4 * c + 1], C[4 * c + 2], NAN, NAN, s, T[f], c, -2 - int(node)});
    }
    for (int c = q; c < e && b > a; c++) {
      const double x = C[4 * c + 1], y = C[4 * c + 2], sc = C[4 * c + 3];
      top.clear();
      for (int j = a; j < b; j++) {
        const Node& p = all[j];
        const double dt = T[f] - p.t, most_ = p.s + sc - miss * (dt - 1);
        if (most_ <= pass || (int(top.size()) == beam && most_ <= top.front().first)) continue;  // 就算一點都不用轉彎也不夠好
        const double vx = (x - p.x) / dt, vy = (y - p.y) / dt, v = std::hypot(vx, vy);
        if (v > vmax) continue;
        double acc2;
        if (std::isnan(p.vx)) acc2 = v / (0.5 * vmax), acc2 *= acc2;
        else {
          const double ax = vx - p.vx, ay = vy - p.vy, w = sa * std::sqrt(1 + 1.5 / dt);
          acc2 = (ax * ax + ay * ay) / (w * w);
        }
        const double s = most_ - turn * (1 - std::exp(-0.5 * acc2 / turn));
        if (s <= pass || (int(top.size()) == beam && s <= top.front().first)) continue;
        const auto worse = [](const std::pair<double, int>& u, const std::pair<double, int>& w) { return u.first > w.first; };  // 堆積的最前面是目前最差的
        if (int(top.size()) == beam) std::pop_heap(top.begin(), top.end(), worse), top.pop_back();
        top.push_back({s, j}), std::push_heap(top.begin(), top.end(), worse);
      }
      for (const auto& t : top) {
        const Node p = all[t.second];
        const double dt = T[f] - p.t;
        add({x, y, (x - p.x) / dt, (y - p.y) / dt, t.first, T[f], c, t.second});
      }
    }
    ptr[f + 1] = int(all.size());
    D[2 * f + 2] = most, D[2 * f + 3] = who;
    q = e;
  }
  nodes.create(int(all.size()), 5, CV_64F);
  double* N = nodes.ptr<double>();
  for (const Node& v : all) *N++ = v.x, *N++ = v.y, *N++ = v.s, *N++ = v.c, *N++ = v.from;
}

// 縮圖，以及它和上一張差多少（明顯變化的像素數；−1 = 沒有上一張）
void glance(const Mat& frame, int k, bool fresh, Mat& small) {
  static Mat last, d;
  if (k > 1) resize(frame, small, Size(frame.cols / k, frame.rows / k), 0, 0, INTER_AREA);
  else frame.copyTo(small);
  R[0] = -1;
  if (!fresh && last.size() == small.size()) differ(small, last, d), R[0] = countNonZero(d > 20);
  small.copyTo(last);
}

void run(int op, int n) {
  Mat a = n > 0 ? in(0) : Mat(), b = n > 1 ? in(1) : Mat(), c = n > 2 ? in(2) : Mat(), d = n > 3 ? in(3) : Mat(), o, o2, o3;
  switch (op) {
    case 0: resize(a, o, Size(I(0), I(1)), P[2], P[3], I(4)); return put(o);
    case 1: cvtColor(a, o, I(0)); return put(o);
    case 2: GaussianBlur(a, o, Size(I(0), I(1)), P[2]); return put(o);
    case 3: Sobel(a, o, I(0), I(1), I(2), I(3)); return put(o);
    case 4: warpPerspective(a, o, Mat(3, 3, CV_64F, P), Size(I(9), I(10)), I(11), I(12)); return put(o);
    case 5: warpAffine(a, o, Mat(2, 3, CV_64F, P), Size(I(6), I(7)), I(8), I(9)); return put(o);
    case 6: remap(a, o, b, c, I(0), I(1)); return put(o);
    case 7: morphologyEx(a, o, I(0), b); return put(o);
    case 8: dilate(a, o, b); return put(o);
    case 9: R[0] = connectedComponentsWithStats(a, o, o2, o3, I(0), CV_32S); put(o), put(o2), put(o3); return;
    case 10: absdiff(a, b, o); return put(o);
    case 11: max(a, b, o); return put(o);
    case 12: min(a, b, o); return put(o);
    case 13: compare(a, P[0], o, I(1)); return put(o);
    case 14: inRange(a, S(0), S(4), o); return put(o);
    case 15: bitwise_and(a, b, o); return put(o);
    case 16: bitwise_or(a, b, o); return put(o);
    case 17: bitwise_not(a, o); return put(o);
    case 19: distanceTransform(a, o, I(0), I(1)); return put(o);
    case 20: createLineSegmentDetector(I(0))->detect(a, o); if (!o.empty()) put(o); return;
    case 21: goodFeaturesToTrack(a, o, I(0), P[1], P[2], noArray(), I(3)); if (!o.empty()) put(o); return;
    case 22: {
      if (n > 3) d.copyTo(o);
      calcOpticalFlowPyrLK(a, b, c, o, o2, o3, Size(I(0), I(1)), I(2), crit(3), I(6));
      put(o), put(o2), put(o3);
      return;
    }
    case 23: { const Point2d p = phaseCorrelate(a, b, c, &R[2]); R[0] = p.x, R[1] = p.y; return; }
    case 24: createHanningWindow(o, Size(I(0), I(1)), I(2)); return put(o);
    case 25: o = estimateAffinePartial2D(a, b, o2, I(0), P[1], static_cast<size_t>(P[2])); if (!o.empty()) put(o), put(o2); return;
    case 26: o = findHomography(a, b, I(0), P[1], o2); if (!o.empty()) put(o), put(o2); return;
    case 27: perspectiveTransform(a, o, b); return put(o);
    case 28: R[0] = kmeans(a, I(0), o, crit(1), I(4), I(5), o2); put(o), put(o2); return;
    case 29: convexHull(a, o); return put(o);
    case 30: {  // 會改到輸入影像，所以把結果當輸出還回去。後面的矩陣是各個多邊形 (N×1 CV_32SC2)
      std::vector<Mat> polys;
      for (int k = 1; k < n; k++) polys.push_back(in(k));
      fillPoly(a, polys, S(0));
      return put(a);
    }
    case 31: line(a, Point(I(0), I(1)), Point(I(2), I(3)), S(4), I(8)); return put(a);
    case 32: put(getStructuringElement(I(0), Size(I(1), I(2)))); return;
    case 33: put(getPerspectiveTransform(a, b)); return;
    case 34: Rodrigues(a, o); return put(o);
    case 35: setRNGSeed(I(0)); return;
    case 36: nearest(a, b, o); return put(o);
    case 37: differ(a, b, o); return put(o);
    case 38:  // 縮圖，以及和上一張差多少（用補曝光之前的畫面算，和 video.py 一樣）。輸出大小給縮圖的大小
      film(a, o), glance(o, 1, I(9) != 0, o2);
      if (P[11] > 1) o2.convertTo(o2, -1, P[11]);
      return put(o2);
    case 43:  // 分析用的整張畫面
      film(a, o);
      if (P[11] > 1) o.convertTo(o, -1, P[11]);
      return put(o);
    case 39: find_ball(a, b, o); return put(o);
    case 40: find_moving(a, b, c, d, in(4), o); return put(o);
    case 41: median(a, o); return put(o);
    case 42: { Mat idle; grow(a, b, o, idle); put(o); return put(idle); }
    default: CV_Error(Error::StsNotImplemented, "unknown function");
  }
}
}  // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE int32_t* in_desc() { return IN; }
EMSCRIPTEN_KEEPALIVE int32_t* out_desc() { return OUT; }
EMSCRIPTEN_KEEPALIVE double* params() { return P; }
EMSCRIPTEN_KEEPALIVE double* results() { return R; }
EMSCRIPTEN_KEEPALIVE const char* error_text() { return ERR; }
// 放輸入資料的空間（每次呼叫重複使用）
EMSCRIPTEN_KEEPALIVE uint8_t* space(size_t bytes) {
  if (arena.size() < bytes) std::vector<uint8_t>().swap(arena), arena.resize(bytes + bytes / 4);
  return arena.data();
}
EMSCRIPTEN_KEEPALIVE int call(int op, int n) {
  outs.clear();
  try {
    run(op, n);
  } catch (const std::exception& e) {
    std::strncpy(ERR, e.what(), sizeof(ERR) - 1);
    return -1;
  }
  for (size_t k = 0; k < outs.size(); k++) {
    const Mat& m = outs[k];
    OUT[4 * k] = static_cast<int32_t>(reinterpret_cast<intptr_t>(m.data)), OUT[4 * k + 1] = m.rows, OUT[4 * k + 2] = m.cols, OUT[4 * k + 3] = m.type();
  }
  return static_cast<int>(outs.size());
}
}
