// OpenCV 裡這個專案用到的那幾十個函式，編譯成 WebAssembly 給瀏覽器版使用。
//
// 呼叫方式：把每個輸入矩陣寫成 (位址, 列, 行, 型別) 放進 in_desc()，數值參數放進 params()，然後 call(編號, 輸入個數)。
// 回傳輸出矩陣的個數（位址等資訊在 out_desc()，數值結果在 results()）；−1 表示失敗，訊息在 error_text()。
#include <emscripten/emscripten.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cstring>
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
    for (int x = 0; x < a.cols; x++) {
      const int u = std::abs(p[3 * x] - q[3 * x]), v = std::abs(p[3 * x + 1] - q[3 * x + 1]), w = std::abs(p[3 * x + 2] - q[3 * x + 2]);
      o[x] = static_cast<uint8_t>(std::max(u, std::max(v, w)));
    }
  }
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
    case 18: blur(a, o, Size(I(0), I(1))); return put(o);
    case 19: distanceTransform(a, o, I(0), I(1)); return put(o);
    case 20: {
      std::vector<Vec4i> v;
      HoughLinesP(a, v, P[0], P[1], I(2), P[3], P[4]);
      if (!v.empty()) put(Mat(v).clone());
      return;
    }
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
