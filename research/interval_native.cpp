// Each leaf is a half-open interval [lo, hi) on the float32 input axis.
// A sklearn left branch accepts equality to its double threshold. The first
// float strictly above that threshold starts the right interval.
// Internal ABI for validated, flattened arrays owned by sklearn_native.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
struct Model {
  const int32_t *left, *right, *feature, *roots;
  const double *threshold, *value;
  int ntrees;
};
static float first_right(double t) {
  float x = static_cast<float>(t);
  return ((double)x <= t)
             ? std::nextafter(x, std::numeric_limits<float>::infinity())
             : x;
}
static void leaves(const Model &m, int i, const float *x, int j, float lo,
                   float hi, std::vector<std::pair<float, double>> &out) {
  if (!(lo < hi))
    return;
  if (m.left[i] < 0) {
    out.emplace_back(lo, m.value[i]);
    return;
  }
  int f = m.feature[i];
  double t = m.threshold[i];
  if (f == j) {
    float c = first_right(t);
    leaves(m, m.left[i], x, j, lo, std::min(hi, c), out);
    leaves(m, m.right[i], x, j, std::max(lo, c), hi, out);
  } else
    leaves(m, x[f] <= t ? m.left[i] : m.right[i], x, j, lo, hi, out);
}
static void collect(const Model &m, int i, const float *x, int j, float lo,
                    float hi, std::vector<float> &out) {
  if (!(lo < hi) || m.left[i] < 0)
    return;
  int f = m.feature[i];
  double t = m.threshold[i];
  if (f == j) {
    float c = first_right(t);
    if (lo < c && c < hi)
      out.push_back(c);
    collect(m, m.left[i], x, j, lo, std::min(hi, c), out);
    collect(m, m.right[i], x, j, std::max(lo, c), hi, out);
  } else
    collect(m, x[f] <= t ? m.left[i] : m.right[i], x, j, lo, hi, out);
}
extern "C" int compile_intervals(const int32_t *l, const int32_t *r,
                                 const int32_t *f, const double *t,
                                 const double *v, const int32_t *roots, int nt,
                                 const float *x, int j, float *outcut,
                                 double *outvals, int cap) try {
  Model m{l, r, f, roots, t, v, nt};
  std::vector<std::pair<float, double>> paths, ev;
  double start = 0;
  float inf = std::numeric_limits<float>::infinity();
  for (int k = 0; k < nt; k++) {
    paths.clear();
    leaves(m, roots[k], x, j, -inf, inf, paths);
    if (paths.empty())
      return -1;
    start += paths[0].second;
    for (size_t q = 1; q < paths.size(); q++)
      ev.emplace_back(paths[q].first, paths[q].second - paths[q - 1].second);
  }
  // Tree leaves are visited in ascending edit order. Coalesce all trees
  // switching at the same float into a single aggregate transition.
  std::sort(ev.begin(), ev.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  size_t i = 0;
  int n = 0;
  long double value = start;
  outvals[0] = start;
  while (i < ev.size()) {
    float c = ev[i].first;
    long double delta = 0;
    while (i < ev.size() && ev[i].first == c) {
      delta += ev[i].second;
      i++;
    }
    if (n >= cap)
      return -2;
    outcut[n] = c;
    value += delta;
    outvals[++n] = (double)value;
  }
  return n;
} catch (...) {
  return -3;
}
extern "C" int reachable(const int32_t *l, const int32_t *r, const int32_t *f,
                         const double *t, const double *v, const int32_t *roots,
                         int nt, const float *x, int j, float *out,
                         int cap) try {
  Model m{l, r, f, roots, t, v, nt};
  std::vector<float> cs;
  float inf = std::numeric_limits<float>::infinity();
  for (int k = 0; k < nt; k++)
    collect(m, roots[k], x, j, -inf, inf, cs);
  std::sort(cs.begin(), cs.end());
  cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
  if ((int)cs.size() > cap)
    return -2;
  std::copy(cs.begin(), cs.end(), out);
  return (int)cs.size();
} catch (...) {
  return -3;
}
extern "C" void predict_direct(const int32_t *l, const int32_t *r,
                               const int32_t *f, const double *t,
                               const double *v, const int32_t *roots, int nt,
                               const float *x, int j, const float *edits, int n,
                               double *out) {
  for (int i = 0; i < n; i++) {
    double y = 0;
    for (int k = 0; k < nt; k++) {
      int p = roots[k];
      while (l[p] >= 0) {
        int pF = f[p];
        float a = pF == j ? edits[i] : x[pF];
        p = a <= t[p] ? l[p] : r[p];
      }
      y += v[p];
    }
    out[i] = y;
  }
}
