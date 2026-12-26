// Dense, binary, numerical XGBoost CPU snapshots only. Internal array ABI.
// The Python loader checks every index and restricts tree depth before use.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using Index = std::int32_t;
struct Node {
  Index left, right, feature, missing;
  float value; // split if internal, additive weight if leaf
};
struct Answer {
  float value, probability, margin;
  Index visits, pruned;
};
static_assert(sizeof(Node) == 20 && sizeof(Answer) == 20);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr int no_solution = 0, found = 1, recheck = 2;
constexpr double guard = 1.e-6;

struct Model {
  const Node *nodes;
  const Index *roots;
  Index trees;
  float intercept;
};
struct Query {
  const float *x;
  Index j;
  float lo, hi;
  double target;
  bool up;
  bool accepts(float p) const { return up ? p >= target : p <= target; }
  bool possible(float extreme) const {
    return up ? extreme >= target - guard : extreme <= target + guard;
  }
};

float probability(float score) {
  // Binary logistic link of the pinned CPU model, with the same float
  // rounding at the exponential, addition and division.
  return 1.f / (1.f + std::exp(std::min(88.7f, -score)));
}

Index child(const Node &n, float v) {
  if (std::isnan(v))
    return n.missing;
  return v < n.value ? n.left : n.right;
}

// Compare |x-a| and |x-b| exactly for a<=b. The low-order residual of
// the rounded sum resolves cases like a=-1, b=1, x=min_subnormal.
bool prefer_lower(double x, double a, double b) {
  const double s = a + b, two_x = 2 * x;
  if (two_x != s)
    return two_x < s;
  const double v = s - a;
  const double residual = (a - (s - v)) + (b - v);
  return residual >= 0;
}

int assess(const Query &q, Answer &a, float v, float score) {
  if (!std::isfinite(score))
    return -2;
  ++a.visits;
  const float p = probability(score);
  if (std::abs(static_cast<double>(p) - q.target) <= guard)
    return recheck;
  if (!q.accepts(p))
    return no_solution;
  a.value = v;
  a.margin = score;
  a.probability = p;
  return found;
}

// A direct traversal can also recover the entire interval sharing this
// path. Walking adjacent cells in both directions permits early exit.
template <bool Track>
float direct(const Model &m, const Query &q, float v, float &left,
             float &right) {
  float s = m.intercept;
  left = q.lo;
  right = inf;
  for (Index k = 0; k < m.trees; ++k) {
    Index id = m.roots[k];
    while (m.nodes[id].left >= 0) {
      const Node &n = m.nodes[id];
      if (n.feature == q.j) {
        if (v < n.value) {
          if constexpr (Track)
            right = std::min(right, n.value);
          id = n.left;
        } else {
          if constexpr (Track)
            left = std::max(left, n.value);
          id = n.right;
        }
      } else
        id = child(n, q.x[n.feature]);
    }
    s += m.nodes[id].value;
  }
  return s;
}

int walk(const Model &m, const Query &q, Answer &a) {
  const float x = q.x[q.j];
  float v = std::clamp(x, q.lo, q.hi);
  float l, r;
  float s = direct<true>(m, q, v, l, r);
  int status = assess(q, a, v, s);
  if (status)
    return status;
  float lower = std::nextafter(l, -inf), upper = r;
  while (lower >= q.lo || upper <= q.hi) {
    bool low = upper > q.hi || (lower >= q.lo && prefer_lower(x, lower, upper));
    v = low ? lower : upper;
    s = direct<true>(m, q, v, l, r);
    status = assess(q, a, v, s);
    if (status)
      return status;
    if (low)
      lower = std::nextafter(l, -inf);
    else
      upper = r;
  }
  return no_solution;
}

struct Run {
  float start, weight;
};
struct Slice {
  std::vector<Run> runs;
  std::vector<float> starts, scores;
  float extreme = 0.f;
};

// Recurse only where a numerical edit is possible. Closed bounds ensure
// singleton cells are retained. A strict split sends equality to the right.
template <bool Store, bool Bound>
void visit(const Model &m, const Query &q, Index id, float lo, float hi,
           Slice &sl, float &best) {
  while (m.nodes[id].left >= 0) {
    const Node &n = m.nodes[id];
    if (n.feature != q.j) {
      id = child(n, q.x[n.feature]);
      continue;
    }
    if (n.value <= lo) {
      id = n.right;
      continue;
    }
    if (n.value > hi) {
      id = n.left;
      continue;
    }
    visit<Store, Bound>(m, q, n.left, lo, std::nextafter(n.value, -inf), sl,
                        best);
    sl.starts.push_back(n.value);
    lo = n.value;
    id = n.right;
  }
  const float w = m.nodes[id].value;
  if constexpr (Store)
    sl.runs.push_back({lo, w});
  if constexpr (Bound)
    best = q.up ? std::max(best, w) : std::min(best, w);
}

template <bool Store, bool Bound>
bool partition(const Model &m, const Query &q, Slice &sl) {
  sl.starts.push_back(q.lo);
  if constexpr (Store)
    sl.runs.reserve(2 * m.trees);
  float extreme = m.intercept;
  for (Index i = 0; i < m.trees; ++i) {
    float best = q.up ? -inf : inf;
    visit<Store, Bound>(m, q, m.roots[i], q.lo, q.hi, sl, best);
    if constexpr (Bound)
      extreme += best;
  }
  if constexpr (Bound) {
    // Float addition is monotone in each operand in this fixed order.
    // The favorable leaves need not be jointly reachable.
    sl.extreme = probability(extreme);
    if (std::isfinite(extreme) && !q.possible(sl.extreme))
      return false;
  }
  std::sort(sl.starts.begin(), sl.starts.end());
  sl.starts.erase(std::unique(sl.starts.begin(), sl.starts.end()),
                  sl.starts.end());
  return true;
}

void aggregate(const Model &m, Slice &sl) {
  auto &c = sl.starts;
  auto &scores = sl.scores;
  scores.assign(c.size(), m.intercept);
  // Leaf starts increase within a tree. Each new tree restarts at lo.
  // Add each tree exactly once per cell, in original prediction order.
  // Consecutive cells reached by the same leaf share the update loop.
  std::size_t start = 0;
  for (std::size_t i = 0; i < sl.runs.size(); ++i) {
    const Run &leaf = sl.runs[i];
    std::size_t end = c.size();
    if (i + 1 < sl.runs.size() && sl.runs[i + 1].start > leaf.start) {
      end = std::lower_bound(c.begin() + start + 1, c.end(),
                             sl.runs[i + 1].start) -
            c.begin();
    }
    for (std::size_t k = start; k < end; ++k)
      scores[k] += leaf.weight;
    start = end == c.size() ? 0 : end;
  }
}

// Ordered and direct methods share projection and tie semantics. They
// differ in how each cell is scored.
template <bool Ordered>
int scan(const Model &m, const Query &q, const Slice &sl, Answer &a) {
  const auto &c = sl.starts;
  const float x = q.x[q.j];
  const float v = std::clamp(x, q.lo, q.hi);
  auto center = std::upper_bound(c.begin(), c.end(), v) - c.begin() - 1;
  auto evaluate = [&](std::size_t i, float edit) {
    float score, l, r;
    if constexpr (Ordered)
      score = sl.scores[i];
    else
      score = direct<false>(m, q, edit, l, r);
    return assess(q, a, edit, score);
  };
  int status = evaluate(center, v);
  if (status)
    return status;
  std::size_t l = center, r = center + 1;
  while (l > 0 || r < c.size()) {
    float lv = l > 0 ? std::nextafter(c[l], -inf) : -inf;
    if (r == c.size() || (l > 0 && prefer_lower(x, lv, c[r]))) {
      status = evaluate(--l, lv);
    } else {
      status = evaluate(r, c[r]);
      ++r;
    }
    if (status)
      return status;
  }
  return no_solution;
}

bool valid(const Model &m, const Query &q, Index width) {
  if (q.j < 0 || q.j >= width || !std::isfinite(q.x[q.j]) ||
      !std::isfinite(m.intercept) || !std::isfinite(q.lo) ||
      !std::isfinite(q.hi) || q.lo > q.hi ||
      !(q.target >= 0. && q.target <= 1.) || std::fegetround() != FE_TONEAREST)
    return false;
  for (Index i = 0; i < width; ++i)
    if (std::isinf(q.x[i]))
      return false;
  return true;
}
} // namespace

extern "C" float xq_intercept(float p) { return -std::log(1.f / p - 1.f); }

extern "C" int xq_solve(const Node *nodes, const Index *roots, Index count,
                        Index width, float intercept, const float *x, Index j,
                        float lo, float hi, double target, int up, int mode,
                        Answer *out) try {
  const Model m{nodes, roots, count, intercept};
  const Query q{x, j, lo, hi, target, up != 0};
  if (!valid(m, q, width))
    return -1;
  *out = {0, 0, 0, 0, 0};
  if (mode == 0)
    return walk(m, q, *out);
  Slice sl;
  if (mode == 1) {
    partition<false, false>(m, q, sl);
    return scan<false>(m, q, sl, *out);
  }
  if (mode != 2 && mode != 3)
    return -1;
  const bool possible = mode == 2 ? partition<false, true>(m, q, sl)
                                  : partition<true, true>(m, q, sl);
  if (!possible) {
    out->pruned = 1;
    return no_solution;
  }
  if (mode == 2)
    return scan<false>(m, q, sl, *out);
  aggregate(m, sl);
  return scan<true>(m, q, sl, *out);
} catch (...) {
  return -3;
}

extern "C" int xq_profile(const Node *nodes, const Index *roots, Index count,
                          Index width, float intercept, const float *x, Index j,
                          float lo, float hi, float *cuts, float *margins,
                          float *probabilities, int capacity) try {
  const Model m{nodes, roots, count, intercept};
  const Query q{x, j, lo, hi, .5, true};
  if (!valid(m, q, width))
    return -1;
  Slice sl;
  partition<true, false>(m, q, sl);
  aggregate(m, sl);
  if (sl.starts.size() > static_cast<std::size_t>(capacity))
    return -2;
  for (std::size_t i = 0; i < sl.starts.size(); ++i) {
    if (!std::isfinite(sl.scores[i]))
      return -2;
    cuts[i] = sl.starts[i];
    margins[i] = sl.scores[i];
    probabilities[i] = probability(sl.scores[i]);
  }
  return static_cast<int>(sl.starts.size());
} catch (...) {
  return -3;
}
