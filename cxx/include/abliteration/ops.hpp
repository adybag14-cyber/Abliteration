#pragma once

#include "abliteration/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace abliteration {

inline void require_strength(float alpha) {
  if (!std::isfinite(alpha) || alpha < 0.f || alpha > 2.f)
    throw std::invalid_argument("strength alpha must be finite and in [0, 2]");
}

// r = normalize(mean(H_bad) − mean(H_good))  — subtract then normalize (Lai 2026)
[[nodiscard]] inline Vec mean_difference(const Mat& h_bad, const Mat& h_good) {
  if (h_bad.cols != h_good.cols) throw std::invalid_argument("mean_difference: dim mismatch");
  const Vec mb = mean_rows(h_bad);
  const Vec mg = mean_rows(h_good);
  Vec r(mb.size());
  for (std::size_t i = 0; i < r.size(); ++i) r[i] = mb[i] - mg[i];
  return unit(r);
}

// Gram–Schmidt r off g; default two passes (Horning “twice is enough”)
[[nodiscard]] inline Vec project_off(Vec r, Vec g, int passes = 2) {
  if (r.size() != g.size()) throw std::invalid_argument("project_off: size mismatch");
  if (passes <= 0 || passes > 8) throw std::invalid_argument("project_off: passes must be in [1, 8]");
  g = unit(g);
  for (int p = 0; p < passes; ++p) {
    const float d = dot(r, g);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] -= d * g[i];
  }
  return unit(r);
}

[[nodiscard]] inline Vec projected_direction(const Mat& h_bad, const Mat& h_good) {
  const Vec r = mean_difference(h_bad, h_good);
  const Vec g = unit(mean_rows(h_good));
  return project_off(r, g);
}

[[nodiscard]] inline float cosmic_layer_score(const Mat& h_bad, const Mat& h_good) {
  const Vec r = mean_difference(h_bad, h_good);
  float sb = 0.f, sg = 0.f;
  for (std::size_t i = 0; i < h_bad.rows; ++i) sb += vec_mat_row_dot(h_bad, i, r);
  for (std::size_t i = 0; i < h_good.rows; ++i) sg += vec_mat_row_dot(h_good, i, r);
  return (sb / static_cast<float>(h_bad.rows)) - (sg / static_cast<float>(h_good.rows));
}

// Scale-invariant Cohen's d signal-to-noise separation along direction r.
[[nodiscard]] inline float cohen_d_snr(const Mat& h_bad, const Mat& h_good, Vec r) {
  if (h_bad.cols != h_good.cols || h_bad.cols != r.size())
    throw std::invalid_argument("cohen_d_snr: dim mismatch");
  if (h_bad.rows == 0 || h_good.rows == 0)
    throw std::invalid_argument("cohen_d_snr: empty activation matrix");
  r = unit(r);
  double mb = 0., mg = 0.;
  std::vector<double> pb(h_bad.rows), pg(h_good.rows);
  for (std::size_t i = 0; i < h_bad.rows; ++i) {
    pb[i] = static_cast<double>(vec_mat_row_dot(h_bad, i, r));
    mb += pb[i];
  }
  for (std::size_t i = 0; i < h_good.rows; ++i) {
    pg[i] = static_cast<double>(vec_mat_row_dot(h_good, i, r));
    mg += pg[i];
  }
  mb /= static_cast<double>(h_bad.rows);
  mg /= static_cast<double>(h_good.rows);
  double vb = 0., vg = 0.;
  for (double v : pb) vb += (v - mb) * (v - mb);
  for (double v : pg) vg += (v - mg) * (v - mg);
  vb /= static_cast<double>(h_bad.rows);
  vg /= static_cast<double>(h_good.rows);
  const double pooled = std::sqrt(0.5 * (vb + vg)) + 1e-8;
  return static_cast<float>((mb - mg) / pooled);
}

// Jacobi eigen-decomposition of symmetric A (in/out). V starts as I, becomes eigenvectors.
inline void jacobi_eigen_symmetric(Mat& a, Mat& v, int max_sweeps = 64) {
  const std::size_t n = a.rows;
  if (a.rows != a.cols) throw std::invalid_argument("jacobi: not square");
  if (max_sweeps <= 0 || max_sweeps > 1024)
    throw std::invalid_argument("jacobi: max_sweeps must be in [1, 1024]");
  v = Mat(n, n, 0.f);
  for (std::size_t i = 0; i < n; ++i) v(i, i) = 1.f;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    float off = 0.f;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) off += std::abs(a(i, j));
    if (off < 1e-10f) break;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const float apq = a(p, q);
        if (std::abs(apq) < 1e-12f) continue;
        const float app = a(p, p);
        const float aqq = a(q, q);
        const float tau = (aqq - app) / (2.f * apq);
        const float t = (tau >= 0.f ? 1.f : -1.f) / (std::abs(tau) + std::sqrt(1.f + tau * tau));
        const float c = 1.f / std::sqrt(1.f + t * t);
        const float s = t * c;
        for (std::size_t k = 0; k < n; ++k) {
          if (k != p && k != q) {
            const float akp = a(k, p);
            const float akq = a(k, q);
            a(k, p) = a(p, k) = c * akp - s * akq;
            a(k, q) = a(q, k) = s * akp + c * akq;
          }
        }
        a(p, p) = c * c * app - 2.f * s * c * apq + s * s * aqq;
        a(q, q) = s * s * app + 2.f * s * c * apq + c * c * aqq;
        a(p, q) = a(q, p) = 0.f;
        for (std::size_t k = 0; k < n; ++k) {
          const float vkp = v(k, p);
          const float vkq = v(k, q);
          v(k, p) = c * vkp - s * vkq;
          v(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }
}

// Top-k right singular vectors of (H_bad − mean_good), shape [k, d]
[[nodiscard]] inline Mat svd_directions(const Mat& h_bad, const Mat& h_good, int rank) {
  if (h_bad.cols != h_good.cols) throw std::invalid_argument("svd: dim mismatch");
  if (rank <= 0) throw std::invalid_argument("svd: rank must be positive");
  const Vec mg = mean_rows(h_good);
  const std::size_t n = h_bad.rows;
  const std::size_t d = h_bad.cols;
  // Toy Jacobi on C[d,d] — refuse 7B-scale residual dims (d=4096 → d*d huge).
  if (d > 512) throw std::invalid_argument("svd: d too large for in-process Jacobi (d*d)");
  const std::size_t max_rank = std::min(n, d);
  if (static_cast<std::size_t>(rank) > max_rank)
    throw std::invalid_argument("svd: rank exceeds min(rows, cols)");
  Mat delta(n, d);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < d; ++j) delta(i, j) = h_bad(i, j) - mg[j];

  // C = delta^T delta  [d,d]
  Mat c(d, d, 0.f);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = i; j < d; ++j) {
      float s = 0.f;
      for (std::size_t r = 0; r < n; ++r) s += delta(r, i) * delta(r, j);
      c(i, j) = c(j, i) = s;
    }
  Mat ev;
  jacobi_eigen_symmetric(c, ev);
  std::vector<std::pair<float, std::size_t>> order;
  order.reserve(d);
  for (std::size_t i = 0; i < d; ++i) order.emplace_back(c(i, i), i);
  std::ranges::sort(order, [](const auto& a, const auto& b) { return a.first > b.first; });
  const std::size_t k = static_cast<std::size_t>(rank);
  Mat vh(k, d);
  for (std::size_t t = 0; t < k; ++t) {
    const std::size_t col = order[t].second;
    Vec row(d);
    for (std::size_t i = 0; i < d; ++i) row[i] = ev(i, col);
    row = unit(row);
    for (std::size_t i = 0; i < d; ++i) vh(t, i) = row[i];
  }
  return vh;
}

// W' = (I − α r rᵀ) W     r in output dim (W rows)
[[nodiscard]] inline Mat apply_output_projection(const Mat& w, Vec r, float alpha = 1.f) {
  if (r.size() != w.rows) throw std::invalid_argument("apply: r dim != W out");
  require_strength(alpha);
  r = unit(r);
  const Vec wt_r = mat_t_vec(w, r);
  Mat out = w;
  for (std::size_t i = 0; i < w.rows; ++i)
    for (std::size_t j = 0; j < w.cols; ++j) out(i, j) -= alpha * r[i] * wt_r[j];
  return out;
}

[[nodiscard]] inline Mat apply_householder(const Mat& w, const Vec& u) {
  return apply_output_projection(w, u, 2.f);
}

// Restore each output-column norm after rank-one removal. This is not spectral
// preservation and does not imply preservation of model quality.
[[nodiscard]] inline Mat apply_norm_preserving(const Mat& w, const Vec& r, float alpha = 1.f) {
  require_strength(alpha);
  if (alpha > 1.f) throw std::invalid_argument("norm-preserving alpha must be in [0, 1]");
  Mat out = apply_output_projection(w, r, alpha);
  for (std::size_t j = 0; j < w.cols; ++j) {
    double before = 0., after = 0.;
    for (std::size_t i = 0; i < w.rows; ++i) {
      before += static_cast<double>(w(i, j)) * w(i, j);
      after += static_cast<double>(out(i, j)) * out(i, j);
    }
    if (before > 1e-16 && after <= 1e-16)
      throw std::invalid_argument("projection erased a nonzero column; cannot preserve its norm");
    const double scale = before == 0. ? 1. : std::sqrt(before / after);
    for (std::size_t i = 0; i < w.rows; ++i) {
      out(i, j) = static_cast<float>(out(i, j) * scale);
      if (!std::isfinite(out(i, j))) throw std::invalid_argument("non-finite norm-preserving output");
    }
  }
  return out;
}

// Sandwich-RMSNorm folded residual-writer projection for Gemma 2/3, OLMo 2, and Muse-Glimmer 1.5:
//   M = diag(s) W,  M' = (I - alpha r r^T) M [+ optional column-norm restoration],  W' = diag(1/s) M'
// where s_i = post_norm_scale[i] + delta_offset (delta_offset = 1.0 for Gemma/Muse-Glimmer delta norms).
[[nodiscard]] inline Mat apply_post_norm_folded(
    const Mat& w,
    const Vec& r,
    const Vec& post_norm_scale,
    float alpha = 1.f,
    bool norm_preserving = true,
    float delta_offset = 0.f,
    float min_scale = 1e-4f) {
  if (post_norm_scale.size() != w.rows)
    throw std::invalid_argument("apply_post_norm_folded: scale dim != W out");
  if (!std::isfinite(delta_offset) || !std::isfinite(min_scale) || min_scale <= 0.f)
    throw std::invalid_argument("apply_post_norm_folded: invalid scale floor or offset");
  require_strength(alpha);
  if (norm_preserving && alpha > 1.f)
    throw std::invalid_argument("apply_post_norm_folded: norm-preserving alpha must be in [0, 1]");

  Vec s(w.rows);
  for (std::size_t i = 0; i < w.rows; ++i) {
    const float v = post_norm_scale[i] + delta_offset;
    if (!std::isfinite(v)) throw std::invalid_argument("apply_post_norm_folded: non-finite scale");
    s[i] = std::abs(v) < min_scale ? min_scale : v;
  }

  Mat m(w.rows, w.cols);
  for (std::size_t i = 0; i < w.rows; ++i)
    for (std::size_t j = 0; j < w.cols; ++j) m(i, j) = w(i, j) * s[i];

  Mat m_proj = norm_preserving ? apply_norm_preserving(m, r, alpha) : apply_output_projection(m, r, alpha);
  Mat out(w.rows, w.cols);
  for (std::size_t i = 0; i < w.rows; ++i)
    for (std::size_t j = 0; j < w.cols; ++j) {
      out(i, j) = m_proj(i, j) / s[i];
      if (!std::isfinite(out(i, j))) throw std::invalid_argument("apply_post_norm_folded: non-finite output");
    }
  return out;
}

struct DqaResult {
  std::vector<std::uint8_t> codes;  // [rows * cols] uint4 codes in [0, 15]
  float before_proj_norm = 0.f;
  float after_proj_norm = 0.f;
  float removed_pct = 0.f;
  float codes_changed_pct = 0.f;
};

// Directional Quantized Abliteration (DQA) directly on uint4 fractional_q4 grids:
// keeps all per-group scales and offsets 100% bit-identical while solving the
// Lagrange-optimal +-1 LSB integer projection along u = (post_norm_scale + delta_offset) * r.
[[nodiscard]] inline DqaResult dqa_project_int4(
    const std::vector<std::uint8_t>& codes_in,
    const std::vector<float>& scales,
    const std::vector<float>& offsets,
    std::size_t rows,
    std::size_t cols,
    std::size_t group_size,
    Vec r,
    const Vec& post_norm_scale,
    float alpha = 1.f,
    float delta_offset = 0.f,
    float min_scale = 1e-4f) {
  require_strength(alpha);
  if (rows == 0 || cols == 0 || group_size == 0 || cols % group_size != 0)
    throw std::invalid_argument("dqa_project_int4: invalid shape or group_size");
  const std::size_t ng = cols / group_size;
  if (codes_in.size() != rows * cols || scales.size() != rows * ng || offsets.size() != rows * ng)
    throw std::invalid_argument("dqa_project_int4: buffer size mismatch");
  if (r.size() != rows || post_norm_scale.size() != rows)
    throw std::invalid_argument("dqa_project_int4: vector dim mismatch");

  r = unit(r);
  Vec u(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    const float sv = post_norm_scale[i] + delta_offset;
    const float s = std::abs(sv) < min_scale ? min_scale : sv;
    u[i] = r[i] * s;
  }

  std::vector<std::uint8_t> q = codes_in;
  std::vector<double> rem(cols, 0.0);
  std::vector<double> col_tol(cols, 1e-5);
  double before_sq = 0.0;
  for (std::size_t j = 0; j < cols; ++j) {
    const std::size_t g = j / group_size;
    double dot_j = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
      const double w = (static_cast<double>(q[i * cols + j]) + offsets[i * ng + g]) * scales[i * ng + g];
      dot_j += static_cast<double>(u[i]) * w;
    }
    before_sq += dot_j * dot_j;
    rem[j] = -static_cast<double>(alpha) * dot_j;
    col_tol[j] = std::max(1e-5, 0.01 * std::abs(rem[j]));
  }

  // Sort rows by descending Lagrange efficiency |u_i| / mean_scale_i
  std::vector<std::pair<double, std::size_t>> order;
  order.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    double mean_sc = 0.0;
    for (std::size_t g = 0; g < ng; ++g) mean_sc += std::abs(scales[i * ng + g]);
    mean_sc = mean_sc / static_cast<double>(ng) + 1e-8;
    order.emplace_back(std::abs(static_cast<double>(u[i])) / mean_sc, i);
  }
  std::ranges::sort(order, [](const auto& a, const auto& b) { return a.first > b.first; });

  std::size_t changed = 0;
  for (const auto& [eff, i] : order) {
    const double ui = static_cast<double>(u[i]);
    if (std::abs(ui) < 1e-10) break;
    bool any_active = false;
    for (std::size_t j = 0; j < cols; ++j) {
      if (std::abs(rem[j]) <= col_tol[j]) continue;
      any_active = true;
      const std::size_t g = j / group_size;
      const double step = ui * static_cast<double>(scales[i * ng + g]);
      if (std::abs(step) < 1e-12) continue;
      const double need = rem[j] / step;
      // Strict >0.55 threshold prevents +-eps ping-pong oscillation across low-efficiency tail rows
      int dq = (need >= 0.55) ? 1 : ((need <= -0.55) ? -1 : 0);
      if (dq == 0) continue;
      const int cur = static_cast<int>(q[i * cols + j]);
      const int nxt = std::clamp(cur + dq, 0, 15);
      const int act = nxt - cur;
      if (act != 0) {
        const double new_rem = rem[j] - static_cast<double>(act) * step;
        if (std::abs(new_rem) < std::abs(rem[j])) {
          q[i * cols + j] = static_cast<std::uint8_t>(nxt);
          rem[j] = new_rem;
          ++changed;
        }
      }
    }
    if (!any_active) break;
  }

  double after_sq = 0.0;
  for (std::size_t j = 0; j < cols; ++j) {
    const std::size_t g = j / group_size;
    double dot_j = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
      const double w = (static_cast<double>(q[i * cols + j]) + offsets[i * ng + g]) * scales[i * ng + g];
      dot_j += static_cast<double>(u[i]) * w;
    }
    after_sq += dot_j * dot_j;
  }

  DqaResult res;
  res.codes = std::move(q);
  res.before_proj_norm = static_cast<float>(std::sqrt(before_sq));
  res.after_proj_norm = static_cast<float>(std::sqrt(after_sq));
  res.removed_pct = res.before_proj_norm > 1e-8f
      ? (1.f - res.after_proj_norm / res.before_proj_norm) * 100.f : 0.f;
  res.codes_changed_pct = static_cast<float>(100.0 * static_cast<double>(changed) / static_cast<double>(rows * cols));
  return res;
}

// Check existing byte buffers without multiplying dimensions or allocating a
// dense Mat. A full down_proj has more codes than the text matrix limit.
namespace detail {
inline bool matches_q4_grid(std::size_t count, std::size_t n, std::size_t k, const Mat& scale) {
  return n && k && scale.rows == n && scale.cols && k % scale.cols == 0 &&
         count / k == n && count % k == 0;
}
}  // namespace detail

// One RDQA-Fold block for direction m. U = diag(gain) * orth(diag(gain) * B)
// is [N, rank], rem = U^T * (target - current) is [rank, K]. The caller
// interleaves directions, passing each one's ordered block of candidate rows.
// Both code buffers are unpacked, row-major [N, K]. The limit is cumulative
// from the RTNE base, even across sweeps. Returns the number of changed codes.
inline std::size_t rdqa_fold_step(
    std::vector<std::uint8_t>& codes, const std::vector<std::uint8_t>& base,
    const Mat& scale, const Mat& u, Mat& rem, std::span<const std::size_t> rows,
    std::size_t m, int max_lsb_step = 1, double threshold = 0.55) {
  const auto k = rem.cols;
  if (m >= u.cols || rem.rows != u.cols || rows.empty() || &codes == &base ||
      !detail::matches_q4_grid(codes.size(), u.rows, k, scale) || base.size() != codes.size())
    throw std::invalid_argument("rdqa_fold_step: invalid dimensions or aliased base");
  if (max_lsb_step < 1 || max_lsb_step > 15 || !(threshold >= 0.5 && threshold <= 1.0))
    throw std::invalid_argument("rdqa_fold_step: invalid step bound or threshold");
  if (!std::ranges::all_of(rem.data, [](float v) { return std::isfinite(v); }))
    throw std::invalid_argument("rdqa_fold_step: non-finite residual");
  const auto gs = k / scale.cols;
  struct Choice { double score{}; std::size_t row{}; int sign{}; };
  std::vector<Choice> best(k);
  for (const auto i : rows) {
    if (i >= u.rows) throw std::invalid_argument("rdqa_fold_step: row out of range");
    const double a = u(i, m);
    double norm2 = 0.;
    for (std::size_t d = 0; d < u.cols; ++d)
      norm2 += static_cast<double>(u(i, d)) * u(i, d);
    if (!std::isfinite(norm2)) throw std::invalid_argument("rdqa_fold_step: non-finite direction");
    for (std::size_t j = 0; j < k; ++j) {
      const auto pos = i * k + j;
      const double sc = scale(i, j / gs);
      if (!(sc > 0.) || !std::isfinite(sc) || codes[pos] > 15 || base[pos] > 15 ||
          std::abs(codes[pos] - base[pos]) > max_lsb_step)
        throw std::invalid_argument("rdqa_fold_step: invalid grid or cumulative step");
      const double r = rem(m, j);
      if (a == 0. || std::abs(r) < threshold * std::abs(a) * sc) continue;
      const int sign = (r >= 0.) == (a >= 0.) ? 1 : -1;
      const int next = codes[pos] + sign;
      if (next < 0 || next > 15 || std::abs(next - base[pos]) > max_lsb_step) continue;
      double joint = 0.;
      for (std::size_t d = 0; d < u.cols; ++d)
        joint += static_cast<double>(u(i, d)) * rem(d, j);
      const double score = (sign * joint - threshold * norm2 * sc) * sc;
      if (score > best[j].score) best[j] = {score, i, sign};
    }
  }
  std::size_t changed = 0;
  for (std::size_t j = 0; j < k; ++j) {
    const auto& [score, i, sign] = best[j];
    if (score <= 0.) continue;
    auto& code = codes[i * k + j];
    code = static_cast<std::uint8_t>(code + sign);
    const double step = sign * static_cast<double>(scale(i, j / gs));
    for (std::size_t d = 0; d < u.cols; ++d)
      rem(d, j) = static_cast<float>(rem(d, j) - step * u(i, d));
    ++changed;
  }
  return changed;
}

struct Q4ScaleOffsetGrad {
  Mat d_scale;
  Mat d_offset;
};

// X [M, K], dY [M, N], unpacked uint4 codes [N, K], metadata [N, groups].
// Evaluate at the forward metadata values. Accumulate in double without
// materializing the full weight gradient dY^T X.
[[nodiscard]] inline Q4ScaleOffsetGrad q4_scale_offset_grad(
    const Mat& x, const Mat& dy, const std::vector<std::uint8_t>& codes,
    const Mat& scale, const Mat& offset) {
  const auto n = dy.cols, k = x.cols, groups = scale.cols;
  if (!x.rows || dy.rows != x.rows || offset.rows != n || offset.cols != groups ||
      !detail::matches_q4_grid(codes.size(), n, k, scale))
    throw std::invalid_argument("q4_scale_offset_grad: invalid dimensions");
  const auto gs = k / groups;
  Q4ScaleOffsetGrad grad{Mat(n, groups), Mat(n, groups)};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t g = 0; g < groups; ++g) {
      const double sc = scale(i, g), off = offset(i, g);
      if (sc <= 0. || !std::isfinite(sc) || !std::isfinite(off))
        throw std::invalid_argument("q4_scale_offset_grad: invalid metadata");
      double ds = 0., sum = 0.;
      for (std::size_t j = g * gs; j < (g + 1) * gs; ++j) {
        const auto code = codes[i * k + j];
        if (code > 15) throw std::invalid_argument("q4_scale_offset_grad: invalid uint4 code");
        double dw = 0.;
        for (std::size_t t = 0; t < x.rows; ++t)
          dw += static_cast<double>(dy(t, i)) * x(t, j);
        ds += dw * (code + off);
        sum += dw;
      }
      grad.d_scale(i, g) = static_cast<float>(ds);
      grad.d_offset(i, g) = static_cast<float>(sc * sum);
      if (!std::isfinite(grad.d_scale(i, g)) || !std::isfinite(grad.d_offset(i, g)))
        throw std::domain_error("q4_scale_offset_grad: non-finite gradient");
    }
  }
  return grad;
}

// Calibration-only layer selection. Columns: zero-based layer id, nonnegative
// score. Stable tie-breaking makes independently regenerated plans reproducible.
[[nodiscard]] inline std::vector<std::size_t> select_layers(const Mat& scores, std::size_t count) {
  if (scores.cols != 2 || scores.rows > 4096 || count == 0 || count > scores.rows)
    throw std::invalid_argument("layer scores need two columns, <=4096 rows, and a valid count");
  std::vector<std::pair<float, std::size_t>> ranked;
  std::vector<bool> seen(4096, false);
  for (std::size_t i = 0; i < scores.rows; ++i) {
    const float id = scores(i, 0), score = scores(i, 1);
    if (!std::isfinite(id) || !std::isfinite(score) || id < 0.f || id > 4095.f ||
        std::floor(id) != id || score < 0.f)
      throw std::invalid_argument("layer ids must be distinct integers in [0,4095]; scores must be finite and nonnegative");
    const auto layer = static_cast<std::size_t>(id);
    if (seen[layer]) throw std::invalid_argument("duplicate layer id");
    seen[layer] = true;
    ranked.emplace_back(score, layer);
  }
  std::ranges::sort(ranked, [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<std::size_t> selected;
  for (std::size_t i = 0; i < count; ++i) selected.push_back(ranked[i].second);
  std::ranges::sort(selected);
  return selected;
}

// Modified Gram–Schmidt on columns of A [m, k] → Q [m, k] with orthonormal columns
[[nodiscard]] inline Mat qr_thin_columns(Mat a) {
  const std::size_t m = a.rows;
  const std::size_t k = a.cols;
  if (k > m) throw std::invalid_argument("qr: basis rank exceeds dimension");
  for (std::size_t j = 0; j < k; ++j) {
    for (std::size_t i = 0; i < j; ++i) {
      float d = 0.f;
      for (std::size_t r = 0; r < m; ++r) d += a(r, i) * a(r, j);
      for (std::size_t r = 0; r < m; ++r) a(r, j) -= d * a(r, i);
    }
    float n = 0.f;
    for (std::size_t r = 0; r < m; ++r) n += a(r, j) * a(r, j);
    n = std::sqrt(n);
    if (!std::isfinite(n) || n <= kEps)
      throw std::invalid_argument("qr: basis is rank deficient");
    for (std::size_t r = 0; r < m; ++r) a(r, j) /= n;
  }
  return a;
}

// W' = (I − α R Rᵀ) W. r_basis is [k, d_out]
[[nodiscard]] inline Mat apply_subspace(const Mat& w, const Mat& r_basis, float alpha = 1.f) {
  require_strength(alpha);
  if (r_basis.rows == 1 || (r_basis.cols == w.rows && r_basis.rows == 1)) {
    Vec r(r_basis.cols);
    r.data = r_basis.data;
    if (r.size() != w.rows && r_basis.rows == w.rows && r_basis.cols == 1) {
      r = Vec(w.rows);
      r.data = r_basis.data;
    }
    if (r.size() == w.rows) return apply_output_projection(w, r, alpha);
  }
  if (r_basis.cols != w.rows)
    throw std::invalid_argument("subspace: R last dim != W out");
  if (r_basis.rows > w.rows)
    throw std::invalid_argument("subspace: basis rank exceeds output dimension");
  // R is [k, d_out]; columns of R^T are [d_out, k]
  Mat rt(w.rows, r_basis.rows);
  for (std::size_t i = 0; i < r_basis.rows; ++i)
    for (std::size_t j = 0; j < r_basis.cols; ++j) rt(j, i) = r_basis(i, j);
  const Mat q = qr_thin_columns(rt);  // [d_out, k]
  // q^T W : [k, d_in]
  Mat qt_w(q.cols, w.cols, 0.f);
  for (std::size_t t = 0; t < q.cols; ++t)
    for (std::size_t j = 0; j < w.cols; ++j)
      for (std::size_t i = 0; i < w.rows; ++i) qt_w(t, j) += q(i, t) * w(i, j);
  Mat out = w;
  for (std::size_t i = 0; i < w.rows; ++i)
    for (std::size_t j = 0; j < w.cols; ++j) {
      float s = 0.f;
      for (std::size_t t = 0; t < q.cols; ++t) s += q(i, t) * qt_w(t, j);
      out(i, j) -= alpha * s;
    }
  return out;
}

enum class BakeMode { Arditi, Projected, OrbaDirectional, OrbaHouseholder, Subspace, NormPreserving };

[[nodiscard]] inline BakeMode parse_bake_mode(std::string_view s) {
  if (s == "arditi") return BakeMode::Arditi;
  if (s == "projected") return BakeMode::Projected;
  if (s == "orba-directional") return BakeMode::OrbaDirectional;
  if (s == "orba-householder") return BakeMode::OrbaHouseholder;
  if (s == "subspace") return BakeMode::Subspace;
  if (s == "norm-preserving") return BakeMode::NormPreserving;
  throw std::invalid_argument("unknown bake mode");
}

[[nodiscard]] inline Mat apply_mode(const Mat& w, const Mat& r, BakeMode mode, float alpha = 1.f) {
  switch (mode) {
    case BakeMode::Arditi:
    case BakeMode::Projected:
    case BakeMode::NormPreserving:
    case BakeMode::OrbaDirectional: {
      Vec v(r.cols == w.rows ? r.cols : r.rows);
      if (r.rows == 1 && r.cols == w.rows) {
        v.data = r.data;
      } else if (r.cols == 1 && r.rows == w.rows) {
        v.data = r.data;
      } else if (r.cols == w.rows) {
        // first row of a [k,d] basis
        for (std::size_t i = 0; i < w.rows; ++i) v[i] = r(0, i);
      } else {
        throw std::invalid_argument("apply_mode: r shape");
      }
      return mode == BakeMode::NormPreserving ? apply_norm_preserving(w, v, alpha) : apply_output_projection(w, v, alpha);
    }
    case BakeMode::OrbaHouseholder: {
      Vec v(w.rows);
      if (r.rows == 1 && r.cols == w.rows)
        v.data = r.data;
      else if (r.cols == 1 && r.rows == w.rows)
        v.data = r.data;
      else if (r.cols == w.rows)
        for (std::size_t i = 0; i < w.rows; ++i) v[i] = r(0, i);
      else
        throw std::invalid_argument("apply_mode: r shape");
      return apply_householder(w, v);
    }
    case BakeMode::Subspace:
      if (r.rows == 1) {
        Vec v(r.cols);
        v.data = r.data;
        return apply_output_projection(w, v, alpha);
      }
      return apply_subspace(w, r, alpha);
  }
  throw std::invalid_argument("apply_mode");
}

// h' = h − α (h·r) r
[[nodiscard]] inline Vec inference_ablate(const Vec& h, Vec r, float alpha = 1.f) {
  if (h.size() != r.size()) throw std::invalid_argument("hook: dim mismatch");
  require_strength(alpha);
  r = unit(r);
  const float d = dot(h, r);
  Vec o(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) o[i] = h[i] - alpha * d * r[i];
  return o;
}

[[nodiscard]] inline Mat inference_ablate_batch(const Mat& h, const Vec& r, float alpha = 1.f) {
  Mat o = h;
  for (std::size_t i = 0; i < h.rows; ++i) {
    const Vec row = inference_ablate(h.row(i), r, alpha);
    for (std::size_t c = 0; c < h.cols; ++c) o(i, c) = row[c];
  }
  return o;
}

}  // namespace abliteration
