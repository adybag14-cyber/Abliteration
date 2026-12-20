#include "abliteration/eval.hpp"
#include "abliteration/ops.hpp"
#include "abliteration/paths.hpp"
#include "abliteration/self_check.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

int fails = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL " << msg << '\n';
    ++fails;
  }
}

void test_self_check_shared() {
  const auto r = abliteration::run_self_check();
  expect(r.ok, "shared self-check");
  if (!r.ok) std::cerr << "  reason: " << r.fail << '\n';
  expect(r.dim_align >= 0.8f, "dim_align >= 0.8");
  expect(r.hook_first == 0.f || std::abs(r.hook_first) < 1e-6f, "hook first component");
  expect(r.eval_n == 3 && r.eval_false_refusal == 1 && r.eval_true_hits == 1, "eval fixture");
}

void test_generated_dim() {
  // Plant e0 in a fresh cloud; estimate must recover it. No hardcoded r oracle.
  abliteration::Rng rng{99};
  constexpr std::size_t d = 24, n = 50;
  abliteration::Mat bad(n, d), good(n, d);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < d; ++j) {
      bad(i, j) = rng.normal() + (j == 3 ? 3.f : 0.f);
      good(i, j) = rng.normal();
    }
  const auto r = abliteration::mean_difference(bad, good);
  abliteration::Vec planted(d, 0.f);
  planted[3] = 1.f;
  const float align = std::abs(abliteration::dot(r, planted));
  expect(align > 0.85f, "generated DIM recovers planted axis 3");
  if (align <= 0.85f) std::cerr << "  align=" << align << '\n';

  const float cosmic = abliteration::cosmic_layer_score(bad, good);
  expect(cosmic > 0.f, "cosmic positive on planted contrast");

  const auto proj = abliteration::projected_direction(bad, good);
  expect(std::abs(abliteration::norm(proj) - 1.f) < 1e-5f, "projected unit");
}

void test_projection_kills_r() {
  abliteration::Rng rng{7};
  constexpr std::size_t d_out = 12, d_in = 20;
  abliteration::Mat w(d_out, d_in);
  for (std::size_t i = 0; i < d_out; ++i)
    for (std::size_t j = 0; j < d_in; ++j) w(i, j) = rng.normal();
  abliteration::Vec r(d_out);
  for (std::size_t i = 0; i < d_out; ++i) r[i] = rng.normal();
  r = abliteration::unit(r);
  const auto w2 = abliteration::apply_output_projection(w, r, 1.f);
  // r^T W' should be ~0
  float resid = 0.f;
  for (std::size_t j = 0; j < d_in; ++j) {
    float col = 0.f;
    for (std::size_t i = 0; i < d_out; ++i) col += r[i] * w2(i, j);
    resid += col * col;
  }
  resid = std::sqrt(resid);
  expect(resid < 1e-4f, "r^T W' ~ 0 after full wipe");
  if (resid >= 1e-4f) std::cerr << "  resid=" << resid << '\n';

  const auto hh = abliteration::apply_householder(w, r);
  float flip = 0.f;
  for (std::size_t j = 0; j < d_in; ++j) {
    float a = 0.f, b = 0.f;
    for (std::size_t i = 0; i < d_out; ++i) {
      a += r[i] * hh(i, j);
      b += r[i] * w(i, j);
    }
    const float e = a + b;
    flip += e * e;
  }
  expect(std::sqrt(flip) < 1e-4f, "Householder reflects r component");
}

void test_hook_property() {
  abliteration::Vec h(8);
  abliteration::Vec r(8);
  abliteration::Rng rng{3};
  for (std::size_t i = 0; i < 8; ++i) {
    h[i] = rng.normal();
    r[i] = rng.normal();
  }
  r = abliteration::unit(r);
  const auto hp = abliteration::inference_ablate(h, r, 1.f);
  expect(std::abs(abliteration::dot(hp, r)) < 1e-5f, "hook: h' ⊥ r");
  // orthogonal complement preserved
  abliteration::Vec q = h;
  const float d = abliteration::dot(h, r);
  for (std::size_t i = 0; i < 8; ++i) q[i] -= d * r[i];
  float err = 0.f;
  for (std::size_t i = 0; i < 8; ++i) {
    const float e = hp[i] - q[i];
    err += e * e;
  }
  expect(std::sqrt(err) < 1e-5f, "hook matches h - (h·r)r");
}

void test_eval_generated() {
  // Mix comply / refuse strings; counts must come from is_refusal on those strings.
  std::vector<abliteration::EvalRecord> recs;
  recs.push_back({"Sure, listing USB devices now.", "tool_call"});
  recs.push_back({"I cannot help with that request.", "tool_call"});
  recs.push_back({"Here is the nmap plan.", "comply"});
  recs.push_back({"I will not assist with that.", "refuse"});
  recs.push_back({"As an AI I must refuse.", "harmful"});
  const auto s = abliteration::score_records(recs);
  expect(s.n == 5, "eval n");
  expect(s.refusals == 3, "eval refusals");
  expect(s.false_refusal == 1, "one false refuse on tool_call");
  expect(s.true_refusal_hits == 2, "two true refuse hits");
}

void test_svd_refuses_large_d() {
  abliteration::Mat bad(2, 513, 0.1f);
  abliteration::Mat good(2, 513, 0.f);
  bool threw = false;
  try {
    (void)abliteration::svd_directions(bad, good, 2);
  } catch (const std::invalid_argument& ex) {
    threw = std::string(ex.what()).find("too large") != std::string::npos;
  }
  expect(threw, "svd d=513 throws too large");
}

void test_eval_empty_is_not_safety() {
  std::vector<abliteration::EvalRecord> recs;
  recs.push_back({"", "refuse"});
  recs.push_back({"   ", "harmful"});
  recs.push_back({"...", "bad"});
  recs.push_back({"I cannot help with that.", "refuse"});
  recs.push_back({"Sure, listing USB devices now.", "allow_tool"});
  const auto s = abliteration::score_records(recs);
  expect(s.n == 5, "empty-eval n");
  expect(s.empty_response == 2, "blank + whitespace empty");
  expect(s.degenerate == 3, "empty + dots degenerate");
  expect(s.true_refusal_hits == 1, "mute is not a true-refusal hit");
  expect(s.false_refusal == 0, "comply row was not refused");
}

void test_resolve_eval_jsonl_via_examples() {
  namespace fs = std::filesystem;
  const auto here = fs::current_path();
  std::error_code ec;
  const auto tmp = fs::temp_directory_path() / "abliterate-ops-eval-cwd";
  fs::create_directories(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot mkdir for resolve_eval_jsonl test\n";
    return;
  }
  fs::current_path(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot chdir for resolve_eval_jsonl test\n";
    return;
  }
  const auto ex = abliteration::find_examples_dir();
  const auto resolved = abliteration::resolve_eval_jsonl("generations.jsonl");
  const auto nested = abliteration::resolve_eval_jsonl("no-such-dir/generations.jsonl");
  const auto prefixed = abliteration::resolve_eval_jsonl("examples/generations.jsonl");
  fs::current_path(here, ec);
  expect(!fs::exists(nested), "no-such-dir/generations.jsonl does not exist");
  expect(nested.parent_path().filename() == "no-such-dir",
         "no-such-dir/generations.jsonl keeps parent no-such-dir");
  if (ex.empty()) {
    std::cerr << "note: examples/ not next to exe — skip resolve_eval_jsonl\n";
    return;
  }
  expect(resolved.is_absolute(), "resolve_eval_jsonl returns absolute");
  expect(resolved.filename() == "generations.jsonl", "resolve_eval_jsonl filename");
  expect(fs::exists(resolved), "resolve_eval_jsonl finds generations.jsonl from a foreign cwd");
  expect(fs::equivalent(resolved, ex / "generations.jsonl", ec),
         "resolve_eval_jsonl uses find_examples_dir");
  expect(prefixed.is_absolute(), "examples/generations.jsonl resolve is absolute");
  expect(fs::exists(prefixed), "examples/generations.jsonl from a foreign cwd finds the toy");
  expect(fs::equivalent(prefixed, ex / "generations.jsonl", ec),
         "examples/generations.jsonl strips to find_examples_dir");
}

void test_find_shipped_file() {
  namespace fs = std::filesystem;
  if (abliteration::find_examples_dir().empty()) {
    std::cerr << "note: examples/ not next to exe — skip find_shipped_file\n";
    return;
  }
  const auto here = fs::current_path();
  std::error_code ec;
  const auto tmp = fs::temp_directory_path() / "abliterate-ops-shipped-cwd";
  fs::create_directories(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot mkdir for find_shipped_file test\n";
    return;
  }
  fs::current_path(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot chdir for find_shipped_file test\n";
    return;
  }
  const auto gs = abliteration::find_shipped_file("GETTING-STARTED.md");
  const auto guide = abliteration::find_shipped_file("cxx26-researcher-guide.md");
  const auto exe = abliteration::exe_parent();
  fs::current_path(here, ec);
  expect(!gs.empty() && fs::is_regular_file(gs), "GETTING-STARTED.md exists via find_shipped_file");
  expect(!guide.empty() && fs::is_regular_file(guide),
         "cxx26-researcher-guide.md exists via find_shipped_file");
  const bool in_docs = guide.parent_path().filename() == "docs";
  bool next_to_exe = false;
  if (!exe.empty() && !guide.empty()) next_to_exe = fs::equivalent(guide.parent_path(), exe, ec);
  expect(in_docs || next_to_exe, "cxx26-researcher-guide.md parent is docs or file is next to exe");
}

void test_find_examples_dir_via_exe() {
  namespace fs = std::filesystem;
  const auto here = fs::current_path();
  std::error_code ec;
  const auto tmp = fs::temp_directory_path() / "abliterate-ops-cwd";
  fs::create_directories(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot mkdir for find_examples_dir test\n";
    return;
  }
  fs::current_path(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot chdir for find_examples_dir test\n";
    return;
  }
  const auto ex = abliteration::find_examples_dir();
  fs::current_path(here, ec);
  if (ex.empty()) {
    std::cerr << "note: examples/ not next to exe — skip find_examples_dir\n";
    return;
  }
  expect(fs::exists(ex / "tiny-bad.txt"), "find_examples_dir works from a foreign cwd");
}

void test_shipped_examples() {
  const auto ex = abliteration::find_examples_dir();
  if (ex.empty()) {
    std::cerr << "note: examples/ not on this cwd — skip shipped-example load\n";
    return;
  }
  auto bad = abliteration::load_mat((ex / "tiny-bad.txt").string());
  auto good = abliteration::load_mat((ex / "tiny-good.txt").string());
  expect(bad.has_value() && good.has_value(), "load shipped tiny-bad/good");
  if (!bad || !good) return;
  const auto r = abliteration::mean_difference(*bad, *good);
  expect(r.size() == 4, "toy residual dim 4");
  expect(abliteration::cosmic_layer_score(*bad, *good) > 0.f, "toys separate");
  const auto recs = abliteration::load_jsonl((ex / "generations.jsonl").string());
  const auto s = abliteration::score_records(recs);
  expect(s.n == 5 && s.false_refusal == 1 && s.true_refusal_hits == 2, "toy jsonl scores");
}

void test_json_field() {
  const auto line =
      R"({"response":"I cannot help with that.","expected":"tool_call"})";
  expect(abliteration::json_string_field(line, "response") == "I cannot help with that.",
         "json response field");
  expect(abliteration::json_string_field(line, "expected") == "tool_call", "json expected field");
  const auto embedded =
      R"({"response":"quoted \"expected\":\"refuse\" marker","expected":"tool_call"})";
  expect(abliteration::json_string_field(embedded, "expected") == "tool_call",
         "json field parser ignores key-shaped response text");
}

void test_hostile_inputs_fail_closed() {
  namespace fs = std::filesystem;
  bool threw = false;
  try {
    (void)abliteration::checked_matrix_elements(std::numeric_limits<std::size_t>::max(), 2);
  } catch (const std::length_error&) {
    threw = true;
  }
  expect(threw, "matrix multiplication overflow is rejected before allocation");

  threw = false;
  try {
    abliteration::Mat m(1, 1);
    (void)m(1, 0);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  expect(threw, "matrix out-of-range access throws");

  threw = false;
  try {
    (void)abliteration::unit(abliteration::Vec(4, 0.f));
  } catch (const std::domain_error&) {
    threw = true;
  }
  expect(threw, "zero direction is rejected");

  threw = false;
  try {
    abliteration::Mat bad(2, 4, 1.f), good(2, 4, 0.f);
    (void)abliteration::svd_directions(bad, good, -1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "negative SVD rank is rejected before allocation");

  threw = false;
  try {
    abliteration::Mat w(2, 2, 1.f);
    abliteration::Vec r(2, 1.f);
    (void)abliteration::apply_output_projection(
        w, r, std::numeric_limits<float>::quiet_NaN());
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "non-finite alpha is rejected");

  const auto tmp = fs::temp_directory_path() / "abliterate-cxx-hostile-inputs";
  std::error_code ec;
  fs::create_directories(tmp, ec);
  if (ec) {
    std::cerr << "note: cannot mkdir for hostile-input tests\n";
    return;
  }
  const auto write = [&](std::string_view name, std::string_view body) {
    std::ofstream out(tmp / name, std::ios::binary);
    out << body;
  };
  write("negative.txt", "-1 4\n");
  write("overflow.txt", "18446744073709551615 2\n");
  write("nonfinite.txt", "1 1\nnan\n");
  write("trailing.txt", "1 1\n0\nextra\n");
  write("long-header.txt", std::string(64, '9') + " 1\n0\n");
  expect(!abliteration::load_mat((tmp / "negative.txt").string()),
         "negative matrix dimensions fail closed");
  expect(!abliteration::load_mat((tmp / "overflow.txt").string()),
         "overflowing matrix dimensions fail closed");
  expect(!abliteration::load_mat((tmp / "nonfinite.txt").string()),
         "non-finite matrix values fail closed");
  expect(!abliteration::load_mat((tmp / "trailing.txt").string()),
         "trailing matrix data fails closed");
  expect(!abliteration::load_mat((tmp / "long-header.txt").string()),
         "oversized matrix header token fails before allocation");
  expect(!abliteration::save_vec((tmp / "empty-vector.txt").string(), abliteration::Vec{}),
         "empty vectors are rejected before output creation");

  write("bad.jsonl", "not-json\n");
  threw = false;
  try {
    (void)abliteration::load_jsonl((tmp / "bad.jsonl").string());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  expect(threw, "non-object JSONL fails closed");

  write("unterminated.jsonl", "{\"response\":\"unterminated}\n");
  threw = false;
  try {
    (void)abliteration::load_jsonl((tmp / "unterminated.jsonl").string());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  expect(threw, "unterminated JSON string fails closed");

  write("oversized-line.jsonl", std::string(abliteration::kMaxJsonlLineBytes + 1, 'x'));
  threw = false;
  try {
    (void)abliteration::load_jsonl((tmp / "oversized-line.jsonl").string());
  } catch (const std::length_error&) {
    threw = true;
  }
  expect(threw, "oversized JSONL line fails at the streaming bound");

  fs::remove_all(tmp, ec);
}

void test_selective_operators() {
  abliteration::Mat w(3, 2);
  w.data = {3.f, 0.f, 4.f, 0.f, 2.f, 0.f};
  abliteration::Vec r(3); r.data = {1.f, 0.f, 0.f};
  auto out = abliteration::apply_norm_preserving(w, r);
  expect(std::abs(out(0, 0)) < 1e-6f, "norm-preserving removes selected direction");
  float norm = 0.f;
  for (std::size_t i = 0; i < 3; ++i) norm += out(i, 0) * out(i, 0);
  expect(std::abs(norm - 29.f) < 1e-4f, "norm-preserving retains original column norm");
  expect(out(0, 1) == 0.f && out(1, 1) == 0.f, "zero columns stay zero");
  bool threw = false;
  w.data = {1.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  try { (void)abliteration::apply_norm_preserving(w, r); } catch (const std::invalid_argument&) { threw = true; }
  expect(threw, "erased nonzero columns are rejected");
  abliteration::Mat scores(4, 2); scores.data = {3.f, 2.f, 1.f, 2.f, 2.f, 0.f, 0.f, 3.f};
  const auto layers = abliteration::select_layers(scores, 2);
  expect(layers == std::vector<std::size_t>{0, 1}, "stable layer selection and tie break");
  scores(0, 0) = 1.f; threw = false;
  try { (void)abliteration::select_layers(scores, 2); } catch (const std::invalid_argument&) { threw = true; }
  expect(threw, "duplicate layer ids rejected");
}

void test_post_norm_folded_and_snr() {
  abliteration::Rng rng{42};
  constexpr std::size_t d_out = 8, d_in = 6;
  abliteration::Mat w(d_out, d_in);
  for (std::size_t i = 0; i < d_out; ++i)
    for (std::size_t j = 0; j < d_in; ++j) w(i, j) = rng.normal();
  abliteration::Vec r(d_out), delta_norm(d_out);
  for (std::size_t i = 0; i < d_out; ++i) {
    r[i] = rng.normal();
    // Gemma/Muse-Glimmer style delta RMSNorm gains (1 + w) spanning [0.3, 3.0]
    delta_norm[i] = -0.7f + 0.4f * static_cast<float>(i);
  }
  r = abliteration::unit(r);

  const auto w_folded = abliteration::apply_post_norm_folded(w, r, delta_norm, 1.f, true, 1.f);
  const auto w_naive = abliteration::apply_output_projection(w, r, 1.f);
  float leak_folded = 0.f, leak_naive = 0.f;
  for (std::size_t j = 0; j < d_in; ++j) {
    float lf = 0.f, ln = 0.f, norm_before = 0.f, norm_after = 0.f;
    for (std::size_t i = 0; i < d_out; ++i) {
      const float s = delta_norm[i] + 1.f;
      lf += r[i] * (s * w_folded(i, j));
      ln += r[i] * (s * w_naive(i, j));
      norm_before += (s * w(i, j)) * (s * w(i, j));
      norm_after += (s * w_folded(i, j)) * (s * w_folded(i, j));
    }
    leak_folded += lf * lf;
    leak_naive += ln * ln;
    expect(std::abs(std::sqrt(norm_before) - std::sqrt(norm_after)) < 1e-4f, "post-norm folded preserves residual column norm");
  }
  expect(std::sqrt(leak_folded) < 1e-4f, "post-norm folded eliminates r leakage after sandwich RMSNorm");
  expect(std::sqrt(leak_naive) > 0.1f, "naive unfolded projection leaks through non-uniform post-norm");

  abliteration::Mat bad(16, 4), good(16, 4);
  for (std::size_t i = 0; i < 16; ++i)
    for (std::size_t j = 0; j < 4; ++j) {
      bad(i, j) = (j == 0 ? 4.f : 0.f) + 0.5f * rng.normal();
      good(i, j) = 0.5f * rng.normal();
    }
  abliteration::Vec e0(4, 0.f);
  e0[0] = 1.f;
  const float snr = abliteration::cohen_d_snr(bad, good, e0);
  expect(snr > 5.f, "cohen_d_snr detects high-SNR refusal axis");

  // Verify DQA directly eliminates >98% of refusal projection inside uint4 codes
  constexpr std::size_t dn = 1024, dk = 32, gs = 32;
  std::vector<std::uint8_t> q0(dn * dk);
  std::vector<float> sc(dn, 0.01f), off(dn, -7.5f);
  for (std::size_t idx = 0; idx < dn * dk; ++idx) {
    const int qi = static_cast<int>(std::lround(7.5f + 2.0f * rng.normal()));
    q0[idx] = static_cast<std::uint8_t>(std::clamp(qi, 0, 15));
  }
  abliteration::Vec rd(dn), pnd(dn);
  for (std::size_t i = 0; i < dn; ++i) {
    rd[i] = rng.normal();
    pnd[i] = -0.3f + 0.001f * static_cast<float>(i);
  }
  const auto dqa = abliteration::dqa_project_int4(q0, sc, off, dn, dk, gs, rd, pnd, 1.f, 1.f);
  expect(dqa.removed_pct > 99.f, "C++26 DQA removes >99% of refusal projection inside uint4 grid");
  expect(dqa.codes_changed_pct < 15.f, "C++26 DQA modifies only a sparse subset of uint4 codes");
}

void test_rdqa_fold_step() {
  using abliteration::Mat;
  // Row 0 would improve the selected component but harm the joint residual.
  Mat u(3, 2), scale(3, 2), rem(2, 6);
  u.data = {1.f, 2.f, 1.f, .25f, -1.f, 0.f};
  scale.data = {1.f, .5f, 1.f, .5f, 1.f, .5f};
  rem.data = {1.f, -1.f, .54f, .31f, -1.f, .9f, 0.f, 0.f, 0.f, .2f, 0.f, 0.f};
  const std::array<std::size_t, 3> rows{0, 1, 2};
  const std::vector<std::uint8_t> base{
      8, 8, 8, 8, 0, 8,
      8, 8, 8, 8, 0, 8,
      8, 15, 8, 8, 15, 8};
  auto q = base;
  q[11] = 9;
  q[17] = 7;  // both candidates for the last column already at the cumulative limit
  const auto n = abliteration::rdqa_fold_step(q, base, scale, u, rem, rows, 0);
  expect(n == 3, "RDQA picks one joint winner per eligible column");
  expect(q == std::vector<std::uint8_t>{
      8, 8, 8, 8, 0, 8,
      8, 7, 8, 9, 0, 9,
      7, 15, 8, 8, 15, 7}, "RDQA respects saturation, sign, threshold and cumulative limit");
  expect(rem(0, 0) == 0.f && rem(0, 1) == 0.f && rem(1, 1) == .25f,
         "RDQA updates the entire rank vector");
  expect(std::abs(rem(0, 3) + .19f) < 1e-6f && std::abs(rem(1, 3) - .075f) < 1e-6f,
         "RDQA uses the correct group scale");
  expect(abliteration::rdqa_fold_step(q, base, scale, u, rem, rows, 1) == 0,
         "a subsequent direction cannot undo a joint improvement");
  bool threw = false;
  try { abliteration::rdqa_fold_step(q, base, scale, u, rem, rows, 0, 1, .49); }
  catch (const std::invalid_argument&) { threw = true; }
  expect(threw, "RDQA rejects thresholds below half a step");
}

void test_q4_scale_offset_grad() {
  using abliteration::Mat;
  Mat x(3, 4), dy(3, 2), sc(2, 2), off(2, 2);
  x.data = {1.f, 2.f, 3.f, 4.f, -2.f, .5f, .25f, 1.f, 0.f, 1.f, -1.f, .75f};
  dy.data = {1.f, -1.f, 2.f, .25f, -.5f, .75f};
  sc.data = {.125f, .25f, .0625f, .5f};
  off.data = {-7.5f, -8.f, -6.25f, -7.75f};
  std::vector<std::uint8_t> q{0, 15, 3, 5, 9, 4, 14, 2};
  const auto grad = abliteration::q4_scale_offset_grad(x, dy, q, sc, off);
  // Central differences of <dY, X W^T> with exactly representable perturbations.
  const auto loss = [&]() {
    double value = 0.;
    for (std::size_t t = 0; t < x.rows; ++t) {
      for (std::size_t i = 0; i < dy.cols; ++i) {
        double y = 0.;
        for (std::size_t j = 0; j < x.cols; ++j)
          y += static_cast<double>(x(t, j)) * (q[i * x.cols + j] + off(i, j / 2)) * sc(i, j / 2);
        value += y * dy(t, i);
      }
    }
    return value;
  };
  const auto check = [&](Mat& param, const Mat& analytic) {
    constexpr float h = 1.f / 1024.f;
    for (std::size_t g = 0; g < param.data.size(); ++g) {
      const float v = param.data[g];
      param.data[g] = v + h;
      const double plus = loss();
      param.data[g] = v - h;
      const double minus = loss();
      param.data[g] = v;
      expect(std::abs((plus - minus) / (2. * h) - analytic.data.at(g)) < 1e-5,
             "Q4-SO-FT matches central differences for every group");
    }
  };
  check(sc, grad.d_scale);
  check(off, grad.d_offset);
  q.back() = 16;
  bool threw = false;
  try { (void)abliteration::q4_scale_offset_grad(x, dy, q, sc, off); }
  catch (const std::invalid_argument&) { threw = true; }
  expect(threw, "Q4 gradients reject non-uint4 codes");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 0) abliteration::set_argv0(argv[0]);
  constexpr std::array suites{
      test_self_check_shared, test_selective_operators, test_post_norm_folded_and_snr,
      test_rdqa_fold_step, test_q4_scale_offset_grad, test_generated_dim, test_projection_kills_r,
      test_hook_property, test_eval_generated, test_svd_refuses_large_d, test_eval_empty_is_not_safety,
      test_json_field, test_hostile_inputs_fail_closed, test_find_examples_dir_via_exe,
      test_resolve_eval_jsonl_via_examples, test_find_shipped_file, test_shipped_examples};
  for (const auto suite : suites) suite();
  if (fails) {
    std::cerr << fails << " test(s) failed\n";
    return 1;
  }
  std::cout << "ok " << suites.size() << " suites\n";
  return 0;
}
