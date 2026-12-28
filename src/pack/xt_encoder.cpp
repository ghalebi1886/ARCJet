#include "arcjet/xt_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>
#include <utility>

#include "arcjet/ldlq.h"

namespace arcjet::pack {
namespace {

uint32_t load_u32_le(const uint8_t* p) noexcept {
  uint32_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void store_u32_le(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

uint16_t load_u16_le(const uint8_t* p) noexcept {
  uint16_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void store_u16_le(uint8_t* p, uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

// Python-compatible floor division & remainder (`divmod(num, den)` with `den > 0`).
std::pair<int, int> floor_divmod(int num, int den) noexcept {
  const int rem = ((num % den) + den) % den;
  const int quot = (num - rem) / den;
  return {quot, rem};
}

struct BitRef {
  uint8_t a = 0;
  uint8_t b = 0;
  int8_t g = 0;

  bool operator<(const BitRef& o) const noexcept {
    return std::tie(a, b, g) < std::tie(o.a, o.b, o.g);
  }
  bool operator==(const BitRef& o) const noexcept {
    return a == o.a && b == o.b && g == o.g;
  }
};

using BitXorExpr = std::vector<BitRef>;

BitXorExpr xor_bit_sets(const BitXorExpr& lhs, const BitXorExpr& rhs) {
  BitXorExpr out;
  out.reserve(lhs.size() + rhs.size());
  size_t i = 0;
  size_t j = 0;
  while (i < lhs.size() && j < rhs.size()) {
    if (lhs[i] < rhs[j]) {
      out.push_back(lhs[i++]);
    } else if (rhs[j] < lhs[i]) {
      out.push_back(rhs[j++]);
    } else {
      ++i;
      ++j;
    }
  }
  while (i < lhs.size()) out.push_back(lhs[i++]);
  while (j < rhs.size()) out.push_back(rhs[j++]);
  return out;
}

XtTrellisTables build_xt_trellis(xt::XtRate rate) {
  const auto& spec = xt::xt_rate_spec(rate);
  XtTrellisTables t{};
  t.rate = rate;
  t.q_dwords = spec.q_dwords;
  t.p_dwords = spec.p_dwords;
  t.lane_bits = spec.lane_bits;
  t.lanes_per_dword = spec.lanes_per_dword;
  t.ring_cols = spec.ring_cols;
  t.zero_point = spec.zero_point;
  t.opt_u = spec.opt_u;

  const int P = static_cast<int>(t.p_dwords);
  const int lw = static_cast<int>(t.lane_bits);

  auto raw_lane = [&](uint8_t a) {
    std::vector<BitXorExpr> bits(static_cast<size_t>(lw));
    for (int b = 0; b < lw; ++b) {
      bits[static_cast<size_t>(b)] = {BitRef{a, static_cast<uint8_t>(b), 0}};
    }
    return bits;
  };

  auto rol_lane = [&](const std::vector<BitXorExpr>& f, int r) {
    std::vector<BitXorExpr> out(static_cast<size_t>(lw));
    for (int q = 0; q < lw; ++q) {
      const auto [d, b] = floor_divmod(q - r, lw);
      BitXorExpr s;
      for (const auto& br : f[static_cast<size_t>(b)]) {
        s.push_back(BitRef{br.a, br.b, static_cast<int8_t>(br.g - d)});
      }
      std::sort(s.begin(), s.end());
      out[static_cast<size_t>(q)] = std::move(s);
    }
    return out;
  };

  struct PhaseField {
    uint8_t mask = 0;
    std::vector<BitXorExpr> bit_exprs;
  };
  std::vector<std::array<PhaseField, 2>> ph(static_cast<size_t>(P));
  for (int j = 0; j < P; ++j) {
    for (size_t fld = 0; fld < 2u; ++fld) {
      const auto& fs = spec.phases[static_cast<size_t>(j)][fld];
      std::vector<BitXorExpr> z(static_cast<size_t>(lw));
      for (uint8_t ti = 0; ti < fs.num_terms; ++ti) {
        const auto term = fs.terms[ti];
        const auto rotated = rol_lane(raw_lane(term.dword), static_cast<int>(term.rot));
        for (int q = 0; q < lw; ++q) {
          z[static_cast<size_t>(q)] =
              xor_bit_sets(z[static_cast<size_t>(q)], rotated[static_cast<size_t>(q)]);
        }
      }
      ph[static_cast<size_t>(j)][fld] = PhaseField{fs.mask, std::move(z)};
    }
  }

  using Key = std::pair<uint8_t, uint8_t>;
  std::map<Key, std::set<int>> uses;
  for (int j = 0; j < P; ++j) {
    for (size_t fld = 0; fld < 2u; ++fld) {
      const auto& pf = ph[static_cast<size_t>(j)][fld];
      for (int q = 0; q < lw; ++q) {
        if (((pf.mask >> q) & 1u) != 0u) {
          for (const auto& br : pf.bit_exprs[static_cast<size_t>(q)]) {
            uses[{br.a, br.b}].insert(j + P * static_cast<int>(br.g));
          }
        }
      }
    }
  }

  std::map<Key, int> fi;
  std::map<Key, int> la;
  for (const auto& [k, times] : uses) {
    fi[k] = *times.begin();
    la[k] = *times.rbegin();
  }

  auto live_at = [&](int step_t) {
    std::vector<BitRef> lv;
    for (const auto& [k, _] : uses) {
      for (int g = -4; g < 8; ++g) {
        if (fi[k] - P * g < step_t && step_t <= la[k] - P * g) {
          lv.push_back(BitRef{k.first, k.second, static_cast<int8_t>(g)});
        }
      }
    }
    std::sort(lv.begin(), lv.end());
    return lv;
  };

  std::vector<std::vector<BitRef>> lv(static_cast<size_t>(P + 1));
  for (int step_t = 0; step_t <= P; ++step_t) {
    lv[static_cast<size_t>(step_t)] = live_at(step_t);
  }

  t.sin_bits.resize(static_cast<size_t>(P));
  t.lw_bits.resize(static_cast<size_t>(P));
  t.so_bits.resize(static_cast<size_t>(P));
  t.phase_edge_offset.resize(static_cast<size_t>(P + 1), 0u);
  t.bwd_phase_offset.resize(static_cast<size_t>(P + 1), 0u);

  double sum_phase_v2 = 0.0;
  for (int j = 0; j < P; ++j) {
    const auto& st = lv[static_cast<size_t>(j)];
    const auto& nx = lv[static_cast<size_t>(j + 1)];
    std::vector<BitRef> nw;
    for (const auto& [k, _] : uses) {
      for (int g = -4; g < 8; ++g) {
        if (fi[k] - P * g == j) {
          nw.push_back(BitRef{k.first, k.second, static_cast<int8_t>(g)});
        }
      }
    }

    std::set<BitRef> keep(nx.begin(), nx.end());
    std::set<BitRef> union_set(st.begin(), st.end());
    union_set.insert(nw.begin(), nw.end());

    std::vector<BitRef> order = nx;
    for (const auto& z : union_set) {
      if (keep.find(z) == keep.end()) order.push_back(z);
    }

    std::map<BitRef, uint8_t> pos;
    for (size_t i = 0; i < order.size(); ++i) {
      pos[order[i]] = static_cast<uint8_t>(i);
    }

    t.sin_bits[static_cast<size_t>(j)] = static_cast<uint8_t>(st.size());
    t.lw_bits[static_cast<size_t>(j)] = static_cast<uint8_t>(order.size());
    t.so_bits[static_cast<size_t>(j)] = static_cast<uint8_t>(nx.size());

    for (const auto& z : nw) {
      t.new_bits.push_back(XtTrellisTables::NewBitRule{
          static_cast<uint8_t>(j), pos[z], z.a, z.b, z.g});
    }

    const uint32_t n_edges = 1u << order.size();
    const uint32_t edge_off = static_cast<uint32_t>(t.fwd_prev_state.size());
    t.phase_edge_offset[static_cast<size_t>(j)] = edge_off;
    t.fwd_prev_state.resize(edge_off + n_edges, 0u);
    t.fwd_signed_val.resize(edge_off + n_edges, 0);

    double phase_v2 = 0.0;
    for (uint32_t w = 0; w < n_edges; ++w) {
      uint16_t ix = 0u;
      for (size_t i = 0; i < st.size(); ++i) {
        ix = static_cast<uint16_t>(ix | (((w >> pos[st[i]]) & 1u) << i));
      }
      int32_t v = 0;
      for (size_t fld = 0; fld < 2u; ++fld) {
        const auto& pf = ph[static_cast<size_t>(j)][fld];
        for (int q = 0; q < lw; ++q) {
          if (((pf.mask >> q) & 1u) != 0u) {
            uint32_t bit = 0u;
            for (const auto& z : pf.bit_exprs[static_cast<size_t>(q)]) {
              bit ^= (w >> pos[z]) & 1u;
            }
            v += static_cast<int32_t>(bit) << q;
          }
        }
      }
      const int32_t sv = v - t.zero_point;
      t.fwd_prev_state[edge_off + w] = ix;
      t.fwd_signed_val[edge_off + w] = static_cast<int8_t>(sv);
      phase_v2 += static_cast<double>(sv * sv);
    }
    sum_phase_v2 += phase_v2 / static_cast<double>(n_edges);
  }
  t.phase_edge_offset[static_cast<size_t>(P)] = static_cast<uint32_t>(t.fwd_prev_state.size());

  // Ring wrap-around state permutation at phase j = 0 (`lv[P]` shifted by `g + 1` -> `lv[0]`).
  std::vector<BitRef> aP;
  aP.reserve(lv[static_cast<size_t>(P)].size());
  for (const auto& z : lv[static_cast<size_t>(P)]) {
    aP.push_back(BitRef{z.a, z.b, static_cast<int8_t>(z.g + 1)});
  }
  std::vector<uint8_t> perm(lv[0].size(), 0u);
  for (size_t i = 0; i < lv[0].size(); ++i) {
    const auto it = std::find(aP.begin(), aP.end(), lv[0][i]);
    perm[i] = static_cast<uint8_t>(std::distance(aP.begin(), it));
  }
  const uint32_t n0 = 1u << t.lw_bits[0];
  for (uint32_t w = 0; w < n0; ++w) {
    const uint16_t old_ix = t.fwd_prev_state[w];
    uint16_t new_ix = 0u;
    for (size_t i = 0; i < perm.size(); ++i) {
      new_ix = static_cast<uint16_t>(new_ix | (((old_ix >> i) & 1u) << perm[i]));
    }
    t.fwd_prev_state[w] = new_ix;
  }

  // Build stable backward adjacency per phase (after phase 0 wrap permutation!).
  t.bwd_edge_w.resize(t.fwd_prev_state.size());
  for (int j = 0; j < P; ++j) {
    const uint32_t off = t.phase_edge_offset[static_cast<size_t>(j)];
    const uint32_t len = t.phase_edge_offset[static_cast<size_t>(j + 1)] - off;
    t.bwd_phase_offset[static_cast<size_t>(j)] = off;
    std::vector<uint16_t> order_w(len);
    std::iota(order_w.begin(), order_w.end(), uint16_t{0});
    std::stable_sort(order_w.begin(), order_w.end(), [&](uint16_t lhs, uint16_t rhs) {
      return t.fwd_prev_state[off + lhs] < t.fwd_prev_state[off + rhs];
    });
    std::copy(order_w.begin(), order_w.end(), t.bwd_edge_w.begin() + off);
  }
  t.bwd_phase_offset[static_cast<size_t>(P)] = static_cast<uint32_t>(t.bwd_edge_w.size());

  t.empirical_sd = std::sqrt(sum_phase_v2 / static_cast<double>(P));
  t.c_unit = t.opt_u / t.empirical_sd;

  t.k_of_t.resize(t.ring_cols);
  t.t_of_k.resize(t.ring_cols);
  for (uint32_t step_t = 0; step_t < t.ring_cols; ++step_t) {
    const uint32_t col =
        t.lanes_per_dword * (step_t % t.p_dwords) + (step_t / t.p_dwords);
    t.k_of_t[step_t] = static_cast<uint16_t>(col);
    t.t_of_k[col] = static_cast<uint16_t>(step_t);
  }
  return t;
}

// Packs one ring's chosen trellis windows `win[0..T-1]` into `Q` payload `uint32_t` dwords.
void pack_ring_windows(const XtTrellisTables& tr,
                       const uint16_t* win,
                       uint32_t payload_out[5]) noexcept {
  for (uint32_t q = 0; q < tr.q_dwords; ++q) payload_out[q] = 0u;

  // Group new_bits by phase for direct sequential walk.
  const int nl = static_cast<int>(tr.lanes_per_dword);
  for (uint32_t step_t = 0; step_t < tr.ring_cols; ++step_t) {
    const uint32_t j = step_t % tr.p_dwords;
    const int i = static_cast<int>(step_t / tr.p_dwords);
    const uint16_t w = win[step_t];
    for (const auto& nb : tr.new_bits) {
      if (nb.phase_j != j) continue;
      const uint32_t bit = (static_cast<uint32_t>(w) >> nb.win_bit_pos) & 1u;
      const int lane_idx = (((i - static_cast<int>(nb.lane_group_off)) % nl) + nl) % nl;
      const uint32_t shift = static_cast<uint32_t>(lane_idx) * tr.lane_bits + nb.bit_in_lane;
      payload_out[nb.payload_dword] |= (bit << shift);
    }
  }
}

// Zero-centered (`zp == 0`) SWAR decode of one lane of one ring directly from `kXtRateSpecs`
// using the exact borrow-free `s4` (`(A | ~0x77777777u) - (~B & 0x77777777u) ^ 0x88888888u`) and
// `s8` (`(A & m) + (B & m) + bias ^ 0x80808080u`) two's-complement formulas of `xt_codec.cl`.
void swar_decode_ring_lane(xt::XtRate rate,
                           const uint32_t payload[5],
                           int8_t signed_cols_out[64]) noexcept {
  const auto& sp = xt::xt_rate_spec(rate);
  const auto eval_xor = [&](const xt::XtFieldSpec& fs) noexcept -> uint32_t {
    uint32_t z = 0u;
    for (uint8_t i = 0; i < fs.num_terms; ++i) {
      z ^= xt::xt_rotl32(payload[fs.terms[i].dword], fs.terms[i].rot);
    }
    return z;
  };

  if (sp.lane_bits == 4u) {
    for (uint8_t j = 0; j < sp.p_dwords; ++j) {
      const uint32_t a = eval_xor(sp.phases[j][0]);
      const uint32_t b = eval_xor(sp.phases[j][1]);
      const uint32_t d = ((a | ~0x77777777u) - (~b & 0x77777777u)) ^ 0x88888888u;
      for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t nib = (d >> (4u * i)) & 0xFu;
        signed_cols_out[8u * j + i] =
            static_cast<int8_t>((nib >= 8u) ? (static_cast<int>(nib) - 16) : static_cast<int>(nib));
      }
    }
  } else {
    uint32_t rep_mask = 0u;
    const uint32_t bias_byte = static_cast<uint32_t>(128 - static_cast<int>(sp.zero_point));
    uint32_t rep_bias = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
      rep_mask |= static_cast<uint32_t>(sp.phases[0][0].mask) << (8u * i);
      rep_bias |= bias_byte << (8u * i);
    }
    for (uint8_t j = 0; j < sp.p_dwords; ++j) {
      const uint32_t a = eval_xor(sp.phases[j][0]) & rep_mask;
      const uint32_t b = eval_xor(sp.phases[j][1]) & rep_mask;
      const uint32_t s8_pack = (a + b + rep_bias) ^ 0x80808080u;
      for (uint32_t i = 0; i < 4u; ++i) {
        signed_cols_out[4u * j + i] = static_cast<int8_t>((s8_pack >> (8u * i)) & 0xFFu);
      }
    }
  }
}

struct ViterbiScratch {
  std::array<float, 512> a_curr{};
  std::array<float, 512> a_next{};
  std::array<float, 512> b_curr{};
  std::array<float, 512> b_next{};
  std::array<uint8_t, 64 * 512> bp{};
  std::vector<float> fb_curr;
  std::vector<float> fb_next;
};

void forward_lap(const XtTrellisTables& tr,
                 const float* y,
                 const float* d_weights,
                 float step_scale,
                 std::array<float, 512>& a_curr,
                 std::array<float, 512>& a_next) noexcept {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kMaxF = std::numeric_limits<float>::max();
  for (uint32_t step_t = 0; step_t < tr.ring_cols; ++step_t) {
    const uint32_t j = step_t % tr.p_dwords;
    const uint32_t so = tr.so_bits[j];
    const uint32_t lw = tr.lw_bits[j];
    const uint32_t n_next = 1u << so;
    const uint32_t n_br = 1u << (lw - so);
    const uint32_t off = tr.phase_edge_offset[j];
    const float yt = y[step_t];
    const float dt = d_weights[step_t];

    float min_metric = kInf;
    for (uint32_t sn = 0; sn < n_next; ++sn) {
      float best = kInf;
      for (uint32_t br = 0; br < n_br; ++br) {
        const uint32_t w = (br << so) | sn;
        const uint16_t prev = tr.fwd_prev_state[off + w];
        const float err = yt - step_scale * static_cast<float>(tr.fwd_signed_val[off + w]);
        const float step_c = dt * err * err;
        const float c = a_curr[prev] + (std::isfinite(step_c) ? step_c : kMaxF);
        if (br == 0u || c < best) best = c;
      }
      if (!std::isfinite(best)) best = kMaxF;
      a_next[sn] = best;
      if (best < min_metric) min_metric = best;
    }
    const float shift = std::isfinite(min_metric) ? min_metric : 0.0f;
    for (uint32_t sn = 0; sn < n_next; ++sn) {
      const float d = a_next[sn] - shift;
      a_curr[sn] = std::isfinite(d) ? d : 0.0f;
    }
  }
}

void backward_lap(const XtTrellisTables& tr,
                  const float* y,
                  const float* d_weights,
                  float step_scale,
                  std::array<float, 512>& b_curr,
                  std::array<float, 512>& b_next) noexcept {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kMaxF = std::numeric_limits<float>::max();
  const uint32_t end_states = 1u << tr.so_bits[tr.p_dwords - 1u];
  std::fill_n(b_curr.begin(), end_states, 0.0f);

  for (int step_t = static_cast<int>(tr.ring_cols) - 1; step_t >= 0; --step_t) {
    const uint32_t j = static_cast<uint32_t>(step_t) % tr.p_dwords;
    const uint32_t sin_b = tr.sin_bits[j];
    const uint32_t so_b = tr.so_bits[j];
    const uint32_t lw_b = tr.lw_bits[j];
    const uint32_t n_in = 1u << sin_b;
    const uint32_t deg = 1u << (lw_b - sin_b);
    const uint32_t sn_mask = (1u << so_b) - 1u;
    const uint32_t off = tr.phase_edge_offset[j];
    const float yt = y[step_t];
    const float dt = d_weights[step_t];

    float min_metric = kInf;
    for (uint32_t st = 0; st < n_in; ++st) {
      float best = kInf;
      const uint16_t* edges = &tr.bwd_edge_w[off + st * deg];
      for (uint32_t d = 0; d < deg; ++d) {
        const uint32_t w = edges[d];
        const uint32_t sn = w & sn_mask;
        const float err = yt - step_scale * static_cast<float>(tr.fwd_signed_val[off + w]);
        const float step_c = dt * err * err;
        const float c = b_curr[sn] + (std::isfinite(step_c) ? step_c : kMaxF);
        if (d == 0u || c < best) best = c;
      }
      if (!std::isfinite(best)) best = kMaxF;
      b_next[st] = best;
      if (best < min_metric) min_metric = best;
    }
    const float shift = std::isfinite(min_metric) ? min_metric : 0.0f;
    for (uint32_t st = 0; st < n_in; ++st) {
      const float d = b_next[st] - shift;
      b_curr[st] = std::isfinite(d) ? d : 0.0f;
    }
  }
}

float closed_viterbi(const XtTrellisTables& tr,
                     const float* w_orig,
                     const float* y,
                     const float* d_weights,
                     const float* lam_in_ring,  // [T, lam_stride] or nullptr
                     uint32_t lam_stride,
                     float step_scale,
                     uint16_t start_state,
                     ViterbiScratch& sc,
                     uint16_t* win_out) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kMaxF = std::numeric_limits<float>::max();
  const uint32_t T = tr.ring_cols;
  const uint32_t s0_cnt = 1u << tr.sin_bits[0];
  std::fill_n(sc.a_curr.begin(), s0_cnt, kInf);
  sc.a_curr[start_state] = 0.0f;

  if (lam_in_ring != nullptr) {
    sc.fb_curr.assign(512u * T, 0.0f);
    sc.fb_next.assign(512u * T, 0.0f);
  }

  for (uint32_t step_t = 0; step_t < T; ++step_t) {
    const uint32_t j = step_t % tr.p_dwords;
    const uint32_t so = tr.so_bits[j];
    const uint32_t lw = tr.lw_bits[j];
    const uint32_t n_next = 1u << so;
    const uint32_t n_br = 1u << (lw - so);
    const uint32_t off = tr.phase_edge_offset[j];
    const float yt = y[step_t];
    const float dt = d_weights[step_t];

    for (uint32_t sn = 0; sn < n_next; ++sn) {
      float best = kInf;
      uint8_t best_br = 0u;
      bool have_br = false;
      for (uint32_t br = 0; br < n_br; ++br) {
        const uint32_t w = (br << so) | sn;
        const uint16_t prev = tr.fwd_prev_state[off + w];
        const float prev_cost = sc.a_curr[prev];
        if (!std::isfinite(prev_cost)) continue;
        const float target =
            (lam_in_ring == nullptr) ? yt : (yt - sc.fb_curr[static_cast<size_t>(prev) * T + step_t]);
        const float err = target - step_scale * static_cast<float>(tr.fwd_signed_val[off + w]);
        const float step_c = dt * err * err;
        const float c = prev_cost + (std::isfinite(step_c) ? step_c : kMaxF);
        if (!have_br || c < best) {
          best = c;
          best_br = static_cast<uint8_t>(br);
          have_br = true;
        }
      }
      sc.a_next[sn] = best;
      sc.bp[step_t * 512u + sn] = best_br;

      if (lam_in_ring != nullptr && have_br && step_t + 1u < T) {
        const uint32_t best_w = (static_cast<uint32_t>(best_br) << so) | sn;
        const uint16_t prev = tr.fwd_prev_state[off + best_w];
        const float q_err =
            step_scale * static_cast<float>(tr.fwd_signed_val[off + best_w]) - w_orig[step_t];
        const float* prev_fb = &sc.fb_curr[static_cast<size_t>(prev) * T];
        const float* lam_row = &lam_in_ring[static_cast<size_t>(step_t) * lam_stride];
        float* dst_fb = &sc.fb_next[static_cast<size_t>(sn) * T];
        for (uint32_t u = step_t + 1u; u < T; ++u) {
          dst_fb[u] = prev_fb[u] + q_err * lam_row[u];
        }
      }
    }
    std::copy_n(sc.a_next.begin(), n_next, sc.a_curr.begin());
    if (lam_in_ring != nullptr && step_t + 1u < T) {
      sc.fb_curr.swap(sc.fb_next);
    }
  }

  const float closed_cost = sc.a_curr[start_state];
  uint16_t ns = start_state;
  for (int step_t = static_cast<int>(T) - 1; step_t >= 0; --step_t) {
    const uint32_t j = static_cast<uint32_t>(step_t) % tr.p_dwords;
    const uint32_t so = tr.so_bits[j];
    const uint8_t br = sc.bp[static_cast<uint32_t>(step_t) * 512u + ns];
    const uint16_t w = static_cast<uint16_t>((static_cast<uint16_t>(br) << so) | ns);
    win_out[step_t] = w;
    ns = tr.fwd_prev_state[tr.phase_edge_offset[j] + w];
  }
  return closed_cost;
}

void encode_one_ring(const XtTrellisTables& tr,
                     const float* w_orig,
                     const float* y,
                     const float* d_weights,
                     const float* lam_in_ring,
                     uint32_t lam_stride,
                     float step_scale,
                     uint32_t ncand,
                     ViterbiScratch& sc,
                     uint16_t* best_win_out,
                     int8_t* best_levels_out,
                     float* quant_out) {
  constexpr float kMaxF = std::numeric_limits<float>::max();
  const uint32_t s0_cnt = 1u << tr.sin_bits[0];
  std::fill_n(sc.a_curr.begin(), s0_cnt, 0.0f);
  forward_lap(tr, y, d_weights, step_scale, sc.a_curr, sc.a_next);
  forward_lap(tr, y, d_weights, step_scale, sc.a_curr, sc.a_next);
  backward_lap(tr, y, d_weights, step_scale, sc.b_curr, sc.b_next);

  const uint32_t k_cand = std::min(std::max(ncand, 1u), s0_cnt);
  std::array<uint16_t, 512> cand_idx{};
  for (uint32_t s = 0; s < s0_cnt; ++s) {
    const float sum = sc.a_curr[s] + sc.b_curr[s];
    sc.a_curr[s] = std::isfinite(sum) ? sum : kMaxF;
    cand_idx[s] = static_cast<uint16_t>(s);
  }
  std::partial_sort(cand_idx.begin(), cand_idx.begin() + k_cand, cand_idx.begin() + s0_cnt,
                    [&](uint16_t lhs, uint16_t rhs) {
                      if (sc.a_curr[lhs] != sc.a_curr[rhs]) return sc.a_curr[lhs] < sc.a_curr[rhs];
                      return lhs < rhs;
                    });

  std::fill_n(best_win_out, tr.ring_cols, uint16_t{0});
  float best_cost = std::numeric_limits<float>::infinity();
  std::array<uint16_t, 64> trial_win{};
  for (uint32_t c = 0; c < k_cand; ++c) {
    const float cost = closed_viterbi(tr, w_orig, y, d_weights, lam_in_ring, lam_stride, step_scale,
                                      cand_idx[c], sc, trial_win.data());
    if (c == 0u || (std::isfinite(cost) && cost < best_cost)) {
      best_cost = cost;
      std::copy_n(trial_win.begin(), tr.ring_cols, best_win_out);
    }
  }

  for (uint32_t step_t = 0; step_t < tr.ring_cols; ++step_t) {
    const uint32_t j = step_t % tr.p_dwords;
    const int8_t lv = tr.fwd_signed_val[tr.phase_edge_offset[j] + best_win_out[step_t]];
    best_levels_out[step_t] = lv;
    quant_out[step_t] = step_scale * static_cast<float>(lv);
  }
}

}  // namespace

const XtTrellisTables& get_xt_trellis(xt::XtRate rate) {
  static const std::array<XtTrellisTables, XT_RATE_COUNT> kTables = {{
      build_xt_trellis(xt::XtRate::XT25),
      build_xt_trellis(xt::XtRate::XT30),
      build_xt_trellis(xt::XtRate::XT40),
      build_xt_trellis(xt::XtRate::XT50),
  }};
  const uint32_t idx = static_cast<uint32_t>(rate);
  return kTables[idx < XT_RATE_COUNT ? idx : XT_RATE_XT30];
}

Result<XtPreparedSchedule> prepare_xt_schedule(const xt::XtColumnPlan& plan,
                                               const double* h_reg_kk,
                                               const XtEncodeOptions& opts) {
  if (!plan.valid()) {
    return Result<XtPreparedSchedule>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "prepare_xt_schedule: invalid XtColumnPlan");
  }
  const uint32_t cols = plan.cols;
  XtPreparedSchedule sched{};
  sched.segs.reserve(plan.rings_a() + plan.rings_b());
  sched.trellis_order.resize(cols, 0u);
  sched.d_weights.assign(cols, 1.0f);
  const float raw_mult = (h_reg_kk != nullptr) ? opts.ldlq_scale_mult : 1.0f;
  sched.scale_mult = (std::isfinite(raw_mult) && raw_mult >= 0.0f) ? raw_mult : 1.0f;

  uint32_t k_cursor = 0u;
  uint32_t u32_cursor = 0u;
  const auto append_rate_rings = [&](xt::XtRate rate, uint32_t n_rings) {
    const auto& tr = get_xt_trellis(rate);
    for (uint32_t r = 0; r < n_rings; ++r) {
      for (uint32_t t = 0; t < tr.ring_cols; ++t) {
        sched.trellis_order[k_cursor + t] = k_cursor + tr.k_of_t[t];
      }
      XtPreparedRingSeg seg{};
      seg.rate = rate;
      seg.k0 = k_cursor;
      seg.ring_cols = tr.ring_cols;
      seg.band_u32_off = u32_cursor;
      sched.segs.push_back(seg);
      k_cursor += tr.ring_cols;
      u32_cursor += tr.q_dwords * xt::kXtBandRows;
    }
  };
  append_rate_rings(plan.rate_a, plan.rings_a());
  append_rate_rings(plan.rate_b, plan.rings_b());

  if (h_reg_kk == nullptr) {
    return Result<XtPreparedSchedule>::Ok(std::move(sched));
  }

  const double safe_ridge =
      (std::isfinite(opts.extra_ridge_rel) && opts.extra_ridge_rel >= 0.0) ? opts.extra_ridge_rel
                                                                           : 0.0;
  auto fac_res = factor_hessian_ldlq(h_reg_kk, cols, safe_ridge, sched.trellis_order.data());
  if (!fac_res.ok()) {
    return Result<XtPreparedSchedule>::Err(fac_res.error(), fac_res.message());
  }
  LdlqFactor fac = std::move(fac_res.value());
  double mean_d = 0.0;
  for (double dv : fac.d) mean_d += dv;
  mean_d = std::max(mean_d / static_cast<double>(cols), 1.0e-30);
  for (double& dv : fac.d) dv /= mean_d;

  // Diagonal of block-factorized intra-ring covariance S_b = Lam_bb * diag(D_b) * Lam_bb^T.
  std::vector<double> s_diag = fac.d;
  std::vector<std::pair<double, size_t>> excess(sched.segs.size());
  double total_excess = 0.0;
  for (size_t si = 0; si < sched.segs.size(); ++si) {
    const uint32_t k0 = sched.segs[si].k0;
    const uint32_t T = sched.segs[si].ring_cols;
    double ring_ex = 0.0;
    for (uint32_t r = 0; r < T; ++r) {
      double sr = 0.0;
      const double* lam_row = &fac.lam[static_cast<size_t>(k0 + r) * cols + k0];
      for (uint32_t c = r; c < T; ++c) {
        sr += (lam_row[c] * lam_row[c]) * fac.d[k0 + c];
      }
      s_diag[k0 + r] = sr;
      ring_ex += (sr - fac.d[k0 + r]);
    }
    excess[si] = {ring_ex, si};
    total_excess += ring_ex;
  }

  if (opts.psp == XtPspMode::All) {
    for (auto& seg : sched.segs) seg.use_psp = true;
  } else if (opts.psp == XtPspMode::Auto) {
    std::sort(excess.begin(), excess.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    const double thresh = 0.01 * static_cast<double>(cols);
    double rem = total_excess;
    size_t n_psp = (rem > thresh) ? 1u : 0u;
    for (size_t i = 0; i < excess.size(); ++i) {
      rem -= excess[i].first;
      if (rem > thresh) ++n_psp;
    }
    n_psp = std::min(n_psp, sched.segs.size());
    for (size_t i = 0; i < n_psp; ++i) sched.segs[excess[i].second].use_psp = true;
  }

  // For rings without per-survivor intra-ring feedback, solve `B[:k0, sl] = Lam[:k0, sl] * U^-1`
  // by exact forward substitution on unit upper-triangular `U = Lam[sl, sl]`, and set `D = S_diag`.
  // For PSP rings, `fac.lam` retains `Lam[:k0, sl]` and `Lam[sl, sl]` in-place!
  for (const auto& seg : sched.segs) {
    if (seg.use_psp) {
      sched.any_psp = true;
      continue;
    }
    const uint32_t k0 = seg.k0;
    const uint32_t T = seg.ring_cols;
    for (uint32_t i = 0; i < k0; ++i) {
      double* row_i = &fac.lam[static_cast<size_t>(i) * cols + k0];
      for (uint32_t c = 0; c < T; ++c) {
        double v = row_i[c];
        for (uint32_t m = 0; m < c; ++m) {
          v -= row_i[m] * fac.lam[static_cast<size_t>(k0 + m) * cols + (k0 + c)];
        }
        row_i[c] = v;
      }
    }
    for (uint32_t r = 0; r < T; ++r) fac.d[k0 + r] = s_diag[k0 + r];
  }

  for (uint32_t k = 0; k < cols; ++k) {
    const float dv = static_cast<float>(fac.d[k]);
    sched.d_weights[k] = (std::isfinite(dv) && dv >= 0.0f) ? dv : 1.0f;
  }
  sched.lam_kk.resize(fac.lam.size());
  for (size_t i = 0; i < fac.lam.size(); ++i) {
    const float lv = static_cast<float>(fac.lam[i]);
    sched.lam_kk[i] = std::isfinite(lv) ? lv : 0.0f;
  }
  sched.has_ldlq = true;
  return Result<XtPreparedSchedule>::Ok(std::move(sched));
}

Result<XtEncodeStats> xt_encode_matrix(uint32_t rows,
                                       uint32_t cols,
                                       const float* src_nk,
                                       const xt::XtColumnPlan& plan,
                                       std::vector<uint8_t>& packed_out,
                                       std::vector<float>* dequant_out,
                                       const double* h_reg_kk,
                                       const XtEncodeOptions& opts) {
  if (src_nk == nullptr || plan.cols != cols || !plan.matrix_dims_valid(rows)) {
    return Result<XtEncodeStats>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "xt_encode_matrix: invalid dimensions, null src, or plan");
  }

  auto sched_res = prepare_xt_schedule(plan, h_reg_kk, opts);
  if (!sched_res.ok()) {
    return Result<XtEncodeStats>::Err(sched_res.error(), sched_res.message());
  }
  const XtPreparedSchedule& sched = sched_res.value();

  const uint32_t num_bands = xt::XtColumnPlan::num_bands(rows);
  const uint64_t total_bytes = plan.total_packed_bytes(rows);
  const uint64_t scales_off_bytes = plan.scales_offset_bytes(rows);
  packed_out.assign(static_cast<size_t>(total_bytes), 0u);
  uint8_t* payload_bytes_base = packed_out.data();
  uint8_t* scales_bytes_base = packed_out.data() + scales_off_bytes;

  std::vector<float> local_deq;
  const size_t total_elems = static_cast<size_t>(rows) * cols;
  if (dequant_out != nullptr) {
    dequant_out->assign(total_elems, 0.0f);
  } else {
    local_deq.assign(total_elems, 0.0f);
  }
  float* deq_ptr = (dequant_out != nullptr) ? dequant_out->data() : local_deq.data();
  std::vector<int8_t> enc_levels(total_elems, 0);

  uint32_t n_threads = opts.threads;
  if (n_threads == 0u) {
    n_threads = std::max(1u, std::thread::hardware_concurrency());
  }
  n_threads = std::min(n_threads, num_bands);

  auto encode_band_range = [&](uint32_t b_begin, uint32_t b_end) {
    ViterbiScratch vsc{};
    std::vector<float> w_ord(cols, 0.0f);
    std::vector<float> err_ord(cols, 0.0f);
    std::array<float, 64> y_ring{};
    std::array<uint16_t, 64> best_win{};
    std::array<int8_t, 64> best_lv{};
    std::array<float, 64> q_ring{};
    uint32_t pay_words[5]{};

    for (uint32_t nb = b_begin; nb < b_end; ++nb) {
      uint8_t* band_bytes = payload_bytes_base + static_cast<size_t>(nb) * plan.band_stride_bytes();
      for (uint32_t lane = 0; lane < xt::kXtBandRows; ++lane) {
        const uint32_t row = nb * xt::kXtBandRows + lane;
        if (row >= rows) {
          store_u16_le(scales_bytes_base + static_cast<size_t>(row) * sizeof(uint16_t), 0u);
          continue;
        }
        const float* src_row = src_nk + static_cast<size_t>(row) * cols;
        double sum_sq = 0.0;
        for (uint32_t k = 0; k < cols; ++k) {
          const float raw_v = src_row[sched.trellis_order[k]];
          const float v = std::isfinite(raw_v) ? raw_v : 0.0f;
          w_ord[k] = v;
          sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double rms_d = std::sqrt(sum_sq / static_cast<double>(cols));
        const float s_target =
            std::isfinite(rms_d)
                ? std::clamp(static_cast<float>(rms_d * static_cast<double>(sched.scale_mult)),
                             0.0f, 65504.0f)
                : 65504.0f;
        const uint16_t s_f16 = xt::xt_f32_to_f16_rne(s_target);
        store_u16_le(scales_bytes_base + static_cast<size_t>(row) * sizeof(uint16_t), s_f16);
        const float s_row = xt::xt_f16_to_f32_exact(s_f16);

        std::fill(err_ord.begin(), err_ord.end(), 0.0f);
        for (const auto& seg : sched.segs) {
          const auto& tr = get_xt_trellis(seg.rate);
          const uint32_t k0 = seg.k0;
          const uint32_t T = seg.ring_cols;

          for (uint32_t t = 0; t < T; ++t) {
            double fb = 0.0;
            if (sched.has_ldlq && k0 > 0u) {
              const uint32_t col_idx = k0 + t;
              for (uint32_t p = 0; p < k0; ++p) {
                fb += static_cast<double>(err_ord[p]) *
                      static_cast<double>(sched.lam_kk[static_cast<size_t>(p) * cols + col_idx]);
              }
            }
            const float yv = static_cast<float>(static_cast<double>(w_ord[k0 + t]) - fb);
            y_ring[t] = std::isfinite(yv) ? yv : w_ord[k0 + t];
          }

          const float step_scale = s_row * static_cast<float>(tr.c_unit);
          const float* lam_in =
              (sched.has_ldlq && seg.use_psp)
                  ? &sched.lam_kk[static_cast<size_t>(k0) * cols + k0]
                  : nullptr;
          encode_one_ring(tr, &w_ord[k0], y_ring.data(), &sched.d_weights[k0], lam_in, cols,
                          step_scale, opts.num_candidates, vsc, best_win.data(), best_lv.data(),
                          q_ring.data());

          pack_ring_windows(tr, best_win.data(), pay_words);
          uint8_t* ring_dst =
              band_bytes + static_cast<size_t>(seg.band_u32_off) * sizeof(uint32_t);
          for (uint32_t q = 0; q < tr.q_dwords; ++q) {
            store_u32_le(
                ring_dst + static_cast<size_t>(q * xt::kXtBandRows + lane) * sizeof(uint32_t),
                pay_words[q]);
          }

          float* dst_deq_row = deq_ptr + static_cast<size_t>(row) * cols;
          int8_t* dst_lv_row = enc_levels.data() + static_cast<size_t>(row) * cols;
          for (uint32_t t = 0; t < T; ++t) {
            err_ord[k0 + t] = q_ring[t] - w_ord[k0 + t];
            const uint32_t nat_col = sched.trellis_order[k0 + t];
            dst_deq_row[nat_col] = q_ring[t];
            dst_lv_row[nat_col] = best_lv[t];
          }
        }
      }
    }
  };

  if (n_threads <= 1u) {
    encode_band_range(0u, num_bands);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (uint32_t ti = 0; ti < n_threads; ++ti) {
      const uint32_t b0 =
          static_cast<uint32_t>((static_cast<uint64_t>(num_bands) * ti) / n_threads);
      const uint32_t b1 =
          static_cast<uint32_t>((static_cast<uint64_t>(num_bands) * (ti + 1u)) / n_threads);
      workers.emplace_back(encode_band_range, b0, b1);
    }
    for (auto& th : workers) th.join();
  }

  XtEncodeStats stats{};
  stats.total_weights = static_cast<uint64_t>(rows) * cols;

  if (opts.verify_swar) {
    std::vector<float> swar_deq;
    std::vector<int8_t> swar_lv;
    auto dec_res = xt_swar_decode_matrix(rows, cols, packed_out.data(), packed_out.size(), plan,
                                         swar_deq, &swar_lv);
    if (!dec_res.ok()) {
      return Result<XtEncodeStats>::Err(dec_res.error(), dec_res.message());
    }
    uint64_t bad = 0ULL;
    for (size_t i = 0; i < swar_lv.size(); ++i) {
      if (swar_lv[i] != enc_levels[i] || !std::isfinite(swar_deq[i]) ||
          !std::isfinite(deq_ptr[i])) {
        ++bad;
      }
    }
    stats.swar_mismatches = bad;
    if (bad != 0ULL) {
      return Result<XtEncodeStats>::Err(
          ErrorCode::INTERNAL_ERROR,
          "xt_encode_matrix: SWAR round-trip verification failed (" + std::to_string(bad) +
              " mismatches)");
    }
  }

  double err2 = 0.0;
  double ref2 = 0.0;
  for (size_t i = 0; i < stats.total_weights; ++i) {
    const double s = std::isfinite(src_nk[i]) ? static_cast<double>(src_nk[i]) : 0.0;
    const double d = static_cast<double>(deq_ptr[i]) - s;
    err2 += d * d;
    ref2 += s * s;
  }
  stats.plain_sqnr_db = -10.0 * std::log10(std::max(err2 / std::max(ref2, 1.0e-30), 1.0e-30));
  return Result<XtEncodeStats>::Ok(stats);
}

Result<void> xt_swar_decode_matrix(uint32_t rows,
                                   uint32_t cols,
                                   const uint8_t* packed_bytes,
                                   size_t packed_size,
                                   const xt::XtColumnPlan& plan,
                                   std::vector<float>& dequant_f32_out,
                                   std::vector<int8_t>* signed_levels_i8_out) {
  if (packed_bytes == nullptr || plan.cols != cols || !plan.matrix_dims_valid(rows)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "xt_swar_decode_matrix: invalid dimensions, buffer, or plan");
  }
  const uint64_t required = plan.total_packed_bytes(rows);
  if (packed_size < static_cast<size_t>(required)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "xt_swar_decode_matrix: packed buffer smaller than plan requires");
  }

  const size_t total = static_cast<size_t>(rows) * cols;
  dequant_f32_out.assign(total, 0.0f);
  if (signed_levels_i8_out != nullptr) {
    signed_levels_i8_out->assign(total, 0);
  }

  const uint8_t* scales_bytes_base = packed_bytes + plan.scales_offset_bytes(rows);
  const uint32_t num_bands = xt::XtColumnPlan::num_bands(rows);

  const auto decode_segment = [&](uint32_t nb,
                                  const uint8_t* seg_bytes,
                                  uint32_t k_base,
                                  xt::XtRate rate,
                                  uint32_t n_rings) {
    const auto& sp = xt::xt_rate_spec(rate);
    const float c_unit = static_cast<float>(sp.c_unit);
    int8_t ring_lv[64]{};
    uint32_t pay[5]{};

    for (uint32_t ring = 0; ring < n_rings; ++ring) {
      const uint8_t* ring_bytes =
          seg_bytes + static_cast<size_t>(ring) * sp.q_dwords * xt::kXtBandRows * sizeof(uint32_t);
      const uint32_t col0 = k_base + ring * sp.ring_cols;
      for (uint32_t lane = 0; lane < xt::kXtBandRows; ++lane) {
        const uint32_t row = nb * xt::kXtBandRows + lane;
        if (row >= rows) continue;
        for (uint32_t q = 0; q < sp.q_dwords; ++q) {
          pay[q] = load_u32_le(
              ring_bytes + static_cast<size_t>(q * xt::kXtBandRows + lane) * sizeof(uint32_t));
        }
        swar_decode_ring_lane(rate, pay, ring_lv);
        const uint16_t raw_sc =
            load_u16_le(scales_bytes_base + static_cast<size_t>(row) * sizeof(uint16_t));
        const float step = xt::xt_f16_to_f32_exact(raw_sc) * c_unit;
        float* dst_f = dequant_f32_out.data() + static_cast<size_t>(row) * cols + col0;
        for (uint32_t c = 0; c < sp.ring_cols; ++c) {
          dst_f[c] = step * static_cast<float>(ring_lv[c]);
        }
        if (signed_levels_i8_out != nullptr) {
          int8_t* dst_i8 = signed_levels_i8_out->data() + static_cast<size_t>(row) * cols + col0;
          std::memcpy(dst_i8, ring_lv, sp.ring_cols);
        }
      }
    }
  };

  for (uint32_t nb = 0; nb < num_bands; ++nb) {
    const uint8_t* band_bytes = packed_bytes + static_cast<size_t>(nb) * plan.band_stride_bytes();
    decode_segment(nb, band_bytes, 0u, plan.rate_a, plan.rings_a());
    if (plan.rings_b() > 0u) {
      decode_segment(nb, band_bytes + static_cast<size_t>(plan.seg_b_offset_u32()) * sizeof(uint32_t),
                     plan.k_split, plan.rate_b, plan.rings_b());
    }
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
