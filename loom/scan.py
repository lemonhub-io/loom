"""Fused token-order scan.

The eager loop launches thousands of tiny kernels. This is the same math in
one forward kernel and one backward kernel. Empty slots are left at zero,
matching the eager normalize mask, because normalizing a zero vector
backprops about 1/eps.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor

_EXT = None
_FAILED = False
_ERR: Exception | None = None
_CUDA_ERR: Exception | None = None

_CPP = r"""
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace py = pybind11;

static float sigmoid_f(float x) {
  if (x >= 0.f) {
    float z = expf(-x);
    return 1.f / (1.f + z);
  }
  float z = expf(x);
  return z / (1.f + z);
}

struct ScanSizes {
  int64_t B, T, H, Dh, M;
};

static ScanSizes sizes_of(const at::Tensor& q, const at::Tensor& slots) {
  ScanSizes s;
  s.B = q.size(0);
  s.T = q.size(1);
  s.H = q.size(2);
  s.Dh = q.size(3);
  s.M = slots.size(2);
  return s;
}

static void check_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& state,
    const at::Tensor& slots_k, const at::Tensor& slots_v, const at::Tensor& recency) {
  TORCH_CHECK(q.is_contiguous() && q.dtype() == at::kFloat && q.dim() == 4, "q");
  TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "k/v");
  TORCH_CHECK(k.size(0) == q.size(0) && k.size(1) == q.size(1) && k.size(2) == q.size(2) && k.size(3) == q.size(3), "k");
  TORCH_CHECK(v.size(0) == q.size(0) && v.size(1) == q.size(1) && v.size(2) == q.size(2) && v.size(3) == q.size(3), "v");
  TORCH_CHECK(beta.dim() == 3 && gamma.dim() == 3, "rates");
  TORCH_CHECK(beta.size(0) == q.size(0) && beta.size(1) == q.size(1) && beta.size(2) == q.size(2), "beta");
  TORCH_CHECK(gamma.size(0) == q.size(0) && gamma.size(1) == q.size(1) && gamma.size(2) == q.size(2), "gamma");
  TORCH_CHECK(state.dim() == 4 && state.size(0) == q.size(0) && state.size(1) == q.size(2), "state");
  TORCH_CHECK(state.size(2) == q.size(3) && state.size(3) == q.size(3), "state head");
  TORCH_CHECK(slots_k.dim() == 4 && slots_v.dim() == 4, "slots");
  TORCH_CHECK(slots_v.size(0) == slots_k.size(0) && slots_v.size(1) == slots_k.size(1) && slots_v.size(2) == slots_k.size(2) && slots_v.size(3) == slots_k.size(3), "slots_v");
  TORCH_CHECK(recency.dim() == 3 && recency.size(0) == slots_k.size(0) && recency.size(1) == slots_k.size(1) && recency.size(2) == slots_k.size(2), "recency");
  TORCH_CHECK(
      k.is_contiguous() && v.is_contiguous() && beta.is_contiguous() && gamma.is_contiguous() &&
          state.is_contiguous() && slots_k.is_contiguous() && slots_v.is_contiguous() &&
          recency.is_contiguous(),
      "contiguous");
}

std::vector<at::Tensor> scan_forward(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor beta, at::Tensor gamma,
    at::Tensor state, at::Tensor slots_k, at::Tensor slots_v, at::Tensor recency,
    int64_t step0, double alpha, double tau, double scale, bool save_history) {
  check_forward(q, k, v, beta, gamma, state, slots_k, slots_v, recency);
  auto sz = sizes_of(q, slots_k);
  const int64_t B = sz.B, T = sz.T, H = sz.H, Dh = sz.Dh, M = sz.M;
  auto opts = q.options();
  auto fast = at::empty({B, T, H, Dh}, opts);
  auto recalled = at::empty({B, T, H, Dh}, opts);
  auto state_out = at::empty_like(state);
  auto sk_out = at::empty_like(slots_k);
  auto sv_out = at::empty_like(slots_v);
  auto rec_out = at::empty_like(recency);
  at::Tensor state_seq, sk_seq, sv_seq, rec_seq;
  if (save_history) {
    // A worker owns one batch/head pair and traverses its history in token order.
    state_seq = at::empty({B, H, T, Dh, Dh}, opts);
    sk_seq = at::empty({B, H, T, M, Dh}, opts);
    sv_seq = at::empty({B, H, T, M, Dh}, opts);
    rec_seq = at::empty({B, H, T, M}, opts);
  }

  const float* q_p = q.data_ptr<float>();
  const float* k_p = k.data_ptr<float>();
  const float* v_p = v.data_ptr<float>();
  const float* beta_p = beta.data_ptr<float>();
  const float* gamma_p = gamma.data_ptr<float>();
  const float* state_p = state.data_ptr<float>();
  const float* sk_p = slots_k.data_ptr<float>();
  const float* sv_p = slots_v.data_ptr<float>();
  const float* rec_p = recency.data_ptr<float>();
  float* fast_p = fast.data_ptr<float>();
  float* recalled_p = recalled.data_ptr<float>();
  float* state_out_p = state_out.data_ptr<float>();
  float* sk_out_p = sk_out.data_ptr<float>();
  float* sv_out_p = sv_out.data_ptr<float>();
  float* rec_out_p = rec_out.data_ptr<float>();
  float* state_seq_p = save_history ? state_seq.data_ptr<float>() : nullptr;
  float* sk_seq_p = save_history ? sk_seq.data_ptr<float>() : nullptr;
  float* sv_seq_p = save_history ? sv_seq.data_ptr<float>() : nullptr;
  float* rec_seq_p = save_history ? rec_seq.data_ptr<float>() : nullptr;
  const float alpha_f = static_cast<float>(alpha);
  const float tau_f = static_cast<float>(tau);
  const float scale_f = static_cast<float>(scale);
  const float norm_eps = 1e-12f;
  const float miss_eps = 1e-6f;
  const float neg = -1.0e9f;

  {
    py::gil_scoped_release release;
    at::parallel_for(0, B * H, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> S(static_cast<size_t>(Dh * Dh)), SK(static_cast<size_t>(M * Dh));
      std::vector<float> SV(static_cast<size_t>(M * Dh)), REC(static_cast<size_t>(M));
      std::vector<float> mixk(static_cast<size_t>(M * Dh)), mixv(static_cast<size_t>(M * Dh));
      std::vector<float> attn(static_cast<size_t>(M)), scores(static_cast<size_t>(M));
      std::vector<float> err(static_cast<size_t>(Dh));
      for (int64_t bh = begin; bh < end; ++bh) {
        const int64_t b = bh / H;
        const int64_t h = bh % H;
        const int64_t s_off = (b * H + h) * Dh * Dh;
        const int64_t slot_off = (b * H + h) * M * Dh;
        const int64_t rec_off = (b * H + h) * M;
        std::memcpy(S.data(), state_p + s_off, sizeof(float) * Dh * Dh);
        std::memcpy(SK.data(), sk_p + slot_off, sizeof(float) * M * Dh);
        std::memcpy(SV.data(), sv_p + slot_off, sizeof(float) * M * Dh);
        std::memcpy(REC.data(), rec_p + rec_off, sizeof(float) * M);
        for (int64_t t = 0; t < T; ++t) {
          if (save_history) {
            const int64_t seq = bh * T + t;
            std::memcpy(state_seq_p + seq * Dh * Dh, S.data(), sizeof(float) * Dh * Dh);
            std::memcpy(sk_seq_p + seq * M * Dh, SK.data(), sizeof(float) * M * Dh);
            std::memcpy(sv_seq_p + seq * M * Dh, SV.data(), sizeof(float) * M * Dh);
            std::memcpy(rec_seq_p + seq * M, REC.data(), sizeof(float) * M);
          }

          const int64_t tok = ((b * T + t) * H + h) * Dh;
          const float* qq = q_p + tok;
          const float* kk = k_p + tok;
          const float* vv = v_p + tok;
          const float gam = gamma_p[(b * T + t) * H + h];
          const float bet = beta_p[(b * T + t) * H + h];
          float* fast_t = fast_p + tok;
          float nerr2 = 0.f, nv2 = 0.f;
          for (int64_t i = 0; i < Dh; ++i) {
            float fq = 0.f, fp = 0.f;
            float* row = S.data() + i * Dh;
            for (int64_t j = 0; j < Dh; ++j) row[j] *= gam;
            for (int64_t j = 0; j < Dh; ++j) {
              fq += row[j] * qq[j];
              fp += row[j] * kk[j];
            }
            fast_t[i] = fq;
            err[i] = fp - vv[i];
            nerr2 += err[i] * err[i];
            nv2 += vv[i] * vv[i];
          }
          float nerr = std::sqrt(nerr2);
          float nv = std::sqrt(nv2);
          float miss = nerr / (nv + miss_eps);
          float promote = sigmoid_f(alpha_f * (miss - tau_f));

          for (int64_t i = 0; i < Dh; ++i) {
            float* row = S.data() + i * Dh;
            float ei = bet * err[i];
            for (int64_t j = 0; j < Dh; ++j) row[j] -= ei * kk[j];
          }

          int victim = 0;
          bool any = false;
          for (int64_t m = 0; m < M; ++m) {
            if (REC[m] < REC[victim]) victim = static_cast<int>(m);
            if (REC[m] > 0.f) any = true;
          }
          float max_score = 0.f;
          for (int64_t m = 0; m < M; ++m) {
            float dot = 0.f;
            const float* row = SK.data() + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) dot += row[j] * qq[j];
            float sc = scale_f * dot;
            if (!(REC[m] > 0.f)) sc = neg;
            scores[m] = sc;
            if (m == 0 || sc > max_score) max_score = sc;
          }
          float* rec_t = recalled_p + tok;
          if (!any) {
            for (int64_t m = 0; m < M; ++m) attn[m] = 0.f;
            for (int64_t j = 0; j < Dh; ++j) rec_t[j] = 0.f;
          } else {
            float sum = 0.f;
            for (int64_t m = 0; m < M; ++m) {
              attn[m] = expf(scores[m] - max_score);
              sum += attn[m];
            }
            float inv = 1.f / sum;
            for (int64_t j = 0; j < Dh; ++j) rec_t[j] = 0.f;
            for (int64_t m = 0; m < M; ++m) {
              attn[m] *= inv;
              const float* row = SV.data() + m * Dh;
              for (int64_t j = 0; j < Dh; ++j) rec_t[j] += attn[m] * row[j];
            }
          }

          for (int64_t m = 0; m < M; ++m) {
            float s = (m == victim) ? promote : 0.f;
            float* mk = mixk.data() + m * Dh;
            float* mv = mixv.data() + m * Dh;
            float* ok = SK.data() + m * Dh;
            float* ov = SV.data() + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) {
              mk[j] = (1.f - s) * ok[j] + s * kk[j];
              mv[j] = (1.f - s) * ov[j] + s * vv[j];
            }
            float ss = 0.f;
            for (int64_t j = 0; j < Dh; ++j) ss += mk[j] * mk[j];
            if (ss > 0.f) {
              float nrm = std::sqrt(ss);
              float denom = nrm < norm_eps ? norm_eps : nrm;
              float inv = 1.f / denom;
              for (int64_t j = 0; j < Dh; ++j) ok[j] = mk[j] * inv;
            } else {
              for (int64_t j = 0; j < Dh; ++j) ok[j] = mk[j];
            }
            for (int64_t j = 0; j < Dh; ++j) ov[j] = mv[j];
            float stamp = static_cast<float>(step0 + t + 1);
            REC[m] = (1.f - s) * REC[m] + s * stamp;
          }
        }
        std::memcpy(state_out_p + s_off, S.data(), sizeof(float) * Dh * Dh);
        std::memcpy(sk_out_p + slot_off, SK.data(), sizeof(float) * M * Dh);
        std::memcpy(sv_out_p + slot_off, SV.data(), sizeof(float) * M * Dh);
        std::memcpy(rec_out_p + rec_off, REC.data(), sizeof(float) * M);
      }
    });
  }
  std::vector<at::Tensor> result{fast, recalled, state_out, sk_out, sv_out, rec_out};
  if (save_history) {
    result.insert(result.end(), {state_seq, sk_seq, sv_seq, rec_seq});
  }
  return result;
}

std::vector<at::Tensor> scan_backward(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor beta, at::Tensor gamma,
    at::Tensor state_seq, at::Tensor sk_seq, at::Tensor sv_seq, at::Tensor rec_seq,
    at::Tensor g_fast, at::Tensor g_recalled, at::Tensor g_state, at::Tensor g_slots_k,
    at::Tensor g_slots_v, double alpha, double tau, double scale) {
  const int64_t B = q.size(0), T = q.size(1), H = q.size(2), Dh = q.size(3);
  const int64_t M = sk_seq.size(3);
  auto gq = at::zeros_like(q);
  auto gk = at::zeros_like(k);
  auto gv = at::zeros_like(v);
  auto gb = at::zeros_like(beta);
  auto gg = at::zeros_like(gamma);
  auto gS0 = at::zeros({B, H, Dh, Dh}, q.options());
  auto gK0 = at::zeros({B, H, M, Dh}, q.options());
  auto gV0 = at::zeros({B, H, M, Dh}, q.options());
  if (T == 0) {
    gS0.copy_(g_state);
    gK0.copy_(g_slots_k);
    gV0.copy_(g_slots_v);
    return {gq, gk, gv, gb, gg, gS0, gK0, gV0};
  }

  const float* q_p = q.data_ptr<float>();
  const float* k_p = k.data_ptr<float>();
  const float* v_p = v.data_ptr<float>();
  const float* beta_p = beta.data_ptr<float>();
  const float* gamma_p = gamma.data_ptr<float>();
  const float* Ss = state_seq.data_ptr<float>();
  const float* SKs = sk_seq.data_ptr<float>();
  const float* SVs = sv_seq.data_ptr<float>();
  const float* Rs = rec_seq.data_ptr<float>();
  const float* gf = g_fast.data_ptr<float>();
  const float* gr = g_recalled.data_ptr<float>();
  const float* g_state_p = g_state.data_ptr<float>();
  const float* g_sk_p = g_slots_k.data_ptr<float>();
  const float* g_sv_p = g_slots_v.data_ptr<float>();
  float* gq_p = gq.data_ptr<float>();
  float* gk_p = gk.data_ptr<float>();
  float* gv_p = gv.data_ptr<float>();
  float* gb_p = gb.data_ptr<float>();
  float* gg_p = gg.data_ptr<float>();
  float* gS0_p = gS0.data_ptr<float>();
  float* gK0_p = gK0.data_ptr<float>();
  float* gV0_p = gV0.data_ptr<float>();
  const float alpha_f = static_cast<float>(alpha);
  const float tau_f = static_cast<float>(tau);
  const float scale_f = static_cast<float>(scale);
  const float norm_eps = 1e-12f;
  const float miss_eps = 1e-6f;
  const float neg = -1.0e9f;

  {
    py::gil_scoped_release release;
    at::parallel_for(0, B * H, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> gS(static_cast<size_t>(Dh * Dh)), gK(static_cast<size_t>(M * Dh));
      std::vector<float> gV(static_cast<size_t>(M * Dh)), S1(static_cast<size_t>(Dh * Dh));
      std::vector<float> err(static_cast<size_t>(Dh)), mixk(static_cast<size_t>(M * Dh));
      std::vector<float> mixv(static_cast<size_t>(M * Dh)), attn(static_cast<size_t>(M));
      std::vector<float> g_mix_k(static_cast<size_t>(M * Dh)), g_mix_v(static_cast<size_t>(M * Dh));
      std::vector<float> g_scores(static_cast<size_t>(M)), scores(static_cast<size_t>(M));
      std::vector<float> g_strength(static_cast<size_t>(M)), g_attn(static_cast<size_t>(M));
      std::vector<float> g_err(static_cast<size_t>(Dh)), gS_e(static_cast<size_t>(Dh));
      std::vector<float> gS_q(static_cast<size_t>(Dh)), gS_k(static_cast<size_t>(Dh));
      for (int64_t bh = begin; bh < end; ++bh) {
        const int64_t b = bh / H;
        const int64_t h = bh % H;
        const int64_t s_off = (b * H + h) * Dh * Dh;
        const int64_t slot_off = (b * H + h) * M * Dh;
        std::memcpy(gS.data(), g_state_p + s_off, sizeof(float) * Dh * Dh);
        std::memcpy(gK.data(), g_sk_p + slot_off, sizeof(float) * M * Dh);
        std::memcpy(gV.data(), g_sv_p + slot_off, sizeof(float) * M * Dh);
        for (int64_t t = T - 1; t >= 0; --t) {
          const int64_t seq = bh * T + t;
          const float* S0 = Ss + seq * Dh * Dh;
          const float* K0 = SKs + seq * M * Dh;
          const float* V0 = SVs + seq * M * Dh;
          const float* R0 = Rs + seq * M;
          const int64_t tok = ((b * T + t) * H + h) * Dh;
          const float* qq = q_p + tok;
          const float* kk = k_p + tok;
          const float* vv = v_p + tok;
          const float* gfast = gf + tok;
          const float* grec = gr + tok;
          const float gam = gamma_p[(b * T + t) * H + h];
          const float bet = beta_p[(b * T + t) * H + h];

          float nerr2 = 0.f, nv2 = 0.f;
          for (int64_t i = 0; i < Dh; ++i) {
            float fp = 0.f;
            float* row = S1.data() + i * Dh;
            const float* prev = S0 + i * Dh;
            for (int64_t j = 0; j < Dh; ++j) row[j] = gam * prev[j];
            for (int64_t j = 0; j < Dh; ++j) fp += row[j] * kk[j];
            err[i] = fp - vv[i];
            nerr2 += err[i] * err[i];
            nv2 += vv[i] * vv[i];
          }
          float nerr = std::sqrt(nerr2);
          float nv = std::sqrt(nv2);
          float miss = nerr / (nv + miss_eps);
          float promote = sigmoid_f(alpha_f * (miss - tau_f));

          int victim = 0;
          bool any = false;
          for (int64_t m = 0; m < M; ++m) {
            if (R0[m] < R0[victim]) victim = static_cast<int>(m);
            if (R0[m] > 0.f) any = true;
          }
          float max_score = 0.f;
          for (int64_t m = 0; m < M; ++m) {
            float dot = 0.f;
            const float* row = K0 + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) dot += row[j] * qq[j];
            float sc = (R0[m] > 0.f) ? scale_f * dot : neg;
            scores[m] = sc;
            if (m == 0 || sc > max_score) max_score = sc;
          }
          if (!any) {
            for (int64_t m = 0; m < M; ++m) attn[m] = 0.f;
          } else {
            float sum = 0.f;
            for (int64_t m = 0; m < M; ++m) {
              attn[m] = expf(scores[m] - max_score);
              sum += attn[m];
            }
            float inv = 1.f / sum;
            for (int64_t m = 0; m < M; ++m) attn[m] *= inv;
          }

          for (int64_t m = 0; m < M; ++m) {
            float s = (m == victim) ? promote : 0.f;
            float* mk = mixk.data() + m * Dh;
            float* mv = mixv.data() + m * Dh;
            const float* ok = K0 + m * Dh;
            const float* ov = V0 + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) {
              mk[j] = (1.f - s) * ok[j] + s * kk[j];
              mv[j] = (1.f - s) * ov[j] + s * vv[j];
            }
          }

          // Normalize backward into g_mix, then mix backward into gK/gV.
          for (int64_t m = 0; m < M; ++m) {
            const float* mk = mixk.data() + m * Dh;
            const float* gy = gK.data() + m * Dh;
            float* gm = g_mix_k.data() + m * Dh;
            float ss = 0.f;
            for (int64_t j = 0; j < Dh; ++j) ss += mk[j] * mk[j];
            if (!(ss > 0.f)) {
              for (int64_t j = 0; j < Dh; ++j) gm[j] = gy[j];
            } else {
              float nrm = std::sqrt(ss);
              if (nrm <= norm_eps) {
                float inv = 1.f / norm_eps;
                for (int64_t j = 0; j < Dh; ++j) gm[j] = gy[j] * inv;
              } else {
                float inv = 1.f / nrm;
                float dot = 0.f;
                for (int64_t j = 0; j < Dh; ++j) dot += gy[j] * mk[j] * inv;
                for (int64_t j = 0; j < Dh; ++j) gm[j] = (gy[j] - mk[j] * inv * dot) * inv;
              }
            }
            const float* gvv = gV.data() + m * Dh;
            float* gmv = g_mix_v.data() + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) gmv[j] = gvv[j];
          }

          for (int64_t m = 0; m < M; ++m) g_strength[m] = 0.f;
          for (int64_t m = 0; m < M; ++m) {
            float s = (m == victim) ? promote : 0.f;
            const float* ok = K0 + m * Dh;
            const float* ov = V0 + m * Dh;
            const float* gmk = g_mix_k.data() + m * Dh;
            const float* gmv = g_mix_v.data() + m * Dh;
            float* nk = gK.data() + m * Dh;
            float* nvslot = gV.data() + m * Dh;
            float gs = 0.f;
            for (int64_t j = 0; j < Dh; ++j) {
              nk[j] = (1.f - s) * gmk[j];
              nvslot[j] = (1.f - s) * gmv[j];
              gs += gmk[j] * (kk[j] - ok[j]) + gmv[j] * (vv[j] - ov[j]);
            }
            g_strength[m] = gs;
          }
          float g_p = g_strength[victim];

          for (int64_t m = 0; m < M; ++m) g_scores[m] = 0.f;
          if (any) {
            float dot_a = 0.f;
            for (int64_t m = 0; m < M; ++m) {
              float ga = 0.f;
              const float* row = V0 + m * Dh;
              for (int64_t j = 0; j < Dh; ++j) ga += grec[j] * row[j];
              g_attn[m] = ga;
              dot_a += ga * attn[m];
            }
            for (int64_t m = 0; m < M; ++m) {
              if (!(R0[m] > 0.f)) continue;
              g_scores[m] = attn[m] * (g_attn[m] - dot_a);
              float* nk = gK.data() + m * Dh;
              float* nvslot = gV.data() + m * Dh;
              for (int64_t j = 0; j < Dh; ++j) {
                nk[j] += g_scores[m] * scale_f * qq[j];
                nvslot[j] += attn[m] * grec[j];
              }
            }
          } else {
            // attn is zero, slot values get no read gradient
          }
          float* gq_t = gq_p + tok;
          for (int64_t m = 0; m < M; ++m) {
            if (!(g_scores[m] != 0.f)) continue;
            const float* row = K0 + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) gq_t[j] += g_scores[m] * scale_f * row[j];
          }

          float sp = promote * (1.f - promote);
          float g_miss = g_p * sp * alpha_f;
          float g_nerr = g_miss / (nv + miss_eps);
          float g_nv = -g_miss * nerr / ((nv + miss_eps) * (nv + miss_eps));
          for (int64_t i = 0; i < Dh; ++i) g_err[i] = 0.f;
          if (nerr > 0.f) {
            float inv = g_nerr / nerr;
            for (int64_t i = 0; i < Dh; ++i) g_err[i] = inv * err[i];
          }
          float* gv_t = gv_p + tok;
          if (nv > 0.f) {
            float inv = g_nv / nv;
            for (int64_t i = 0; i < Dh; ++i) gv_t[i] += inv * vv[i];
          }

          // S2 grad is gS. err and k and beta feed the rank-1 update.
          float g_beta = 0.f;
          std::fill(gS_e.begin(), gS_e.end(), 0.f);
          for (int64_t i = 0; i < Dh; ++i) {
            float acc_k = 0.f;
            const float* row = gS.data() + i * Dh;
            for (int64_t j = 0; j < Dh; ++j) {
              acc_k += row[j] * kk[j];
              float write_grad = row[j] * err[i];
              g_beta += write_grad * kk[j];
              gS_e[j] += write_grad;
            }
            g_err[i] -= bet * acc_k;
          }
          float* gk_t = gk_p + tok;
          for (int64_t j = 0; j < Dh; ++j) gk_t[j] -= bet * gS_e[j];
          gb_p[(b * T + t) * H + h] -= g_beta;

          for (int64_t i = 0; i < Dh; ++i) gv_t[i] -= g_err[i];

          // fast = S1 @ q, pred = S1 @ k
          std::fill(gS_q.begin(), gS_q.end(), 0.f);
          std::fill(gS_k.begin(), gS_k.end(), 0.f);
          float g_gamma = 0.f;
          for (int64_t i = 0; i < Dh; ++i) {
            float* row = gS.data() + i * Dh;
            const float* prev = S0 + i * Dh;
            const float* decayed = S1.data() + i * Dh;
            for (int64_t j = 0; j < Dh; ++j) {
              gS_q[j] += gfast[i] * decayed[j];
              gS_k[j] += g_err[i] * decayed[j];
              row[j] += gfast[i] * qq[j] + g_err[i] * kk[j];
              g_gamma += row[j] * prev[j];
              row[j] *= gam;
            }
          }
          for (int64_t j = 0; j < Dh; ++j) {
            gq_t[j] += gS_q[j];
            gk_t[j] += gS_k[j];
          }
          for (int64_t m = 0; m < M; ++m) {
            float s = (m == victim) ? promote : 0.f;
            if (s == 0.f) continue;
            const float* gmk = g_mix_k.data() + m * Dh;
            const float* gmv = g_mix_v.data() + m * Dh;
            for (int64_t j = 0; j < Dh; ++j) {
              gk_t[j] += s * gmk[j];
              gv_t[j] += s * gmv[j];
            }
          }

          gg_p[(b * T + t) * H + h] += g_gamma;
        }
        std::memcpy(gS0_p + s_off, gS.data(), sizeof(float) * Dh * Dh);
        std::memcpy(gK0_p + slot_off, gK.data(), sizeof(float) * M * Dh);
        std::memcpy(gV0_p + slot_off, gV.data(), sizeof(float) * M * Dh);
      }
    });
  }
  return {gq, gk, gv, gb, gg, gS0, gK0, gV0};
}
"""


def _build():
    import hashlib
    import importlib.util
    import subprocess
    import sysconfig
    from pathlib import Path

    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    digest = hashlib.sha256(_CPP.encode()).hexdigest()[:16]
    cache = Path.home() / ".cache" / "loom-scan"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"loom_scan_{digest}.so"
    if not so.exists():
        src = cache / f"loom_scan_{digest}.cpp"
        src.write_text(
            _CPP
            + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
            + '  m.def("scan_forward", &scan_forward);\n'
            + '  m.def("scan_backward", &scan_backward);\n'
            + "}\n"
        )
        abi = "1" if torch.compiled_with_cxx11_abi() else "0"
        includes = [*include_paths(), sysconfig.get_path("include")]
        libs = library_paths()
        cmd = [
            "g++", "-O3", "-std=c++20", "-fPIC", "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            "-DTORCH_EXTENSION_NAME=loom_scan",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            *[f"-I{path}" for path in includes],
            str(src), "-o", str(so),
            *[f"-L{path}" for path in libs],
            "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10",
            "-Wl,-rpath," + ":".join(libs),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            so.unlink(missing_ok=True)
            lines = [line for line in proc.stderr.splitlines() if "error:" in line][:12]
            raise RuntimeError("\n".join(lines) or proc.stderr[-2000:])
    spec = importlib.util.spec_from_file_location("loom_scan", so)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load():
    global _EXT, _FAILED, _ERR
    if _EXT is not None or _FAILED:
        return _EXT
    try:
        _EXT = _build()
    except Exception as exc:
        _FAILED = True
        _ERR = exc
        _EXT = None
    return _EXT


@lru_cache(maxsize=1)
def _load_cuda():
    global _CUDA_ERR
    try:
        import os

        prebuilt = os.environ.get("LOOM_CUDA_EXTENSION")
        if prebuilt:
            import importlib.util

            spec = importlib.util.spec_from_file_location("loom_scan_cuda", prebuilt)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load prebuilt CUDA scan at {prebuilt}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        from torch.utils.cpp_extension import load

        sources = Path(__file__).with_name("csrc")
        return load(
            name="loom_scan_cuda",
            sources=[str(sources / "scan_cuda.cpp"), str(sources / "scan_cuda.cu")],
            extra_cuda_cflags=["--fmad=false"],
            with_cuda=True,
        )
    except Exception as exc:
        _CUDA_ERR = exc
        return None


class _FusedScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ext, q, k, v, beta, gamma, state, slots_k, slots_v, recency, step0, alpha, tau, scale):
        out = ext.scan_forward(
            q, k, v, beta, gamma, state, slots_k, slots_v, recency,
            step0, alpha, tau, scale, True,
        )
        fast, recalled, state_o, sk_o, sv_o, rec_o, *history = out
        ctx.save_for_backward(q, k, v, beta, gamma, *history)
        ctx.ext = ext
        ctx.params = (alpha, tau, scale)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(rec_o)
        return fast, recalled, state_o, sk_o, sv_o, rec_o

    @staticmethod
    def backward(ctx, g_fast, g_recalled, g_state, g_sk, g_sv, _g_rec):
        q, k, v, beta, gamma, *history = ctx.saved_tensors

        def densify(grad, like):
            if grad is None:
                return torch.zeros_like(like)
            return grad.contiguous()

        g_fast = densify(g_fast, q)
        g_recalled = densify(g_recalled, q)
        if q.is_cuda:
            cache_grads = tuple(grad.contiguous() if grad is not None else None for grad in (g_state, g_sk, g_sv))
        else:
            state_seq, sk_seq = history[:2]
            state_shape = state_seq.shape[:2] + state_seq.shape[3:]
            slot_shape = sk_seq.shape[:2] + sk_seq.shape[3:]
            cache_grads = (
                q.new_zeros(state_shape) if g_state is None else g_state.contiguous(),
                q.new_zeros(slot_shape) if g_sk is None else g_sk.contiguous(),
                q.new_zeros(slot_shape) if g_sv is None else g_sv.contiguous(),
            )
        gq, gk, gv, gb, gg, gs, gsk, gsv = ctx.ext.scan_backward(
            q, k, v, beta, gamma, *history, g_fast, g_recalled, *cache_grads, *ctx.params,
        )
        return None, gq, gk, gv, gb, gg, gs, gsk, gsv, None, None, None, None, None


def fused_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    gamma: Tensor,
    state: Tensor,
    slots_k: Tensor,
    slots_v: Tensor,
    recency: Tensor,
    step0: int,
    alpha: float,
    tau: float,
    scale: float,
):
    """Run the scan. Returns None when the fused kernel is unavailable."""
    if q.dtype != torch.float32:
        return None
    if q.device.type == "cuda":
        ext = _load_cuda()
    elif q.device.type == "cpu":
        ext = _load()
    else:
        return None
    if ext is None:
        return None
    inputs = tuple(
        tensor.contiguous() for tensor in (q, k, v, beta, gamma, state, slots_k, slots_v, recency)
    )
    params = (step0, alpha, tau, scale)
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in inputs[:8]):
        return _FusedScan.apply(ext, *inputs, *params)
    return tuple(ext.scan_forward(*inputs, *params, False))
