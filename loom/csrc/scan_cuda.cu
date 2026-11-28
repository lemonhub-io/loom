#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int threads = 128;
constexpr int warp_size = 32;
constexpr float norm_eps = 1e-12f;
constexpr float miss_eps = 1e-6f;

struct Scan {
  const float *q, *k, *v, *beta, *gamma;
  int64_t time, heads, dim, slots;
  float alpha, tau, scale;

  __device__ int64_t token(int64_t pair, int64_t t) const {
    return (pair / heads * time + t) * heads + pair % heads;
  }
};

struct History {
  float *state, *keys, *values, *recency;
};

struct Bank {
  float *state, *keys, *values, *recency;
};

struct Initial {
  const float *state, *keys, *values, *recency;
};

void check_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& state,
    const at::Tensor& keys, const at::Tensor& values, const at::Tensor& recency) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 4, "expected CUDA queries of shape [B, T, H, Dh]");
  for (const auto& tensor : {q, k, v, beta, gamma, state, keys, values, recency}) {
    TORCH_CHECK(tensor.device() == q.device() && tensor.scalar_type() == at::kFloat &&
                tensor.is_contiguous(), "CUDA scan expects contiguous float32 tensors on one device");
  }
  const auto b = q.size(0), t = q.size(1), h = q.size(2), d = q.size(3);
  TORCH_CHECK(h > 0 && d > 0 && k.sizes() == q.sizes() && v.sizes() == q.sizes(), "invalid CUDA scan q/k/v");
  TORCH_CHECK(beta.sizes() == c10::IntArrayRef({b, t, h}) &&
              gamma.sizes() == beta.sizes(), "invalid CUDA scan rates");
  TORCH_CHECK(state.sizes() == c10::IntArrayRef({b, h, d, d}), "invalid CUDA scan state");
  TORCH_CHECK(keys.dim() == 4 && keys.size(0) == b && keys.size(1) == h &&
              keys.size(2) > 0 && keys.size(3) == d && values.sizes() == keys.sizes() &&
              recency.sizes() == c10::IntArrayRef({b, h, keys.size(2)}), "invalid CUDA scan slots");
}

// Shared scratch is reused after all threads have read the returned sums.
__device__ float2 block_sum(float2 x, float2* sums) {
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  for (int offset = warp_size / 2; offset; offset /= 2) {
    x.x += __shfl_down_sync(0xffffffff, x.x, offset);
    x.y += __shfl_down_sync(0xffffffff, x.y, offset);
  }
  if (lane == 0) sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    x = lane < threads / warp_size ? sums[lane] : make_float2(0.f, 0.f);
    for (int offset = warp_size / 2; offset; offset /= 2) {
      x.x += __shfl_down_sync(0xffffffff, x.x, offset);
      x.y += __shfl_down_sync(0xffffffff, x.y, offset);
    }
    if (lane == 0) sums[0] = x;
  }
  __syncthreads();
  x = sums[0];
  __syncthreads();
  return x;
}

__device__ float dot(const float* x, const float* y, int64_t size) {
  float result = 0.f;
  for (int64_t i = 0; i < size; ++i) result += x[i] * y[i];
  return result;
}

__device__ float promotion(float error_norm, float value_norm, const Scan& scan) {
  const float logit = scan.alpha * (error_norm / (value_norm + miss_eps) - scan.tau);
  const float e = expf(-fabsf(logit));
  return logit >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}

__device__ void slot_weights(
    const Scan& scan, const float* query, const float* keys, const float* recency,
    float* weights, int64_t* victim) {
  for (int64_t m = threadIdx.x; m < scan.slots; m += threads) {
    weights[m] = recency[m] > 0.f ? scan.scale * dot(query, keys + m * scan.dim, scan.dim) : -1e9f;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *victim = 0;
    bool occupied = false;
    float high = weights[0];
    for (int64_t m = 0; m < scan.slots; ++m) {
      if (recency[m] < recency[*victim]) *victim = m;
      occupied |= recency[m] > 0.f;
      high = fmaxf(high, weights[m]);
    }
    float sum = 0.f;
    for (int64_t m = 0; m < scan.slots; ++m) {
      weights[m] = occupied ? expf(weights[m] - high) : 0.f;
      sum += weights[m];
    }
    const float inv = occupied ? 1.f / sum : 0.f;
    for (int64_t m = 0; m < scan.slots; ++m) weights[m] *= inv;
  }
  __syncthreads();
}

__global__ void forward_kernel(
    Scan scan, Initial initial, Bank output, History history, int64_t step,
    float* fast, float* recalled, float* scratch) {
  const int64_t pair = blockIdx.x;
  const int64_t d = scan.dim, msize = scan.slots * d, ssize = d * d;
  float* state = output.state + pair * ssize;
  float* keys = output.keys + pair * msize;
  float* values = output.values + pair * msize;
  float* recency = output.recency + pair * scan.slots;
  float* error = scratch + pair * (d + scan.slots);
  float* weights = error + d;
  __shared__ float2 sums[threads / warp_size];
  __shared__ int64_t victim;

  for (int64_t j = threadIdx.x; j < ssize; j += threads) state[j] = initial.state[pair * ssize + j];
  for (int64_t j = threadIdx.x; j < msize; j += threads) {
    keys[j] = initial.keys[pair * msize + j];
    values[j] = initial.values[pair * msize + j];
  }
  for (int64_t m = threadIdx.x; m < scan.slots; m += threads) recency[m] = initial.recency[pair * scan.slots + m];
  __syncthreads();

  for (int64_t t = 0; t < scan.time; ++t) {
    const int64_t token = scan.token(pair, t), offset = token * d;
    const int64_t record = pair * scan.time + t;
    const float* query = scan.q + offset;
    const float* key = scan.k + offset;
    const float* value = scan.v + offset;
    const float decay = scan.gamma[token], write = scan.beta[token];

    if (history.keys != nullptr) {
      for (int64_t j = threadIdx.x; j < msize; j += threads) {
        history.keys[record * msize + j] = keys[j];
        history.values[record * msize + j] = values[j];
      }
      for (int64_t m = threadIdx.x; m < scan.slots; m += threads) {
        history.recency[record * scan.slots + m] = recency[m];
      }
    }

    float2 norms = make_float2(0.f, 0.f);
    for (int64_t i = threadIdx.x; i < d; i += threads) {
      float* row = state + i * d;
      float fast_read = 0.f, predicted = 0.f;
      for (int64_t j = 0; j < d; ++j) {
        if (history.state != nullptr) history.state[record * ssize + i * d + j] = row[j];
        row[j] *= decay;
        fast_read += row[j] * query[j];
        predicted += row[j] * key[j];
      }
      const float e = predicted - value[i];
      fast[offset + i] = fast_read;
      error[i] = e;
      norms.x += e * e;
      norms.y += value[i] * value[i];
    }
    norms = block_sum(norms, sums);
    const float mix = promotion(sqrtf(norms.x), sqrtf(norms.y), scan);
    for (int64_t i = threadIdx.x; i < ssize; i += threads) {
      state[i] -= (write * error[i / d]) * key[i % d];
    }

    slot_weights(scan, query, keys, recency, weights, &victim);
    for (int64_t j = threadIdx.x; j < d; j += threads) {
      float result = 0.f;
      for (int64_t m = 0; m < scan.slots; ++m) result += weights[m] * values[m * d + j];
      recalled[offset + j] = result;
    }
    __syncthreads();

    for (int64_t m = threadIdx.x; m < scan.slots; m += threads) {
      const float w = m == victim ? mix : 0.f;
      const float keep = 1.f - w;
      float* old_key = keys + m * d;
      float* old_value = values + m * d;
      float square = 0.f;
      for (int64_t j = 0; j < d; ++j) {
        old_key[j] = keep * old_key[j] + w * key[j];
        old_value[j] = keep * old_value[j] + w * value[j];
        square += old_key[j] * old_key[j];
      }
      if (square > 0.f) {
        const float inv = 1.f / fmaxf(norm_eps, sqrtf(square));
        for (int64_t j = 0; j < d; ++j) old_key[j] *= inv;
      }
      recency[m] = keep * recency[m] + w * static_cast<float>(step + t + 1);
    }
    __syncthreads();
  }
}

struct InputGrads {
  const float *fast, *recalled, *state, *keys, *values;
};

struct OutputGrads {
  float *q, *k, *v, *beta, *gamma, *state, *keys, *values;
};

__global__ void backward_kernel(
    Scan scan, Initial history, InputGrads input, OutputGrads output, float* scratch) {
  const int64_t pair = blockIdx.x;
  const int64_t d = scan.dim, msize = scan.slots * d, ssize = d * d;
  float* grad_state = output.state + pair * ssize;
  float* grad_keys = output.keys + pair * msize;
  float* grad_values = output.values + pair * msize;
  float* error = scratch + pair * (2 * d + 2 * scan.slots);
  float* grad_error = error + d;
  float* weights = grad_error + d;
  float* grad_scores = weights + scan.slots;
  __shared__ float2 sums[threads / warp_size];
  __shared__ float grad_mix;
  __shared__ int64_t victim;

  for (int64_t j = threadIdx.x; j < ssize; j += threads) grad_state[j] = input.state[pair * ssize + j];
  for (int64_t j = threadIdx.x; j < msize; j += threads) {
    grad_keys[j] = input.keys[pair * msize + j];
    grad_values[j] = input.values[pair * msize + j];
  }
  __syncthreads();

  for (int64_t t = scan.time - 1; t >= 0; --t) {
    const int64_t token = scan.token(pair, t), offset = token * d;
    const int64_t record = pair * scan.time + t;
    const float* query = scan.q + offset;
    const float* key = scan.k + offset;
    const float* value = scan.v + offset;
    const float* gfast = input.fast + offset;
    const float* grecalled = input.recalled + offset;
    const float* state = history.state + record * ssize;
    const float* keys = history.keys + record * msize;
    const float* values = history.values + record * msize;
    const float* recency = history.recency + record * scan.slots;
    float* gquery = output.q + offset;
    float* gkey = output.k + offset;
    float* gvalue = output.v + offset;
    const float decay = scan.gamma[token], write = scan.beta[token];

    float2 squared = make_float2(0.f, 0.f);
    for (int64_t i = threadIdx.x; i < d; i += threads) {
      float predicted = 0.f;
      for (int64_t j = 0; j < d; ++j) predicted += (decay * state[i * d + j]) * key[j];
      const float e = predicted - value[i];
      error[i] = e;
      squared.x += e * e;
      squared.y += value[i] * value[i];
    }
    squared = block_sum(squared, sums);
    const float error_norm = sqrtf(squared.x), value_norm = sqrtf(squared.y);
    const float mix = promotion(error_norm, value_norm, scan);

    slot_weights(scan, query, keys, recency, weights, &victim);
    float weighted = 0.f;
    for (int64_t m = threadIdx.x; m < scan.slots; m += threads) {
      const float g = dot(grecalled, values + m * d, d);
      grad_scores[m] = g;
      weighted += g * weights[m];
    }
    weighted = block_sum(make_float2(weighted, 0.f), sums).x;

    // Backpropagate through normalization and the write, then through the slot read.
    for (int64_t m = threadIdx.x; m < scan.slots; m += threads) {
      const bool replaced = m == victim;
      const float w = replaced ? mix : 0.f;
      const float keep = 1.f - w;
      const float* old_key = keys + m * d;
      const float* old_value = values + m * d;
      float* gk = grad_keys + m * d;
      float* gv = grad_values + m * d;
      float square = 0.f, dot_gradient = 0.f;
      for (int64_t j = 0; j < d; ++j) {
        const float mixed = keep * old_key[j] + w * key[j];
        square += mixed * mixed;
        dot_gradient += mixed * gk[j];
      }
      const float norm = sqrtf(square);
      const float inv = square > 0.f ? 1.f / fmaxf(norm_eps, norm) : 1.f;
      const float projection = norm > norm_eps ? dot_gradient * inv : 0.f;
      const float score_grad = recency[m] > 0.f ? scan.scale * weights[m] * (grad_scores[m] - weighted) : 0.f;
      grad_scores[m] = score_grad;
      float strength_grad = 0.f;
      for (int64_t j = 0; j < d; ++j) {
        const float mixed = keep * old_key[j] + w * key[j];
        const float norm_grad = (gk[j] - mixed * inv * projection) * inv;
        const float value_grad = gv[j];
        if (replaced) {
          strength_grad += norm_grad * (key[j] - old_key[j]) + value_grad * (value[j] - old_value[j]);
          gkey[j] = w * norm_grad;
          gvalue[j] = w * value_grad;
        }
        gk[j] = keep * norm_grad + score_grad * query[j];
        gv[j] = keep * value_grad + weights[m] * grecalled[j];
      }
      if (replaced) grad_mix = strength_grad;
    }
    __syncthreads();

    const float miss_grad = grad_mix * mix * (1.f - mix) * scan.alpha;
    const float denominator = value_norm + miss_eps;
    const float error_scale = error_norm > 0.f ? miss_grad / denominator / error_norm : 0.f;
    const float value_scale = value_norm > 0.f ? -miss_grad * error_norm / (denominator * denominator * value_norm) : 0.f;
    float gbeta = 0.f;
    for (int64_t i = threadIdx.x; i < d; i += threads) {
      const float projected = dot(grad_state + i * d, key, d);
      grad_error[i] = error_scale * error[i] - write * projected;
      gbeta -= error[i] * projected;
    }
    __syncthreads();

    for (int64_t j = threadIdx.x; j < d; j += threads) {
      float dq = 0.f, dk = 0.f, written_key = 0.f;
      for (int64_t i = 0; i < d; ++i) {
        const float decayed = decay * state[i * d + j];
        dq += gfast[i] * decayed;
        dk += grad_error[i] * decayed;
        written_key += grad_state[i * d + j] * error[i];
      }
      for (int64_t m = 0; m < scan.slots; ++m) dq += grad_scores[m] * keys[m * d + j];
      gquery[j] = dq;
      gkey[j] += dk - write * written_key;
      gvalue[j] += value_scale * value[j] - grad_error[j];
    }
    __syncthreads();

    float ggamma = 0.f;
    for (int64_t index = threadIdx.x; index < ssize; index += threads) {
      const int64_t i = index / d, j = index % d;
      const float g = grad_state[index] + gfast[i] * query[j] + grad_error[i] * key[j];
      ggamma += g * state[index];
      grad_state[index] = decay * g;
    }
    const float2 rates = block_sum(make_float2(gbeta, ggamma), sums);
    if (threadIdx.x == 0) {
      output.beta[token] = rates.x;
      output.gamma[token] = rates.y;
    }
  }
}

Scan scan_inputs(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, int64_t slots,
    double alpha, double tau, double scale) {
  return {
      q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
      beta.data_ptr<float>(), gamma.data_ptr<float>(),
      q.size(1), q.size(2), q.size(3), slots,
      static_cast<float>(alpha), static_cast<float>(tau), static_cast<float>(scale),
  };
}

}  // namespace

std::vector<at::Tensor> scan_forward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& state,
    const at::Tensor& slots_k, const at::Tensor& slots_v, const at::Tensor& recency,
    int64_t step, double alpha, double tau, double scale, bool save_history) {
  check_forward(q, k, v, beta, gamma, state, slots_k, slots_v, recency);
  const c10::cuda::CUDAGuard guard(q.device());
  const auto params = scan_inputs(q, k, v, beta, gamma, slots_k.size(2), alpha, tau, scale);
  const auto b = q.size(0), h = params.heads, t = params.time, d = params.dim, m = params.slots;
  auto fast = at::empty_like(q), recalled = at::empty_like(q);
  auto s = at::empty_like(state), sk = at::empty_like(slots_k);
  auto sv = at::empty_like(slots_v), r = at::empty_like(recency);
  std::vector<at::Tensor> result{fast, recalled, s, sk, sv, r};
  History history{};
  if (save_history) {
    auto hs = at::empty({b, h, t, d, d}, q.options());
    auto hk = at::empty({b, h, t, m, d}, q.options());
    auto hv = at::empty_like(hk);
    auto hr = at::empty({b, h, t, m}, q.options());
    history = {hs.data_ptr<float>(), hk.data_ptr<float>(), hv.data_ptr<float>(), hr.data_ptr<float>()};
    result.insert(result.end(), {hs, hk, hv, hr});
  }
  if (b > 0) {
    auto scratch = at::empty({b, h, d + m}, q.options());
    const Initial initial{state.data_ptr<float>(), slots_k.data_ptr<float>(), slots_v.data_ptr<float>(), recency.data_ptr<float>()};
    const Bank bank{s.data_ptr<float>(), sk.data_ptr<float>(), sv.data_ptr<float>(), r.data_ptr<float>()};
    forward_kernel<<<b * h, threads, 0, c10::cuda::getCurrentCUDAStream(q.get_device())>>>(
        params, initial, bank, history, step, fast.data_ptr<float>(), recalled.data_ptr<float>(), scratch.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return result;
}

std::vector<at::Tensor> scan_backward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& state_history,
    const at::Tensor& key_history, const at::Tensor& value_history, const at::Tensor& recency_history,
    const at::Tensor& grad_fast, const at::Tensor& grad_recalled, const at::Tensor& grad_state,
    const at::Tensor& grad_slots_k, const at::Tensor& grad_slots_v,
    double alpha, double tau, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const auto params = scan_inputs(q, k, v, beta, gamma, key_history.size(3), alpha, tau, scale);
  auto gq = at::empty_like(q), gk = at::empty_like(k), gv = at::empty_like(v);
  auto gb = at::empty_like(beta), gg = at::empty_like(gamma);
  auto gs = at::empty_like(grad_state), gsk = at::empty_like(grad_slots_k), gsv = at::empty_like(grad_slots_v);
  if (q.size(0) > 0) {
    auto scratch = at::empty({q.size(0), params.heads, 2 * (params.dim + params.slots)}, q.options());
    const Initial history{
        state_history.data_ptr<float>(), key_history.data_ptr<float>(),
        value_history.data_ptr<float>(), recency_history.data_ptr<float>()};
    const InputGrads input{
        grad_fast.data_ptr<float>(), grad_recalled.data_ptr<float>(), grad_state.data_ptr<float>(),
        grad_slots_k.data_ptr<float>(), grad_slots_v.data_ptr<float>()};
    const OutputGrads output{
        gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), gb.data_ptr<float>(), gg.data_ptr<float>(),
        gs.data_ptr<float>(), gsk.data_ptr<float>(), gsv.data_ptr<float>()};
    backward_kernel<<<q.size(0) * params.heads, threads, 0, c10::cuda::getCurrentCUDAStream(q.get_device())>>>(
        params, history, input, output, scratch.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {gq, gk, gv, gb, gg, gs, gsk, gsv};
}
