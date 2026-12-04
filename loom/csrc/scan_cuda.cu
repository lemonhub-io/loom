#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <math_constants.h>

#include <cstdint>
#include <optional>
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

struct Bank {
  float *state, *keys, *values, *recency;
};

struct Initial {
  const float *state, *keys, *values, *recency;
};

template <class Float, class Index>
struct History {
  Float *checkpoints, *steps;
  Index* victims;
};

constexpr int64_t shared_floats = 32 * 1024 / sizeof(float);
constexpr int64_t checkpoint_steps = 4;
constexpr int64_t step_scalars = 3;  // promotion, error norm, value norm
constexpr int state_rows = threads / warp_size;
constexpr int state_tiles = warp_size / state_rows;
constexpr int gradient_width = 2 * warp_size + 2;  // q, k, beta, gamma

struct Layout {
  int64_t matrix, bank, width, interval, forward_shared, backward_shared;
};

Layout layout_for(int64_t dim, int64_t slots) {
  const int64_t matrix = dim * dim;
  const int64_t bank = matrix + 2 * slots * dim;
  const int64_t width = dim + slots + step_scalars;
  const int64_t forward = bank + dim + 2 * slots;
  const int64_t scratch = dim + slots;
  const int64_t interval = checkpoint_steps * bank + scratch <= shared_floats ? checkpoint_steps : 1;
  const int64_t backward = interval * bank + scratch;
  return {matrix, bank, width, interval,
          forward <= shared_floats ? forward : 0,
          backward <= shared_floats ? backward : 0};
}

bool split_state(const Scan& scan, const Layout& layout, int64_t pairs) {
  // Extra launches and partials pay off when the fused grid leaves SMs idle.
  return scan.dim == warp_size && scan.time >= warp_size && layout.interval == checkpoint_steps &&
      pairs < at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
}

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

// The reduction is broadcast so every lane can use it to update its own element.
__device__ float warp_sum(float x) {
  for (int offset = warp_size / 2; offset; offset /= 2) {
    x += __shfl_down_sync(0xffffffff, x, offset);
  }
  return __shfl_sync(0xffffffff, x, 0);
}

__device__ float2 block_sum(float2 x, float2* sums) {
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  x = make_float2(warp_sum(x.x), warp_sum(x.y));
  if (lane == 0) sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    x = lane < threads / warp_size ? sums[lane] : make_float2(0.f, 0.f);
    x = make_float2(warp_sum(x.x), warp_sum(x.y));
    if (lane == 0) sums[threads / warp_size] = x;
  }
  __syncthreads();
  return sums[threads / warp_size];
}

__device__ float promotion(float error_norm, float value_norm, const Scan& scan) {
  const float logit = scan.alpha * (error_norm / (value_norm + miss_eps) - scan.tau);
  const float e = expf(-fabsf(logit));
  return logit >= 0.f ? 1.f / (1.f + e) : e / (1.f + e);
}

__device__ float dot_partial(const float* x, const float* y, int64_t size, int lane) {
  float result = 0.f;
  for (int64_t i = lane; i < size; i += warp_size) result += x[i] * y[i];
  return result;
}

__device__ void slot_weights(
    const Scan& scan, const float* query, const float* keys, const float* recency,
    float* weights, int64_t* victim) {
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  for (int64_t m = warp; m < scan.slots; m += threads / warp_size) {
    const bool occupied = recency[m] > 0.f;
    const float score = occupied ? scan.scale * warp_sum(dot_partial(query, keys + m * scan.dim, scan.dim, lane)) : -1e9f;
    if (lane == 0) weights[m] = score;
  }
  __syncthreads();
  if (scan.slots <= warp_size) {
    if (warp == 0) {
      const bool valid = lane < scan.slots;
      const float age = valid ? recency[lane] : CUDART_INF_F;
      const float score = valid ? weights[lane] : -CUDART_INF_F;
      float oldest = age, high = score;
      for (int offset = warp_size / 2; offset; offset /= 2) {
        oldest = fminf(oldest, __shfl_down_sync(0xffffffff, oldest, offset));
        high = fmaxf(high, __shfl_down_sync(0xffffffff, high, offset));
      }
      oldest = __shfl_sync(0xffffffff, oldest, 0);
      high = __shfl_sync(0xffffffff, high, 0);
      const unsigned oldest_lanes = __ballot_sync(0xffffffff, valid && age == oldest);
      const bool occupied = __any_sync(0xffffffff, valid && age > 0.f);
      const float weight = occupied && valid ? expf(score - high) : 0.f;
      const float sum = warp_sum(weight);
      if (lane == 0) *victim = oldest_lanes ? __ffs(oldest_lanes) - 1 : 0;
      if (valid) weights[lane] = occupied ? weight / sum : 0.f;
    }
  } else if (threadIdx.x == 0) {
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

// Use the same write in forward and replay, including normalization of untouched keys.
__device__ void write_slots(
    int64_t d, int64_t slots, const float* key, const float* value, int64_t victim, float mix,
    const float* keys, const float* values, float* updated_keys, float* updated_values) {
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  for (int64_t m = warp; m < slots; m += threads / warp_size) {
    const float strength = m == victim ? mix : 0.f;
    const float keep = 1.f - strength;
    float square = 0.f;
    for (int64_t j = lane; j < d; j += warp_size) {
      const int64_t index = m * d + j;
      const float mixed = keep * keys[index] + strength * key[j];
      updated_keys[index] = mixed;
      updated_values[index] = keep * values[index] + strength * value[j];
      square += mixed * mixed;
    }
    square = warp_sum(square);
    if (square > 0.f) {
      const float inv = 1.f / fmaxf(norm_eps, sqrtf(square));
      for (int64_t j = lane; j < d; j += warp_size) updated_keys[m * d + j] *= inv;
    }
  }
}

__device__ float write_state(float decayed, float write, float error, float key) {
  return decayed - (write * error) * key;
}

// The delta rule never mixes value rows. A warp keeps one row in registers
// across the entire token loop, and different row tiles can run on different SMs.
template <bool Training>
__global__ void state_forward_kernel(
    Scan scan, Layout layout, const float* initial, float* final,
    float* checkpoints, float* errors, float* fast) {
  const int lane = threadIdx.x % warp_size;
  const int row = blockIdx.y * state_rows + threadIdx.x / warp_size;
  const int64_t pair = blockIdx.x, cell = row * warp_size + lane;
  const int64_t state_offset = pair * layout.matrix + cell;
  const int64_t chunks = (scan.time + checkpoint_steps - 1) / checkpoint_steps;
  const int64_t error_stride = Training ? layout.width : warp_size;
  float state = initial[state_offset];
  for (int64_t t = 0; t < scan.time; ++t) {
    if constexpr (Training) {
      if (t % checkpoint_steps == 0) {
        checkpoints[(pair * chunks + t / checkpoint_steps) * layout.bank + cell] = state;
      }
    }
    const int64_t token = scan.token(pair, t), offset = token * warp_size;
    const float key = scan.k[offset + lane];
    const float decayed = scan.gamma[token] * state;
    const float read = warp_sum(decayed * scan.q[offset + lane]);
    const float error = warp_sum(decayed * key) - scan.v[offset + row];
    state = write_state(decayed, scan.beta[token], error, key);
    if (lane == 0) {
      fast[offset + row] = read;
      errors[(pair * scan.time + t) * error_stride + row] = error;
    }
  }
  final[state_offset] = state;
}

template <int HeadDim, bool Training, bool SplitState = false>
__global__ void forward_kernel(
    Scan scan, Layout layout, Initial initial, Bank output,
    History<float, int64_t> history, int64_t step,
    float* fast, float* recalled, float* scratch, const float* state_errors) {
  extern __shared__ float local[];
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  const int64_t pair = blockIdx.x;
  const int64_t d = HeadDim ? HeadDim : scan.dim;
  const int64_t msize = scan.slots * d, ssize = layout.matrix;
  const bool resident = layout.forward_shared != 0;
  float* const out_state = output.state + pair * ssize;
  float* const out_keys = output.keys + pair * msize;
  float* const out_values = output.values + pair * msize;
  float* const out_recency = output.recency + pair * scan.slots;
  float* const state = resident ? local : out_state;
  float* const keys = resident ? local + (SplitState ? 0 : ssize) : out_keys;
  float* const values = resident ? keys + msize : out_values;
  float* const recency = resident ? values + msize : out_recency;
  float* const error = resident ? recency + scan.slots : scratch + pair * (d + scan.slots);
  float* const weights = error + d;
  __shared__ float2 sums[threads / warp_size + 1];
  __shared__ int64_t victim;

  if constexpr (!SplitState) {
    for (int64_t j = threadIdx.x; j < ssize; j += threads) state[j] = initial.state[pair * ssize + j];
  }
  for (int64_t j = threadIdx.x; j < msize; j += threads) {
    keys[j] = initial.keys[pair * msize + j];
    values[j] = initial.values[pair * msize + j];
  }
  for (int64_t m = threadIdx.x; m < scan.slots; m += threads) recency[m] = initial.recency[pair * scan.slots + m];
  __syncthreads();

  for (int64_t t = 0; t < scan.time; ++t) {
    const int64_t token = scan.token(pair, t), offset = token * d;
    const float* query = scan.q + offset;
    const float* key = scan.k + offset;
    const float* value = scan.v + offset;
    const float decay = scan.gamma[token], write = scan.beta[token];
    const int64_t record = pair * scan.time + t;
    float* checkpoint = nullptr;
    if constexpr (Training) {
      if (t % layout.interval == 0) {
        const int64_t count = (scan.time + layout.interval - 1) / layout.interval;
        checkpoint = history.checkpoints + (pair * count + t / layout.interval) * layout.bank;
        for (int64_t j = threadIdx.x; j < msize; j += threads) {
          checkpoint[ssize + j] = keys[j];
          checkpoint[ssize + msize + j] = values[j];
        }
      }
    }

    float2 norms = make_float2(0.f, 0.f);
    for (int64_t i = warp; i < d; i += threads / warp_size) {
      float fast_read = 0.f, predicted = 0.f;
      if constexpr (!SplitState) {
        float* row = state + i * d;
        for (int64_t j = lane; j < d; j += warp_size) {
          const float previous = row[j];
          if (checkpoint != nullptr) checkpoint[i * d + j] = previous;
          const float decayed = decay * previous;
          row[j] = decayed;
          fast_read += decayed * query[j];
          predicted += decayed * key[j];
        }
        fast_read = warp_sum(fast_read);
        predicted = warp_sum(predicted);
      }
      if (lane == 0) {
        float e;
        if constexpr (SplitState) {
          e = state_errors[record * (Training ? layout.width : d) + i];
        } else {
          e = predicted - value[i];
          fast[offset + i] = fast_read;
          error[i] = e;
        }
        norms.x += e * e;
        norms.y += value[i] * value[i];
      }
    }
    norms = block_sum(norms, sums);
    const float error_norm = sqrtf(norms.x), value_norm = sqrtf(norms.y);
    const float mix = promotion(error_norm, value_norm, scan);
    if constexpr (!SplitState) {
      for (int64_t i = threadIdx.x; i < d * d; i += threads) {
        state[i] = write_state(state[i], write, error[i / d], key[i % d]);
      }
    }

    slot_weights(scan, query, keys, recency, weights, &victim);
    for (int64_t j = threadIdx.x; j < d; j += threads) {
      float result = 0.f;
      for (int64_t m = 0; m < scan.slots; ++m) result += weights[m] * values[m * d + j];
      recalled[offset + j] = result;
    }
    if constexpr (Training) {
      float* tape = history.steps + record * layout.width;
      if constexpr (!SplitState) {
        for (int64_t j = threadIdx.x; j < d; j += threads) tape[j] = error[j];
      }
      for (int64_t m = threadIdx.x; m < scan.slots; m += threads) tape[d + m] = weights[m];
      if (threadIdx.x == 0) {
        tape[d + scan.slots] = mix;
        tape[d + scan.slots + 1] = error_norm;
        tape[d + scan.slots + 2] = value_norm;
        history.victims[record] = victim;
      }
    }
    __syncthreads();
    write_slots(d, scan.slots, key, value, victim, mix, keys, values, keys, values);
    if (threadIdx.x == 0) {
      recency[victim] = (1.f - mix) * recency[victim] + mix * static_cast<float>(step + t + 1);
    }
    __syncthreads();
  }

  if (resident) {
    if constexpr (!SplitState) {
      for (int64_t j = threadIdx.x; j < ssize; j += threads) out_state[j] = state[j];
    }
    for (int64_t j = threadIdx.x; j < msize; j += threads) {
      out_keys[j] = keys[j];
      out_values[j] = values[j];
    }
    for (int64_t m = threadIdx.x; m < scan.slots; m += threads) out_recency[m] = recency[m];
  }
}

struct InputGrads {
  const float *fast, *recalled, *state, *keys, *values;
};

struct OutputGrads {
  float *q, *k, *v, *beta, *gamma, *state, *keys, *values;
};

template <bool SplitState>
__device__ void replay_step(
    const Scan& scan, const Layout& layout, int64_t d, int64_t token, const float* tape,
    int64_t victim, const float* previous, float* next) {
  const float* key = scan.k + token * d;
  const float* value = scan.v + token * d;
  if constexpr (!SplitState) {
    const float decay = scan.gamma[token], write = scan.beta[token];
    for (int64_t i = threadIdx.x; i < d * d; i += threads) {
      const float decayed = decay * previous[i];
      next[i] = write_state(decayed, write, tape[i / d], key[i % d]);
    }
  }
  const int64_t keys = SplitState ? 0 : layout.matrix;
  const int64_t values = keys + scan.slots * d;
  write_slots(d, scan.slots, key, value, victim, tape[d + scan.slots],
              previous + keys, previous + values, next + keys, next + values);
  __syncthreads();
}

template <int HeadDim, bool SplitState = false>
__global__ void backward_kernel(
    Scan scan, Layout layout, History<const float, const int64_t> history,
    InputGrads input, OutputGrads output, float* scratch, float* miss_error) {
  extern __shared__ float local[];
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  const int64_t pair = blockIdx.x;
  const int64_t d = HeadDim ? HeadDim : scan.dim;
  const int64_t msize = scan.slots * d, ssize = layout.matrix;
  const int64_t state_size = SplitState ? 0 : ssize;
  const int64_t replay_stride = state_size + 2 * msize;
  const bool resident = layout.backward_shared != 0;
  float* const out_state = output.state + pair * ssize;
  float* const out_keys = output.keys + pair * msize;
  float* const out_values = output.values + pair * msize;
  float* const grad_state = resident ? local : out_state;
  float* const grad_keys = resident ? local + state_size : out_keys;
  float* const grad_values = resident ? grad_keys + msize : out_values;
  float* const grad_error = resident ? grad_values + msize : scratch + pair * (d + scan.slots);
  float* const grad_scores = grad_error + d;
  float* const replay = grad_scores + scan.slots;
  __shared__ float2 sums[threads / warp_size + 1];
  __shared__ float grad_mix;

  if constexpr (!SplitState) {
    for (int64_t j = threadIdx.x; j < ssize; j += threads) {
      grad_state[j] = input.state ? input.state[pair * ssize + j] : 0.f;
    }
  }
  for (int64_t j = threadIdx.x; j < msize; j += threads) {
    grad_keys[j] = input.keys ? input.keys[pair * msize + j] : 0.f;
    grad_values[j] = input.values ? input.values[pair * msize + j] : 0.f;
  }
  __syncthreads();

  const int64_t count = (scan.time + layout.interval - 1) / layout.interval;
  for (int64_t chunk = count - 1; chunk >= 0; --chunk) {
    const int64_t begin = chunk * layout.interval;
    const int64_t end = scan.time < begin + layout.interval ? scan.time : begin + layout.interval;
    const float* const checkpoint = history.checkpoints + (pair * count + chunk) * layout.bank + (ssize - state_size);
    const float* previous = checkpoint;
    for (int64_t t = begin; t + 1 < end; ++t) {
      const int64_t record = pair * scan.time + t;
      float* next = replay + (t - begin) * replay_stride;
      replay_step<SplitState>(scan, layout, d, scan.token(pair, t),
                              history.steps + record * layout.width,
                              history.victims[record], previous, next);
      previous = next;
    }

    for (int64_t t = end - 1; t >= begin; --t) {
      const int64_t token = scan.token(pair, t), offset = token * d;
      const int64_t record = pair * scan.time + t;
      const float* query = scan.q + offset;
      const float* key = scan.k + offset;
      const float* value = scan.v + offset;
      const float* gfast = input.fast + offset;
      const float* grecalled = input.recalled + offset;
      const float* state = t == begin ? checkpoint : replay + (t - begin - 1) * replay_stride;
      const float* keys = state + state_size;
      const float* values = keys + msize;
      const float* error = history.steps + record * layout.width;
      const float* weights = error + d;
      const float mix = weights[scan.slots];
      const float error_norm = weights[scan.slots + 1], value_norm = weights[scan.slots + 2];
      const int64_t victim = history.victims[record];
      float* gquery = output.q + offset;
      float* gkey = output.k + offset;
      float* gvalue = output.v + offset;
      const float decay = scan.gamma[token], write = scan.beta[token];

      float weighted = 0.f;
      for (int64_t m = warp; m < scan.slots; m += threads / warp_size) {
        const float g = warp_sum(dot_partial(grecalled, values + m * d, d, lane));
        if (lane == 0) {
          grad_scores[m] = g;
          weighted += g * weights[m];
        }
      }
      weighted = block_sum(make_float2(weighted, 0.f), sums).x;

      // Backpropagate through normalization and the write, then through the slot read.
      for (int64_t m = warp; m < scan.slots; m += threads / warp_size) {
        const bool replaced = m == victim;
        const float strength = replaced ? mix : 0.f;
        const float keep = 1.f - strength;
        const float* old_key = keys + m * d;
        const float* old_value = values + m * d;
        float* gk = grad_keys + m * d;
        float* gv = grad_values + m * d;
        float square = 0.f, dot_gradient = 0.f;
        for (int64_t j = lane; j < d; j += warp_size) {
          const float mixed = keep * old_key[j] + strength * key[j];
          square += mixed * mixed;
          dot_gradient += mixed * gk[j];
        }
        square = warp_sum(square);
        dot_gradient = warp_sum(dot_gradient);
        const float norm = sqrtf(square);
        const float inv = square > 0.f ? 1.f / fmaxf(norm_eps, norm) : 1.f;
        const float projection = norm > norm_eps ? dot_gradient * inv : 0.f;
        // The scalar from the first phase belongs to lane 0. Broadcast its
        // result before that lane overwrites the scratch with the score grad.
        const float score_grad = scan.scale * weights[m] *
            (__shfl_sync(0xffffffff, lane == 0 ? grad_scores[m] : 0.f, 0) - weighted);
        if (lane == 0) grad_scores[m] = score_grad;
        float strength_grad = 0.f;
        for (int64_t j = lane; j < d; j += warp_size) {
          const float mixed = keep * old_key[j] + strength * key[j];
          const float norm_grad = (gk[j] - mixed * inv * projection) * inv;
          const float value_grad = gv[j];
          if (replaced) {
            strength_grad += norm_grad * (key[j] - old_key[j]) + value_grad * (value[j] - old_value[j]);
            gkey[j] = strength * norm_grad;
            gvalue[j] = strength * value_grad;
          }
          gk[j] = keep * norm_grad + score_grad * query[j];
          gv[j] = keep * value_grad + weights[m] * grecalled[j];
        }
        if (replaced) {
          strength_grad = warp_sum(strength_grad);
          if (lane == 0) grad_mix = strength_grad;
        }
      }
      __syncthreads();

      const float miss_grad = grad_mix * mix * (1.f - mix) * scan.alpha;
      const float denominator = value_norm + miss_eps;
      const float error_scale = error_norm > 0.f ? miss_grad / denominator / error_norm : 0.f;
      const float value_scale = value_norm > 0.f ? -miss_grad * error_norm / (denominator * denominator * value_norm) : 0.f;
      if constexpr (SplitState) {
        for (int64_t j = threadIdx.x; j < d; j += threads) {
          float dq = 0.f;
          for (int64_t m = 0; m < scan.slots; ++m) dq += grad_scores[m] * keys[m * d + j];
          gquery[j] = dq;
          gvalue[j] += value_scale * value[j];
          miss_error[record * d + j] = error_scale * error[j];
        }
        __syncthreads();
        continue;
      }
      float gbeta = 0.f;
      for (int64_t i = warp; i < d; i += threads / warp_size) {
        const float projected = warp_sum(dot_partial(grad_state + i * d, key, d, lane));
        if (lane == 0) {
          grad_error[i] = error_scale * error[i] - write * projected;
          gbeta -= error[i] * projected;
        }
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
      for (int64_t index = threadIdx.x; index < d * d; index += threads) {
        const int64_t i = index / d, j = index % d;
        const float g = grad_state[index] + (gfast[i] * query[j] + grad_error[i] * key[j]);
        ggamma += g * state[index];
        grad_state[index] = decay * g;
      }
      const float2 rates = block_sum(make_float2(gbeta, ggamma), sums);
      if (threadIdx.x == 0) {
        output.beta[token] = rates.x;
        output.gamma[token] = rates.y;
      }
      // The next slot reduction may reuse the same scratch.
      __syncthreads();
    }
  }

  if (resident) {
    if constexpr (!SplitState) {
      for (int64_t j = threadIdx.x; j < ssize; j += threads) out_state[j] = grad_state[j];
    }
    for (int64_t j = threadIdx.x; j < msize; j += threads) {
      out_keys[j] = grad_keys[j];
      out_values[j] = grad_values[j];
    }
  }
}

// The slot adjoint supplies dL/d(Sk - v) before the independent row sweeps.
// Each tile writes its own partials, avoiding atomics between state rows.
__global__ void state_backward_kernel(
    Scan scan, Layout layout, const float* checkpoints, const float* tape,
    InputGrads input, OutputGrads output, const float* miss_error, float* partials) {
  const int lane = threadIdx.x % warp_size, warp = threadIdx.x / warp_size;
  const int tile = blockIdx.y, row = tile * state_rows + warp;
  const int64_t pair = blockIdx.x, cell = row * warp_size + lane;
  const int64_t state_offset = pair * layout.matrix + cell;
  const int64_t chunks = (scan.time + checkpoint_steps - 1) / checkpoint_steps;
  float grad_state = input.state ? input.state[state_offset] : 0.f;
  __shared__ float dq[state_rows][warp_size];
  __shared__ float dk[state_rows][warp_size];
  __shared__ float2 rates[state_rows];

  for (int64_t chunk = chunks - 1; chunk >= 0; --chunk) {
    const int64_t begin = chunk * checkpoint_steps;
    float state[checkpoint_steps];
    state[0] = checkpoints[(pair * chunks + chunk) * layout.bank + cell];
    #pragma unroll
    for (int j = 1; j < checkpoint_steps; ++j) {
      const int64_t t = begin + j - 1;
      if (t + 1 >= scan.time) break;
      const int64_t token = scan.token(pair, t), record = pair * scan.time + t;
      state[j] = write_state(scan.gamma[token] * state[j - 1], scan.beta[token],
                             tape[record * layout.width + row], scan.k[token * warp_size + lane]);
    }

    #pragma unroll
    for (int j = checkpoint_steps - 1; j >= 0; --j) {
      const int64_t t = begin + j;
      if (t >= scan.time) continue;
      const int64_t token = scan.token(pair, t), offset = token * warp_size;
      const int64_t record = pair * scan.time + t;
      const float key = scan.k[offset + lane];
      const float decay = scan.gamma[token], write = scan.beta[token];
      const float error = tape[record * layout.width + row];
      const float projected = warp_sum(grad_state * key);
      const float grad_error = miss_error[record * warp_size + row] - write * projected;
      const float grad_fast = input.fast[offset + row];
      const float decayed = decay * state[j];
      dq[warp][lane] = grad_fast * decayed;
      dk[warp][lane] = grad_error * decayed - write * (grad_state * error);
      const float grad = grad_state + (grad_fast * scan.q[offset + lane] + grad_error * key);
      const float grad_decay = warp_sum(grad * state[j]);
      grad_state = decay * grad;
      if (lane == 0) {
        output.v[offset + row] -= grad_error;
        rates[warp] = make_float2(-error * projected, grad_decay);
      }
      __syncthreads();

      float* partial = partials + ((pair * scan.time + t) * state_tiles + tile) * gradient_width;
      if (warp < 2) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < state_rows; ++i) sum += warp == 0 ? dq[i][lane] : dk[i][lane];
        partial[threadIdx.x] = sum;
      }
      if (threadIdx.x == 2 * warp_size || threadIdx.x == 2 * warp_size + 1) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < state_rows; ++i) sum += lane == 0 ? rates[i].x : rates[i].y;
        partial[threadIdx.x] = sum;
      }
      __syncthreads();
    }
  }
  output.state[state_offset] = grad_state;
}

__global__ void sum_state_gradients(
    Scan scan, OutputGrads output, const float* partials, int64_t records) {
  const int64_t work = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t record = work / gradient_width;
  if (record >= records) return;
  const int column = work % gradient_width;
  float sum = 0.f;
  #pragma unroll
  for (int tile = 0; tile < state_tiles; ++tile) {
    sum += partials[(record * state_tiles + tile) * gradient_width + column];
  }
  const int64_t token = scan.token(record / scan.time, record % scan.time);
  const int64_t offset = token * warp_size;
  if (column < warp_size) {
    output.q[offset + column] += sum;
  } else if (column < 2 * warp_size) {
    output.k[offset + column - warp_size] += sum;
  } else if (column == 2 * warp_size) {
    output.beta[token] = sum;
  } else {
    output.gamma[token] = sum;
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

template <int HeadDim>
void launch_forward(
    Scan scan, Layout layout, int64_t pairs, Initial initial, Bank output,
    History<float, int64_t> history, int64_t step,
    float* fast, float* recalled, float* scratch, cudaStream_t stream) {
  const auto bytes = layout.forward_shared * sizeof(float);
  if (history.steps != nullptr) {
    forward_kernel<HeadDim, true><<<pairs, threads, bytes, stream>>>(
        scan, layout, initial, output, history, step, fast, recalled, scratch, nullptr);
  } else {
    forward_kernel<HeadDim, false><<<pairs, threads, bytes, stream>>>(
        scan, layout, initial, output, history, step, fast, recalled, scratch, nullptr);
  }
}

template <bool Training>
void launch_split_forward(
    Scan scan, Layout layout, int64_t pairs, Initial initial, Bank output,
    History<float, int64_t> history, int64_t step,
    float* fast, float* recalled, float* errors, cudaStream_t stream) {
  state_forward_kernel<Training><<<dim3(pairs, state_tiles), threads, 0, stream>>>(
      scan, layout, initial.state, output.state, history.checkpoints, errors, fast);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const auto bytes = (layout.forward_shared - layout.matrix) * sizeof(float);
  forward_kernel<warp_size, Training, true><<<pairs, threads, bytes, stream>>>(
      scan, layout, initial, output, history, step, fast, recalled, nullptr, errors);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

const float* optional_data(const std::optional<at::Tensor>& tensor) {
  return tensor ? tensor->data_ptr<float>() : nullptr;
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
  const auto layout = layout_for(d, m);
  auto fast = at::empty_like(q), recalled = at::empty_like(q);
  auto s = at::empty_like(state), sk = at::empty_like(slots_k);
  auto sv = at::empty_like(slots_v), r = at::empty_like(recency);
  std::vector<at::Tensor> result{fast, recalled, s, sk, sv, r};
  History<float, int64_t> history{};
  if (save_history) {
    auto checkpoints = at::empty({b, h, (t + layout.interval - 1) / layout.interval, layout.bank}, q.options());
    auto tape = at::empty({b, h, t, layout.width}, q.options());
    auto victims = at::empty({b, h, t}, q.options().dtype(at::kLong));
    history = {checkpoints.data_ptr<float>(), tape.data_ptr<float>(), victims.data_ptr<int64_t>()};
    result.insert(result.end(), {checkpoints, tape, victims});
  }
  if (b > 0) {
    const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    const Initial initial{state.data_ptr<float>(), slots_k.data_ptr<float>(), slots_v.data_ptr<float>(), recency.data_ptr<float>()};
    const Bank bank{s.data_ptr<float>(), sk.data_ptr<float>(), sv.data_ptr<float>(), r.data_ptr<float>()};
    if (split_state(params, layout, b * h)) {
      const auto errors = save_history ? at::Tensor() : at::empty({b, h, t, d}, q.options());
      auto launch = save_history ? launch_split_forward<true> : launch_split_forward<false>;
      launch(params, layout, b * h, initial, bank, history, step, fast.data_ptr<float>(),
             recalled.data_ptr<float>(), save_history ? history.steps : errors.data_ptr<float>(), stream);
    } else {
      const auto scratch = layout.forward_shared ? at::Tensor() : at::empty({b, h, d + m}, q.options());
      auto launch = d == warp_size ? launch_forward<warp_size> : launch_forward<0>;
      launch(params, layout, b * h, initial, bank, history, step, fast.data_ptr<float>(),
             recalled.data_ptr<float>(), scratch.defined() ? scratch.data_ptr<float>() : nullptr, stream);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  return result;
}

std::vector<at::Tensor> scan_backward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& checkpoints,
    const at::Tensor& tape, const at::Tensor& victims, const at::Tensor& grad_fast,
    const at::Tensor& grad_recalled, const std::optional<at::Tensor>& grad_state,
    const std::optional<at::Tensor>& grad_slots_k, const std::optional<at::Tensor>& grad_slots_v,
    double alpha, double tau, double scale) {
  const c10::cuda::CUDAGuard guard(q.device());
  const auto b = q.size(0), d = q.size(3), m = tape.size(3) - d - step_scalars;
  const auto params = scan_inputs(q, k, v, beta, gamma, m, alpha, tau, scale);
  const auto h = params.heads;
  const auto layout = layout_for(d, m);
  auto gq = at::empty_like(q), gk = at::empty_like(k), gv = at::empty_like(v);
  auto gb = at::empty_like(beta), gg = at::empty_like(gamma);
  auto gs = at::empty({b, h, d, d}, q.options());
  auto gsk = at::empty({b, h, m, d}, q.options()), gsv = at::empty_like(gsk);
  if (b > 0) {
    const History<const float, const int64_t> history{
        checkpoints.data_ptr<float>(), tape.data_ptr<float>(), victims.data_ptr<int64_t>()};
    const InputGrads input{
        grad_fast.data_ptr<float>(), grad_recalled.data_ptr<float>(), optional_data(grad_state),
        optional_data(grad_slots_k), optional_data(grad_slots_v)};
    const OutputGrads output{
        gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), gb.data_ptr<float>(), gg.data_ptr<float>(),
        gs.data_ptr<float>(), gsk.data_ptr<float>(), gsv.data_ptr<float>()};
    const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    if (split_state(params, layout, b * h)) {
      const auto t = params.time;
      auto miss_error = at::empty({b, h, t, d}, q.options());
      auto partials = at::empty({b, h, t, state_tiles, gradient_width}, q.options());
      const auto bytes = (layout.backward_shared - layout.interval * layout.matrix) * sizeof(float);
      backward_kernel<warp_size, true><<<b * h, threads, bytes, stream>>>(
          params, layout, history, input, output, nullptr, miss_error.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      state_backward_kernel<<<dim3(b * h, state_tiles), threads, 0, stream>>>(
          params, layout, history.checkpoints, history.steps, input, output,
          miss_error.data_ptr<float>(), partials.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      const auto work = b * h * t * gradient_width;
      sum_state_gradients<<<(work + threads - 1) / threads, threads, 0, stream>>>(
          params, output, partials.data_ptr<float>(), b * h * t);
    } else {
      const auto scratch = layout.backward_shared ? at::Tensor() : at::empty({b, h, d + m}, q.options());
      const auto bytes = layout.backward_shared * sizeof(float);
      float* work = scratch.defined() ? scratch.data_ptr<float>() : nullptr;
      if (d == warp_size) {
        backward_kernel<warp_size><<<b * h, threads, bytes, stream>>>(
            params, layout, history, input, output, work, nullptr);
      } else {
        backward_kernel<0><<<b * h, threads, bytes, stream>>>(
            params, layout, history, input, output, work, nullptr);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {gq, gk, gv, gb, gg, gs, gsk, gsv};
}
