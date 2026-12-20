// engine/src/cascade3/mamba2/c3_mamba2_cuda.cuh - Cascade-3 Mamba-2 CUDA kernels: decode +
// sequential prefill. Plain CUDA, no library GEMM, no engine code.
//
// The kernels transcribe the math of c3_mamba2_ref.hpp step for step (the CPU file owns the
// spec and the layout of every tensor and state; geometry comes from C3Mamba2Dims). The FP32
// reduction orders differ from the CPU's, so the kernels are not bitwise-equal to the CPU
// reference; CPU parity is the test's job, this file is the GPU shape of the same math.
//
// Stream rules (the point of this file): every kernel launch and every memset is bound to the
// cudaStream_t argument. No default stream, no cudaDeviceSynchronize, no stream created or
// destroyed here: the caller owns the stream and the ordering, and a sequence of decode steps
// enqueued on one stream runs in token order.
//
// Inclusion rules: this is a CUDA-only header (never include it from CPU code). The kernel
// and host-function definitions sit under C3_MAMBA2_CUDA_IMPLEMENTATION so the header can be
// included by any .cu without duplicate symbols; exactly one translation unit defines the
// macro before the include - that is c3_mamba2_cuda.cu in this directory.
//
// Buffers (all device-resident, caller-owned; a fresh slot must be zeroed first, see
// c3_mamba2_zero_states_device):
//   conv_state  [(d_conv-1)*6144 = 18432 floats per slot], [channel * 3 + t], t=2 newest
//   ssm_state   [n_heads * head_dim * d_state = 524288 floats per slot], [(head*64+dim)*128 + s]
//   scratch     kC3Mamba2DeviceScratchFloats = 20672 floats (one slot, one step)
#pragma once

#include "c3_mamba2_ref.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace strata::cascade3 {

// Device-resident copy of the per-layer weights (same layout as C3Mamba2Weights, device pointers).
struct C3Mamba2DeviceWeights {
    const float* in_proj = nullptr;      // device [10304 x d_model]; rows z | xBC | dt
    const float* conv_weight = nullptr;  // device [6144 x 4]
    const float* conv_bias = nullptr;    // device [6144]
    const float* a_log = nullptr;        // device [64]
    const float* dt_bias = nullptr;      // device [64]
    const float* d_skip = nullptr;       // device [64]
    const float* norm_weight = nullptr;  // device [4096]
    const float* out_proj = nullptr;     // device [d_model x 4096]
};

// Scratch a decode step needs on device, in floats: in_proj output (10304) + conv output
// (6144) + dt (64) + decay (64) + normalized y (4096).
inline constexpr size_t kC3Mamba2DeviceScratchFloats =
    static_cast<size_t>(C3Mamba2Dims::kInProjRows) + static_cast<size_t>(C3Mamba2Dims::kXBC) +
    2 * static_cast<size_t>(C3Mamba2Dims::kDt) + static_cast<size_t>(C3Mamba2Dims::kDInner);

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_MAMBA2_CUDA_CHECK
#define C3_MAMBA2_CUDA_CHECK(call)                                            \
    do {                                                                      \
        const cudaError_t c3_mamba2_check_rc_ = (call);                       \
        if (c3_mamba2_check_rc_ != cudaSuccess) return c3_mamba2_check_rc_;   \
    } while (0)
#endif

// --- kernels (declarations; definitions under C3_MAMBA2_CUDA_IMPLEMENTATION below) ---

// y[r] = sum_c w[r][c] * x[c] for one row per thread (the in_proj and out_proj GEMMs).
__global__ void c3_mamba2_gemv_kernel(const float* w, const float* x, float* y, int rows, int cols);

// Causal conv1d (width 4) + SiLU over xBC for one channel per thread: dots the slot's window
// with the taps, folds the new raw input in, writes silu(...) to conv_out and the shifted
// window back to conv_state (oldest first, newest last).
__global__ void c3_mamba2_conv_decode_kernel(const float* conv_weight, const float* conv_bias,
                                             const float* xbc_raw, float* conv_out, float* conv_state);

// dt = softplus(dt_raw + dt_bias) and decay = exp(dt * (-exp(A_log))), one head per thread;
// both land in scratch (dt multiplies the B*x term in the SSM update).
__global__ void c3_mamba2_dt_decay_kernel(const float* dt_raw, const float* dt_bias,
                                          const float* a_log, float* dt_out, float* decay);

// SSM decode step, one (head, dim) row per thread over the slot's state:
// h = decay * h + dt * B * x (in place), y = sum_state(C * h) + D * x.
__global__ void c3_mamba2_ssm_decode_kernel(const float* conv_out, const float* dt,
                                            const float* decay, const float* d_skip, float* y,
                                            float* ssm_state);

// Gated RMSNorm (gate before the norm), one 512-element group per block of 512 threads:
// g = y * silu(z); y = norm_weight * g * rsqrt(mean_group(g^2) + eps), written in place.
__global__ void c3_mamba2_gated_norm_kernel(const float* z, const float* norm_weight, float* y,
                                            float eps);

// --- host API (all pointers device-resident unless named otherwise; everything is enqueued
// on `stream` and returns cudaSuccess or the cudaError that stopped the enqueue) ---

// Zeroes a slot pool's conv + SSM state (call once per fresh pool, or per slot slice).
inline cudaError_t c3_mamba2_zero_states_device(float* conv_state, float* ssm_state, int slots,
                                                cudaStream_t stream) {
    if (conv_state == nullptr || ssm_state == nullptr || slots <= 0) return cudaErrorInvalidValue;
    C3_MAMBA2_CUDA_CHECK(cudaMemsetAsync(
        conv_state, 0, sizeof(float) * static_cast<size_t>(slots) * C3Mamba2Dims::kConvStatePerSlot, stream));
    C3_MAMBA2_CUDA_CHECK(cudaMemsetAsync(
        ssm_state, 0, sizeof(float) * static_cast<size_t>(slots) * C3Mamba2Dims::kSsmStatePerSlot, stream));
    return cudaSuccess;
}

// One decode step for one slot: in[d_model] -> out[d_model], conv_state/ssm_state updated in
// place on the stream. scratch holds kC3Mamba2DeviceScratchFloats floats. Nothing
// synchronizes; the caller syncs the stream when it wants the output.
cudaError_t c3_mamba2_decode_device(const C3Mamba2DeviceWeights& dw, int d_model, const float* in,
                                    float* out, float* conv_state, float* ssm_state, float* scratch,
                                    cudaStream_t stream);

// Sequential prefill: the same decode step, launched token by token on the stream, so the
// kernels run in token order and each token sees the previous token's state. This is the
// sequential-prefill contract (parity with the CPU recurrence), not a chunked parallel scan.
cudaError_t c3_mamba2_prefill_sequential_device(const C3Mamba2DeviceWeights& dw, int d_model,
                                                const float* in, int n_tokens, int in_stride,
                                                float* out, int out_stride, float* conv_state,
                                                float* ssm_state, float* scratch, cudaStream_t stream);

#ifdef C3_MAMBA2_CUDA_IMPLEMENTATION

// --- kernel definitions ---

__global__ void c3_mamba2_gemv_kernel(const float* w, const float* x, float* y, int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc += row[c] * x[c];
    y[r] = acc;
}

__global__ void c3_mamba2_conv_decode_kernel(const float* conv_weight, const float* conv_bias,
                                             const float* xbc_raw, float* conv_out, float* conv_state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C3Mamba2Dims::kXBC) return;
    float* state = conv_state + static_cast<size_t>(c) * (C3Mamba2Dims::kDConv - 1);
    const float* taps = conv_weight + static_cast<size_t>(c) * C3Mamba2Dims::kDConv;
    const float x_new = xbc_raw[c];
    const float acc = conv_bias[c] + taps[0] * state[0] + taps[1] * state[1] + taps[2] * state[2] +
                      taps[3] * x_new;
    conv_out[c] = acc / (1.0f + expf(-acc));  // silu (the expf saturates at both ends)
    state[0] = state[1];
    state[1] = state[2];
    state[2] = x_new;
}

__global__ void c3_mamba2_dt_decay_kernel(const float* dt_raw, const float* dt_bias,
                                          const float* a_log, float* dt_out, float* decay) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= C3Mamba2Dims::kDt) return;
    const float d = dt_raw[h] + dt_bias[h];
    const float softplus = d > 20.0f ? d : log1pf(expf(d));
    dt_out[h] = softplus;
    decay[h] = expf(softplus * (-expf(a_log[h])));
}

__global__ void c3_mamba2_ssm_decode_kernel(const float* conv_out, const float* dt,
                                            const float* decay, const float* d_skip, float* y,
                                            float* ssm_state) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // 0..4095 = head * head_dim + dim
    if (idx >= C3Mamba2Dims::kDInner) return;
    const int h = idx / C3Mamba2Dims::kHeadDim;
    const int g = h / (C3Mamba2Dims::kNHeads / C3Mamba2Dims::kNGroups);
    const float* b = conv_out + C3Mamba2Dims::kDInner + static_cast<size_t>(g) * C3Mamba2Dims::kDState;
    const float* c = conv_out + C3Mamba2Dims::kDInner + C3Mamba2Dims::kBC +
                     static_cast<size_t>(g) * C3Mamba2Dims::kDState;
    float* state = ssm_state + static_cast<size_t>(idx) * C3Mamba2Dims::kDState;
    const float dec = decay[h];
    const float dt_h = dt[h];
    const float x = conv_out[idx];
    float acc = 0.0f;
    for (int s = 0; s < C3Mamba2Dims::kDState; ++s) {
        state[s] = dec * state[s] + dt_h * b[s] * x;
        acc += c[s] * state[s];
    }
    y[idx] = acc + d_skip[h] * x;
}

__global__ void c3_mamba2_gated_norm_kernel(const float* z, const float* norm_weight, float* y,
                                            float eps) {
    __shared__ float warp_sums[C3Mamba2Dims::kNormGroup / 32];  // one partial per warp (16)
    const int i = blockIdx.x * C3Mamba2Dims::kNormGroup + threadIdx.x;
    const float zi = z[i];
    const float gated = y[i] * (zi / (1.0f + expf(-zi)));  // y * silu(z)

    float sq = gated * gated;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = (threadIdx.x < C3Mamba2Dims::kNormGroup / 32) ? warp_sums[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        if (threadIdx.x == 0) {
            const float ms = p / static_cast<float>(C3Mamba2Dims::kNormGroup);
            warp_sums[0] = rsqrtf(ms + eps);
        }
    }
    __syncthreads();
    y[i] = gated * warp_sums[0] * norm_weight[i];
}

// --- host implementations ---

cudaError_t c3_mamba2_decode_device(const C3Mamba2DeviceWeights& dw, int d_model, const float* in,
                                    float* out, float* conv_state, float* ssm_state, float* scratch,
                                    cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (d_model <= 0) return cudaErrorInvalidValue;
    if (dw.in_proj == nullptr || dw.out_proj == nullptr || dw.conv_weight == nullptr ||
        dw.conv_bias == nullptr || dw.a_log == nullptr || dw.dt_bias == nullptr ||
        dw.d_skip == nullptr || dw.norm_weight == nullptr)
        return cudaErrorInvalidValue;
    if (in == nullptr || out == nullptr || conv_state == nullptr || ssm_state == nullptr ||
        scratch == nullptr)
        return cudaErrorInvalidValue;

    // scratch layout: in_proj output | conv output | dt | decay | normalized y
    float* ip = scratch;                               // [10304]: z | xBC | dt
    float* conv_out = ip + D::kInProjRows;             // [6144]: x | B | C
    float* dt = conv_out + D::kXBC;                    // [64]
    float* decay = dt + D::kDt;                        // [64]
    float* y = decay + D::kDt;                         // [4096]

    {
        const int block = 256;
        const int grid = (D::kInProjRows + block - 1) / block;
        c3_mamba2_gemv_kernel<<<grid, block, 0, stream>>>(dw.in_proj, in, ip, D::kInProjRows, d_model);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    {
        const int block = 256;
        const int grid = (D::kXBC + block - 1) / block;
        c3_mamba2_conv_decode_kernel<<<grid, block, 0, stream>>>(dw.conv_weight, dw.conv_bias,
                                                                 ip + D::kDInner, conv_out, conv_state);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    {
        c3_mamba2_dt_decay_kernel<<<1, D::kDt, 0, stream>>>(ip + D::kDInner + D::kXBC, dw.dt_bias,
                                                            dw.a_log, dt, decay);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    {
        const int block = 256;
        const int grid = (D::kDInner + block - 1) / block;
        c3_mamba2_ssm_decode_kernel<<<grid, block, 0, stream>>>(conv_out, dt, decay, dw.d_skip, y,
                                                                ssm_state);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    {
        // one block per 512-element norm group, 512 threads each (the kernel's reduction
        // assumes blockDim.x == kNormGroup)
        c3_mamba2_gated_norm_kernel<<<D::kDInner / D::kNormGroup, D::kNormGroup, 0, stream>>>(
            ip, dw.norm_weight, y, D::kRmsEps);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    {
        const int block = 256;
        const int grid = (d_model + block - 1) / block;
        c3_mamba2_gemv_kernel<<<grid, block, 0, stream>>>(dw.out_proj, y, out, d_model, D::kDInner);
        C3_MAMBA2_CUDA_CHECK(cudaGetLastError());
    }
    return cudaSuccess;
}

cudaError_t c3_mamba2_prefill_sequential_device(const C3Mamba2DeviceWeights& dw, int d_model,
                                                const float* in, int n_tokens, int in_stride,
                                                float* out, int out_stride, float* conv_state,
                                                float* ssm_state, float* scratch, cudaStream_t stream) {
    if (n_tokens < 0 || in_stride <= 0 || out_stride <= 0) return cudaErrorInvalidValue;
    for (int t = 0; t < n_tokens; ++t) {
        C3_MAMBA2_CUDA_CHECK(c3_mamba2_decode_device(
            dw, d_model, in + static_cast<size_t>(t) * static_cast<size_t>(in_stride),
            out + static_cast<size_t>(t) * static_cast<size_t>(out_stride), conv_state, ssm_state,
            scratch, stream));
    }
    return cudaSuccess;
}

#endif  // C3_MAMBA2_CUDA_IMPLEMENTATION

}  // namespace strata::cascade3
