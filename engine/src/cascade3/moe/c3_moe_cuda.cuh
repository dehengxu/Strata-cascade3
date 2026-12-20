// engine/src/cascade3/moe/c3_moe_cuda.cuh - Cascade-3 MoE CUDA kernels: routing and the
// squared-ReLU expert MLP. Plain CUDA, no library GEMM, no engine code.
//
// The kernels transcribe the math of c3_moe_ref.hpp step for step (the CPU file owns the
// spec and the layout of every tensor; geometry comes from C3MoeDims). The FP32 reduction
// orders differ from the CPU's, so the kernels are not bitwise-equal to the CPU reference;
// the CPU file is the spec, this file is the GPU shape of the same math, and the engine
// tickets check the two against each other on the GPU.
//
// Stream rules (the point of this file): every kernel launch is bound to the cudaStream_t
// argument. No default stream, no cudaDeviceSynchronize, no stream created or destroyed
// here: the caller owns the stream and the ordering, and the launcher returns cudaError_t
// instead of throwing or exiting.
//
// Inclusion rules: this is a CUDA-only header (never include it from CPU code). The kernel
// and host-function definitions sit under C3_MOE_CUDA_IMPLEMENTATION so the header can be
// included by any .cu without duplicate symbols; exactly one translation unit defines the
// macro before the include - that is c3_moe_cuda.cu in this directory.
//
// Buffers (all device-resident, caller-owned; the launchers never allocate and never sync):
//   x            [n_tokens x hidden]
//   gate         [n_experts x hidden]
//   bias         [n_experts]          e_score_correction_bias; required on the device path
//   scores       [n_tokens x n_experts]
//   out_expert   [n_tokens x top_k]   expert ids, best biased score first
//   out_weight   [n_tokens x top_k]   routing weights, unbiased scores x routed_scale
//
// Reference-grade, on purpose: the router is one thread per (token, expert) dot plus a
// serial top-k per token, and the projections are one-thread-per-row GEMVs. The engine
// tickets replace both with the tiled kernels; these pin the shapes, the launches and the
// stream plumbing first, and moe/CMakeLists.txt builds them wherever a CUDA toolkit exists.
#pragma once

#include "c3_moe_ref.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace strata::cascade3 {

// Device-resident MoE weights for one 'E' block (same layout as C3MoeWeights, device pointers).
struct C3MoeDeviceWeights {
    const float* gate = nullptr;                     // device [n_experts x hidden]
    const float* routed_up = nullptr;                // device [n_experts x moe_intermediate x hidden]
    const float* routed_down = nullptr;              // device [n_experts x hidden x moe_intermediate]
    const float* shared_up = nullptr;                // device [shared_intermediate x hidden]
    const float* shared_down = nullptr;              // device [hidden x shared_intermediate]
    const float* e_score_correction_bias = nullptr;  // device [n_experts]; required (no null fall-through)
};

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_MOE_CUDA_CHECK
#define C3_MOE_CUDA_CHECK(call)                                          \
    do {                                                                 \
        const cudaError_t c3_moe_check_rc_ = (call);                     \
        if (c3_moe_check_rc_ != cudaSuccess) return c3_moe_check_rc_;    \
    } while (0)
#endif

// --- kernels (declarations; definitions under C3_MOE_CUDA_IMPLEMENTATION below) ---

// scores[t * n_experts + e] = sigmoid(dot(x[t], gate[e])), one thread per (token, expert);
// block.x is n_experts (Cascade-3's 128 fits one block). The bias is NOT folded in here:
// the weights must stay unbiased, and the selection kernel reads scores + bias.
__global__ void c3_moe_route_scores_kernel(const float* x, const float* gate, float* scores,
                                           int hidden, int n_experts, int n_tokens);

// One thread per token: top_k experts by (scores + bias) - the bias for the selection only -
// then the weights, the chosen UNBIASED scores normalized to sum 1 and scaled by
// routed_scale (uniform 1/top_k when every chosen score underflowed to exactly 0, as on the
// CPU). n_experts must be <= 128: the chosen mask is two 64-bit words.
__global__ void c3_moe_route_topk_kernel(const float* scores, const float* bias, int* out_expert,
                                         float* out_weight, int n_experts, int top_k,
                                         float routed_scale, int n_tokens);

// h[i] = max(h[i], 0)^2 over a device buffer (the expert-MLP hidden activations),
// grid-stride.
__global__ void c3_moe_squ_relu_kernel(float* h, int n);

// out[m] = dot(w[m], x): one thread per output row, the reference-grade shape of one
// squared-ReLU expert's up or down projection (the engine tickets tile this).
__global__ void c3_moe_gemv_kernel(const float* w, const float* x, float* out, int k, int m);

// --- host launchers (definitions under C3_MOE_CUDA_IMPLEMENTATION below); all stream-bound ---

// Routing for n_tokens tokens: the scores kernel then the top-k kernel, both on stream.
// d_scores needs n_tokens * n_experts floats, d_out_expert / d_out_weight n_tokens * top_k
// entries each. n_experts over 1024 cannot share one block in the scores kernel and over
// 128 does not fit the top-k mask; the launcher returns cudaErrorInvalidValue for either,
// and for a null pointer among the required ones (d_bias included). No sync: the caller
// reads the results through its own stream ordering.
cudaError_t c3_moe_cuda_route(const float* d_x, const C3MoeDeviceWeights& dw, const C3MoeDims& d,
                              int n_tokens, float* d_scores, int* d_out_expert, float* d_out_weight,
                              cudaStream_t stream);

// One squared-ReLU pass over n floats of a device buffer, on stream.
cudaError_t c3_moe_cuda_squ_relu(float* d_h, int n, cudaStream_t stream);

// One GEMV out[m] = W[m x k] @ x[k], on stream; the projection primitive of the expert MLP.
cudaError_t c3_moe_cuda_gemv(const float* d_w, const float* d_x, float* d_out, int k, int m,
                             cudaStream_t stream);

#ifdef C3_MOE_CUDA_IMPLEMENTATION

__global__ void c3_moe_route_scores_kernel(const float* x, const float* gate, float* scores,
                                           int hidden, int n_experts, int n_tokens) {
    const int t = blockIdx.x;   // one block per token
    const int e = threadIdx.x;  // one thread per expert
    if (t >= n_tokens || e >= n_experts) return;
    const float* xt = x + (size_t)t * (size_t)hidden;
    const float* ge = gate + (size_t)e * (size_t)hidden;
    float acc = 0.0f;
    for (int i = 0; i < hidden; ++i) acc += xt[i] * ge[i];
    scores[(size_t)t * (size_t)n_experts + (size_t)e] = 1.0f / (1.0f + expf(-acc));
}

__global__ void c3_moe_route_topk_kernel(const float* scores, const float* bias, int* out_expert,
                                         float* out_weight, int n_experts, int top_k,
                                         float routed_scale, int n_tokens) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    const float* s = scores + (size_t)t * (size_t)n_experts;
    int* ids = out_expert + (size_t)t * (size_t)top_k;
    float* ws = out_weight + (size_t)t * (size_t)top_k;

    // the chosen mask: two 64-bit words cover n_experts <= 128 (the launcher rejects more)
    unsigned long long chosen[2] = {0ull, 0ull};

    // top-k by the biased score, K serial passes of argmax; strict > keeps the first of a
    // tie, i.e. the lower expert id, the CPU reference's tie-break. A NaN biased score never
    // wins (its comparisons are false); if that empties a pass, bail out - the launcher
    // guarantees n_experts >= top_k, so this line is unreachable without NaN scores.
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int best = -1;
        float best_biased = -1e30f;  // scores are in [0, 1]; any finite bias sits above this
        for (int e = 0; e < n_experts; ++e) {
            if (chosen[e >> 6] & (1ull << (e & 63))) continue;
            const float b = s[e] + bias[e];
            if (b > best_biased) {
                best_biased = b;
                best = e;
            }
        }
        if (best < 0) return;
        chosen[best >> 6] |= 1ull << (best & 63);
        ids[k] = best;
        ws[k] = s[best];  // the unbiased score; the bias stops here
        sum += ws[k];
    }

    // the weights: unbiased scores normalized to sum 1, times routed_scale; uniform 1/top_k
    // when every chosen score underflowed to exactly 0, as on the CPU
    if (sum > 0.0f) {
        for (int k = 0; k < top_k; ++k) ws[k] /= sum;
    } else {
        const float uniform = 1.0f / (float)top_k;
        for (int k = 0; k < top_k; ++k) ws[k] = uniform;
    }
    for (int k = 0; k < top_k; ++k) ws[k] *= routed_scale;
}

__global__ void c3_moe_squ_relu_kernel(float* h, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = h[i];
        h[i] = v > 0.0f ? v * v : 0.0f;
    }
}

__global__ void c3_moe_gemv_kernel(const float* w, const float* x, float* out, int k, int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    const float* wrow = w + (size_t)row * (size_t)k;
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) acc += wrow[i] * x[i];
    out[row] = acc;
}

cudaError_t c3_moe_cuda_route(const float* d_x, const C3MoeDeviceWeights& dw, const C3MoeDims& d,
                              int n_tokens, float* d_scores, int* d_out_expert, float* d_out_weight,
                              cudaStream_t stream) {
    if (!d_x || !dw.gate || !dw.e_score_correction_bias || !d_scores || !d_out_expert || !d_out_weight)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.n_experts <= 0 || d.top_k <= 0 || d.top_k > d.n_experts || d.routed_scale < 0.0f)
        return cudaErrorInvalidValue;
    if (d.n_experts > 1024)  // the scores kernel puts all experts of a token in one block
        return cudaErrorInvalidValue;
    if (d.n_experts > 128)   // the top-k kernel's chosen mask is two 64-bit words
        return cudaErrorInvalidValue;
    if (n_tokens < 0) return cudaErrorInvalidValue;
    if (n_tokens == 0) return cudaSuccess;

    const int block = d.n_experts;  // <= 1024: one thread per expert
    c3_moe_route_scores_kernel<<<dim3((unsigned)n_tokens), dim3((unsigned)block), 0, stream>>>(
        d_x, dw.gate, d_scores, d.hidden, d.n_experts, n_tokens);
    C3_MOE_CUDA_CHECK(cudaGetLastError());

    const int topk_block = 128;
    const int topk_grid = (n_tokens + topk_block - 1) / topk_block;
    c3_moe_route_topk_kernel<<<dim3((unsigned)topk_grid), dim3((unsigned)topk_block), 0, stream>>>(
        d_scores, dw.e_score_correction_bias, d_out_expert, d_out_weight, d.n_experts, d.top_k,
        d.routed_scale, n_tokens);
    return cudaGetLastError();
}

cudaError_t c3_moe_cuda_squ_relu(float* d_h, int n, cudaStream_t stream) {
    if (!d_h || n < 0) return cudaErrorInvalidValue;
    if (n == 0) return cudaSuccess;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 4096) grid = 4096;  // grid-stride: the tail elements loop
    c3_moe_squ_relu_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(d_h, n);
    return cudaGetLastError();
}

cudaError_t c3_moe_cuda_gemv(const float* d_w, const float* d_x, float* d_out, int k, int m,
                             cudaStream_t stream) {
    if (!d_w || !d_x || !d_out || k <= 0 || m <= 0) return cudaErrorInvalidValue;
    const int block = 128;
    const int grid = (m + block - 1) / block;
    c3_moe_gemv_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(d_w, d_x, d_out, k, m);
    return cudaGetLastError();
}

#endif  // C3_MOE_CUDA_IMPLEMENTATION

}  // namespace strata::cascade3
