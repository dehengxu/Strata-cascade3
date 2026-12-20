// engine/src/cascade3/attn/c3_attn_cuda.cuh - Cascade-3 attention CUDA decode kernel skeleton.
// Plain CUDA, no library GEMM, no engine code.
//
// The kernel transcribes the math of c3_attn_ref.hpp step for step (the CPU file owns the spec
// and the cache layout; the geometry comes from C3AttnDims and the plane bases from
// c3_attn_kv_plane_base). The FP32 reduction order differs from the CPU's, so the kernel is not
// bitwise-equal to the CPU reference; CPU parity is the test's job, this file is the GPU shape
// of the same math.
//
// Stream rules (the point of this file): every launch is bound to the cudaStream_t argument. No
// default stream, no cudaDeviceSynchronize, no stream created or destroyed here: the caller owns
// the stream and the ordering, and a sequence of decode launches on one stream runs in token
// order.
//
// Inclusion rules: this is a CUDA-only header (never include it from CPU code). The kernel and
// host-function definitions sit under C3_ATTN_CUDA_IMPLEMENTATION so the header can be included
// by any .cu without duplicate symbols; exactly one translation unit defines the macro before
// the include - that is c3_attn_cuda.cu in this directory.
//
// Skeleton status (what is deliberately not here yet; each is later tickets' work):
//   - the QKV projection and the cache append around this kernel (the engine owns them);
//   - multi-slot or multi-layer batching in one launch (one launch is one slot, one layer,
//     one token today);
//   - flash tiling / tensor-core paths for long contexts (the loop below is the simple form);
//   - BF16 Q/O and quantized K/V compute (cache storage in FP32 or BF16 is supported).
#pragma once

#include "c3_attn_ref.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace strata::cascade3 {

// Decode attention for ONE token of ONE slot/attention layer: Q head h reads its KV head's K/V
// planes (c3_attn_kv_plane_base), scores the causal prefix [0, cache_pos), and writes its 128
// outputs. All buffers device-resident, caller-owned:
//   cache      the slot-indexed KV cache of c3_attn_ref.hpp (FP32 or BF16 storage, FP32 compute)
//   q          device [kNHeads * kHeadDim] = [4096] floats: this token's projected Q
//   out        device [kNHeads * kHeadDim] = [4096] floats: the heads-concat output
struct C3AttnDecodeArgs {
    const void* cache = nullptr;
    C3KVDType dtype = C3KVDType::F32;
    const float* q = nullptr;
    float* out = nullptr;
    int slot = 0;
    int layer = 0;      // 0..5, the attention layer's attn_idx
    int cache_pos = 0;  // the token's own cache position; it attends to [0, cache_pos)
    int capacity = 0;
};

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_ATTN_CUDA_CHECK
#define C3_ATTN_CUDA_CHECK(call)                                            \
    do {                                                                    \
        const cudaError_t c3_attn_check_rc_ = (call);                       \
        if (c3_attn_check_rc_ != cudaSuccess) return c3_attn_check_rc_;     \
    } while (0)
#endif

cudaError_t c3_attn_decode_launch(const C3AttnDecodeArgs& args, cudaStream_t stream);

#ifdef C3_ATTN_CUDA_IMPLEMENTATION

namespace {

__device__ __forceinline__ float c3_attn_to_f32(float v) { return v; }
__device__ __forceinline__ float c3_attn_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

// One block per Q head (grid kNHeads = 32), kHeadDim = 128 threads. Pass 1 walks the causal
// prefix once: per token a block-wide dot q . K_t (warp shuffles + 4 warp partials), scaled by
// 1/sqrt(128), folded into the online-softmax state - the running max m and sum l on thread 0,
// the rescaled accumulator on the lanes. Pass 2 normalizes. The formulation is the CPU decode's
// (c3_attn_attend_one in c3_attn_ref.hpp), so a CPU and a GPU decode of the same cache agree to
// FP32 rounding. expf keeps the CPU's exp; swap for __expf only with a measured reason.
template <typename TCache>
__global__ void c3_attn_decode_kernel(const TCache* __restrict__ cache, const float* __restrict__ q,
                                      float* __restrict__ out, int capacity, int cache_pos, int slot,
                                      int layer, float scale) {
    __shared__ float warp_red[C3AttnDims::kHeadDim / 32];  // the 4 warps' dot partials
    __shared__ float bcast[2];                             // corr, p (then 1/l after the loop)

    const int h = static_cast<int>(blockIdx.x);   // one block per Q head
    const int kvh = h / C3AttnDims::kQPerKV;      // GQA 16:1: the Q head's shared K/V
    const int d = static_cast<int>(threadIdx.x);  // this lane's element of head_dim
    const float* qh = q + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
    const size_t k_base = c3_attn_kv_plane_base(slot, layer, 0, kvh, C3AttnDims::kNLayers,
                                                C3AttnDims::kNKVHeads, capacity, C3AttnDims::kHeadDim);
    const size_t v_base = c3_attn_kv_plane_base(slot, layer, 1, kvh, C3AttnDims::kNLayers,
                                                C3AttnDims::kNKVHeads, capacity, C3AttnDims::kHeadDim);

    const float neg_inf = __int_as_float(0xff800000);
    float m = neg_inf;
    float l = 0.0f;
    float acc = 0.0f;  // this lane's element of the head's accumulator

    for (int t = 0; t < cache_pos; ++t) {
        const TCache* kt = cache + k_base + static_cast<size_t>(t) * C3AttnDims::kHeadDim;
        float prod = qh[d] * c3_attn_to_f32(kt[d]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
        if ((d & 31) == 0) warp_red[d >> 5] = prod;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < C3AttnDims::kHeadDim / 32; ++w) s += warp_red[w];
            s *= scale;
            const float m_new = fmaxf(m, s);
            const float corr = expf(m - m_new);
            const float p = expf(s - m_new);
            l = l * corr + p;
            m = m_new;
            bcast[0] = corr;
            bcast[1] = p;
        }
        __syncthreads();
        const TCache* vt = cache + v_base + static_cast<size_t>(t) * C3AttnDims::kHeadDim;
        acc = acc * bcast[0] + bcast[1] * c3_attn_to_f32(vt[d]);
    }

    __syncthreads();  // every lane's last read of bcast is done before thread 0 reuses it
    if (d == 0) bcast[0] = 1.0f / l;
    __syncthreads();
    out[static_cast<size_t>(h) * C3AttnDims::kHeadDim + d] = acc * bcast[0];
}

}  // namespace

// Launches one decode-attention step for (slot, layer, token at cache_pos) on `stream`.
// Returns cudaSuccess, or the error that stopped it (bad shape, bad launch). cache_pos must be
// 1..capacity: the token always sees itself.
cudaError_t c3_attn_decode_launch(const C3AttnDecodeArgs& args, cudaStream_t stream) {
    if (args.cache == nullptr || args.q == nullptr || args.out == nullptr) return cudaErrorInvalidValue;
    if (args.slot < 0 || args.layer < 0 || args.layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    if (args.capacity < 1 || args.cache_pos < 1 || args.cache_pos > args.capacity) return cudaErrorInvalidValue;

    const dim3 grid(C3AttnDims::kNHeads);
    const dim3 block(C3AttnDims::kHeadDim);
    if (args.dtype == C3KVDType::F32) {
        c3_attn_decode_kernel<float>
            <<<grid, block, 0, stream>>>(static_cast<const float*>(args.cache), args.q, args.out, args.capacity,
                                         args.cache_pos, args.slot, args.layer, c3_attn_softmax_scale());
    } else {
        c3_attn_decode_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args.cache), args.q, args.out, args.capacity, args.cache_pos,
            args.slot, args.layer, c3_attn_softmax_scale());
    }
    return cudaGetLastError();
}

#endif  // C3_ATTN_CUDA_IMPLEMENTATION

}  // namespace strata::cascade3
