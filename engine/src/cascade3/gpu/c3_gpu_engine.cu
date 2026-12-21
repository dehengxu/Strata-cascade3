// engine/src/cascade3/gpu/c3_gpu_engine.cu - the one translation unit of the Cascade-3
// GPU execution engine (c3_gpu_engine.hpp carries the interface and the CPU-checkable
// pieces; this file compiles the whole CUDA side).
//
// What one decode_step(slot, token, ...) enqueues, in order, all on the caller's stream:
//
//   0. the token's embedding row (BF16) -> the residual stream (FP32);
//   1. per block: the pre-norm RMSNorm kernel, then the mixer, then the residual add;
//      - 'M': cuBLAS in_proj (BF16 [10304 x 2688] -> FP32 [10304]) into the sibling
//        scratch layout (ip | conv_out | dt | decay | y), then the existing
//        c3_mamba2_{conv_decode,dt_decay,ssm_decode,gated_norm}_kernel, then cuBLAS
//        out_proj ([2688 x 4096]);
//      - '*': cuBLAS q/k/v ([4096|256|256] x 2688), the KV append kernel (BF16 planes at
//        the slot's current position), the existing c3_attn_decode_kernel (the token sees
//        itself: the launch's cache_pos is the position plus one), then cuBLAS o
//        ([2688 x 4096]);
//      - 'E': cuBLAS gate ([128 x 2688]), the sigmoid kernel, the existing
//        c3_moe_route_topk_kernel (the biased top-6; the ids come back to the host - the
//        step's one sync per MoE block - to drive the expert cache), then per expert: an
//        async H2D copy when the expert is not resident (the LRU pool slot it lands in is
//        reused; experts are immutable so nothing is written back), then the up/down pair -
//        cuBLAS GEMVs on the checkpoint's BF16 bytes (expert_dtype BF16), or the Q4G32
//        warp-per-row GEMV straight over the pack's packed bytes with the FP32 inputs
//        (expert_dtype Q4G32, no dequant scratch) - with the existing c3_moe_squ_relu
//        kernel between them, and the down into the expert's row of the combine buffer; the
//        shared expert the same way into its own buffer, always BF16/cuBLAS; the combine
//        kernel sums the six rows in selection order and adds the shared output last;
//   2. the final norm_f, cuBLAS lm_head ([131072 x 2688]) and the two-kernel argmax;
//      the token id comes back through the pinned stage and the stream is synchronized.
//
// Every launch, every memcpy and every cuBLAS call names the caller's stream - the GEMV
// helper rebinds the handle per call (cublasSetStream), the helper launchers pass the
// stream to every <<<...>>>, and the two host readbacks are cudaMemcpyAsync on the same
// stream.  No default stream anywhere, no cudaDeviceSynchronize.
//
// The FP32 reduction orders differ from the CPU reference's (tree over serial, cuBLAS
// over the serial dot): the cuBLAS pieces and the RMSNorm/argmax kernels are parity by
// tolerance; the sibling kernels keep their own contracts (c3_mamba2_decode_device's
// step is bitwise against the CPU on sm_120 where the reduction order matches).
//
// Inclusion shape: the three sibling kernel headers and the Q4G32 GEMV header are included
// under their implementation macros (exactly the shape their own .cu files use), so the
// definitions - their kernels and host launchers, and this engine - all live in this one TU
// and the library links nothing but cudart and cublas.  A binary links this library OR any
// sibling c3_<name>_cuda library, never both.
#define C3_MAMBA2_CUDA_IMPLEMENTATION
#include "../mamba2/c3_mamba2_cuda.cuh"
#define C3_ATTN_CUDA_IMPLEMENTATION
#include "../attn/c3_attn_cuda.cuh"
#define C3_MOE_CUDA_IMPLEMENTATION
#include "../moe/c3_moe_cuda.cuh"
#define C3_Q4G32_CUDA_IMPLEMENTATION
#include "../quant/c3_q4g32_cuda.cuh"

#include "c3_gpu_engine.hpp"

#include <string>
#include <vector>

namespace strata::cascade3::gpu {

namespace {

// ---- file-local launchers: one cudaError_t per kernel, stream always explicit ----

cudaError_t c3_gpu_launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n,
                                      cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 1024) grid = 1024;  // grid-stride: the tail elements loop
    c3_gpu_f32_to_bf16_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_bf16_to_f32(const __nv_bfloat16* src, float* dst, int n,
                                      cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 1024) grid = 1024;
    c3_gpu_bf16_to_f32_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_residual_add(float* x, const float* m, int n, cudaStream_t stream) {
    if (x == nullptr || m == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    c3_gpu_residual_add_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(x, m, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_sigmoid(const float* logits, float* scores, int n, cudaStream_t stream) {
    if (logits == nullptr || scores == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 128;
    const int grid = (n + block - 1) / block;
    c3_gpu_sigmoid_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(logits, scores, n);
    return cudaGetLastError();
}

// One block, 256 threads, grid-stride inside the block: n is 2688 here.
cudaError_t c3_gpu_launch_rmsnorm(const float* x, const float* w, float* out, int n, float eps,
                                  cudaStream_t stream) {
    if (x == nullptr || w == nullptr || out == nullptr || n <= 0) return cudaErrorInvalidValue;
    c3_gpu_rmsnorm_kernel<<<dim3(1), dim3(256), 0, stream>>>(x, w, out, n, eps);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_kv_append(__nv_bfloat16* cache, int slot, int layer, int pos, int capacity,
                                    const float* k, const float* v, cudaStream_t stream) {
    if (cache == nullptr || k == nullptr || v == nullptr || capacity <= 0 || pos < 0 ||
        pos >= capacity)
        return cudaErrorInvalidValue;
    c3_gpu_kv_append_bf16_kernel<<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
        cache, slot, layer, pos, capacity, k, v);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_moe_combine(const float* obuf, const float* shared_out, const float* w,
                                      float* out, int d_model, int top_k, cudaStream_t stream) {
    if (obuf == nullptr || shared_out == nullptr || w == nullptr || out == nullptr || d_model <= 0 ||
        top_k <= 0)
        return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (d_model + block - 1) / block;
    c3_gpu_moe_combine_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        obuf, shared_out, w, out, d_model, top_k);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_argmax(const float* logits, int n, C3GpuArgmaxPartial* partials,
                                 int n_blocks, int* out, cudaStream_t stream) {
    if (logits == nullptr || partials == nullptr || out == nullptr || n <= 0 || n_blocks <= 0 ||
        n_blocks > kC3GpuMaxArgmaxBlocks)
        return cudaErrorInvalidValue;
    c3_gpu_argmax_partial_kernel<<<dim3((unsigned)n_blocks), dim3(256), 0, stream>>>(logits, partials, n);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    c3_gpu_argmax_final_kernel<<<dim3(1), dim3((unsigned)n_blocks), 0, stream>>>(partials, out, n_blocks);
    return cudaGetLastError();
}

}  // namespace

// ---- the kernels ----

__global__ void c3_gpu_f32_to_bf16_kernel(const float* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = __float2bfloat16(src[i]);  // round to nearest even, as the cache helper does
}

__global__ void c3_gpu_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                          float* __restrict__ dst, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = __bfloat162float(src[i]);
}

__global__ void c3_gpu_residual_add_kernel(float* __restrict__ x, const float* __restrict__ m,
                                           int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += m[i];
}

__global__ void c3_gpu_sigmoid_kernel(const float* __restrict__ logits, float* __restrict__ scores,
                                      int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) scores[i] = 1.0f / (1.0f + expf(-logits[i]));  // the router's FP32 sigmoid
}

// The pre-norm RMSNorm, c3_forward.hpp's c3_rmsnorm on the card: out = w * (x * inv) with
// inv = 1/sqrt(mean(x^2) + eps) - the eps inside the sqrt, so a zero vector norms to
// zero.  The sum of squares reduces over the block's threads (the CPU reference sums
// serially; the values agree to FP32 rounding).  One block handles the whole n.
__global__ void c3_gpu_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out, int n, float eps) {
    __shared__ float warp_red[32];  // the warps' partial sums (blockDim <= 1024)
    __shared__ float inv_rms;       // thread 0's result, broadcast
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sq += x[i] * x[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_red[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        const int warps = ((int)blockDim.x + 31) >> 5;
        for (int wi = 0; wi < warps; ++wi) total += warp_red[wi];
        inv_rms = 1.0f / sqrtf(total / (float)n + eps);  // sqrt + divide, not rsqrtf: the CPU's form
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = w[i] * (x[i] * inv_rms);
}

// Appends one token's K and V ([kv_dim] each, [kv_head][head_dim]) to the slot's BF16
// planes for `layer` at `pos` - c3_attn_cache_append's write, one kernel instead of four
// copies.  One thread per (K|V, head, dim) element of the token, 512 threads.
__global__ void c3_gpu_kv_append_bf16_kernel(__nv_bfloat16* __restrict__ cache, int slot, int layer,
                                             int pos, int capacity, const float* __restrict__ k,
                                             const float* __restrict__ v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C3AttnDims::kKVPerTokenPerLayer) return;
    const int kv = i / (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);          // 0 = K, 1 = V
    const int rest = i - kv * (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);   // head * 128 + d
    const int head = rest / C3AttnDims::kHeadDim;
    const int d = rest - head * C3AttnDims::kHeadDim;
    const float val = kv == 0 ? k[rest] : v[rest];
    const size_t base = c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers,
                                              C3AttnDims::kNKVHeads, capacity, C3AttnDims::kHeadDim);
    cache[base + (size_t)pos * (size_t)C3AttnDims::kHeadDim + (size_t)d] = __float2bfloat16(val);
}

// The MoE block's combination, c3_moe_block's step 6 on the card: out = (the routed rows
// weighted and summed left to right in selection order) + the shared expert's output.
// One thread per hidden element; the weights are the router's (on the card).
__global__ void c3_gpu_moe_combine_kernel(const float* __restrict__ obuf,
                                          const float* __restrict__ shared_out,
                                          const float* __restrict__ w, float* __restrict__ out,
                                          int d_model, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model) return;
    float acc = w[0] * obuf[i];
    for (int k = 1; k < top_k; ++k)
        acc += w[k] * obuf[(size_t)k * (size_t)d_model + (size_t)i];
    out[i] = acc + shared_out[i];
}

// ---- the argmax (the greedy pick; ties go to the lower logit index, as c3_argmax does) ----

namespace {

__device__ __forceinline__ bool c3_gpu_argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

}  // namespace

__global__ void c3_gpu_argmax_partial_kernel(const float* __restrict__ logits,
                                             C3GpuArgmaxPartial* __restrict__ partials, int n) {
    __shared__ float s_v[32];
    __shared__ int s_i[32];
    float best_v = __int_as_float(0xff800000);  // -inf
    int best_i = -1;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = logits[i];
        if (c3_gpu_argmax_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (c3_gpu_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int warps = ((int)blockDim.x + 31) >> 5;
        for (int wi = 1; wi < warps; ++wi)
            if (c3_gpu_argmax_better(s_v[wi], s_i[wi], best_v, best_i)) {
                best_v = s_v[wi];
                best_i = s_i[wi];
            }
        partials[blockIdx.x].v = best_v;
        partials[blockIdx.x].i = best_i;
    }
}

__global__ void c3_gpu_argmax_final_kernel(const C3GpuArgmaxPartial* __restrict__ partials,
                                           int* __restrict__ out, int n_partials) {
    __shared__ float s_v[kC3GpuMaxArgmaxBlocks];
    __shared__ int s_i[kC3GpuMaxArgmaxBlocks];
    const int tid = threadIdx.x;
    float best_v = __int_as_float(0xff800000);
    int best_i = -1;
    if (tid < n_partials) {
        best_v = partials[tid].v;
        best_i = partials[tid].i;
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        for (int p = 1; p < n_partials; ++p)
            if (c3_gpu_argmax_better(s_v[p], s_i[p], best_v, best_i)) {
                best_v = s_v[p];
                best_i = s_i[p];
            }
        // A NaN logit never wins a comparison (as in the CPU scan); the degenerate
        // nothing-won case answers token 0, the CPU's answer for an empty best.
        out[0] = best_i < 0 ? 0 : best_i;
    }
}

// ---- C3GpuConfig ----

// cascade3_default() is inline in c3_gpu_engine.hpp.


// ---- C3GpuBlas: every call binds its stream first ----

cublasStatus_t C3GpuBlas::gemv_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y,
                                    int rows, int cols, cudaStream_t stream) const {
    if (handle == nullptr || w == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return CUBLAS_STATUS_MAPPING_ERROR;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // The row-major W[rows x cols] read as the column-major [cols x rows]: C = W_cm^T x,
    // one GemmEx, BF16 x BF16 with FP32 accumulate into the FP32 y.
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, cols, &alpha, (const void*)w,
                        CUDA_R_16BF, cols, (const void*)x, CUDA_R_16BF, cols, &beta, (void*)y,
                        CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t C3GpuBlas::gemv_f32(const float* w, const float* x, float* y, int rows, int cols,
                                   cudaStream_t stream) const {
    if (handle == nullptr || w == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return CUBLAS_STATUS_MAPPING_ERROR;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Same mapping, FP32 weights: y = W_cm^T x through cublasSgemv.
    return cublasSgemv(handle, CUBLAS_OP_T, cols, rows, &alpha, w, cols, x, 1, &beta, y, 1);
}

// ---- C3GpuEngine ----

cudaError_t C3GpuEngine::alloc_dev_(void** dst, size_t bytes) {
    if (bytes == 0) {
        *dst = nullptr;
        return cudaSuccess;
    }
    const cudaError_t rc = cudaMalloc(dst, bytes);
    if (rc == cudaSuccess) vram_bytes_ += bytes;
    return rc;
}

cudaError_t C3GpuEngine::init(const C3GpuConfig& cfg, int resident_expert_slots,
                              cudaStream_t setup_stream, std::string& err) {
    destroy();
    err.clear();
    if (setup_stream == nullptr) {
        err = "c3 gpu engine: init needs the caller's stream (the pools are zeroed on it)";
        return cudaErrorInvalidValue;
    }
    if (cfg.n_slots <= 0 || cfg.kv_capacity <= 0 || cfg.block_kinds.empty()) {
        err = "c3 gpu engine: the config needs n_slots >= 1, kv_capacity >= 1 and a block order";
        return cudaErrorInvalidValue;
    }
    if (resident_expert_slots < 0) {
        err = "c3 gpu engine: resident_expert_slots is negative";
        return cudaErrorInvalidValue;
    }
    cfg_ = cfg;
    n_blocks_ = (int)cfg_.block_kinds.size();
    for (const BlockKind k : cfg_.block_kinds) {
        if (k == BlockKind::MAMBA2) ++n_mamba_;
        else if (k == BlockKind::ATTENTION) ++n_attn_;
        else ++n_moe_;
    }
    total_experts_ = n_moe_ * kExpertsPerBlock();
    expert_bytes_ = c3_gpu_routed_expert_bytes_of(cfg_.expert_dtype, C3AttnDims::kDModel,
                                                  C3MoeDims::kMoeIntermediate);
    // One slot's up matrix in bytes; the down matrix starts here in the slot (BF16:
    // moe_intermediate * d_model * 2, Q4G32: the packed up rows).
    expert_up_bytes_ = cfg_.expert_dtype == C3GpuExpertDtype::Q4G32
                           ? static_cast<size_t>(quant::c3_q4g32_expert_up_bytes(
                                 C3AttnDims::kDModel, C3MoeDims::kMoeIntermediate))
                           : static_cast<size_t>(C3AttnDims::kDModel) *
                                 static_cast<size_t>(C3MoeDims::kMoeIntermediate) * 2u;
    resident_slots_ = resident_expert_slots;
    const int argmax_grid = (kC3GpuVocab + 255) / 256;
    argmax_blocks_ = argmax_grid < kC3GpuMaxArgmaxBlocks ? argmax_grid : kC3GpuMaxArgmaxBlocks;
    lru_.reset(resident_slots_, total_experts_);
    kv_pos_.assign((size_t)cfg_.n_slots, 0);

    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    const size_t d_model = (size_t)A::kDModel;
    const size_t slots = (size_t)cfg_.n_slots;

    // The step scratch and the slot pools; on the first failure the engine is destroyed
    // again and the error comes back.
    const auto alloc_all = [&]() -> cudaError_t {
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_norm_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_m_out_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_shared_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_bf16_, d_model * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_vec_bf16_, (size_t)A::kQDim * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_ip_, kC3Mamba2DeviceScratchFloats * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_q_, (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_heads_, (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_k_, (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_v_, (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_logits_, (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_scores_, (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_ids_, (size_t)E::kTopK * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_weights_, (size_t)E::kTopK * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_obuf_, (size_t)E::kTopK * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_, (size_t)E::kSharedIntermediate * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_bf16_, (size_t)E::kSharedIntermediate * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_logits_, (size_t)kC3GpuVocab * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_argmax_partials_,
                                     (size_t)argmax_blocks_ * sizeof(C3GpuArgmaxPartial)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_argmax_out_, sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_mamba_conv_,
                                     slots * (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot *
                                         sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_mamba_ssm_,
                                     slots * (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot *
                                         sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_kv_,
                                     slots * (size_t)A::kNLayers * 2u * (size_t)A::kNKVHeads *
                                         (size_t)cfg_.kv_capacity * (size_t)A::kHeadDim * 2u));
        if (resident_slots_ > 0)
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_pool_,
                                         (size_t)resident_slots_ * expert_bytes_));
        return cudaSuccess;
    };
    const cudaError_t alloc_rc = alloc_all();
    if (alloc_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: a device allocation failed: ") +
              cudaGetErrorString(alloc_rc);
        destroy();
        return alloc_rc;
    }

    // The pinned side: the readback stage and the expert backing store (the plan's
    // "pinned host RAM"; the engine pins every expert, so an eviction never writes back).
    const cudaError_t stage_rc = cudaHostAlloc((void**)&h_stage_,
                                               sizeof(int) * (size_t)(E::kTopK + 1),
                                               cudaHostAllocDefault);
    if (stage_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: pinning the readback stage failed: ") +
              cudaGetErrorString(stage_rc);
        destroy();
        return stage_rc;
    }
    pinned_bytes_ += sizeof(int) * (size_t)(E::kTopK + 1);
    if (total_experts_ > 0) {
        const size_t store_bytes = c3_gpu_pinned_expert_store_bytes(
            total_experts_, A::kDModel, E::kMoeIntermediate, cfg_.expert_dtype);
        const cudaError_t store_rc = cudaHostAlloc((void**)&h_expert_store_, store_bytes,
                                                   cudaHostAllocDefault);
        if (store_rc != cudaSuccess) {
            err = "c3 gpu engine: pinning the expert store (" + std::to_string(store_bytes) +
                  " bytes) failed: " + cudaGetErrorString(store_rc);
            destroy();
            return store_rc;
        }
        pinned_bytes_ += store_bytes;
    }

    // A fresh slot's Mamba-2 states are all zeros (the KV planes are not zeroed:
    // attention reads only the written prefix).  Setup runs on the caller's stream.
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_conv_, 0, slots * (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        setup_stream));
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_ssm_, 0, slots * (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        setup_stream));

    if (cublasCreate(&blas_.handle) != CUBLAS_STATUS_SUCCESS) {
        err = "c3 gpu engine: cublasCreate failed";
        destroy();
        return cudaErrorUnknown;
    }
    // The scalars (alpha, beta) are host pointers; the stream is bound per call.
    if (cublasSetPointerMode(blas_.handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
        err = "c3 gpu engine: cublasSetPointerMode failed";
        destroy();
        return cudaErrorUnknown;
    }
    inited_ = true;
    return cudaSuccess;
}

void C3GpuEngine::destroy() {
    if (blas_.handle != nullptr) {
        cublasDestroy(blas_.handle);
        blas_.handle = nullptr;
    }
    void* dev_ptrs[] = {d_x_,          d_x_norm_,  d_m_out_,       d_moe_shared_, d_x_bf16_,
                        d_vec_bf16_,   d_ip_,      d_attn_q_,      d_attn_heads_, d_attn_k_,
                        d_attn_v_,     d_gate_logits_, d_gate_scores_, d_expert_ids_,
                        d_expert_weights_, d_moe_obuf_,    d_moe_h_,      d_moe_h_bf16_,
                        d_logits_,     (void*)d_argmax_partials_, d_argmax_out_, d_mamba_conv_,
                        d_mamba_ssm_,  (void*)d_kv_, (void*)d_expert_pool_};
    for (void* p : dev_ptrs)
        if (p != nullptr) cudaFree(p);
    d_x_ = nullptr;
    d_x_norm_ = nullptr;
    d_m_out_ = nullptr;
    d_moe_shared_ = nullptr;
    d_x_bf16_ = nullptr;
    d_vec_bf16_ = nullptr;
    d_ip_ = nullptr;
    d_attn_q_ = nullptr;
    d_attn_heads_ = nullptr;
    d_attn_k_ = nullptr;
    d_attn_v_ = nullptr;
    d_gate_logits_ = nullptr;
    d_gate_scores_ = nullptr;
    d_expert_ids_ = nullptr;
    d_expert_weights_ = nullptr;
    d_moe_obuf_ = nullptr;
    d_moe_h_ = nullptr;
    d_moe_h_bf16_ = nullptr;
    d_logits_ = nullptr;
    d_argmax_partials_ = nullptr;
    d_argmax_out_ = nullptr;
    d_mamba_conv_ = nullptr;
    d_mamba_ssm_ = nullptr;
    d_kv_ = nullptr;
    d_expert_pool_ = nullptr;
    if (h_stage_ != nullptr) {
        cudaFreeHost(h_stage_);
        h_stage_ = nullptr;
    }
    if (h_expert_store_ != nullptr) {
        cudaFreeHost(h_expert_store_);
        h_expert_store_ = nullptr;
    }
    vram_bytes_ = 0;
    pinned_bytes_ = 0;
    n_blocks_ = 0;
    n_mamba_ = 0;
    n_attn_ = 0;
    n_moe_ = 0;
    total_experts_ = 0;
    resident_slots_ = 0;
    argmax_blocks_ = 0;
    expert_bytes_ = 0;
    expert_up_bytes_ = 0;
    kv_pos_.clear();
    weights_ = C3GpuTrunkDeviceWeights{};
    lru_.reset(0, 0);
    perf_ = C3GpuPerfStats{};
    inited_ = false;
}

uint8_t* C3GpuEngine::pinned_expert_bytes(int gid) {
    if (!inited_ || gid < 0 || gid >= total_experts_) return nullptr;
    return h_expert_store_ + (size_t)gid * expert_bytes_;
}

const uint8_t* C3GpuEngine::pinned_expert_bytes(int gid) const {
    if (!inited_ || gid < 0 || gid >= total_experts_) return nullptr;
    return h_expert_store_ + (size_t)gid * expert_bytes_;
}

cudaError_t C3GpuEngine::preload_expert_vram(int gid, cudaStream_t stream) {
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    if (gid < 0 || gid >= total_experts_) return cudaErrorInvalidValue;
    if (resident_slots_ == 0) return cudaErrorInvalidValue;  // no pool to land in
    const C3GpuExpertLru::Acquired acq = lru_.acquire(gid);
    if (acq.slot < 0) return cudaErrorInvalidValue;  // every slot pinned
    if (acq.hit) {
        ++perf_.expert_hits;
        return cudaSuccess;
    }
    ++perf_.expert_misses;
    perf_.h2d_bytes += expert_bytes_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_expert_pool_ + (size_t)acq.slot * expert_bytes_,
                                      h_expert_store_ + (size_t)gid * expert_bytes_, expert_bytes_,
                                      cudaMemcpyHostToDevice, stream));
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::reset_slot(int slot, cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot, 0,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float), stream));
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot, 0,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float), stream));
    kv_pos_[(size_t)slot] = 0;
    return cudaSuccess;
}

cudaError_t C3GpuEngine::save_slot_states(int slot, float* dst_conv, float* dst_ssm,
                                          cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || dst_conv == nullptr || dst_ssm == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_conv, d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_ssm, d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::restore_slot_states(int slot, const float* src_conv, const float* src_ssm,
                                             cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || src_conv == nullptr || src_ssm == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot, src_conv,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot, src_ssm,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    return cudaStreamSynchronize(stream);
}

void C3GpuEngine::set_kv_pos(int slot, int pos) {
    if (slot < 0 || slot >= cfg_.n_slots || pos < 0) return;
    kv_pos_[(size_t)slot] = pos;
}

cudaError_t C3GpuEngine::decode_step(int slot, int token, int* out_token, cudaStream_t stream,
                                    bool need_logits) {
    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    if (!inited_ || stream == nullptr || out_token == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (token < 0 || token >= kC3GpuVocab) return cudaErrorInvalidValue;
    if (kv_pos_[(size_t)slot] >= cfg_.kv_capacity) return cudaErrorInvalidValue;  // the slot is full
    if (weights_.embed == nullptr || weights_.block_norms == nullptr ||
        weights_.final_norm == nullptr || weights_.lm_head == nullptr)
        return cudaErrorInvalidValue;
    if ((n_mamba_ > 0 && weights_.mamba == nullptr) || (n_attn_ > 0 && weights_.attn == nullptr) ||
        (n_moe_ > 0 && weights_.moe == nullptr))
        return cudaErrorInvalidValue;

    const int d_model = A::kDModel;
    const int pos = kv_pos_[(size_t)slot];

    // 0. the token's embedding row (BF16) becomes the residual stream (FP32)
    const __nv_bfloat16* emb_row =
        weights_.embed + (size_t)token * (size_t)d_model;
    C3_GPU_CUDA_CHECK(c3_gpu_launch_bf16_to_f32(emb_row, d_x_, d_model, stream));

    int m_i = 0, a_i = 0, e_i = 0;
    for (int bi = 0; bi < n_blocks_; ++bi) {
        const BlockKind kind = cfg_.block_kinds[(size_t)bi];
        const float* norm_w =
            weights_.block_norms + (size_t)bi * (size_t)d_model;
        C3_GPU_CUDA_CHECK(c3_gpu_launch_rmsnorm(d_x_, norm_w, d_x_norm_, d_model, C3Mamba2Dims::kRmsEps, stream));
        switch (kind) {
        case BlockKind::MAMBA2: {
            const C3GpuMambaDeviceBlock& mb = weights_.mamba[m_i++];
            float* ip = d_ip_;                       // [10304]: z | xBC | dt
            float* conv_out = ip + D::kInProjRows;   // [6144]: x | B | C
            float* dt = conv_out + D::kXBC;          // [64]
            float* decay = dt + D::kDt;              // [64]
            float* y = decay + D::kDt;               // [4096]
            float* conv_state = conv_state_(slot, m_i - 1);
            float* ssm_state = ssm_state_(slot, m_i - 1);
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(mb.in_proj, d_x_bf16_, ip, D::kInProjRows, d_model, stream)));
            c3_mamba2_conv_decode_kernel<<<dim3((unsigned)((D::kXBC + 255) / 256)), dim3(256), 0, stream>>>(
                mb.conv_weight, mb.conv_bias, ip + D::kDInner, conv_out, conv_state);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_mamba2_dt_decay_kernel<<<dim3(1), dim3((unsigned)D::kDt), 0, stream>>>(
                ip + D::kDInner + D::kXBC, mb.dt_bias, mb.a_log, dt, decay);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_mamba2_ssm_decode_kernel<<<dim3((unsigned)((D::kDInner + 255) / 256)), dim3(256), 0, stream>>>(
                conv_out, dt, decay, mb.d_skip, y, ssm_state);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_mamba2_gated_norm_kernel<<<dim3((unsigned)(D::kDInner / D::kNormGroup)),
                                          dim3((unsigned)D::kNormGroup), 0, stream>>>(
                ip, mb.norm_weight, y, D::kRmsEps);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(y, d_vec_bf16_, D::kDInner, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(mb.out_proj, d_vec_bf16_, d_m_out_, d_model, D::kDInner, stream)));
            break;
        }
        case BlockKind::ATTENTION: {
            const C3GpuAttnDeviceBlock& ab = weights_.attn[a_i++];
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wq, d_x_bf16_, d_attn_q_, A::kQDim, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wk, d_x_bf16_, d_attn_k_, A::kKVDim, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wv, d_x_bf16_, d_attn_v_, A::kKVDim, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append(d_kv_, slot, a_i - 1, pos, cfg_.kv_capacity,
                                                      d_attn_k_, d_attn_v_, stream));
            C3AttnDecodeArgs aa;
            aa.cache = d_kv_;
            aa.dtype = C3KVDType::BF16;
            aa.q = d_attn_q_;
            aa.out = d_attn_heads_;
            aa.slot = slot;
            aa.layer = a_i - 1;
            aa.cache_pos = pos + 1;  // the kernel attends to [0, cache_pos): the token sees itself
            aa.capacity = cfg_.kv_capacity;
            C3_GPU_CUDA_CHECK(c3_attn_decode_launch(aa, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_attn_heads_, d_vec_bf16_, A::kQDim, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wo, d_vec_bf16_, d_m_out_, d_model, A::kQDim, stream)));
            break;
        }
        case BlockKind::MOE: {
            const C3GpuMoeDeviceBlock& eb = weights_.moe[e_i++];
            if (eb.e_score_correction_bias == nullptr) return cudaErrorInvalidValue;
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(eb.gate, d_x_bf16_, d_gate_logits_, E::kNExperts, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_sigmoid(d_gate_logits_, d_gate_scores_, E::kNExperts, stream));
            c3_moe_route_topk_kernel<<<dim3(1), dim3((unsigned)E::kNExperts), 0, stream>>>(
                d_gate_scores_, eb.e_score_correction_bias, d_expert_ids_, d_expert_weights_,
                E::kNExperts, E::kTopK, E::kRoutedScale, 1);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            // The ids come back (the step's one sync per MoE block) so the engine can
            // drive the expert cache; the routing weights stay on the card.
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_, d_expert_ids_,
                                              sizeof(int) * (size_t)E::kTopK, cudaMemcpyDeviceToHost,
                                              stream));
            C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int k = 0; k < E::kTopK; ++k) {
                const int gid = expert_gid(e_i - 1, h_stage_[k]);
                const C3GpuExpertLru::Acquired acq = lru_.acquire(gid);
                if (acq.slot < 0) return cudaErrorInvalidValue;  // every slot pinned: a caller bug
                uint8_t* slot_base = d_expert_pool_ + (size_t)acq.slot * expert_bytes_;
                if (acq.hit) {
                    ++perf_.expert_hits;
                } else {
                    ++perf_.expert_misses;
                    perf_.h2d_bytes += expert_bytes_;
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(slot_base,
                                                      h_expert_store_ + (size_t)gid * expert_bytes_,
                                                      expert_bytes_, cudaMemcpyHostToDevice, stream));
                }
                if (cfg_.expert_dtype == C3GpuExpertDtype::Q4G32) {
                    // The pack's Q4G32 bytes run through the warp-per-row quant GEMV: the
                    // packed rows are the only weight traffic (no dequant scratch, no cuBLAS),
                    // and the FP32 vectors go straight in - no BF16 staging for the routed
                    // path.  The slot splits at the up matrix's bytes, the same up-then-down
                    // order the pinned store holds.
                    C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(slot_base, d_x_norm_, d_moe_h_, d_model,
                                                         E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(d_moe_h_, E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(
                        slot_base + expert_up_bytes_, d_moe_h_,
                        d_moe_obuf_ + (size_t)k * (size_t)d_model, E::kMoeIntermediate, d_model,
                        stream));
                } else {
                    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(slot_base);
                    const __nv_bfloat16* down = reinterpret_cast<const __nv_bfloat16*>(
                        slot_base + (size_t)E::kMoeIntermediate * (size_t)d_model * 2u);
                    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
                        up, d_x_bf16_, d_moe_h_, E::kMoeIntermediate, d_model, stream)));
                    C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(d_moe_h_, E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(
                        c3_gpu_launch_f32_to_bf16(d_moe_h_, d_moe_h_bf16_, E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                        blas_.gemv_bf16(down, d_moe_h_bf16_,
                                        d_moe_obuf_ + (size_t)k * (size_t)d_model, d_model,
                                        E::kMoeIntermediate, stream)));
                }
            }
            // The shared expert: always on, no routing weight.
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
                eb.shared_up, d_x_bf16_, d_moe_h_, E::kSharedIntermediate, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(d_moe_h_, E::kSharedIntermediate, stream));
            C3_GPU_CUDA_CHECK(
                c3_gpu_launch_f32_to_bf16(d_moe_h_, d_moe_h_bf16_, E::kSharedIntermediate, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
                eb.shared_down, d_moe_h_bf16_, d_moe_shared_, d_model, E::kSharedIntermediate, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_combine(d_moe_obuf_, d_moe_shared_, d_expert_weights_,
                                                        d_m_out_, d_model, E::kTopK, stream));
            break;
        }
        }
        C3_GPU_CUDA_CHECK(c3_gpu_launch_residual_add(d_x_, d_m_out_, d_model, stream));
    }

    if (!need_logits) {
        *out_token = 0;
        kv_pos_[(size_t)slot] = pos + 1;
        return cudaSuccess;
    }

    // The final norm_f, then the lm_head GEMV and the greedy argmax; the token comes back.
    C3_GPU_CUDA_CHECK(
        c3_gpu_launch_rmsnorm(d_x_, weights_.final_norm, d_x_norm_, d_model, C3Mamba2Dims::kRmsEps, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
        blas_.gemv_bf16(weights_.lm_head, d_x_bf16_, d_logits_, kC3GpuVocab, d_model, stream)));
    C3_GPU_CUDA_CHECK(c3_gpu_launch_argmax(d_logits_, kC3GpuVocab, d_argmax_partials_, argmax_blocks_,
                                           d_argmax_out_, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
    C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    *out_token = h_stage_[E::kTopK];
    kv_pos_[(size_t)slot] = pos + 1;
    return cudaSuccess;
}

}  // namespace strata::cascade3::gpu
