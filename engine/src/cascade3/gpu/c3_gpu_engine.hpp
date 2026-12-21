// engine/src/cascade3/gpu/c3_gpu_engine.hpp - Cascade-3's stream-bound CUDA execution
// engine: the interface, the layout arithmetic and the expert cache.
//
// The engine runs one decode step of the 52-block trunk (23 Mamba-2, 23 MoE, 6 NoPE
// attention; see ../c3_config.hpp) on one CUDA stream: every dense projection goes through
// cuBLAS (BF16 weights, FP32 accumulate via cublasGemmEx; an FP32 path via cublasSgemv),
// every elementwise/recurrent piece through the existing sibling kernels (the Mamba-2
// conv/dt/ssm/gated-norm kernels, the attention decode kernel, the MoE squ-ReLU and
// routing kernels - included from their headers, see the inclusion rules below) plus the
// small kernels this file declares (RMSNorm, residual add, conversions, the KV append,
// the MoE combine, the argmax).  Zero ggml / llama.cpp code, no engine dependency: the
// only includes are the sibling reference headers, which own every tensor's layout.
//
// Precision: the trunk weights live on the card as BF16 (the checkpoint's own dtype; the
// BF16 trunk, the 6-layer BF16 KV cache and the FP32 Mamba-2 states are the plan's fixed
// VRAM residents), the Mamba-2 states are FP32, the KV cache is BF16, and every compute
// buffer is FP32.  cuBLAS multiplies BF16 x BF16 with CUBLAS_COMPUTE_32F, so the FP32
// accumulation differs from the CPU reference's serial order only where a parallel reduce
// does - CPU parity is by tolerance for the cuBLAS pieces, and the sibling kernels keep
// their own contracts.
//
// Stream rules (the point of this engine): every kernel launch, every memcpy and every
// cuBLAS call is bound to the cudaStream_t argument - the GEMV helpers rebind the handle's
// stream before each call, so a caller cannot forget the binding.  No default stream, no
// cudaDeviceSynchronize.  A decode step is not fully asynchronous: each MoE block reads
// its top-k ids back to the host to drive the expert cache, and the final argmax token
// comes back the same way - one cudaStreamSynchronize per MoE block plus one at the end,
// all on the caller's own stream.  A single-threaded caller drives one engine.
//
// The expert cache: the routed experts (23 x 128 = 2944, each the same size) live in a
// VRAM slot pool managed LRU-first over a pinned host RAM backing store
// (cudaHostAlloc + cudaMemcpyAsync on the caller's stream).  Experts are immutable, so an
// eviction is a relabel, never a write-back: the pinned store holds every expert's bytes
// and the pool is a read cache over it.  The bookkeeping (which expert sits in which VRAM
// slot, what is pinned, what the LRU order is) is the std-only C3GpuExpertLru below - the
// one piece of this file a CPU-only machine can run, which is what c3_gpu_lru_test.cpp
// checks.
//
// Inclusion rules: the CPU parts (config, sizes, the LRU cache) compile anywhere; the
// CUDA parts (the device weight structs, the GEMV helper, the kernels, the engine class)
// sit under __CUDACC__ and compile only where nvcc compiles - CPU code that includes this
// header sees none of them.  Exactly one translation unit compiles the definitions: the
// sibling kernel headers are included from c3_gpu_engine.cu under their own implementation
// macros (the same single-TU shape their own .cu files use), so that file is
// self-contained and libc3_gpu_engine.a needs only cudart and cublas.  Consequence: a
// binary links either this library or the three sibling c3_<name>_cuda libraries, never
// both - the kernel and host-function definitions would collide.
//
// Ownership: the trunk weights are borrowed device pointers (a loader ticket uploads
// them); every buffer the engine allocates is the engine's (device scratch, the slot
// state pools, the KV cache, the expert pool) and lives until destroy().  The pinned
// expert store is the engine's too, and the caller fills it byte by byte through
// pinned_expert_bytes(gid) before the first decode - a plain CPU memcpy, no CUDA call.
#pragma once

#include "../c3_config.hpp"             // BlockKind, DEFAULT_PATTERN, parse_c3_pattern
#include "../mamba2/c3_mamba2_ref.hpp"  // C3Mamba2Dims (the Mamba-2 tensor layout)
#include "../attn/c3_attn_ref.hpp"      // C3AttnDims, the KV plane layout, BF16 helpers
#include "../moe/c3_moe_ref.hpp"        // C3MoeDims (the MoE tensor layout)
#include "../quant/c3_q4g32.hpp"        // the .c3q row format and the Q4G32 expert byte sizes

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace strata::cascade3::gpu {

// The lm_head's rows and the embed table's (the config's vocab_size; the sibling dims
// structs carry every other width this engine needs).
inline constexpr int kC3GpuVocab = 131072;

// The routed expert set's storage dtype.  BF16 keeps the checkpoint's bits and the cuBLAS
// expert GEMVs (the --model-dir serve).  Q4G32 keeps a .c3q pack's packed bytes verbatim in
// the pinned store and the VRAM pool and runs the warp-per-row quant GEMV instead of cuBLAS
// on the routed experts; the trunk stays BF16/FP32 either way (a pack that quantized the
// trunk dequantizes it on the host at load, so the card's trunk path never changes).
enum class C3GpuExpertDtype { BF16, Q4G32 };

// ---- config ----

// The runtime shape a C3GpuEngine is built for: the model's block order (one letter per
// pre-norm block, as ../c3_config.hpp parses it) plus the per-slot cache geometry.  The
// mixer widths are the fixed constants of C3Mamba2Dims / C3AttnDims / C3MoeDims and are
// not restated here.
struct C3GpuConfig {
    int n_slots = 1;                     // parallel slots; each holds its own Mamba-2 state and KV planes
    int kv_capacity = 1048576;            // tokens per slot (the model's trained context ceiling; --ctx lowers it)
    std::vector<BlockKind> block_kinds;  // one per block, in dispatch order
    C3GpuExpertDtype expert_dtype = C3GpuExpertDtype::BF16;  // the routed experts' storage (see the enum)

    // The real Cascade-3-30B-A3B shape: one slot, full context, DEFAULT_PATTERN parsed.
    static C3GpuConfig cascade3_default();
};

// ---- expert ids and sizes ----

// The cache's global expert id: one per (MoE block, routed expert) pair, row-major over
// the blocks - gid = moe_idx * experts_per_block + expert_id.
inline int c3_gpu_expert_gid(int moe_idx, int expert_id, int experts_per_block) {
    return moe_idx * experts_per_block + expert_id;
}

// The gid's two halves back.
inline void c3_gpu_expert_split(int gid, int experts_per_block, int& moe_idx, int& expert_id) {
    moe_idx = gid / experts_per_block;
    expert_id = gid - moe_idx * experts_per_block;
}

// One routed expert's bytes: the up matrix [moe_intermediate x hidden] and the down
// matrix [hidden x moe_intermediate], both BF16 row-major, concatenated (up first), so
// one contiguous cudaMemcpyAsync moves the whole expert either way between the pinned
// store and a VRAM pool slot.
inline size_t c3_gpu_routed_expert_bytes(int hidden, int moe_intermediate) {
    return (size_t)2 * (size_t)hidden * (size_t)moe_intermediate * 2u;  // up + down, BF16
}

// One routed expert's Q4G32 bytes (the .c3q pack's storage): the up matrix
// [moe_intermediate x hidden] rows of quant::c3_q4g32_row_bytes(hidden), then the down matrix
// [hidden x moe_intermediate] rows of quant::c3_q4g32_row_bytes(moe_intermediate) - the same
// up-then-down order the BF16 layout uses, so the pinned store and the VRAM pool keep one
// contiguous expert per slot and only the stride changes.  The Cascade-3 shape is 5,612,544
// bytes an expert, ~3.56x under the BF16 slot.  0 when a width fails c3_q4g32_cols_ok.
inline size_t c3_gpu_routed_expert_bytes_q4g32(int hidden, int moe_intermediate) {
    return static_cast<size_t>(quant::c3_q4g32_expert_bytes(hidden, moe_intermediate));
}

// One routed expert's bytes in the given storage dtype - the pool slot's stride and the
// pinned store's per-expert stride.
inline size_t c3_gpu_routed_expert_bytes_of(C3GpuExpertDtype dtype, int hidden,
                                            int moe_intermediate) {
    return dtype == C3GpuExpertDtype::Q4G32
               ? c3_gpu_routed_expert_bytes_q4g32(hidden, moe_intermediate)
               : c3_gpu_routed_expert_bytes(hidden, moe_intermediate);
}

// The pinned backing store's size for a whole expert set (what cudaHostAlloc must hold).
inline size_t c3_gpu_pinned_expert_store_bytes(int total_experts, int hidden, int moe_intermediate,
                                               C3GpuExpertDtype dtype = C3GpuExpertDtype::BF16) {
    return (size_t)total_experts * c3_gpu_routed_expert_bytes_of(dtype, hidden, moe_intermediate);
}

// ---- the LRU bookkeeping of the VRAM expert slot pool ----

// One global expert id is either resident in one of `capacity` VRAM slots or lives only
// in the pinned host store.  The class tracks residency, recency and pinning; it never
// touches bytes (the engine moves them) and never allocates beyond its vectors.  A fresh
// miss prefers an empty unpinned slot (lowest index first) and only then evicts the
// least recently used unpinned resident; when every slot is pinned, the acquire fails
// and the caller must not proceed.  Recency: both lookup and acquire bump an expert to
// most-recently-used, so a hot expert survives evictions a FIFO would take.
class C3GpuExpertLru {
public:
    struct Acquired {
        int slot;   // the VRAM slot the expert's bytes live in (or -1 when nothing fit)
        bool hit;   // true when the expert was already resident (no copy is needed)
    };

    C3GpuExpertLru() = default;
    C3GpuExpertLru(int capacity, int total_experts) { reset(capacity, total_experts); }

    // Starts over: nothing resident, nothing pinned.
    void reset(int capacity, int total_experts) {
        capacity_ = capacity > 0 ? capacity : 0;
        total_experts_ = total_experts > 0 ? total_experts : 0;
        slot_to_gid_.assign((size_t)capacity_, -1);
        pinned_.assign((size_t)capacity_, 0);
        slot_lru_.assign((size_t)capacity_, lru_.end());
        gid_to_slot_.clear();
        lru_.clear();
    }

    int capacity() const { return capacity_; }
    int total_experts() const { return total_experts_; }
    int resident_count() const { return (int)gid_to_slot_.size(); }
    bool resident(int gid) const { return gid_to_slot_.count(gid) != 0; }
    int slot_of(int gid) const {
        const auto it = gid_to_slot_.find(gid);
        return it == gid_to_slot_.end() ? -1 : it->second;
    }
    bool slot_pinned(int slot) const {
        return slot >= 0 && slot < capacity_ && pinned_[(size_t)slot] != 0;
    }

    // Hit: the expert's slot, recency bumped.  Miss: -1, no state change.
    int lookup(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it == gid_to_slot_.end()) return -1;
        bump(it->second);
        return it->second;
    }

    // Hit: the slot, hit=true (recency bumped).  Miss: the empty-unpinned-then-LRU
    // unpinned slot is taken over - the caller moves the expert's bytes into it - and
    // hit=false.  An out-of-range gid, or a cache with nothing to give (every slot
    // pinned and none free), returns {-1, false} and changes nothing.
    Acquired acquire(int gid) {
        if (gid < 0 || gid >= total_experts_) return {-1, false};
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) {
            bump(it->second);
            return {it->second, true};
        }
        int slot = -1;
        for (int s = 0; s < capacity_ && slot < 0; ++s)
            if (slot_to_gid_[(size_t)s] < 0 && pinned_[(size_t)s] == 0) slot = s;
        if (slot < 0) {
            for (const int vgid : lru_) {
                const int s = gid_to_slot_.at(vgid);
                if (pinned_[(size_t)s] == 0) {
                    slot = s;
                    break;
                }
            }
        }
        if (slot < 0) return {-1, false};
        if (slot_to_gid_[(size_t)slot] >= 0) {
            gid_to_slot_.erase(slot_to_gid_[(size_t)slot]);
            lru_.erase(slot_lru_[(size_t)slot]);
        }
        slot_to_gid_[(size_t)slot] = gid;
        gid_to_slot_[gid] = slot;
        lru_.push_back(gid);
        slot_lru_[(size_t)slot] = std::prev(lru_.end());
        return {slot, false};
    }

    // Pinning: a pinned slot is skipped by eviction (its expert may be in flight).  A
    // pinned empty slot is skipped by the empty-slot choice too - pinning reserves a
    // slot.  Pinning something not resident is a no-op; pinning every slot makes the
    // next miss fail until something unpins.
    void pin(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) pinned_[(size_t)it->second] = 1;
    }
    void unpin(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) pinned_[(size_t)it->second] = 0;
    }
    void pin_slot(int slot) {
        if (slot >= 0 && slot < capacity_) pinned_[(size_t)slot] = 1;
    }
    void unpin_slot(int slot) {
        if (slot >= 0 && slot < capacity_) pinned_[(size_t)slot] = 0;
    }

    void clear() { reset(capacity_, total_experts_); }

    // The resident gids, least recently used first (the test's view of the order).
    std::vector<int> lru_order() const { return std::vector<int>(lru_.begin(), lru_.end()); }

private:
    void bump(int slot) { lru_.splice(lru_.end(), lru_, slot_lru_[(size_t)slot]); }

    int capacity_ = 0;
    int total_experts_ = 0;
    std::vector<int> slot_to_gid_;                    // -1 = empty slot
    std::unordered_map<int, int> gid_to_slot_;        // gid -> slot
    std::list<int> lru_;                              // resident gids, front = least recently used
    std::vector<std::list<int>::iterator> slot_lru_;  // each slot's node in lru_
    std::vector<uint8_t> pinned_;                     // one flag per slot
};

// The routed-expert cache's counters - the serving side's per-request perf line.  Every
// acquire the engine makes (a decode step's top-k, an explicit preload) lands here: a hit
// found the expert resident, a miss streamed its bytes host -> device.  Plain integers,
// so the bridge hands the struct across the C++/CUDA boundary unchanged.
struct C3GpuPerfStats {
    uint64_t expert_hits = 0;    // acquires that found the expert resident (no copy)
    uint64_t expert_misses = 0;  // acquires that had to stream the expert up
    uint64_t h2d_bytes = 0;      // the bytes the misses streamed host -> device
};

#if defined(__CUDACC__)

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_GPU_CUDA_CHECK
#define C3_GPU_CUDA_CHECK(call)                                        \
    do {                                                               \
        const cudaError_t c3_gpu_check_rc_ = (call);                   \
        if (c3_gpu_check_rc_ != cudaSuccess) return c3_gpu_check_rc_;  \
    } while (0)
#endif

// A cuBLAS status as a cudaError_t: success stays success, everything else surfaces as
// cudaErrorUnknown (init's err string carries the status; the step has no string to
// carry it in).
inline cudaError_t c3_gpu_cublas_rc(cublasStatus_t st) {
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// ---- the resident trunk's device weights (borrowed pointers; shapes in the comments) ----

// One Mamba-2 block ('M').  The big matrices are BF16; the vectors the sibling kernels
// read are FP32 (the kernels take float*).  The rows of in_proj: z [0, kDInner), xBC
// [kDInner, kDInner + kXBC), dt [kDInner + kXBC, kInProjRows) - c3_mamba2_ref.hpp's
// layout, BF16.
struct C3GpuMambaDeviceBlock {
    const __nv_bfloat16* in_proj = nullptr;   // [kInProjRows x d_model]
    const float* conv_weight = nullptr;       // [kXBC x kDConv]
    const float* conv_bias = nullptr;         // [kXBC]
    const float* a_log = nullptr;             // [kDt]
    const float* dt_bias = nullptr;           // [kDt]
    const float* d_skip = nullptr;            // [kDt]
    const float* norm_weight = nullptr;       // [kDInner]
    const __nv_bfloat16* out_proj = nullptr;  // [d_model x kDInner]
};

// One attention block ('*'): NoPE GQA, no biases anywhere (c3_attn_ref.hpp's layout, BF16).
struct C3GpuAttnDeviceBlock {
    const __nv_bfloat16* wq = nullptr;  // [kQDim x d_model]
    const __nv_bfloat16* wk = nullptr;  // [kKVDim x d_model]
    const __nv_bfloat16* wv = nullptr;  // [kKVDim x d_model]
    const __nv_bfloat16* wo = nullptr;  // [d_model x kQDim]
};

// One MoE block ('E'): the router and the shared expert (the routed experts live in the
// expert cache, not here).  The gate is BF16; the selection bias stays FP32 (the routing
// kernel reads float*).
struct C3GpuMoeDeviceBlock {
    const __nv_bfloat16* gate = nullptr;             // [n_experts x d_model]
    const float* e_score_correction_bias = nullptr;  // [n_experts]; required
    const __nv_bfloat16* shared_up = nullptr;        // [shared_intermediate x d_model]
    const __nv_bfloat16* shared_down = nullptr;      // [d_model x shared_intermediate]
};

// The whole trunk's device weights, one slot per block kind in the parsed order.
struct C3GpuTrunkDeviceWeights {
    const __nv_bfloat16* embed = nullptr;          // [kC3GpuVocab x d_model]
    const float* block_norms = nullptr;            // [n_blocks x d_model], block-major
    const float* final_norm = nullptr;             // [d_model] (backbone.norm_f)
    const __nv_bfloat16* lm_head = nullptr;        // [kC3GpuVocab x d_model], untied
    const C3GpuMambaDeviceBlock* mamba = nullptr;  // [n_mamba]
    const C3GpuAttnDeviceBlock* attn = nullptr;    // [n_attention]
    const C3GpuMoeDeviceBlock* moe = nullptr;      // [n_moe]
};

// One argmax reduction's partial (the block's best value and its logit index).
struct C3GpuArgmaxPartial {
    float v;
    int i;
};

// The argmax reduction stops at this many blocks (the final kernel scans them in one
// block of the same size).
inline constexpr int kC3GpuMaxArgmaxBlocks = 512;

// ---- the chunked prefill's shape ----

// prefill_chunk's token ceiling: the largest chunk the scratch is sized for.  The caller
// asks for its own chunk size (the serve loop's default is 128) and the engine clamps it
// to this - the scratch is allocated once in init for exactly this many tokens, so a
// larger ask has nowhere to land.
inline constexpr int kC3GpuPrefillMaxTokens = 256;

// One chunk token's share of the device scratch, the exact sum of the per-token buffer
// sizes in init's chunk allocation:
//   tok 4 + x 10752 + x_norm 10752 + x_bf16 5376 + ip 41216 + conv_out 24576
//   + dt 256 + decay 256 + y 16384 + vec_bf16 8192 + m_out 10752
//   + q 16384 + k 1024 + v 1024 + heads 16384
//   + gate_logits 512 + gate_scores 512 + ids 24 + weights 24
//   + obuf 64512 + moe_h 44544 + moe_h_bf16 22272 + xg 32256 + perm 24 + perm_inv 24
//   + shared 10752 = 338788 bytes (d_model 2688, q_dim 4096, kv_dim 256, top_k 6,
//   moe_intermediate 1856, shared_intermediate 3712; moe_h holds 6*1856 = 11136 floats
//   a token, the shared expert's 3712 rides inside it).
inline constexpr size_t kC3GpuPrefillPerTokenScratch = 338788;

// The scratch budget max_chunk_ derives from: the largest chunk whose buffers fit it.
// 96 MiB / 338,788 B = 297, so the cap above is what binds (the allocation is
// kC3GpuPrefillMaxTokens * kC3GpuPrefillPerTokenScratch = 86.7 MiB; c3_main.cpp's
// kGpuScratchBytes reserves for it beside the step scratch and the cuBLAS workspace).
inline constexpr size_t kC3GpuPrefillScratchBudget = (size_t)96 << 20;

// ---- the kernels this engine adds (definitions in c3_gpu_engine.cu) ----

__global__ void c3_gpu_f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, int n);
__global__ void c3_gpu_bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n);
__global__ void c3_gpu_residual_add_kernel(float* x, const float* m, int n);
__global__ void c3_gpu_sigmoid_kernel(const float* logits, float* scores, int n);
__global__ void c3_gpu_rmsnorm_kernel(const float* x, const float* w, float* out, int n, float eps);
__global__ void c3_gpu_kv_append_bf16_kernel(__nv_bfloat16* cache, int slot, int layer, int pos,
                                             int capacity, const float* k, const float* v);
__global__ void c3_gpu_moe_combine_kernel(const float* obuf, const float* shared_out, const float* w,
                                          float* out, int d_model, int top_k);
__global__ void c3_gpu_argmax_partial_kernel(const float* logits, C3GpuArgmaxPartial* partials, int n);
__global__ void c3_gpu_argmax_final_kernel(const C3GpuArgmaxPartial* partials, int* out, int n_partials);

// ---- the chunked prefill's kernels (definitions in c3_gpu_engine.cu) ----

// Every one keeps its sequential counterpart's math and order per token (see the
// definitions for what differs and why - only the GEMMs' FP32 reduce order and the SSM
// chunk kernel's y reduce are tolerance-level vs decode_step).
__global__ void c3_gpu_embed_gather_kernel(const __nv_bfloat16* __restrict__ embed,
                                           const int* __restrict__ tokens, float* __restrict__ x,
                                           int d_model, int n_tokens);
__global__ void c3_gpu_rmsnorm_batch_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ out, int n, float eps);
__global__ void c3_gpu_conv_chunk_kernel(const float* __restrict__ conv_weight,
                                         const float* __restrict__ conv_bias,
                                         const float* __restrict__ ip, float* __restrict__ conv_out,
                                         float* __restrict__ conv_state, int n_tokens);
__global__ void c3_gpu_dt_decay_batch_kernel(const float* __restrict__ ip,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_log, float* __restrict__ dt_out,
                                             float* __restrict__ decay, int n_tokens);
__global__ void c3_gpu_ssm_chunk_kernel(const float* __restrict__ conv_out,
                                        const float* __restrict__ dt, const float* __restrict__ decay,
                                        const float* __restrict__ d_skip, float* __restrict__ y,
                                        float* __restrict__ ssm_state, int n_tokens);
__global__ void c3_gpu_gated_norm_batch_kernel(const float* __restrict__ ip,
                                               const float* __restrict__ norm_weight,
                                               float* __restrict__ y, float eps, int n_tokens);
__global__ void c3_gpu_kv_append_chunk_kernel(__nv_bfloat16* __restrict__ cache, int slot, int layer,
                                              int pos, int capacity, const float* __restrict__ k,
                                              const float* __restrict__ v, int n_tokens);
__global__ void c3_gpu_attn_prefill_kernel(const __nv_bfloat16* __restrict__ cache,
                                           const float* __restrict__ q, float* __restrict__ out,
                                           int capacity, int pos, int slot, int layer, float scale,
                                           int n_tokens);
__global__ void c3_gpu_moe_gather_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                              const int* __restrict__ perm,
                                              __nv_bfloat16* __restrict__ xg, int cols, int top_k,
                                              int n_rows);
__global__ void c3_gpu_moe_combine_batch_kernel(const float* __restrict__ obuf,
                                                const float* __restrict__ shared_out,
                                                const float* __restrict__ w,
                                                const int* __restrict__ perm_inv,
                                                float* __restrict__ out, int d_model, int top_k,
                                                int n_tokens);

// ---- the stream-bound dense GEMV helper ----

// Every call rebinds the handle's stream first (the hard rule: no cuBLAS call without an
// explicit stream), then runs one GEMV: y[rows] = W[rows x cols] * x[cols], W row-major.
// The BF16 form multiplies BF16 x BF16 with FP32 accumulate and an FP32 y (cublasGemmEx);
// the FP32 form is the plain cublasSgemv (for an FP32-resident weight set).
struct C3GpuBlas {
    cublasHandle_t handle = nullptr;

    cublasStatus_t gemv_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows,
                             int cols, cudaStream_t stream) const;
    cublasStatus_t gemv_f32(const float* w, const float* x, float* y, int rows, int cols,
                            cudaStream_t stream) const;

    // The chunked prefill's dense form: y[c x n] = W[c x rows] * X[c x cols] for n tokens
    // stacked row-major - the same row-major-W mapping gemv_bf16 uses with the token
    // count in place of the 1.  BF16 x BF16, FP32 accumulate, FP32 y (cublasGemmEx);
    // the stream rebinds first, like every call here.
    cublasStatus_t gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows,
                             int cols, int n_tokens, cudaStream_t stream) const;
};

// ---- the engine ----

// One decode step - or one chunk of prompt prefill - of the whole 52-block trunk for one
// slot, on the caller's stream.
//
//   decode_step(slot, token, &out_token, stream)
//   prefill_chunk(slot, tokens, n_tokens, &out_last_token, need_logits, stream)
//
// decode_step reads the token's embedding row, runs every block (pre-norm RMSNorm ->
// mixer -> residual add), then the final norm_f, the lm_head GEMV and a greedy argmax,
// and writes the argmax token id.  The slot's Mamba-2 states and KV planes advance;
// kv_pos(slot) grows by one per step.  reset_slot(slot, stream) zeroes a slot's states
// and rewinds its position (a fresh engine has every slot reset already).
//
// prefill_chunk is the same trunk over a chunk of tokens with the dense projections
// batched (gemm_bf16, the GEMVs' cublasGemmEx with the token count where the 1 was) and
// each MoE block's routed experts streamed once for the whole chunk: the chunk's routing
// ids come back in one readback, the host buckets the tokens by expert gid, and every
// expert runs all its tokens before the next expert's.  The recurrence kernels keep
// decode_step's per-token math and causal order, so the states and KV planes a chunk
// leaves are the ones n_tokens sequential steps would (to the GEMMs' FP32 reduce order).
// With need_logits the final norm / lm_head / argmax run on the chunk's last token only.
//
// The engine allocates everything in init (device scratch for one decode step and for
// prefill_chunk_max() prefill tokens, the state pools, the KV cache, the expert pool, the
// pinned expert store), so a step or a chunk allocates nothing.  The weights attach
// separately (attach_weights) and are the caller's to keep alive.
// reads the token's embedding row, runs every block (pre-norm RMSNorm -> mixer ->
// residual add), then the final norm_f and the lm_head GEMV, and either a greedy argmax
// (writes the argmax token id) or, on want_logits_host, the full logits row copied to the
// pinned host stage for the caller to sample (temperature / top_k / top_p / seed, on the
// host; see gpu/c3_gpu_sampling.hpp).  The slot's Mamba-2 states and KV planes advance;
// kv_pos(slot) grows by one per step.  reset_slot(slot, stream) zeroes a slot's states and
// rewinds its position (a fresh engine has every slot reset already).
//
// The engine allocates everything in init (device scratch, the state pools, the KV
// cache, the expert pool, the pinned expert store and the pinned logits stage), so a
// step allocates nothing.  The weights attach separately (attach_weights) and are the
// caller's to keep alive.
class C3GpuEngine {
public:
    C3GpuEngine() = default;
    ~C3GpuEngine() { destroy(); }
    C3GpuEngine(const C3GpuEngine&) = delete;
    C3GpuEngine& operator=(const C3GpuEngine&) = delete;

    // Allocates the buffers, zeroes the state pools on `setup_stream` (a fresh slot's
    // states are all zeros), creates the cuBLAS handle and sizes the expert cache.
    // resident_expert_slots is the VRAM pool's slot count (the memory plan's
    // resident_experts; 0 is legal and leaves only the pinned store - a step that needs
    // a routed expert then fails).  On failure the engine is left destroyed and err
    // (when given) carries a one-line note.
    cudaError_t init(const C3GpuConfig& cfg, int resident_expert_slots, cudaStream_t setup_stream,
                     std::string& err);

    // Frees everything the engine owns; safe to call twice, and the destructor calls it.
    void destroy();

    void attach_weights(const C3GpuTrunkDeviceWeights& w) { weights_ = w; }
    const C3GpuTrunkDeviceWeights& weights() const { return weights_; }

    const C3GpuConfig& config() const { return cfg_; }
    const C3GpuExpertLru& expert_cache() const { return lru_; }

    size_t expert_bytes() const { return expert_bytes_; }
    // One pool slot's up matrix in bytes; the down matrix starts here (BF16: mi*hidden*2,
    // Q4G32: the packed up rows).  init() sizes it from the config's expert_dtype.
    size_t expert_up_bytes() const { return expert_up_bytes_; }
    int expert_gid(int moe_idx, int expert_id) const {
        return c3_gpu_expert_gid(moe_idx, expert_id, kExpertsPerBlock());
    }

    // The pinned store's writable bytes for one expert - the caller fills them from the
    // checkpoint (a plain memcpy; no CUDA call).  Null when out of range or not inited.
    uint8_t* pinned_expert_bytes(int gid);
    const uint8_t* pinned_expert_bytes(int gid) const;

    // The pinned logits stage: the lm_head row of the token decode_step just ran, valid
    // after a call with want_logits_host (the sampled path reads and samples it on the
    // host).  kC3GpuVocab floats; null when not inited.
    const float* host_logits() const { return h_logits_; }

    // Optional warm-up: makes one expert resident (async H2D on `stream`, then the
    // stream is synchronized so the caller knows the bytes are in place).  A miss that
    // finds no slot returns cudaErrorInvalidValue.
    cudaError_t preload_expert_vram(int gid, cudaStream_t stream);

    // Zeroes one slot's Mamba-2 states (conv + SSM) on `stream` and rewinds its KV
    // position.  The KV planes are not zeroed: attention reads only the written prefix.
    cudaError_t reset_slot(int slot, cudaStream_t stream);

    // The prompt-prefix checkpoint's state half (the caller keeps the tokens and the
    // position bookkeeping; the buffers are the caller's device allocations of exactly
    // n_mamba x kConvStatePerSlot and n_mamba x kSsmStatePerSlot floats - the plan's
    // MAMBA2_STATE_BYTES_PER_SLOT).  save copies the slot's pools into the buffers and
    // synchronizes `stream`; restore copies them back (the serving loop's next decode_step
    // on the same stream then sees the restored states) and the caller rewinds the slot's
    // KV position to the checkpoint boundary with set_kv_pos.  Never rewinds anything by
    // itself: restore overwrites the whole per-slot state, wholesale.
    cudaError_t save_slot_states(int slot, float* dst_conv, float* dst_ssm, cudaStream_t stream);
    cudaError_t restore_slot_states(int slot, const float* src_conv, const float* src_ssm,
                                    cudaStream_t stream);
    void set_kv_pos(int slot, int pos);

    // The one entry point a serving loop calls.  See the class comment.
    // When need_logits is false (prompt prefill tokens 0..N-2), skips final_norm, lm_head, argmax,
    // and the D2H sync, advancing Mamba-2 state and KV planes only.
    // When want_logits_host is true (a request samples: temperature > 0), need_logits is implied:
    // after the lm_head GEMV the full logits row (kC3GpuVocab floats) is copied to the pinned
    // host buffer host_logits() and the argmax is skipped - *out_token is 0 and the caller
    // samples on the host.  Greedy (want_logits_host false) keeps the on-card argmax path.
    cudaError_t decode_step(int slot, int token, int* out_token, cudaStream_t stream,
                            bool need_logits = true, bool want_logits_host = false);

    // The chunked prefill: n_tokens tokens (1..prefill_chunk_max()) through the whole
    // trunk for one slot, in order, on the caller's stream - what n_tokens sequential
    // decode_step calls compute, with the dense projections batched as GEMMs and each
    // MoE block's routed experts streamed once for the whole chunk.  The slot's Mamba-2
    // states and KV planes advance by n_tokens.  With need_logits the final norm, the
    // lm_head GEMV and the argmax run on the chunk's LAST token only (and the last
    // token's pre-final-norm residual stream lands in d_x_, where the debug read and a
    // following decode_step find it); without it they are skipped entirely.  out_last_token
    // receives the argmax id when need_logits and must be null otherwise.
    cudaError_t prefill_chunk(int slot, const int* tokens, int n_tokens, int* out_last_token,
                              bool need_logits, cudaStream_t stream);

    // What init allocated (the plan check's numbers).
    size_t vram_bytes_allocated() const { return vram_bytes_; }
    size_t pinned_bytes_allocated() const { return pinned_bytes_; }
    int kv_pos(int slot) const {
        return slot >= 0 && slot < (int)kv_pos_.size() ? kv_pos_[(size_t)slot] : -1;
    }

    // The expert pool's slot count (the LRU's capacity): what resident_count can grow to
    // as requests warm the cache.  The startup log's "pool = N slots x one expert's
    // bytes" is this, never the (0 at start) resident count beside it.
    int pool_slots() const { return lru_.capacity(); }

    // The largest token count prefill_chunk accepts (init's chunk-scratch sizing).
    int prefill_chunk_max() const { return max_chunk_; }

    // Debug readbacks for the chunked-vs-sequential parity check only - not part of the
    // serving path.  Each copies on `stream` and synchronizes so the host bytes are ready.
    // debug_read_hidden: d_x_'s d_model floats - both entry points leave the last token's
    // pre-final-norm residual stream there.  debug_read_states: the slot's whole Mamba-2
    // conv state (n_mamba * kConvStatePerSlot floats) and SSM state (n_mamba *
    // kSsmStatePerSlot floats); either host pointer may be null to skip that half.
    cudaError_t debug_read_hidden(int slot, float* host, cudaStream_t stream);
    cudaError_t debug_read_states(int slot, float* conv_host, float* ssm_host, cudaStream_t stream);

    // The step counters (C3GpuPerfStats) and their reset: a serving request clears them
    // at its prefill and reads them at its DONE, so the perf line reports the one
    // request's cache behavior, not the run's cumulative.
    C3GpuPerfStats perf_stats() const { return perf_; }
    void reset_perf_stats() { perf_ = C3GpuPerfStats{}; }

private:
    static int kExpertsPerBlock() { return C3MoeDims::kNExperts; }

    // One cudaMalloc tracked into vram_bytes_; a 0-byte request lands as nullptr.
    cudaError_t alloc_dev_(void** dst, size_t bytes);

    // A slot's state slices - the pool is [slot][mamba_idx][...], the layout the sibling
    // kernels' conv/ssm state pointers expect (c3_mamba2_ref.hpp's per-slot layout).
    float* conv_state_(int slot, int mamba_idx) {
        return d_mamba_conv_ +
               ((size_t)slot * (size_t)n_mamba_ + (size_t)mamba_idx) *
                   (size_t)C3Mamba2Dims::kConvStatePerSlot;
    }
    float* ssm_state_(int slot, int mamba_idx) {
        return d_mamba_ssm_ +
               ((size_t)slot * (size_t)n_mamba_ + (size_t)mamba_idx) *
                   (size_t)C3Mamba2Dims::kSsmStatePerSlot;
    }

    C3GpuConfig cfg_;
    C3GpuTrunkDeviceWeights weights_;
    C3GpuBlas blas_;
    C3GpuExpertLru lru_;
    C3GpuPerfStats perf_;

    int n_blocks_ = 0;
    int n_mamba_ = 0;
    int n_attn_ = 0;
    int n_moe_ = 0;
    int total_experts_ = 0;
    int resident_slots_ = 0;
    int argmax_blocks_ = 0;
    size_t expert_bytes_ = 0;
    size_t expert_up_bytes_ = 0;
    size_t vram_bytes_ = 0;
    size_t pinned_bytes_ = 0;
    bool inited_ = false;
    std::vector<int> kv_pos_;

    // The step's scratch (one token), allocated in init.
    float* d_x_ = nullptr;                   // [d_model]  the residual stream
    float* d_x_norm_ = nullptr;              // [d_model]  the block's pre-norm output
    float* d_m_out_ = nullptr;               // [d_model]  the mixer's contribution
    float* d_moe_shared_ = nullptr;          // [d_model]  the shared expert's output
    __nv_bfloat16* d_x_bf16_ = nullptr;      // [d_model]  x_norm as BF16 (the GEMVs' input)
    __nv_bfloat16* d_vec_bf16_ = nullptr;    // [q_dim]    the Mamba y / Attn heads as BF16
    float* d_ip_ = nullptr;                  // [kC3Mamba2DeviceScratchFloats]
    float* d_attn_q_ = nullptr;              // [q_dim]
    float* d_attn_heads_ = nullptr;          // [q_dim]
    float* d_attn_k_ = nullptr;              // [kv_dim]
    float* d_attn_v_ = nullptr;              // [kv_dim]
    float* d_gate_logits_ = nullptr;         // [n_experts]
    float* d_gate_scores_ = nullptr;         // [n_experts]
    int* d_expert_ids_ = nullptr;            // [top_k]
    float* d_expert_weights_ = nullptr;      // [top_k]
    float* d_moe_obuf_ = nullptr;            // [top_k * d_model]
    float* d_moe_h_ = nullptr;               // [shared_intermediate]
    __nv_bfloat16* d_moe_h_bf16_ = nullptr;  // [shared_intermediate]
    float* d_logits_ = nullptr;              // [kC3GpuVocab]
    C3GpuArgmaxPartial* d_argmax_partials_ = nullptr;  // [argmax_blocks_]
    int* d_argmax_out_ = nullptr;            // [1]

    // The slot-indexed state pools.
    float* d_mamba_conv_ = nullptr;   // [n_slots * n_mamba * kConvStatePerSlot] floats
    float* d_mamba_ssm_ = nullptr;    // [n_slots * n_mamba * kSsmStatePerSlot] floats
    __nv_bfloat16* d_kv_ = nullptr;   // c3_attn_kv_plane_base's layout, BF16

    // The expert cache: the VRAM pool and the pinned backing store, plus the pinned
    // readback stage (top_k ids, then the argmax token) and the sampled path's pinned
    // logits row.
    uint8_t* d_expert_pool_ = nullptr;   // [resident_slots_ * expert_bytes_]
    uint8_t* h_expert_store_ = nullptr;  // pinned [total_experts_ * expert_bytes_]
    int* h_stage_ = nullptr;             // pinned [top_k + 1]

    // The chunked prefill's scratch (max_chunk_ tokens), allocated in init.  The chunk
    // runs block-major, so one block kind's buffers are dead by the next block's turn;
    // every buffer here is per-chunk scratch, never the decode step's.
    int max_chunk_ = 0;                                  // init's derived cap (<= 256)
    int* d_tok_chunk_ = nullptr;                         // [max_chunk_] the token ids
    float* d_x_chunk_ = nullptr;                         // [max_chunk_ * d_model] the residual stream
    float* d_x_norm_chunk_ = nullptr;                    // [max_chunk_ * d_model]
    __nv_bfloat16* d_x_bf16_chunk_ = nullptr;            // [max_chunk_ * d_model]
    float* d_ip_chunk_ = nullptr;                        // [max_chunk_ * kInProjRows]
    float* d_conv_out_chunk_ = nullptr;                  // [max_chunk_ * kXBC]
    float* d_dt_chunk_ = nullptr;                        // [max_chunk_ * kDt]
    float* d_decay_chunk_ = nullptr;                     // [max_chunk_ * kDt]
    float* d_y_chunk_ = nullptr;                         // [max_chunk_ * kDInner]
    __nv_bfloat16* d_vec_bf16_chunk_ = nullptr;          // [max_chunk_ * kQDim]
    float* d_m_out_chunk_ = nullptr;                     // [max_chunk_ * d_model]
    float* d_attn_q_chunk_ = nullptr;                    // [max_chunk_ * kQDim]
    float* d_attn_k_chunk_ = nullptr;                    // [max_chunk_ * kKVDim]
    float* d_attn_v_chunk_ = nullptr;                    // [max_chunk_ * kKVDim]
    float* d_attn_heads_chunk_ = nullptr;                // [max_chunk_ * kQDim]
    float* d_gate_logits_chunk_ = nullptr;               // [max_chunk_ * n_experts]
    float* d_gate_scores_chunk_ = nullptr;               // [max_chunk_ * n_experts]
    int* d_expert_ids_chunk_ = nullptr;                  // [max_chunk_ * top_k]
    float* d_expert_weights_chunk_ = nullptr;            // [max_chunk_ * top_k]
    float* d_moe_obuf_chunk_ = nullptr;                  // [max_chunk_ * top_k * d_model], perm-ordered
    float* d_moe_h_chunk_ = nullptr;                     // [max_chunk_ * top_k * kMoeIntermediate]
    __nv_bfloat16* d_moe_h_bf16_chunk_ = nullptr;        // [max_chunk_ * top_k * kMoeIntermediate]
    __nv_bfloat16* d_moe_xg_chunk_ = nullptr;            // [max_chunk_ * top_k * d_model], perm-ordered
    int* d_moe_perm_chunk_ = nullptr;                    // [max_chunk_ * top_k]
    int* d_moe_perm_inv_chunk_ = nullptr;                // [max_chunk_ * top_k]
    float* d_moe_shared_chunk_ = nullptr;                // [max_chunk_ * d_model]
    int* h_stage_chunk_ = nullptr;  // pinned [max_chunk_ * (1 + 3 * top_k)]: tokens, ids, perm, perm_inv
    float* h_logits_ = nullptr;          // pinned [kC3GpuVocab], the sampled path's readback
};

#endif  // __CUDACC__


inline C3GpuConfig C3GpuConfig::cascade3_default() {
    C3GpuConfig c;
    c.n_slots = 1;
    c.kv_capacity = 1048576;  // the model's trained context ceiling; --ctx lowers it
    std::vector<BlockSpec> blocks;
    int nm = 0, na = 0, ne = 0;
    std::string parse_err;
    (void)parse_c3_pattern(DEFAULT_PATTERN, blocks, nm, na, ne, parse_err);  // the default is valid
    c.block_kinds.reserve(blocks.size());
    for (const BlockSpec& b : blocks) c.block_kinds.push_back(b.kind);
    return c;
}

}  // namespace strata::cascade3::gpu
