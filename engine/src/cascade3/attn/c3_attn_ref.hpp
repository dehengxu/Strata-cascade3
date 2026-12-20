// engine/src/cascade3/attn/c3_attn_ref.hpp - Cascade-3 NoPE GQA causal attention, plain FP32 CPU reference.
//
// Header-only, standard library only. This file states one attention block's math in one place
// so loaders and kernels can be checked against it. The constants and the sizing mirror
// c3_config.hpp (one directory up); the cache layout is the one the CUDA decode kernel skeleton
// (c3_attn_cuda.cuh) reads.
//
// One attention token, everything FP32, in this order (x is the block's post-RMSNorm hidden
// state; the pre-norm RMSNorm (eps 1e-5) is the block's job, not this file's):
//   1. projections, no biases: q = Wq x [4096], k = Wk x [256], v = Wv x [256]; row-major
//      weights, y = W x.
//   2. K and V are appended to the slot's cache plane for this attention layer, at the token's
//      position: 2 (K, V) x 2 KV heads x 128 = 512 elements per token per layer (1024 B/token/
//      layer in BF16, 2048 in FP32; 6144 B/token across the 6 layers in BF16).
//   3. per Q head h (32 of them): its KV head is h/16 (GQA 16:1); scores s_t = (q . K_t)/sqrt(128)
//      over the causal prefix [0, pos); max-subtracted FP32 softmax; out_h = sum_t p_t V_t.
//   4. the heads-concat [4096] goes through the output projection Wo [2688 x 4096].
// NoPE: nothing above depends on the position - no rotary, no learned position bias; the causal
// mask is the prefix cut and nothing else.
//
// Two entry points share the math and the cache:
//   c3_attn_prefill  n tokens at once, the score-matrix path (a full pass over each row's causal
//                    keys, then P . V);
//   c3_attn_decode   one token appended at its cache position, the online-softmax pass (running
//                    max m, running sum l, the rescaled accumulator) - the formulation the CUDA
//                    decode kernel mirrors.
// The two paths differ in FP32 accumulation order only; the unit test holds them within 1e-5.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::cascade3 {

// Fixed Cascade-3 attention geometry (the '*' blocks of the 52-letter pattern).
struct C3AttnDims {
    static constexpr int kNLayers = 6;   // attention layers, indexed by attn_idx 0..5 (not the 52 blocks)
    static constexpr int kNHeads = 32;   // Q heads
    static constexpr int kNKVHeads = 2;  // KV heads (GQA)
    static constexpr int kHeadDim = 128;
    static constexpr int kQPerKV = kNHeads / kNKVHeads;  // 16:1
    static constexpr int kQDim = kNHeads * kHeadDim;     // 4096
    static constexpr int kKVDim = kNKVHeads * kHeadDim;  // 256
    static constexpr int kDModel = 2688;                 // hidden_size (the output projection maps 4096 -> 2688)
    static constexpr int kKVPerTokenPerLayer = 2 * kNKVHeads * kHeadDim;  // 512 elements
};
static_assert(C3AttnDims::kNLayers == 6);
static_assert(C3AttnDims::kQPerKV == 16);
static_assert(C3AttnDims::kQDim == 4096);
static_assert(C3AttnDims::kKVDim == 256);
static_assert(C3AttnDims::kDModel == 2688);
static_assert(C3AttnDims::kKVPerTokenPerLayer == 512);

// --- BF16 cache storage (round-to-nearest-even; the compute stays FP32 throughout) ---

inline uint16_t c3_f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)  // keep NaN NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

inline float c3_bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// The cache's element type: BF16 (1024 B/token/layer) or FP32 (2048).
enum class C3KVDType : uint8_t { F32 = 0, BF16 = 1 };

#if defined(__CUDACC__)
#define C3_ATTN_HD __host__ __device__
#else
#define C3_ATTN_HD
#endif

// The cache layout, in elements (one plane per (slot, attention layer, K|V, kv_head)):
//   [slot][layer][kv 0=K 1=V][kv_head][token][head_dim]
// A (kv_head, token) run of head_dim values is contiguous - what the decode kernel's dot
// products and the prefill's reads walk. The token's element is base + token*head_dim + d.
C3_ATTN_HD inline size_t c3_attn_kv_plane_base(int slot, int layer, int kv, int kv_head, int n_layers,
                                               int n_kv_heads, int capacity, int head_dim) {
    return ((((static_cast<size_t>(slot) * static_cast<size_t>(n_layers) + static_cast<size_t>(layer)) * 2u +
              static_cast<size_t>(kv)) *
                 static_cast<size_t>(n_kv_heads) +
             static_cast<size_t>(kv_head)) *
                static_cast<size_t>(capacity)) *
           static_cast<size_t>(head_dim);
}

// --- the slot-indexed KV cache ---

struct C3KVCache {
    int n_layers = C3AttnDims::kNLayers;
    int n_slots = 0;
    int capacity = 0;
    C3KVDType dtype = C3KVDType::F32;
    std::vector<uint8_t> data;  // raw storage, C3KVDType-sized elements in the layout above

    size_t elems_per_token_per_layer() const { return C3AttnDims::kKVPerTokenPerLayer; }
    size_t elem_size() const { return dtype == C3KVDType::F32 ? 4u : 2u; }
    size_t bytes_per_token_per_layer() const { return elems_per_token_per_layer() * elem_size(); }
    size_t bytes_per_token() const { return bytes_per_token_per_layer() * static_cast<size_t>(n_layers); }
    size_t total_elems() const {
        return static_cast<size_t>(n_slots) * static_cast<size_t>(n_layers) * 2u *
               static_cast<size_t>(C3AttnDims::kNKVHeads) * static_cast<size_t>(capacity) *
               static_cast<size_t>(C3AttnDims::kHeadDim);
    }
    size_t plane_elems() const {  // one (slot, layer, K|V, kv_head) plane
        return static_cast<size_t>(capacity) * static_cast<size_t>(C3AttnDims::kHeadDim);
    }

    void alloc(int slots, int cap, C3KVDType dt) {
        n_slots = slots;
        capacity = cap;
        dtype = dt;
        data.assign(total_elems() * elem_size(), 0);
    }
    void zero() { std::fill(data.begin(), data.end(), static_cast<uint8_t>(0)); }

    // One plane's first element; tokens then head_dim values run contiguously after it.
    size_t plane_base(int slot, int layer, int kv, int kv_head) const {
        return c3_attn_kv_plane_base(slot, layer, kv, kv_head, n_layers, C3AttnDims::kNKVHeads, capacity,
                                     C3AttnDims::kHeadDim);
    }

    float get(int slot, int layer, int kv, int kv_head, int token, int d) const {
        const size_t e = plane_base(slot, layer, kv, kv_head) +
                         static_cast<size_t>(token) * static_cast<size_t>(C3AttnDims::kHeadDim) +
                         static_cast<size_t>(d);
        float v = 0.0f;
        if (dtype == C3KVDType::F32) {
            std::memcpy(&v, data.data() + e * 4u, sizeof v);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, data.data() + e * 2u, sizeof h);
            v = c3_bf16_to_f32(h);
        }
        return v;
    }

    void set(int slot, int layer, int kv, int kv_head, int token, int d, float v) {
        const size_t e = plane_base(slot, layer, kv, kv_head) +
                         static_cast<size_t>(token) * static_cast<size_t>(C3AttnDims::kHeadDim) +
                         static_cast<size_t>(d);
        if (dtype == C3KVDType::F32) {
            std::memcpy(data.data() + e * 4u, &v, sizeof v);
        } else {
            const uint16_t h = c3_f32_to_bf16_rne(v);
            std::memcpy(data.data() + e * 2u, &h, sizeof h);
        }
    }
};

// --- the layer's weights: row-major [row][col], y = W x, no biases anywhere ---

struct C3AttnWeights {
    std::vector<float> wq;  // [kQDim x kDModel]    x -> 4096 (32 heads x 128)
    std::vector<float> wk;  // [kKVDim x kDModel]   x -> 256 (2 KV heads x 128)
    std::vector<float> wv;  // [kKVDim x kDModel]
    std::vector<float> wo;  // [kDModel x kQDim]    the heads-concat 4096 -> 2688

    void alloc() {
        wq.assign(static_cast<size_t>(C3AttnDims::kQDim) * C3AttnDims::kDModel, 0.0f);
        wk.assign(static_cast<size_t>(C3AttnDims::kKVDim) * C3AttnDims::kDModel, 0.0f);
        wv.assign(static_cast<size_t>(C3AttnDims::kKVDim) * C3AttnDims::kDModel, 0.0f);
        wo.assign(static_cast<size_t>(C3AttnDims::kDModel) * C3AttnDims::kQDim, 0.0f);
    }
};

// --- scalar pieces (public so tests can probe each piece) ---

// The score scale of Q*K^T: 1/sqrt(head_dim) = 1/sqrt(128).
inline float c3_attn_softmax_scale() { return 1.0f / std::sqrt(static_cast<float>(C3AttnDims::kHeadDim)); }

// GQA: Q head h reads its contiguous group's KV head (heads 0..15 -> KV 0, 16..31 -> KV 1).
inline int c3_attn_kv_head_of(int q_head) { return q_head / C3AttnDims::kQPerKV; }

// y = W x for a row-major [rows][cols] matrix; the reference's only GEMV.
inline void c3_attn_matvec(const float* w, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* row = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += row[c] * x[c];
        y[r] = acc;
    }
}

// q = Wq x, k = Wk x, v = Wv x for one token (q [4096], k and v [256], each [kv_head][head_dim]).
inline void c3_attn_project_qkv(const C3AttnWeights& w, const float* x, float* q, float* k, float* v) {
    c3_attn_matvec(w.wq.data(), x, q, C3AttnDims::kQDim, C3AttnDims::kDModel);
    c3_attn_matvec(w.wk.data(), x, k, C3AttnDims::kKVDim, C3AttnDims::kDModel);
    c3_attn_matvec(w.wv.data(), x, v, C3AttnDims::kKVDim, C3AttnDims::kDModel);
}

// Appends one token's K and V (each [256], [kv_head][head_dim]) to the slot/layer planes at
// `token`. The caller guarantees 0 <= token < capacity.
inline void c3_attn_cache_append(C3KVCache& c, int slot, int layer, int token, const float* k, const float* v) {
    for (int kv = 0; kv < 2; ++kv) {
        const float* src = kv == 0 ? k : v;
        for (int h = 0; h < C3AttnDims::kNKVHeads; ++h)
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d)
                c.set(slot, layer, kv, h, token, d, src[h * C3AttnDims::kHeadDim + d]);
    }
}

// One Q head of one query token against the causal prefix [0, n_cached): scores q . K_t scaled
// by 1/sqrt(128), the online-softmax pass (running max m, running sum l, the rescaled
// accumulator - the formulation the CUDA decode kernel mirrors), then the normalized V-weighted
// sum. NoPE: no position-dependent term anywhere. out is the head's [128] result.
inline void c3_attn_attend_one(const C3KVCache& c, int slot, int layer, int q_head, const float* q,
                               int n_cached, float* out) {
    const int kvh = c3_attn_kv_head_of(q_head);
    const float scale = c3_attn_softmax_scale();
    float m = -INFINITY;
    float l = 0.0f;
    float acc[C3AttnDims::kHeadDim] = {0.0f};
    for (int t = 0; t < n_cached; ++t) {
        float s = 0.0f;
        for (int d = 0; d < C3AttnDims::kHeadDim; ++d) s += q[d] * c.get(slot, layer, 0, kvh, t, d);
        s *= scale;
        const float m_new = s > m ? s : m;
        const float corr = std::exp(m - m_new);
        const float p = std::exp(s - m_new);
        l = l * corr + p;
        for (int d = 0; d < C3AttnDims::kHeadDim; ++d)
            acc[d] = acc[d] * corr + p * c.get(slot, layer, 1, kvh, t, d);
        m = m_new;
    }
    const float inv = 1.0f / l;
    for (int d = 0; d < C3AttnDims::kHeadDim; ++d) out[d] = acc[d] * inv;
}

// --- the two entry points (both take the block's post-RMSNorm hidden state) ---

// Causal prefill of n tokens whose first lands at cache position cache_start (a chunked prefill
// passes the running length). Score-matrix path: every query row gets a full pass over its
// causal keys [0, cache_start + t] (max-subtracted softmax), then P . V. heads_out is
// [n][kQDim] (may be null), out is [n][kDModel] after the output projection (may be null).
inline void c3_attn_prefill(const C3AttnWeights& w, C3KVCache& c, int slot, int layer, const float* x, int n,
                            int cache_start, float* heads_out, float* out) {
    if (n <= 0) return;
    std::vector<float> qs(static_cast<size_t>(n) * C3AttnDims::kQDim);
    std::vector<float> k(C3AttnDims::kKVDim), v(C3AttnDims::kKVDim);
    for (int t = 0; t < n; ++t) {
        c3_attn_project_qkv(w, x + static_cast<size_t>(t) * C3AttnDims::kDModel,
                            qs.data() + static_cast<size_t>(t) * C3AttnDims::kQDim, k.data(), v.data());
        c3_attn_cache_append(c, slot, layer, cache_start + t, k.data(), v.data());
    }

    const int n_keys = cache_start + n;
    std::vector<float> srow(static_cast<size_t>(n_keys));
    std::vector<float> heads_cat(C3AttnDims::kQDim);
    float acc[C3AttnDims::kHeadDim];
    for (int t = 0; t < n; ++t) {
        const int n_vis = cache_start + t + 1;  // the causal prefix
        const float* qt = qs.data() + static_cast<size_t>(t) * C3AttnDims::kQDim;
        for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
            const int kvh = c3_attn_kv_head_of(h);
            const float* qh = qt + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
            float smax = -INFINITY;
            for (int u = 0; u < n_vis; ++u) {
                float s = 0.0f;
                for (int d = 0; d < C3AttnDims::kHeadDim; ++d) s += qh[d] * c.get(slot, layer, 0, kvh, u, d);
                s *= c3_attn_softmax_scale();
                srow[static_cast<size_t>(u)] = s;
                if (s > smax) smax = s;
            }
            float denom = 0.0f;
            for (int u = 0; u < n_vis; ++u) {
                const float e = std::exp(srow[static_cast<size_t>(u)] - smax);
                srow[static_cast<size_t>(u)] = e;
                denom += e;
            }
            const float inv = 1.0f / denom;
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d) acc[d] = 0.0f;
            for (int u = 0; u < n_vis; ++u) {
                const float p = srow[static_cast<size_t>(u)] * inv;
                for (int d = 0; d < C3AttnDims::kHeadDim; ++d)
                    acc[d] += p * c.get(slot, layer, 1, kvh, u, d);
            }
            if (heads_out) {
                float* oh = heads_out +
                            (static_cast<size_t>(t) * C3AttnDims::kNHeads + h) * C3AttnDims::kHeadDim;
                for (int d = 0; d < C3AttnDims::kHeadDim; ++d) oh[d] = acc[d];
            }
            float* cat = heads_cat.data() + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d) cat[d] = acc[d];
        }
        if (out)
            c3_attn_matvec(w.wo.data(), heads_cat.data(), out + static_cast<size_t>(t) * C3AttnDims::kDModel,
                           C3AttnDims::kDModel, C3AttnDims::kQDim);
    }
}

// Decode of ONE token appended at cache position cache_start: the online-softmax path
// (c3_attn_attend_one), the formulation the CUDA decode kernel mirrors. heads_out is [kQDim]
// (may be null), out is [kDModel] (may be null).
inline void c3_attn_decode(const C3AttnWeights& w, C3KVCache& c, int slot, int layer, const float* x,
                           int cache_start, float* heads_out, float* out) {
    float q[C3AttnDims::kQDim];
    float k[C3AttnDims::kKVDim];
    float v[C3AttnDims::kKVDim];
    c3_attn_project_qkv(w, x, q, k, v);
    c3_attn_cache_append(c, slot, layer, cache_start, k, v);

    float heads_cat[C3AttnDims::kQDim];
    for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
        float* dst = heads_cat + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
        c3_attn_attend_one(c, slot, layer, h, q + static_cast<size_t>(h) * C3AttnDims::kHeadDim,
                           cache_start + 1, dst);
        if (heads_out) {
            float* oh = heads_out + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d) oh[d] = dst[d];
        }
    }
    if (out) c3_attn_matvec(w.wo.data(), heads_cat, out, C3AttnDims::kDModel, C3AttnDims::kQDim);
}

}  // namespace strata::cascade3
