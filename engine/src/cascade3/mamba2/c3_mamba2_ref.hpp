// engine/src/cascade3/mamba2/c3_mamba2_ref.hpp - Cascade-3 Mamba-2 block, plain FP32 CPU reference.
//
// Header-only, standard library only. This file states the whole block's math in one place
// so loaders and kernels can be checked against it.
//
// Fixed geometry (Cascade-3 Mamba-2 spec):
//   n_heads=64, head_dim=64 (d_inner=4096), n_groups=8, d_state=128, d_conv=4,
//   in_proj = 10304 rows (z:4096, xBC:6144, dt:64), gated-RMSNorm group size = 512.
//
// One token, everything FP32, in this order:
//   1. in_proj GEMV: one [10304 x d_model] matrix; rows [0,4096) are z, [4096,10240) are
//      xBC, [10240,10304) are dt.
//   2. causal conv1d (width 4, per-channel weight + bias) over xBC, then SiLU. The slot's
//      conv state holds the last (d_conv-1)=3 raw xBC inputs per channel (18432 floats per
//      slot), oldest first; the step shifts the window before the dot, so the newest input
//      enters through tap 3 and the state keeps the window for the next token.
//   3. dt = softplus(dt + dt_bias) per head; A = -exp(A_log) per head;
//      decay = exp(dt * A) per head. dt also multiplies the B*x term (dB = dt * B), matching
//      NVIDIA's modeling_nemotron_h.py mamba2 mixer: h = dA * h + dB * x.
//   4. split the post-conv post-SiLU xBC: x [0,4096), B [4096,5120), C [5120,6144). B and C
//      come from the convolved channels, one group of d_state per n_groups heads.
//   5. SSM state update, slot-indexed FP32 (n_heads * head_dim * d_state = 524288 floats per
//      layer per slot, laid out [head][head_dim][d_state]):
//        h = decay * h + dt * B * x
//        y = sum_state(C * h) + D * x        (D skip, per head)
//   6. gated RMSNorm (Mamba-2 RMSNormGated, gate before the norm), group size 512, eps 1e-5:
//        g = y * silu(z)
//        out = norm_weight * g * rsqrt(mean(g^2) + eps)
//   7. out_proj GEMV: [d_model x 4096].
//
// Slots: C3Mamba2States holds one conv+SSM state pair per slot. A step touches only its
// slot's slice, so slots are independent; a fresh slot is all zeros.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

namespace strata::cascade3 {

// Fixed Cascade-3 Mamba-2 geometry.
struct C3Mamba2Dims {
    static constexpr int kNHeads = 64;                             // n_heads
    static constexpr int kHeadDim = 64;                            // head_dim
    static constexpr int kDInner = kNHeads * kHeadDim;             // 4096
    static constexpr int kNGroups = 8;                             // n_groups
    static constexpr int kDState = 128;                            // d_state
    static constexpr int kDConv = 4;                               // d_conv (conv1d width)
    static constexpr int kBC = kNGroups * kDState;                 // 1024 (B and C each)
    static constexpr int kXBC = kDInner + 2 * kBC;                 // 6144
    static constexpr int kDt = kNHeads;                            // 64
    static constexpr int kInProjRows = kDInner + kXBC + kDt;       // 10304
    static constexpr int kNormGroup = 512;                         // gated-RMSNorm group size
    static constexpr int kConvStatePerSlot = (kDConv - 1) * kXBC;  // 18432
    static constexpr int kSsmStatePerSlot = kDInner * kDState;     // 524288
    static constexpr int kDModel = 2048;  // block input/output width Cascade-3 pairs with d_inner (the
                                          // reference takes the width from C3Mamba2Weights::d_model)
    static constexpr float kRmsEps = 1e-5f;
};
static_assert(C3Mamba2Dims::kInProjRows == 10304);
static_assert(C3Mamba2Dims::kXBC == 6144);
static_assert(C3Mamba2Dims::kConvStatePerSlot == 18432);
static_assert(C3Mamba2Dims::kSsmStatePerSlot == 524288);
static_assert(C3Mamba2Dims::kDInner % C3Mamba2Dims::kNormGroup == 0);
static_assert(C3Mamba2Dims::kNHeads % C3Mamba2Dims::kNGroups == 0);

// --- scalar math (used by the step below; kept public so tests can probe each piece) ---

// softplus with the torch default threshold (20): an input above it passes through.
inline float c3_softplus(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

inline float c3_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float c3_silu(float x) { return x * c3_sigmoid(x); }

// dt = softplus(dt_raw + dt_bias) and decay = exp(dt * (-exp(a_log))), both returned: the
// SSM state update needs dt for the B*x term (see c3_ssm_row_step), not only the decay.
struct C3DtDecay {
    float dt;
    float decay;
};

inline C3DtDecay c3_dt_decay(float dt_raw, float dt_bias, float a_log) {
    const float dt = c3_softplus(dt_raw + dt_bias);
    const float a = -std::exp(a_log);
    return {dt, std::exp(dt * a)};
}

// Causal conv1d step for one channel: the state is the last (d_conv-1)=3 raw inputs, oldest
// first. Folds x_new in (the newest input rides tap 3), returns silu(weight . window + bias),
// and leaves the state holding the window for the next token.
inline float c3_conv1d_step(const float* conv_w, float conv_b, float* state, float x_new) {
    const float acc = conv_b + conv_w[0] * state[0] + conv_w[1] * state[1] + conv_w[2] * state[2] +
                      conv_w[3] * x_new;
    state[0] = state[1];
    state[1] = state[2];
    state[2] = x_new;
    return c3_silu(acc);
}

// One SSM row (one (head, dim) pair), d_state entries: h = decay * h + dt * B * x (in place;
// dt multiplies B*x, as in NVIDIA's mamba2 mixer), returns sum_state(C * h) + d_skip * x.
// Sums run s = 0 .. d_state-1, in that order.
inline float c3_ssm_row_step(float dt, float decay, const float* b, const float* c, float x,
                             float d_skip, float* h, int d_state) {
    float acc = 0.0f;
    for (int s = 0; s < d_state; ++s) {
        h[s] = decay * h[s] + dt * b[s] * x;
        acc += c[s] * h[s];
    }
    return acc + d_skip * x;
}

// Gated RMSNorm (Mamba-2 RMSNormGated, gate before the norm): groups of `group` contiguous
// elements; within a group, g = y * silu(z), out = norm_w * g * rsqrt(mean(g^2) + eps).
// out may alias y.
inline void c3_gated_rmsnorm(const float* z, const float* y, const float* norm_w, float* out,
                             int n, int group, float eps) {
    assert(group > 0 && n % group == 0);
    for (int i = 0; i < n; ++i) out[i] = y[i] * c3_silu(z[i]);
    for (int g0 = 0; g0 < n; g0 += group) {
        float ms = 0.0f;
        for (int i = g0; i < g0 + group; ++i) ms += out[i] * out[i];
        ms /= static_cast<float>(group);
        const float rstd = 1.0f / std::sqrt(ms + eps);
        for (int i = g0; i < g0 + group; ++i) out[i] *= rstd * norm_w[i];
    }
}

inline float c3_dotf(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

// --- per-layer weights ---

// Row-major FP32, caller-owned (const pointers; the reference never writes a weight).
struct C3Mamba2Weights {
    int d_model = C3Mamba2Dims::kDModel;
    const float* in_proj = nullptr;      // [10304 x d_model]; rows: z [0,4096), xBC [4096,10240), dt [10240,10304)
    const float* conv_weight = nullptr;  // [6144 x 4]; w[c*4 + t], t=3 sees the newest input
    const float* conv_bias = nullptr;    // [6144]
    const float* a_log = nullptr;        // [64]
    const float* dt_bias = nullptr;      // [64]
    const float* d_skip = nullptr;       // [64]
    const float* norm_weight = nullptr;  // [4096]
    const float* out_proj = nullptr;     // [d_model x 4096]
};

// --- slot-indexed recurrent state ---

// One conv window (18432 floats) + one SSM state (524288 floats) per slot, all zero on
// construction. conv(slot) holds [channel * 3 + t], t=0 oldest, t=2 newest; ssm(slot) holds
// [(head * head_dim + dim) * d_state + state].
class C3Mamba2States {
public:
    explicit C3Mamba2States(int slots)
        : slots_(slots > 0 ? slots : 1),
          conv_(static_cast<size_t>(slots_) * static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot), 0.0f),
          ssm_(static_cast<size_t>(slots_) * static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot), 0.0f) {}

    int slots() const { return slots_; }

    void reset(int slot) {
        assert(slot >= 0 && slot < slots_);
        const size_t nc = static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ns = static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        std::fill(conv_.begin() + static_cast<size_t>(slot) * nc,
                  conv_.begin() + static_cast<size_t>(slot + 1) * nc, 0.0f);
        std::fill(ssm_.begin() + static_cast<size_t>(slot) * ns,
                  ssm_.begin() + static_cast<size_t>(slot + 1) * ns, 0.0f);
    }

    void reset_all() {
        std::fill(conv_.begin(), conv_.end(), 0.0f);
        std::fill(ssm_.begin(), ssm_.end(), 0.0f);
    }

    float* conv(int slot) {
        assert(slot >= 0 && slot < slots_);
        return conv_.data() + static_cast<size_t>(slot) * static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
    }
    const float* conv(int slot) const {
        assert(slot >= 0 && slot < slots_);
        return conv_.data() + static_cast<size_t>(slot) * static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
    }
    float* ssm(int slot) {
        assert(slot >= 0 && slot < slots_);
        return ssm_.data() + static_cast<size_t>(slot) * static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
    }
    const float* ssm(int slot) const {
        assert(slot >= 0 && slot < slots_);
        return ssm_.data() + static_cast<size_t>(slot) * static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
    }

private:
    int slots_;
    std::vector<float> conv_;
    std::vector<float> ssm_;
};

// Reusable per-call scratch, grown on demand (sizes are fixed by the geometry).
struct C3Mamba2Scratch {
    std::vector<float> in_proj;   // [10304]: z | xBC | dt
    std::vector<float> conv_out;  // [6144]: post-conv post-SiLU x | B | C
    std::vector<float> dt;        // [64]
    std::vector<float> decay;     // [64]
    std::vector<float> y;         // [4096]: SSM output, then the normalized gated value
};

// --- the two entry points ---

// One decode step for one layer and one slot: in[d_model] -> out[d_model], the slot's conv
// and SSM states updated in place. Deterministic: fixed loop order, all FP32, so a given
// token history always yields bitwise-identical outputs and states.
inline void c3_mamba2_decode_step(const C3Mamba2Weights& w, C3Mamba2States& st, int slot,
                                  const float* in, float* out, C3Mamba2Scratch& sc) {
    using D = C3Mamba2Dims;
    const int d_model = w.d_model;
    assert(d_model > 0);
    assert(slot >= 0 && slot < st.slots());
    assert(in != nullptr && out != nullptr);
    assert(w.in_proj != nullptr && w.conv_weight != nullptr && w.conv_bias != nullptr);
    assert(w.a_log != nullptr && w.dt_bias != nullptr && w.d_skip != nullptr);
    assert(w.norm_weight != nullptr && w.out_proj != nullptr);

    sc.in_proj.resize(static_cast<size_t>(D::kInProjRows));
    sc.conv_out.resize(static_cast<size_t>(D::kXBC));
    sc.dt.resize(static_cast<size_t>(D::kDt));
    sc.decay.resize(static_cast<size_t>(D::kDt));
    sc.y.resize(static_cast<size_t>(D::kDInner));

    // 1. in_proj: z | xBC | dt
    for (int r = 0; r < D::kInProjRows; ++r)
        sc.in_proj[static_cast<size_t>(r)] =
            c3_dotf(in, w.in_proj + static_cast<size_t>(r) * static_cast<size_t>(d_model), d_model);

    // 2. causal conv1d + SiLU over xBC (the window state shifts inside c3_conv1d_step)
    const float* xbc_raw = sc.in_proj.data() + D::kDInner;
    for (int c = 0; c < D::kXBC; ++c)
        sc.conv_out[static_cast<size_t>(c)] =
            c3_conv1d_step(w.conv_weight + c * D::kDConv, w.conv_bias[c],
                           st.conv(slot) + static_cast<size_t>(c) * (D::kDConv - 1), xbc_raw[c]);

    // 3. dt and decay per head
    const float* dt_raw = sc.in_proj.data() + D::kDInner + D::kXBC;
    for (int h = 0; h < D::kDt; ++h) {
        const C3DtDecay dd = c3_dt_decay(dt_raw[h], w.dt_bias[h], w.a_log[h]);
        sc.dt[static_cast<size_t>(h)] = dd.dt;
        sc.decay[static_cast<size_t>(h)] = dd.decay;
    }

    // 4/5. SSM update and y, one (head, dim) row at a time
    const int heads_per_group = D::kNHeads / D::kNGroups;
    float* ssm = st.ssm(slot);
    for (int h = 0; h < D::kNHeads; ++h) {
        const int g = h / heads_per_group;
        const float* b_row = sc.conv_out.data() + D::kDInner + static_cast<size_t>(g) * D::kDState;
        const float* c_row = sc.conv_out.data() + D::kDInner + D::kBC + static_cast<size_t>(g) * D::kDState;
        const float* x_row = sc.conv_out.data() + static_cast<size_t>(h) * D::kHeadDim;
        float* y_row = sc.y.data() + static_cast<size_t>(h) * D::kHeadDim;
        for (int d = 0; d < D::kHeadDim; ++d)
            y_row[d] = c3_ssm_row_step(
                sc.dt[static_cast<size_t>(h)], sc.decay[static_cast<size_t>(h)], b_row, c_row,
                x_row[d], w.d_skip[h],
                ssm + (static_cast<size_t>(h) * D::kHeadDim + d) * D::kDState, D::kDState);
    }

    // 6. gated RMSNorm over (y, z); z is the first d_inner rows of the in_proj output
    c3_gated_rmsnorm(sc.in_proj.data(), sc.y.data(), w.norm_weight, sc.y.data(), D::kDInner,
                     D::kNormGroup, D::kRmsEps);

    // 7. out_proj
    for (int o = 0; o < d_model; ++o)
        out[o] = c3_dotf(sc.y.data(), w.out_proj + static_cast<size_t>(o) * static_cast<size_t>(D::kDInner),
                         D::kDInner);
}

// Sequential prefill: the decode recurrence applied token by token over one slot. in and out
// are row-major [n_tokens x width] with the given strides. Running this equals calling
// c3_mamba2_decode_step per token, bitwise (same code, same order, all FP32).
inline void c3_mamba2_prefill(const C3Mamba2Weights& w, C3Mamba2States& st, int slot,
                              const float* in, int n_tokens, int in_stride, float* out,
                              int out_stride, C3Mamba2Scratch& sc) {
    assert(n_tokens >= 0 && in_stride > 0 && out_stride > 0);
    for (int t = 0; t < n_tokens; ++t)
        c3_mamba2_decode_step(w, st, slot, in + static_cast<size_t>(t) * static_cast<size_t>(in_stride),
                              out + static_cast<size_t>(t) * static_cast<size_t>(out_stride), sc);
}

}  // namespace strata::cascade3
