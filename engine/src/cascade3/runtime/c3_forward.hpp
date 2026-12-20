// engine/src/cascade3/runtime/c3_forward.hpp - Cascade-3's 52-block trunk, one decode step,
// plain FP32 on the CPU.  Header-only, standard library only, no GPU: this file states the
// trunk's wiring in one place so loaders, kernels and the reference comparison can be checked
// against it.
//
// The trunk drives every letter of hybrid_override_pattern (see ../c3_config.hpp) as its own
// single-stream pre-norm block, in the pattern's order:
//
//   x = x + mixer[block]( RMSNorm(x, block_norm[block], eps) )
//
// with eps 1e-5: 23 Mamba-2 mixers (M), 23 MoE mixers (E) and 6 NoPE attention mixers (*).
// After all 52 blocks one final RMSNorm (backbone.norm_f) runs, and the untied lm_head GEMV
// writes the vocab logits.  The driver carries no positional bookkeeping: the * blocks are
// NoPE and the M blocks hold the sequence state in their own recurrent state, which the
// mixers own.
//
// The mixers themselves are NOT here.  They arrive as three injected interfaces (MambaFn,
// AttnFn, MoeFn): a mixer takes the block's pre-norm output and writes its contribution to
// the residual stream, and it owns everything else - weights, per-slot recurrent states, the
// KV cache.  The driver treats the three as opaque, so tiny stubs test the wiring today and
// the real mamba2/ (c3_mamba2_decode_step), attn/ and moe/ kernels adapt into the same
// interfaces later, with no dependency in either direction.
//
// One call is one token (a decode step): the caller feeds the token's embedding row as x_in
// and reads the vocab logits out.  An optional capture callback sees the residual stream
// after every block (block_idx 0..51, in dispatch order; the pointer is only valid for the
// call), which is what the Step 1 layer-by-layer reference comparison diffs.
//
// The eps and the pattern come from ../c3_config.hpp; this file adds no numbers of its own.
// Builds standalone (see CMakeLists.txt beside this file):
//
//   cmake -S engine/src/cascade3/runtime -B build-cascade3-runtime
//   cmake --build build-cascade3-runtime -j
//   ctest --test-dir build-cascade3-runtime --output-on-failure
#pragma once

#include "../c3_config.hpp"  // BlockKind, BlockSpec, parse_c3_pattern, DEFAULT_PATTERN, C3Config

#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace strata::cascade3::runtime {

// ---- the three injected mixers ----
//
// A mixer reads the block's pre-norm output x_norm (d_model floats) and writes its
// contribution out (all d_model floats; out must not alias x_norm).  The slot index is the
// block's own pool index - mamba_idx 0..22, attn_idx 0..5, moe_idx 0..22, as the parsed
// pattern numbered them - which is how real weights and per-slot states are indexed.  A
// mixer holds its own weights and recurrent state, so one call advances exactly that slot.
struct MambaFn {
    virtual ~MambaFn() = default;
    virtual void operator()(int mamba_idx, const float* x_norm, float* out) = 0;
};

struct AttnFn {
    virtual ~AttnFn() = default;
    virtual void operator()(int attn_idx, const float* x_norm, float* out) = 0;
};

struct MoeFn {
    virtual ~MoeFn() = default;
    virtual void operator()(int moe_idx, const float* x_norm, float* out) = 0;
};

// ---- the pieces the driver owns ----

// RMSNorm, the way the model's pre-norms and backbone.norm_f do it (eps 1e-5 in the config):
// out = w * ( x * rsqrt(mean(x^2) + eps) ).  The eps sits inside the sqrt, added to the mean
// of the squares - a zero vector norms to zero, not to NaN.  All pointers hold n floats; out
// may not alias x.
inline void c3_rmsnorm(const float* x, const float* weight, int n, float eps, float* out) {
    assert(n > 0 && x != nullptr && weight != nullptr && out != nullptr);
    float sum_sq = 0.0f;
    for (int i = 0; i < n; ++i) sum_sq += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = weight[i] * (x[i] * inv);
}

// The untied lm_head: one GEMV, logits[v] = lm_head row v . x.  lm_head is row-major
// [vocab_size x d_model].
inline void c3_lm_head(const float* lm_head, const float* x, int vocab_size, int d_model, float* logits) {
    assert(vocab_size > 0 && d_model > 0 && lm_head != nullptr && x != nullptr && logits != nullptr);
    for (int v = 0; v < vocab_size; ++v) {
        const float* row = lm_head + static_cast<size_t>(v) * static_cast<size_t>(d_model);
        float acc = 0.0f;
        for (int d = 0; d < d_model; ++d) acc += row[d] * x[d];
        logits[v] = acc;
    }
}

// Greedy argmax: the first index of the largest logit wins a tie, so the same logits always
// give the same token.
inline int c3_argmax(const float* logits, int n) {
    assert(n > 0 && logits != nullptr);
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

// ---- the plan: what one forward step drives ----

// The pattern parsed, plus the widths the trunk itself needs.  The mixer dimensions live in
// the mixer implementations, not here - which is why a synthetic test plan can shrink
// d_model and vocab_size while keeping the real 52-letter pattern.
struct C3ForwardPlan {
    std::vector<BlockSpec> blocks;  // one per letter, in dispatch order
    int d_model = 0;                // the residual stream's width (hidden_size)
    int vocab_size = 0;             // the lm_head's rows
    float norm_eps = 1e-5f;         // every block's pre-norm, and the final norm
};

// The trunk's view of a parsed C3Config: its blocks, hidden_size, vocab_size and norm_eps.
// The config's per-mixer dimensions are the mixers' business; the plan does not carry them.
inline C3ForwardPlan c3_forward_plan_from_config(const C3Config& cfg) {
    C3ForwardPlan plan;
    plan.blocks = cfg.blocks;
    plan.d_model = cfg.hidden_size;
    plan.vocab_size = cfg.vocab_size;
    plan.norm_eps = cfg.norm_eps;
    return plan;
}

// ---- the weights and the wiring ----

// Row-major FP32, caller-owned (const pointers; the driver never writes a weight).
struct C3ForwardWeights {
    // One pre-norm RMSNorm weight per block, block-major: block b's weight sits at
    // block_norms + b * d_model.  (HF: backbone.layers.N.norm.weight, stacked in block order.)
    const float* block_norms = nullptr;
    // The trunk's final RMSNorm (backbone.norm_f.weight).
    const float* final_norm = nullptr;  // [d_model]
    // The untied lm_head (not the embedding table).
    const float* lm_head = nullptr;  // [vocab_size x d_model]
};

// The three mixer implementations, wired by the caller.  Only the kinds the pattern actually
// uses have to be set; Cascade-3's own pattern uses all three.
struct C3Mixers {
    MambaFn* mamba = nullptr;
    AttnFn* attn = nullptr;
    MoeFn* moe = nullptr;
};

// Optional per-block capture: called with the block's index (0..51, in dispatch order) and
// the residual stream after that block's residual add.  Empty = capture nothing.
using C3CaptureFn = std::function<void(int block_idx, const float* hidden)>;

// ---- the step ----

// One decode step through the whole trunk: x_in[d_model] (the token's embedding row) in,
// logits_out[vocab_size] out.  x_in is left untouched.  The driver allocates its scratch
// (three d_model-wide vectors) on every call - simple over fast; this is the reference
// wiring, not the batched engine loop.
//
// Per block: pre-norm RMSNorm, the block's mixer, the residual add, then the capture.  After
// the last block: the final RMSNorm, then the lm_head GEMV.
inline void c3_forward_step(const C3ForwardPlan& plan, const C3ForwardWeights& w, const C3Mixers& mixers,
                            const float* x_in, float* logits_out, const C3CaptureFn& capture = {}) {
    const int d_model = plan.d_model;
    assert(d_model > 0 && plan.vocab_size > 0 && !plan.blocks.empty());
    assert(x_in != nullptr && logits_out != nullptr);
    assert(w.block_norms != nullptr && w.final_norm != nullptr && w.lm_head != nullptr);
    bool need_mamba = false, need_attn = false, need_moe = false;
    for (const BlockSpec& b : plan.blocks) {
        if (b.kind == BlockKind::MAMBA2) need_mamba = true;
        else if (b.kind == BlockKind::ATTENTION) need_attn = true;
        else need_moe = true;
    }
    assert(!need_mamba || mixers.mamba != nullptr);
    assert(!need_attn || mixers.attn != nullptr);
    assert(!need_moe || mixers.moe != nullptr);

    std::vector<float> x(x_in, x_in + static_cast<size_t>(d_model));  // the residual stream
    std::vector<float> x_norm(static_cast<size_t>(d_model));
    std::vector<float> m_out(static_cast<size_t>(d_model));

    for (const BlockSpec& b : plan.blocks) {
        c3_rmsnorm(x.data(), w.block_norms + static_cast<size_t>(b.block_idx) * static_cast<size_t>(d_model),
                   d_model, plan.norm_eps, x_norm.data());
        switch (b.kind) {
        case BlockKind::MAMBA2:
            assert(mixers.mamba != nullptr);
            (*mixers.mamba)(b.mamba_idx, x_norm.data(), m_out.data());
            break;
        case BlockKind::ATTENTION:
            assert(mixers.attn != nullptr);
            (*mixers.attn)(b.attn_idx, x_norm.data(), m_out.data());
            break;
        case BlockKind::MOE:
            assert(mixers.moe != nullptr);
            (*mixers.moe)(b.moe_idx, x_norm.data(), m_out.data());
            break;
        }
        for (int d = 0; d < d_model; ++d) x[static_cast<size_t>(d)] += m_out[static_cast<size_t>(d)];
        if (capture) capture(b.block_idx, x.data());
    }

    c3_rmsnorm(x.data(), w.final_norm, d_model, plan.norm_eps, x_norm.data());
    c3_lm_head(w.lm_head, x_norm.data(), plan.vocab_size, d_model, logits_out);
}

}  // namespace strata::cascade3::runtime
