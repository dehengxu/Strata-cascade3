// engine/src/cascade3/moe/c3_moe_ref.hpp - Cascade-3 MoE block, plain FP32 CPU reference.
//
// Header-only, standard library only. This file states the whole 'E' block's math in one
// place so loaders and kernels can be checked against it. One token at a time; a batched
// path calls it per token.
//
// Fixed geometry (Cascade-3 MoE spec, nemotron_h_moe; the sibling c3_config.hpp carries the
// same numbers, and the GGUF tensor names behind the weights are the weights spec's job):
//   128 routed experts, top-6 per token, plus 1 shared expert,
//   routed expert: hidden 2688 -> 1856 -> 2688 (non-gated: one up matrix, no 2x gate_up),
//   shared expert: 2688 -> 3712 -> 2688,
//   routed_scaling_factor = 2.5.
//
// One token, everything FP32, in this order:
//   1. router scores: s_e = sigmoid(dot(x, gate.row(e))) for each of the 128 experts. The
//      router is a plain linear ([128 x 2688] gate, no bias term) and the sigmoid runs in
//      FP32, so every score is in [0, 1] and can underflow to exactly 0.
//   2. selection: top-6 by the BIASED score (s_e + e_score_correction_bias[e]). The bias
//      decides which experts go and in which order; it never enters the weights.
//      n_group = topk_group = 1, so the grouped top-k step of wider routers is a no-op here:
//      one group holds all 128 experts and plain top-6 over the biased scores IS the whole
//      selection.
//   3. weights: the chosen experts' UNBIASED scores, normalized to sum 1 over the 6, times
//      routed_scaling_factor 2.5. Ties on the biased score break to the lower expert id.
//      The normalizer can only reach 0 when every chosen score underflowed to exactly 0 in
//      FP32; that one case falls back to a uniform 1/6 instead of dividing by zero.
//   4. each chosen expert, in selection order: down(relu(up(x))^2). Squared ReLU, non-gated:
//      negatives clamp to 0, positives square. up is [1856 x 2688], down is [2688 x 1856],
//      one pair per expert.
//   5. the shared expert: the same squared-ReLU MLP with its own [3712 x 2688] up and
//      [2688 x 3712] down. Always on, no routing weight.
//   6. output = routed weighted sum + shared expert output, accumulated in that order (the
//      routed sum in selection order, the shared expert added last). The block's pre-norm
//      RMSNorm and the residual add belong to the caller: this file takes the post-norm x
//      and returns the MoE output to add onto the residual stream.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::cascade3 {

struct C3MoeDims {
    // Cascade-3's constants.
    static constexpr int kHidden = 2688;
    static constexpr int kNExperts = 128;
    static constexpr int kTopK = 6;
    static constexpr int kMoeIntermediate = 1856;
    static constexpr int kSharedIntermediate = 3712;
    static constexpr float kRoutedScale = 2.5f;

    // One routing + MLP call's geometry. The defaults are the real dims; the unit test runs
    // synthetic (smaller) dims, so these are runtime values, not compile-time ones.
    int hidden = kHidden;
    int n_experts = kNExperts;
    int top_k = kTopK;
    int moe_intermediate = kMoeIntermediate;
    int shared_intermediate = kSharedIntermediate;
    float routed_scale = kRoutedScale;
};
static_assert(C3MoeDims::kHidden == 2688);
static_assert(C3MoeDims::kNExperts == 128 && C3MoeDims::kTopK == 6);
static_assert(C3MoeDims::kMoeIntermediate == 1856);
static_assert(C3MoeDims::kSharedIntermediate == 3712);
static_assert(C3MoeDims::kRoutedScale == 2.5f);

// Weight pointers for one 'E' block, row-major throughout (a device copy keeps the same
// layout, see c3_moe_cuda.cuh). e_score_correction_bias is the selection-only bias; nullptr
// reads as a zero bias.
struct C3MoeWeights {
    const float* gate = nullptr;                     // [n_experts x hidden]
    const float* routed_up = nullptr;                // [n_experts x moe_intermediate x hidden]
    const float* routed_down = nullptr;              // [n_experts x hidden x moe_intermediate]
    const float* shared_up = nullptr;                // [shared_intermediate x hidden]
    const float* shared_down = nullptr;              // [hidden x shared_intermediate]
    const float* e_score_correction_bias = nullptr;  // [n_experts]
};

// --- scalar math (public so the tests can probe each piece) ---

// FP32 logistic sigmoid; a very negative input overflows std::exp to infinity and the score
// is exactly 0, a very positive one gives exactly 1.
inline float c3_moe_sigmoid(float z) {
    return 1.0f / (1.0f + std::exp(-z));
}

// Plain FP32 dot with one accumulator. The reference keeps the reduction order simple and
// fixed; the CUDA kernels reduce differently, so GPU parity is by tolerance, not bitwise.
inline float c3_moe_dot(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

// Squared ReLU, non-gated: negatives clamp to 0, positives square.
inline float c3_moe_squ_relu(float v) {
    return v > 0.0f ? v * v : 0.0f;
}

// Routing for one token (steps 1-3): top_k expert ids by the biased score into out_expert,
// their unbiased scores normalized to sum 1 and scaled by routed_scale into out_weight. Both
// outputs need top_k slots. Returns top_k, or 0 when an input is broken (null x or gate,
// dims out of range) - the caller then skips the routed sum; the shared expert still runs.
// A NaN score never wins an argmax (its comparisons are false); if that ever empties a
// whole pass the routing returns 0 rather than select out of bounds.
inline int c3_moe_route(const float* x, const C3MoeDims& d, const C3MoeWeights& w,
                        int* out_expert, float* out_weight) {
    const int E = d.n_experts, K = d.top_k, H = d.hidden;
    if (E <= 0 || K <= 0 || K > E || H <= 0 || !x || !w.gate || !out_expert || !out_weight) return 0;

    // 1. the scores, in FP32
    std::vector<float> scores((size_t)E);
    for (int e = 0; e < E; ++e)
        scores[(size_t)e] = c3_moe_sigmoid(c3_moe_dot(x, w.gate + (size_t)e * (size_t)H, H));

    // 2. top-K by the biased score, K passes of argmax with a chosen mask. Strict > keeps the
    //    first of a tie, i.e. the lower expert id.
    std::vector<uint8_t> chosen((size_t)E, 0);
    const float* bias = w.e_score_correction_bias;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int best = -1;
        float best_biased = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) {
            if (chosen[(size_t)e]) continue;
            const float b = scores[(size_t)e] + (bias ? bias[(size_t)e] : 0.0f);
            if (b > best_biased) {
                best_biased = b;
                best = e;
            }
        }
        if (best < 0) return 0;  // only reachable with NaN scores; see the contract above
        chosen[(size_t)best] = 1;
        out_expert[k] = best;
        out_weight[k] = scores[(size_t)best];  // the unbiased score; the bias stops here
        sum += out_weight[k];
    }

    // 3. normalize the unbiased scores to sum 1, then scale
    if (sum > 0.0f) {
        for (int k = 0; k < K; ++k) out_weight[k] /= sum;
    } else {
        // every chosen sigmoid underflowed to exactly 0 in FP32: uniform 1/K, not NaN
        const float uniform = 1.0f / (float)K;
        for (int k = 0; k < K; ++k) out_weight[k] = uniform;
    }
    for (int k = 0; k < K; ++k) out_weight[k] *= d.routed_scale;
    return K;
}

// The non-gated squared-ReLU expert MLP (steps 4-5, one expert or the shared one):
// out = down(squ_relu(up(x))). up is [n_out x hidden], down is [hidden x n_out], row-major.
// scratch needs n_out floats, and out and scratch must not alias.
inline void c3_moe_squ_relu_mlp(const float* x, const float* up, const float* down, int hidden,
                                int n_out, float* out, float* scratch) {
    if (hidden <= 0 || n_out <= 0 || !x || !up || !down || !out || !scratch) {
        if (out && hidden > 0)
            for (int h = 0; h < hidden; ++h) out[h] = 0.0f;
        return;
    }
    for (int i = 0; i < n_out; ++i)
        scratch[(size_t)i] = c3_moe_squ_relu(c3_moe_dot(x, up + (size_t)i * (size_t)hidden, hidden));
    for (int h = 0; h < hidden; ++h)
        out[h] = c3_moe_dot(scratch, down + (size_t)h * (size_t)n_out, n_out);
}

// Scratch one c3_moe_block call needs, in floats: the routed sum's accumulator (hidden) plus
// an MLP output buffer and an MLP hidden buffer over the larger of the two intermediates.
inline size_t c3_moe_scratch_floats(const C3MoeDims& d) {
    const size_t H = (size_t)(d.hidden > 0 ? d.hidden : 0);
    const size_t mid = (size_t)std::max(d.moe_intermediate, d.shared_intermediate);
    return H + 2 * mid;
}

// One 'E' block for one token (steps 1-6): routing, the chosen experts' MLPs, the shared
// expert, and the combination out = routed + shared. scratch needs c3_moe_scratch_floats(d)
// floats; out and scratch must not alias. Returns false (and zeroes out) when a pointer the
// block cannot do without is missing - the broken-input contract is "zeroes, not NaNs".
inline bool c3_moe_block(const C3MoeDims& d, const C3MoeWeights& w, const float* x, float* out,
                         float* scratch) {
    const int H = d.hidden;
    const bool ok = H > 0 && d.top_k > 0 && d.top_k <= d.n_experts && d.moe_intermediate > 0 &&
                    d.shared_intermediate > 0 && x && out && scratch && w.gate && w.routed_up &&
                    w.routed_down && w.shared_up && w.shared_down;
    if (!ok) {
        if (out && H > 0)
            for (int h = 0; h < H; ++h) out[h] = 0.0f;
        return false;
    }

    const size_t I = (size_t)d.moe_intermediate, S = (size_t)d.shared_intermediate;
    const size_t mid = I > S ? I : S;
    float* acc = scratch;        // [H]   the routed weighted sum
    float* hbuf = scratch + H;   // [mid] the current MLP's post-squ_relu hidden values
    float* obuf = hbuf + mid;    // [mid] the current MLP's output
    for (int h = 0; h < H; ++h) acc[h] = 0.0f;

    // the routed experts, in selection order
    std::vector<int> ids((size_t)d.top_k);
    std::vector<float> ws((size_t)d.top_k);
    if (c3_moe_route(x, d, w, ids.data(), ws.data()) != d.top_k) {
        for (int h = 0; h < H; ++h) out[h] = 0.0f;
        return false;
    }
    for (int k = 0; k < d.top_k; ++k) {
        const size_t e = (size_t)ids[(size_t)k];
        c3_moe_squ_relu_mlp(x, w.routed_up + e * I * (size_t)H, w.routed_down + e * (size_t)H * I, H,
                            d.moe_intermediate, obuf, hbuf);
        for (int h = 0; h < H; ++h) acc[h] += ws[(size_t)k] * obuf[h];
    }

    // the shared expert, added last
    c3_moe_squ_relu_mlp(x, w.shared_up, w.shared_down, H, d.shared_intermediate, obuf, hbuf);
    for (int h = 0; h < H; ++h) out[h] = acc[h] + obuf[h];
    return true;
}

}  // namespace strata::cascade3
