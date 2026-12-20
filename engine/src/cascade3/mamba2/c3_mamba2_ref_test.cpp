// engine/src/cascade3/mamba2/c3_mamba2_ref_test.cpp - standalone CPU test for the Cascade-3
// Mamba-2 FP32 reference (c3_mamba2_ref.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_mamba2_ref_test.cpp -o c3_mamba2_ref_test && ./c3_mamba2_ref_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_mamba2_ref_test).
//
// What it checks:
//   1. parity: sequential prefill output equals decode step-by-step output, and the final
//      conv and SSM states agree, bitwise (same recurrence, all FP32);
//   2. the scalar pieces of the math (softplus, SiLU, dt decay, conv window shift, SSM row
//      recurrence, gated RMSNorm grouping) against hand-computed values;
//   3. slots: states of one slot are never perturbed by another slot's steps, interleaved
//      per-slot runs reproduce the sequential runs bitwise, and the same input token yields
//      different outputs from a warm and a fresh slot.
#include "c3_mamba2_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::cascade3;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// Bit-exact float buffer compare (the ref is deterministic, so parity holds bitwise).
bool bitwise_eq(const float* a, const float* b, size_t n) {
    return a != nullptr && b != nullptr && std::memcmp(a, b, n * sizeof(float)) == 0;
}

void check_bitwise(const float* a, const float* b, size_t n, const char* what) {
    if (!bitwise_eq(a, b, n)) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_diff) max_diff = d;
        }
        ++checks;
        ++failures;
        std::fprintf(stderr, "FAIL: %s (first differing buffer, max |diff| = %.9g)\n", what, max_diff);
        return;
    }
    ++checks;
}

void check_near(float got, float want, float tol, const char* what) {
    ++checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %.9g, want %.9g +- %.1g)\n", what, got, want, tol);
    }
}

// Deterministic pseudo-random values (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform01() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
    float symmetric() { return uniform01() * 2.0f - 1.0f; }                                // [-1, 1)
};

// A full Cascade-3 Mamba-2 layer of pseudo-random weights (sizes per C3Mamba2Dims).
struct LayerWeights {
    std::vector<float> in_proj, conv_weight, conv_bias, a_log, dt_bias, d_skip, norm_weight, out_proj;

    static LayerWeights make(int d_model, uint64_t seed) {
        using D = C3Mamba2Dims;
        SplitMix64 rng(seed);
        LayerWeights w;
        w.in_proj.resize(static_cast<size_t>(D::kInProjRows) * d_model);
        for (float& v : w.in_proj) v = 0.05f * rng.symmetric();
        w.conv_weight.resize(static_cast<size_t>(D::kXBC) * D::kDConv);
        for (float& v : w.conv_weight) v = 0.5f * rng.symmetric();
        w.conv_bias.resize(D::kXBC);
        for (float& v : w.conv_bias) v = 0.1f * rng.symmetric();
        w.a_log.resize(D::kDt);
        for (float& v : w.a_log) v = std::log(1.0f + 15.0f * rng.uniform01());  // A in [1, 16]
        w.dt_bias.resize(D::kDt);
        for (float& v : w.dt_bias) v = 0.5f * rng.symmetric();
        w.d_skip.resize(D::kDt);
        for (float& v : w.d_skip) v = 0.5f * rng.symmetric();
        w.norm_weight.resize(D::kDInner);
        for (float& v : w.norm_weight) v = 1.0f + 0.2f * rng.symmetric();
        w.out_proj.resize(static_cast<size_t>(d_model) * static_cast<size_t>(D::kDInner));
        for (float& v : w.out_proj) v = 0.05f * rng.symmetric();
        return w;
    }

    C3Mamba2Weights view() {
        C3Mamba2Weights v;
        v.d_model = static_cast<int>(in_proj.size() / static_cast<size_t>(C3Mamba2Dims::kInProjRows));
        v.in_proj = in_proj.data();
        v.conv_weight = conv_weight.data();
        v.conv_bias = conv_bias.data();
        v.a_log = a_log.data();
        v.dt_bias = dt_bias.data();
        v.d_skip = d_skip.data();
        v.norm_weight = norm_weight.data();
        v.out_proj = out_proj.data();
        return v;
    }
};

void copy_slot_state(const C3Mamba2States& st, int slot, std::vector<float>& conv, std::vector<float>& ssm) {
    conv.assign(st.conv(slot), st.conv(slot) + C3Mamba2Dims::kConvStatePerSlot);
    ssm.assign(st.ssm(slot), st.ssm(slot) + C3Mamba2Dims::kSsmStatePerSlot);
}

bool all_zero(const std::vector<float>& v) {
    for (float f : v)
        if (f != 0.0f) return false;
    return true;
}

// --- 1. parity: prefill == decode step-by-step, outputs and final states, at two widths ---

void run_parity(int d_model, int n_tokens, const char* label) {
    LayerWeights lw = LayerWeights::make(d_model, 0xC3BAull + static_cast<uint64_t>(d_model));
    C3Mamba2Weights w = lw.view();

    std::vector<float> tokens(static_cast<size_t>(n_tokens) * d_model);
    SplitMix64 rng(0x51Dull + static_cast<uint64_t>(n_tokens));
    for (float& v : tokens) v = rng.symmetric();

    std::vector<float> prefill_out(static_cast<size_t>(n_tokens) * d_model, 0.0f);
    std::vector<float> decode_out(static_cast<size_t>(n_tokens) * d_model, 0.0f);
    std::vector<float> conv_after_prefill, ssm_after_prefill;
    C3Mamba2Scratch sc;

    // prefill: one call over the whole sequence
    {
        C3Mamba2States st(1);
        c3_mamba2_prefill(w, st, 0, tokens.data(), n_tokens, d_model, prefill_out.data(), d_model, sc);
        copy_slot_state(st, 0, conv_after_prefill, ssm_after_prefill);
    }

    // decode: the same tokens, one step at a time, from the same fresh state
    {
        C3Mamba2States st(1);
        for (int t = 0; t < n_tokens; ++t)
            c3_mamba2_decode_step(w, st, 0, tokens.data() + static_cast<size_t>(t) * d_model,
                                  decode_out.data() + static_cast<size_t>(t) * d_model, sc);
        check_bitwise(prefill_out.data(), decode_out.data(), prefill_out.size(), label);
        check_bitwise(st.conv(0), conv_after_prefill.data(), C3Mamba2Dims::kConvStatePerSlot, label);
        check_bitwise(st.ssm(0), ssm_after_prefill.data(), C3Mamba2Dims::kSsmStatePerSlot, label);
    }

    // a zero-token prefill changes nothing and touches nothing
    {
        C3Mamba2States st(1);
        std::vector<float> empty_out(1, 0.0f);
        c3_mamba2_prefill(w, st, 0, tokens.data(), 0, d_model, empty_out.data(), d_model, sc);
        std::vector<float> conv, ssm;
        copy_slot_state(st, 0, conv, ssm);
        check(all_zero(conv) && all_zero(ssm), (std::string(label) + ": zero-token prefill leaves the slot zeroed").c_str());
    }
}

// --- 2. the scalar pieces, against hand-computed values ---

void run_piecewise() {
    check_near(c3_softplus(0.0f), std::log(2.0f), 1e-6f, "softplus(0) == log 2");
    check_near(c3_softplus(25.0f), 25.0f, 1e-5f, "softplus(25) passes through (torch threshold 20)");
    check_near(c3_softplus(-25.0f), std::exp(-25.0f), 1e-12f, "softplus(-25) ~ exp(-25)");

    check_near(c3_silu(0.0f), 0.0f, 0.0f, "silu(0) == 0");
    check_near(c3_silu(1.0f), 0.7310586f, 1e-6f, "silu(1)");
    check_near(c3_silu(-1.0f), -0.26894143f, 1e-6f, "silu(-1)");

    // dt = softplus(dt_raw + dt_bias) = softplus(0) = log 2, A = -exp(0) = -1 ->
    // decay = exp(-log 2) = 0.5; dt comes back alongside (the SSM step needs it for B*x)
    {
        const C3DtDecay dd = c3_dt_decay(-0.37f, 0.37f, 0.0f);
        check_near(dd.dt, std::log(2.0f), 1e-6f, "dt alongside decay is softplus(0) = log 2");
        check_near(dd.decay, 0.5f, 1e-6f, "decay with dt=softplus(0), A=-1");
    }

    // conv window: taps [0, 0, 1, 1], no bias; the newest input rides tap 3
    {
        const float w_c[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        float state[3] = {0.0f, 0.0f, 0.0f};
        float out1 = c3_conv1d_step(w_c, 0.0f, state, 0.5f);
        check_near(out1, c3_silu(0.5f), 1e-6f, "conv step 1 sees only the new input");
        check(state[0] == 0.0f && state[1] == 0.0f && state[2] == 0.5f, "conv state after step 1");
        float out2 = c3_conv1d_step(w_c, 0.0f, state, -0.25f);
        check_near(out2, c3_silu(0.25f), 1e-6f, "conv step 2 window is [0, 0, 0.5, -0.25]");
        check(state[0] == 0.0f && state[1] == 0.5f && state[2] == -0.25f, "conv state after step 2");
        float out3 = c3_conv1d_step(w_c, 0.0f, state, 2.0f);
        check_near(out3, c3_silu(1.75f), 1e-6f, "conv step 3 window is [0, 0.5, -0.25, 2]");
        check(state[0] == 0.5f && state[1] == -0.25f && state[2] == 2.0f, "conv state after step 3");
    }

    // SSM row: B = C = 1, x = 1, dt = 2; h = decay * h + dt * B * x, y = sum(h) + D * x. All
    // partial sums are exactly representable, so the compares are exact. The dt factor on the
    // injected term matters: a step that drops it (h = decay * h + B * x) fails both steps.
    {
        std::vector<float> b(128, 1.0f), c(128, 1.0f), h(128, 0.0f);
        float y1 = c3_ssm_row_step(2.0f, 0.5f, b.data(), c.data(), 1.0f, 3.0f, h.data(), 128);
        check(y1 == 259.0f, "ssm row step 1: y == 128*(dt*B*x) + D*x (fresh state)");
        bool h_all_two = true;
        for (float v : h) h_all_two = h_all_two && v == 2.0f;
        check(h_all_two, "ssm row state after step 1 is all dt*B*x = 2");
        float y2 = c3_ssm_row_step(2.0f, 0.5f, b.data(), c.data(), 1.0f, 3.0f, h.data(), 128);
        check(y2 == 387.0f, "ssm row step 2: y == 128*(0.5*2+2) + 3 (decay applied)");
        bool h_all_three = true;
        for (float v : h) h_all_three = h_all_three && v == 3.0f;
        check(h_all_three, "ssm row state after step 2 is all 3");
    }

    // The same row with distinct factors, so a misplaced dt cannot cancel: B = 2, x = 3,
    // dt = 0.5 -> the injected term is dt * B * x = 3 (not B*x = 6, not dt*x = 1.5).
    {
        std::vector<float> b(128, 2.0f), c(128, 1.0f), h(128, 0.0f);
        float y1 = c3_ssm_row_step(0.5f, 0.5f, b.data(), c.data(), 3.0f, 1.0f, h.data(), 128);
        check(y1 == 384.0f + 3.0f, "ssm row with B=2, x=3, dt=0.5: y == 128*(dt*B*x) + D*x");
        float y2 = c3_ssm_row_step(0.5f, 0.5f, b.data(), c.data(), 3.0f, 1.0f, h.data(), 128);
        check(y2 == 576.0f + 3.0f, "ssm row step 2 with B=2, x=3: y == 128*4.5 + 3");
    }

    // gated RMSNorm: n=4, two groups of 2. With a shared z (so a shared silu factor s), the
    // factor cancels inside a group: out = [3/sqrt(12.5), 4/sqrt(12.5)] for the first group,
    // and the second group (y = 0) normalizes independently.
    {
        const float z[4] = {1.0f, 1.0f, 5.0f, -2.0f};
        const float y[4] = {3.0f, 4.0f, 0.0f, 0.0f};
        const float nw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        c3_gated_rmsnorm(z, y, nw, out, 4, 2, C3Mamba2Dims::kRmsEps);
        const float inv = 1.0f / std::sqrt(12.5f);
        check_near(out[0], 3.0f * inv, 1e-6f, "gated norm group 0 element 0");
        check_near(out[1], 4.0f * inv, 1e-6f, "gated norm group 0 element 1");
        check_near(out[2], 0.0f, 1e-6f, "gated norm group 1 element 0 (its own group)");
        check_near(out[3], 0.0f, 1e-6f, "gated norm group 1 element 1 (its own group)");
    }

    // gated RMSNorm at unit scale: a constant gated value normalizes to ~1 per element
    // (mean over the 512-element group, then the rsqrt), matching RMSNormGated.
    {
        const int n = C3Mamba2Dims::kNormGroup;
        std::vector<float> z(n, 10.0f), y(n, 1.0f), nw(n, 1.0f), out(n, 0.0f);
        c3_gated_rmsnorm(z.data(), y.data(), nw.data(), out.data(), n, C3Mamba2Dims::kNormGroup, C3Mamba2Dims::kRmsEps);
        // g = silu(10) ~ 9.9995 per element; out = g / sqrt(g^2 + eps) ~ 1 - eps-lev
        check_near(out[0], 1.0f, 1e-5f, "gated norm unit scale (constant group)");
        check_near(out[n - 1], 1.0f, 1e-5f, "gated norm unit scale (last element)");
    }
}

// --- 3. slots: isolation, order independence, state feeds the output ---

void run_slots() {
    using D = C3Mamba2Dims;
    const int d_model = D::kDModel;
    const int t_count = 8;
    LayerWeights lw = LayerWeights::make(d_model, 0x51ABull);
    C3Mamba2Weights w = lw.view();
    C3Mamba2Scratch sc;

    SplitMix64 rng_a(0xA0001ull), rng_b(0xB0002ull), rng_c(0xC0003ull);
    std::vector<float> tokens_a(static_cast<size_t>(t_count) * d_model);
    std::vector<float> tokens_b(static_cast<size_t>(t_count) * d_model);
    std::vector<float> token_c(d_model);
    for (float& v : tokens_a) v = rng_a.symmetric();
    for (float& v : tokens_b) v = rng_b.symmetric();
    for (float& v : token_c) v = rng_c.symmetric();

    std::vector<float> out_a(static_cast<size_t>(t_count) * d_model), out_b(static_cast<size_t>(t_count) * d_model);
    std::vector<float> conv_a, ssm_a, conv_b, ssm_b;

    // (a) one states object, slot 0 walks A then slot 1 walks B
    C3Mamba2States st(3);
    for (int t = 0; t < t_count; ++t)
        c3_mamba2_decode_step(w, st, 0, tokens_a.data() + static_cast<size_t>(t) * d_model,
                              out_a.data() + static_cast<size_t>(t) * d_model, sc);
    copy_slot_state(st, 0, conv_a, ssm_a);
    for (int t = 0; t < t_count; ++t)
        c3_mamba2_decode_step(w, st, 1, tokens_b.data() + static_cast<size_t>(t) * d_model,
                              out_b.data() + static_cast<size_t>(t) * d_model, sc);
    copy_slot_state(st, 1, conv_b, ssm_b);

    // (b) the untouched third slot is still all zeros
    {
        std::vector<float> conv2, ssm2;
        copy_slot_state(st, 2, conv2, ssm2);
        check(all_zero(conv2) && all_zero(ssm2), "untouched slot stays zeroed while other slots step");
    }

    // (c) slot 0 was not perturbed by slot 1's walk
    {
        std::vector<float> conv0, ssm0;
        copy_slot_state(st, 0, conv0, ssm0);
        check_bitwise(conv0.data(), conv_a.data(), conv0.size(), "slot 0 conv state untouched by slot 1");
        check_bitwise(ssm0.data(), ssm_a.data(), ssm0.size(), "slot 0 ssm state untouched by slot 1");
    }

    // (d) order independence: a second states object interleaves the same histories on other
    // slot indices; every slot reproduces its sequential run bitwise (outputs and states).
    {
        C3Mamba2States st2(3);
        std::vector<float> out_a2(static_cast<size_t>(t_count) * d_model), out_b2(static_cast<size_t>(t_count) * d_model);
        for (int t = 0; t < t_count; ++t) {
            c3_mamba2_decode_step(w, st2, 1, tokens_a.data() + static_cast<size_t>(t) * d_model,
                                  out_a2.data() + static_cast<size_t>(t) * d_model, sc);
            c3_mamba2_decode_step(w, st2, 2, tokens_b.data() + static_cast<size_t>(t) * d_model,
                                  out_b2.data() + static_cast<size_t>(t) * d_model, sc);
        }
        check_bitwise(out_a2.data(), out_a.data(), out_a.size(), "interleaved slot 1 outputs == sequential slot 0 outputs");
        check_bitwise(out_b2.data(), out_b.data(), out_b.size(), "interleaved slot 2 outputs == sequential slot 1 outputs");
        std::vector<float> conv1, ssm1, conv2, ssm2;
        copy_slot_state(st2, 1, conv1, ssm1);
        copy_slot_state(st2, 2, conv2, ssm2);
        check_bitwise(conv1.data(), conv_a.data(), conv1.size(), "interleaved slot 1 conv state == sequential A state");
        check_bitwise(ssm1.data(), ssm_a.data(), ssm1.size(), "interleaved slot 1 ssm state == sequential A state");
        check_bitwise(conv2.data(), conv_b.data(), conv2.size(), "interleaved slot 2 conv state == sequential B state");
        check_bitwise(ssm2.data(), ssm_b.data(), ssm2.size(), "interleaved slot 2 ssm state == sequential B state");
    }

    // (e) the state feeds the output: the same input token gives different outputs from a
    // warm and a fresh slot (guards against a step that ignores the state).
    {
        std::vector<float> warm_out(d_model), fresh_out(d_model);
        c3_mamba2_decode_step(w, st, 0, token_c.data(), warm_out.data(), sc);    // slot 0: walked A
        c3_mamba2_decode_step(w, st, 2, token_c.data(), fresh_out.data(), sc);   // slot 2: fresh
        bool differs = false;
        for (int i = 0; i < d_model; ++i)
            if (warm_out[static_cast<size_t>(i)] != fresh_out[static_cast<size_t>(i)]) { differs = true; break; }
        check(differs, "same input, warm vs fresh slot: outputs differ");
    }

    // (f) a reset slot returns to zero and reproduces its fresh-slot run
    {
        std::vector<float> out_again(static_cast<size_t>(t_count) * d_model);
        st.reset(0);
        for (int t = 0; t < t_count; ++t)
            c3_mamba2_decode_step(w, st, 0, tokens_a.data() + static_cast<size_t>(t) * d_model,
                                  out_again.data() + static_cast<size_t>(t) * d_model, sc);
        check_bitwise(out_again.data(), out_a.data(), out_a.size(), "reset slot reproduces the fresh-slot run");
        std::vector<float> conv0, ssm0;
        copy_slot_state(st, 0, conv0, ssm0);
        check_bitwise(conv0.data(), conv_a.data(), conv0.size(), "reset slot reproduces the fresh-slot conv state");
        check_bitwise(ssm0.data(), ssm_a.data(), ssm0.size(), "reset slot reproduces the fresh-slot ssm state");
    }
}

}  // namespace

int main() {
    run_piecewise();
    run_parity(C3Mamba2Dims::kDModel, 8, "prefill == decode (d_model=2048, 8 tokens)");
    run_parity(512, 5, "prefill == decode (d_model=512, 5 tokens)");
    run_parity(C3Mamba2Dims::kDModel, 1, "prefill == decode (d_model=2048, 1 token)");
    run_slots();

    if (failures != 0) {
        std::fprintf(stderr, "c3_mamba2_ref_test: %d of %d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("c3_mamba2_ref_test: all stages OK (%d checks)\n", checks);
    return 0;
}
