// engine/src/cascade3/runtime/c3_forward_test.cpp - standalone CPU test for the Cascade-3
// trunk driver (c3_forward.hpp).  Needs no GPU, no model, no downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_forward_test.cpp -o c3_forward_test && ./c3_forward_test
//
// (the CMakeLists.txt beside this file builds and registers the same binary as c3_forward_test).
//
// What it checks:
//   1. dispatch: on the full 52-letter Cascade-3 pattern the driver calls the injected mixers
//      exactly 23 M / 6 * / 23 E times, each kind's slots in 0..N-1 order, and the kind
//      sequence reproduces the pattern letter for letter;
//   2. the math: RMSNorm and the untied lm_head GEMV against hand-computed values, and the
//      pre-norm residual wiring on a 3-block "M*E" chain (scalar stub mixers, every value
//      hand-computed) - the mixer sees the normed vector, the residual adds the mixer's
//      output, the capture sees each post-block hidden, x_in is left untouched;
//   3. the whole 52-block chain against an independent double recompute (all 52 captured
//      hiddens, every mixer input, the logits);
//   4. zero mixers: the stream passes through unchanged and the capture still fires 52 times;
//   5. greedy argmax: first-max-wins ties, and a repeat run is bitwise identical.
#include "c3_forward.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::runtime;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

void check_near(float got, double want, double tol, const std::string& what) {
    if (std::fabs(static_cast<double>(got) - want) <= tol) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL (got %.9g, want %.9g +- %.1g)\n", what.c_str(), static_cast<double>(got), want, tol);
    ++g_failures;
}

void check_vec(const float* got, const std::vector<double>& want, double tol, const std::string& what) {
    bool ok = got != nullptr && !want.empty();
    for (size_t i = 0; ok && i < want.size(); ++i)
        ok = std::fabs(static_cast<double>(got[i]) - want[i]) <= tol;
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL\n", what.c_str());
    ++g_failures;
    if (got == nullptr) return;
    for (size_t i = 0; i < want.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (diff > tol)
            std::printf("      [%zu] got %.9g, want %.9g (|diff| %.3g > %.1g)\n", i, static_cast<double>(got[i]),
                        want[i], diff, tol);
    }
}

// Lists of float vectors against lists of double vectors, elementwise; one check line, the
// worst offenders printed only on failure.
void check_vec_list(const std::vector<std::vector<float>>& got, const std::vector<std::vector<double>>& want,
                    double tol, const std::string& what) {
    bool ok = got.size() == want.size();
    size_t worst_i = 0, worst_d = 0;
    double worst_diff = -1.0;
    if (ok) {
        for (size_t i = 0; i < want.size(); ++i) {
            if (got[i].size() != want[i].size()) {
                ok = false;
                break;
            }
            for (size_t d = 0; d < want[i].size(); ++d) {
                const double diff = std::fabs(static_cast<double>(got[i][d]) - want[i][d]);
                if (diff > worst_diff) {
                    worst_diff = diff;
                    worst_i = i;
                    worst_d = d;
                }
            }
        }
        ok = ok && worst_diff <= tol;
    }
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL (worst |diff| %.3g > %.1g at vector %zu, element %zu)\n", what.c_str(), worst_diff, tol,
                worst_i, worst_d);
    ++g_failures;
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

// ---- the stub mixers ----

// The stub's behavior spec, shared by the stubs and the double recompute: element d of slot
// `slot` of kind `kind` (0 = M, 1 = *, 2 = E) scales its input by this gain.  Distinct seeds
// per (kind, slot, d): 1009 * slot stays below the kind step, 31 * d below the slot step.
float stub_gain(int kind, int slot, int d) {
    SplitMix64 rng(0x5EEDC3ull + 1000003ull * static_cast<uint64_t>(kind) + 1009ull * static_cast<uint64_t>(slot) +
                   31ull * static_cast<uint64_t>(d));
    return rng.symmetric();
}

int kind_code(const BlockSpec& b) {
    return b.kind == BlockKind::MAMBA2 ? 0 : b.kind == BlockKind::ATTENTION ? 1 : 2;
}

// One stub mixer: records every call (the shared log's kind code, its own slot sequence, the
// input it received) and writes out[d] = gain * in[d], with the gain either the fixed scalar
// or the seeded per-element one.  Pure: two calls with the same input give the same output.
template <typename Base>
struct StubMixer : Base {
    int kind = 0;
    int d_model = 0;
    std::vector<int>* call_log = nullptr;  // shared across the three stubs; kind per call
    bool seeded = false;                   // false: out = scalar * in; true: seeded per element
    float scalar = 0.0f;
    std::vector<int> slots;
    std::vector<std::vector<float>> inputs;

    StubMixer(int kind_, int d_model_, std::vector<int>* log, bool seeded_, float scalar_)
        : kind(kind_), d_model(d_model_), call_log(log), seeded(seeded_), scalar(scalar_) {}

    void operator()(int slot, const float* in, float* out) override {
        if (call_log != nullptr) call_log->push_back(kind);
        slots.push_back(slot);
        inputs.emplace_back(in, in + static_cast<size_t>(d_model));
        for (int d = 0; d < d_model; ++d) out[d] = (seeded ? stub_gain(kind, slot, d) : scalar) * in[d];
    }
};

// ---- the independent double recompute ----

// The whole trunk in double precision, written straight from the wiring: for each block in
// order, h[d] += gain(kind, slot, d) * rmsnorm(h)[d]; then the final RMSNorm, then the
// lm_head.  Independent of c3_forward.hpp - the only shared pieces are BlockSpec and
// stub_gain (the stub behavior spec above).
struct TrunkRun {
    std::vector<std::vector<double>> norm_in;  // [block][d]: what each mixer receives
    std::vector<std::vector<double>> hidden;   // [block][d]: the stream after the block
    std::vector<double> logits;                // [vocab]
};

TrunkRun recompute_trunk(const C3ForwardPlan& plan, const std::vector<float>& block_norms,
                         const std::vector<float>& final_norm, const std::vector<float>& lm_head,
                         const float* x0) {
    const int d_model = plan.d_model;
    const double eps = static_cast<double>(plan.norm_eps);
    TrunkRun run;
    std::vector<double> x(x0, x0 + d_model);
    for (const BlockSpec& b : plan.blocks) {
        std::vector<double> nx(static_cast<size_t>(d_model));
        double sum_sq = 0.0;
        for (int d = 0; d < d_model; ++d) sum_sq += x[static_cast<size_t>(d)] * x[static_cast<size_t>(d)];
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_model) + eps);
        const int kind = kind_code(b);
        const int slot = b.kind == BlockKind::MAMBA2 ? b.mamba_idx : b.kind == BlockKind::ATTENTION ? b.attn_idx : b.moe_idx;
        for (int d = 0; d < d_model; ++d) {
            nx[static_cast<size_t>(d)] =
                static_cast<double>(block_norms[static_cast<size_t>(b.block_idx) * static_cast<size_t>(d_model) +
                                                static_cast<size_t>(d)]) * (x[static_cast<size_t>(d)] * inv);
            x[static_cast<size_t>(d)] += stub_gain(kind, slot, d) * nx[static_cast<size_t>(d)];
        }
        run.norm_in.push_back(nx);
        run.hidden.push_back(x);
    }
    double sum_sq = 0.0;
    for (int d = 0; d < d_model; ++d) sum_sq += x[static_cast<size_t>(d)] * x[static_cast<size_t>(d)];
    const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_model) + eps);
    std::vector<double> nf(static_cast<size_t>(d_model));
    for (int d = 0; d < d_model; ++d)
        nf[static_cast<size_t>(d)] = static_cast<double>(final_norm[static_cast<size_t>(d)]) * (x[static_cast<size_t>(d)] * inv);
    run.logits.assign(static_cast<size_t>(plan.vocab_size), 0.0);
    for (int v = 0; v < plan.vocab_size; ++v) {
        double acc = 0.0;
        for (int d = 0; d < d_model; ++d)
            acc += static_cast<double>(lm_head[static_cast<size_t>(v) * static_cast<size_t>(d_model) +
                                               static_cast<size_t>(d)]) * nf[static_cast<size_t>(d)];
        run.logits[static_cast<size_t>(v)] = acc;
    }
    return run;
}

// ---- 1. RMSNorm ----

void test_rmsnorm() {
    std::printf("c3_forward_test: RMSNorm (eps 1e-5)\n");
    // Hand-computed: x = [3, 4], w = [2, 0.5]: mean(x^2) = 12.5, denom = sqrt(12.5 + 1e-5),
    // out = [2*3/denom, 0.5*4/denom] = [1.69705560, 0.56568520].
    {
        const float x[2] = {3.0f, 4.0f}, w[2] = {2.0f, 0.5f};
        float out[2] = {0.0f, 0.0f};
        c3_rmsnorm(x, w, 2, 1e-5f, out);
        check_near(out[0], 1.69705560, 1e-4, "hand RMSNorm [3,4] w [2,0.5]: out[0]");
        check_near(out[1], 0.56568520, 1e-4, "hand RMSNorm [3,4] w [2,0.5]: out[1]");
    }
    // A zero vector norms to zero: the eps keeps the rsqrt finite, no NaN.
    {
        const float x[3] = {0.0f, 0.0f, 0.0f}, w[3] = {1.0f, 2.0f, 3.0f};
        float out[3] = {-1.0f, -1.0f, -1.0f};
        c3_rmsnorm(x, w, 3, 1e-5f, out);
        check(out[0] == 0.0f && out[1] == 0.0f && out[2] == 0.0f, "a zero vector norms to zero, not to NaN");
    }
    // A constant vector: x = [2, 2, 2, 2], w = [3, 5, 7, 9]: mean(x^2) = 4,
    // out = w * 2 / sqrt(4 + 1e-5) = w * 0.499999375.
    {
        const float x[4] = {2.0f, 2.0f, 2.0f, 2.0f}, w[4] = {3.0f, 5.0f, 7.0f, 9.0f};
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        c3_rmsnorm(x, w, 4, 1e-5f, out);
        check_vec(out, {2.99999625, 4.99999375, 6.99999125, 8.99998875}, 1e-5,
                  "hand RMSNorm constant [2,2,2,2] w [3,5,7,9]");
    }
    // The eps is honored, and it sits inside the sqrt: with eps 1.0 the same x gives
    // [3/sqrt(13.5), 4/sqrt(13.5)] = [0.81649658, 1.08866211] - not 3/(1/sqrt(12.5) + 1).
    {
        const float x[2] = {3.0f, 4.0f}, w[2] = {1.0f, 1.0f};
        float out_small[2] = {0.0f, 0.0f}, out_big[2] = {0.0f, 0.0f};
        c3_rmsnorm(x, w, 2, 1e-5f, out_small);
        c3_rmsnorm(x, w, 2, 1.0f, out_big);
        check_near(out_big[0], 0.81649658, 1e-4, "eps 1.0 shrinks the output (eps inside the sqrt): out[0]");
        check_near(out_big[1], 1.08866211, 1e-4, "eps 1.0 shrinks the output (eps inside the sqrt): out[1]");
        check(out_big[0] < out_small[0] && out_big[1] < out_small[1], "a bigger eps gives a smaller output");
    }
    // A seeded n=16 case against the double recompute.
    {
        SplitMix64 rng(0xC31A5EEDull);
        std::vector<float> x(16), w(16), out(16, 0.0f);
        for (float& v : x) v = rng.symmetric();
        for (float& v : w) v = 1.0f + 0.2f * rng.symmetric();
        c3_rmsnorm(x.data(), w.data(), 16, 1e-5f, out.data());
        double sum_sq = 0.0;
        for (float v : x) sum_sq += static_cast<double>(v) * v;
        const double inv = 1.0 / std::sqrt(sum_sq / 16.0 + static_cast<double>(1e-5f));
        std::vector<double> want(16);
        for (int i = 0; i < 16; ++i) want[static_cast<size_t>(i)] = static_cast<double>(w[static_cast<size_t>(i)]) * (static_cast<double>(x[static_cast<size_t>(i)]) * inv);
        check_vec(out.data(), want, 1e-5, "a seeded n=16 RMSNorm matches the double recompute");
    }
    check(C3ForwardPlan{}.norm_eps == 1e-5f, "the plan's default eps is 1e-5");
}

// ---- 2. the untied lm_head and the greedy argmax ----

void test_lm_head_and_argmax() {
    std::printf("c3_forward_test: the untied lm_head GEMV and the greedy argmax\n");
    // Hand-computed: rows [[3,4],[0.5,-1],[2,2]], x = [1,2] -> [11, -1.5, 6]; argmax 0.
    {
        const float lm[6] = {3.0f, 4.0f, 0.5f, -1.0f, 2.0f, 2.0f};
        const float x[2] = {1.0f, 2.0f};
        float logits[3] = {0.0f, 0.0f, 0.0f};
        c3_lm_head(lm, x, 3, 2, logits);
        check_vec(logits, {11.0, -1.5, 6.0}, 1e-5, "hand lm_head rows [[3,4],[0.5,-1],[2,2]] x [1,2]");
        check(c3_argmax(logits, 3) == 0, "the greedy argmax of [11, -1.5, 6] is 0");
    }
    // The tie rule: the first of two equal logits wins.
    {
        const float t[3] = {5.0f, 5.0f, 2.0f};
        check(c3_argmax(t, 3) == 0, "a tie goes to the first (lowest index)");
        const float t2[4] = {0.0f, -1.0f, 0.0f, 1.0f};
        check(c3_argmax(t2, 4) == 3, "a later larger logit beats an earlier equal one");
    }
    {
        const float n[2] = {-1.0f, -2.0f};
        check(c3_argmax(n, 2) == 0, "negative logits: the largest wins");
        const float n2[3] = {-3.0f, -1.0f, -2.0f};
        check(c3_argmax(n2, 3) == 1, "negative logits: the largest wins (middle)");
        const float one[1] = {7.0f};
        check(c3_argmax(one, 1) == 0, "one logit, argmax 0");
    }
    // A seeded 16x8 case against the double recompute.
    {
        SplitMix64 rng(0xC3C0FFEEull);
        std::vector<float> lm(16 * 8), x(8), logits(16, 0.0f);
        for (float& v : lm) v = 0.5f * rng.symmetric();
        for (float& v : x) v = rng.symmetric();
        c3_lm_head(lm.data(), x.data(), 16, 8, logits.data());
        std::vector<double> want(16);
        for (int v = 0; v < 16; ++v) {
            double acc = 0.0;
            for (int d = 0; d < 8; ++d)
                acc += static_cast<double>(lm[static_cast<size_t>(v) * 8 + static_cast<size_t>(d)]) * static_cast<double>(x[static_cast<size_t>(d)]);
            want[static_cast<size_t>(v)] = acc;
        }
        check_vec(logits.data(), want, 1e-5, "a seeded 16x8 lm_head matches the double recompute");
    }
}

// ---- 3. the pre-norm residual wiring, hand-computed on a 3-block "M*E" chain ----

void test_small_chain() {
    std::printf("c3_forward_test: the pre-norm residual wiring on a hand-computed M*E chain\n");
    // Pattern "M*E", d_model 2, vocab 3, unit norm weights, scalar stubs 0.5 / 2.0 / -1.0,
    // x0 = [3, 4].  The stream stays parallel to x0, so every pre-norm output is the same
    // vector u = [3, 4] / sqrt(12.5 + 1e-5):
    //   u   = [0.84852780, 1.13137040]
    //   h1  = x0 + 0.5 u  = [3.42426390, 4.56568520]
    //   h2  = h1 + 2.0 u  = [5.12131950, 6.82842600]
    //   h3  = h2 - 1.0 u  = [4.27279170, 5.69705560]
    //   norm_f(h3) = u again; logits = [u0, u1, u0 + u1]; the greedy argmax is 2.
    C3Config cfg;
    std::string err;
    if (!parse_c3_pattern("M*E", cfg.blocks, cfg.num_mamba, cfg.num_attention, cfg.num_moe, err)) {
        check(false, "\"M*E\" parses: " + err);
        return;
    }
    cfg.hidden_size = 2;  // tiny synthetic dimensions through the plan helper
    cfg.vocab_size = 3;
    cfg.norm_eps = 1e-5f;
    const C3ForwardPlan plan = c3_forward_plan_from_config(cfg);
    check(plan.blocks.size() == 3 && plan.d_model == 2 && plan.vocab_size == 3, "the plan is \"M*E\" at 2-wide, vocab 3");

    std::vector<float> block_norms(6, 1.0f);  // three blocks x 2, all ones
    std::vector<float> final_norm(2, 1.0f);
    std::vector<float> lm_head{1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};  // rows [1,0], [0,1], [1,1]
    const float x0[2] = {3.0f, 4.0f};

    StubMixer<MambaFn> mamba(0, 2, nullptr, false, 0.5f);
    StubMixer<AttnFn> attn(1, 2, nullptr, false, 2.0f);
    StubMixer<MoeFn> moe(2, 2, nullptr, false, -1.0f);
    const C3ForwardWeights w{block_norms.data(), final_norm.data(), lm_head.data()};

    std::vector<int> cap_idx;
    std::vector<std::vector<float>> captured;
    std::vector<float> logits(3, 0.0f);
    c3_forward_step(plan, w, C3Mixers{&mamba, &attn, &moe}, x0, logits.data(),
                    [&](int bi, const float* h) {
                        cap_idx.push_back(bi);
                        captured.emplace_back(h, h + 2);
                    });

    check(cap_idx.size() == 3 && cap_idx[0] == 0 && cap_idx[1] == 1 && cap_idx[2] == 2,
          "the capture fired once per block, in block order");
    check(mamba.slots.size() == 1 && mamba.slots[0] == 0 && attn.slots.size() == 1 && attn.slots[0] == 0 &&
              moe.slots.size() == 1 && moe.slots[0] == 0,
          "each mixer ran once, with its slot 0");
    const std::vector<double> u{0.84852780, 1.13137040};
    check_vec(mamba.inputs[0].data(), u, 1e-4, "the M mixer's input is norm(x0), not x0");
    check_vec(attn.inputs[0].data(), u, 1e-4, "the * mixer's input is norm(h1)");
    check_vec(moe.inputs[0].data(), u, 1e-4, "the E mixer's input is norm(h2)");
    check_vec(captured[0].data(), {3.42426390, 4.56568520}, 1e-4, "after M: x0 + 0.5 * norm(x0)");
    check_vec(captured[1].data(), {5.12131950, 6.82842600}, 1e-4, "after *: h1 + 2.0 * norm(h1)");
    check_vec(captured[2].data(), {4.27279170, 5.69705560}, 1e-4, "after E: h2 - 1.0 * norm(h2)");
    check_vec(logits.data(), {0.84852780, 1.13137040, 1.97989820}, 1e-4, "logits = lm_head . norm_f(h3)");
    check(c3_argmax(logits.data(), 3) == 2, "the greedy argmax of the chain is token 2");
    check(x0[0] == 3.0f && x0[1] == 4.0f, "x_in is left untouched");
}

// ---- 4. the full 52-block pattern: counts, order, capture, the double recompute ----

void test_full_pattern() {
    std::printf("c3_forward_test: the full 52-block pattern, driven end to end\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return;
    }
    C3ForwardPlan plan = c3_forward_plan_from_config(cfg);
    check(plan.blocks.size() == 52 && plan.norm_eps == 1e-5f, "the plan takes the config's 52 blocks and eps");
    check(plan.d_model == 2688 && plan.vocab_size == 131072, "the plan takes the config's widths");
    plan.d_model = 8;     // tiny synthetic dims for the stubs: the mixers are opaque, so the
    plan.vocab_size = 16; // 52-letter trunk runs at test size with no mixer dimension in sight

    // Weights: one seeded near-1 pre-norm per block, a seeded final norm, a seeded lm_head,
    // a seeded x0.
    SplitMix64 rng(0xC3F02Dull);
    std::vector<float> block_norms(52 * 8), final_norm(8), lm_head(16 * 8), x0(8), x0_copy(8);
    for (float& v : block_norms) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : final_norm) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : lm_head) v = 0.5f * rng.symmetric();
    for (float& v : x0) v = rng.symmetric();
    x0_copy = x0;

    std::vector<int> call_log;
    StubMixer<MambaFn> mamba(0, 8, &call_log, true, 0.0f);
    StubMixer<AttnFn> attn(1, 8, &call_log, true, 0.0f);
    StubMixer<MoeFn> moe(2, 8, &call_log, true, 0.0f);
    const C3ForwardWeights w{block_norms.data(), final_norm.data(), lm_head.data()};

    std::vector<int> cap_idx;
    std::vector<std::vector<float>> captured;
    std::vector<float> logits(16, 0.0f);
    const C3CaptureFn capture = [&](int bi, const float* h) {
        cap_idx.push_back(bi);
        captured.emplace_back(h, h + 8);
    };
    c3_forward_step(plan, w, C3Mixers{&mamba, &attn, &moe}, x0.data(), logits.data(), capture);

    // (a) the exact dispatch counts and the layer order
    check(call_log.size() == 52, "52 mixer calls, one per letter");
    check(mamba.slots.size() == 23 && attn.slots.size() == 6 && moe.slots.size() == 23,
          "exactly 23 M calls, 6 * calls, 23 E calls");
    std::string got;
    for (int k : call_log) got += k == 0 ? 'M' : k == 1 ? '*' : 'E';
    check(got == DEFAULT_PATTERN, "the dispatch sequence is the 52-letter pattern, letter for letter");
    bool slots_ok = true;
    for (int i = 0; i < 23; ++i) slots_ok = slots_ok && mamba.slots[static_cast<size_t>(i)] == i;
    for (int i = 0; i < 6; ++i) slots_ok = slots_ok && attn.slots[static_cast<size_t>(i)] == i;
    for (int i = 0; i < 23; ++i) slots_ok = slots_ok && moe.slots[static_cast<size_t>(i)] == i;
    check(slots_ok, "each kind's slots run 0..N-1 in order (pool indices, not block indices)");

    // (c) the capture: one call per block, in block order
    check(cap_idx.size() == 52, "the capture fired for all 52 blocks");
    bool cap_ok = true;
    for (int i = 0; i < 52; ++i) cap_ok = cap_ok && cap_idx[static_cast<size_t>(i)] == i;
    check(cap_ok, "the capture's block indices run 0..51 in dispatch order");

    // (b) the whole chain against the independent double recompute
    const TrunkRun run = recompute_trunk(plan, block_norms, final_norm, lm_head, x0.data());
    check_vec_list(captured, run.hidden, 1e-3, "all 52 captured hiddens match the double recompute");
    check_vec(logits.data(), run.logits, 1e-3, "the logits match the double recompute");
    // each kind's i-th call happens at the pattern's i-th letter of that kind
    std::vector<int> m_block, a_block, e_block;
    for (const BlockSpec& b : plan.blocks) {
        if (b.kind == BlockKind::MAMBA2) m_block.push_back(b.block_idx);
        else if (b.kind == BlockKind::ATTENTION) a_block.push_back(b.block_idx);
        else e_block.push_back(b.block_idx);
    }
    std::vector<std::vector<float>> mamba_in, attn_in, moe_in;
    for (int i = 0; i < 23; ++i) mamba_in.push_back(mamba.inputs[static_cast<size_t>(i)]);
    for (int i = 0; i < 6; ++i) attn_in.push_back(attn.inputs[static_cast<size_t>(i)]);
    for (int i = 0; i < 23; ++i) moe_in.push_back(moe.inputs[static_cast<size_t>(i)]);
    std::vector<std::vector<double>> mamba_want, attn_want, moe_want;
    for (int i = 0; i < 23; ++i) mamba_want.push_back(run.norm_in[static_cast<size_t>(m_block[static_cast<size_t>(i)])]);
    for (int i = 0; i < 6; ++i) attn_want.push_back(run.norm_in[static_cast<size_t>(a_block[static_cast<size_t>(i)])]);
    for (int i = 0; i < 23; ++i) moe_want.push_back(run.norm_in[static_cast<size_t>(e_block[static_cast<size_t>(i)])]);
    check_vec_list(mamba_in, mamba_want, 1e-3, "all 23 M mixers received their recompute'd pre-norm vector");
    check_vec_list(attn_in, attn_want, 1e-3, "all 6 * mixers received their recompute'd pre-norm vector");
    check_vec_list(moe_in, moe_want, 1e-3, "all 23 E mixers received their recompute'd pre-norm vector");

    // (d) determinism: a second, identically wired run (fresh stubs, same weights and input)
    // gives bitwise-identical logits and the same argmax
    StubMixer<MambaFn> mamba_b(0, 8, nullptr, true, 0.0f);
    StubMixer<AttnFn> attn_b(1, 8, nullptr, true, 0.0f);
    StubMixer<MoeFn> moe_b(2, 8, nullptr, true, 0.0f);
    std::vector<float> logits_again(16, 0.0f);
    c3_forward_step(plan, w, C3Mixers{&mamba_b, &attn_b, &moe_b}, x0.data(), logits_again.data());
    check(std::memcmp(logits.data(), logits_again.data(), 16 * sizeof(float)) == 0,
          "a second identical run is bitwise identical");
    int want_best = 0;
    for (int v = 1; v < 16; ++v)
        if (run.logits[static_cast<size_t>(v)] > run.logits[static_cast<size_t>(want_best)]) want_best = v;
    check(c3_argmax(logits.data(), 16) == want_best, "the greedy pick matches the recompute's argmax");
    check(std::memcmp(x0.data(), x0_copy.data(), 8 * sizeof(float)) == 0, "x_in is left untouched");
}

// ---- 5. zero mixers: the stream passes through ----

void test_zero_mixers() {
    std::printf("c3_forward_test: zero mixers, the stream passes through unchanged\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return;
    }
    C3ForwardPlan plan = c3_forward_plan_from_config(cfg);
    plan.d_model = 8;
    plan.vocab_size = 16;

    SplitMix64 rng(0xC300Dull);
    std::vector<float> block_norms(52 * 8), final_norm(8), lm_head(16 * 8), x0(8), x0_copy(8);
    for (float& v : block_norms) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : final_norm) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : lm_head) v = 0.5f * rng.symmetric();
    for (float& v : x0) v = rng.symmetric();
    x0_copy = x0;

    StubMixer<MambaFn> mamba(0, 8, nullptr, false, 0.0f);
    StubMixer<AttnFn> attn(1, 8, nullptr, false, 0.0f);
    StubMixer<MoeFn> moe(2, 8, nullptr, false, 0.0f);
    const C3ForwardWeights w{block_norms.data(), final_norm.data(), lm_head.data()};

    std::vector<std::vector<float>> captured;
    std::vector<float> logits(16, 0.0f);
    c3_forward_step(plan, w, C3Mixers{&mamba, &attn, &moe}, x0.data(), logits.data(),
                    [&](int, const float* h) { captured.emplace_back(h, h + 8); });

    check(mamba.slots.size() == 23 && attn.slots.size() == 6 && moe.slots.size() == 23,
          "the dispatch still runs all 52 blocks");
    bool pass_ok = captured.size() == 52;
    for (size_t i = 0; pass_ok && i < captured.size(); ++i)
        pass_ok = std::memcmp(captured[i].data(), x0_copy.data(), 8 * sizeof(float)) == 0;
    check(pass_ok, "all 52 captured hiddens are bitwise x0 (a zero mixer adds nothing)");
    // the logits are lm_head . norm_f(x0), hand-recomputed in double
    double sum_sq = 0.0;
    for (float v : x0_copy) sum_sq += static_cast<double>(v) * v;
    const double inv = 1.0 / std::sqrt(sum_sq / 8.0 + static_cast<double>(1e-5f));
    std::vector<double> want(16, 0.0);
    for (int v = 0; v < 16; ++v) {
        double acc = 0.0;
        for (int d = 0; d < 8; ++d) {
            const double nf = static_cast<double>(final_norm[static_cast<size_t>(d)]) * (static_cast<double>(x0_copy[static_cast<size_t>(d)]) * inv);
            acc += static_cast<double>(lm_head[static_cast<size_t>(v) * 8 + static_cast<size_t>(d)]) * nf;
        }
        want[static_cast<size_t>(v)] = acc;
    }
    check_vec(logits.data(), want, 1e-3, "the logits are lm_head . norm_f(x0), recomputed");
    check(std::memcmp(x0.data(), x0_copy.data(), 8 * sizeof(float)) == 0, "x_in is left untouched");
}

}  // namespace

int main() {
    std::printf("c3_forward_test\n");
    test_rmsnorm();
    test_lm_head_and_argmax();
    test_small_chain();
    test_full_pattern();
    test_zero_mixers();
    std::printf("c3_forward_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
