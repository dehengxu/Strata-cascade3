// engine/src/cascade3/moe/c3_moe_ref_test.cpp - standalone CPU test for the Cascade-3 MoE
// FP32 reference (c3_moe_ref.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_moe_ref_test.cpp -o c3_moe_ref_test && ./c3_moe_ref_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_moe_ref_test).
//
// What it checks:
//   1. biased selection vs unbiased weights: the e_score_correction_bias decides which
//      experts go (it can flip both membership and order) and never touches the weights -
//      the weights are the chosen raw sigmoid scores normalized to sum 1, times 2.5, so
//      their sum is routed_scaling_factor;
//   2. squared-ReLU clamping: negative inputs give 0, positive inputs give exactly x^2
//      (integer and dyadic cases, so FP32 holds them exactly);
//   3. the combination: output = routed weighted sum (selection order) + shared expert,
//      bitwise against hand-derived dyadic cases and against the public helpers combined in
//      the documented order, and within 1e-6 of a double-precision oracle written from the
//      spec text with a different selection algorithm;
//   4. the routing at the real dims (128 experts over a 2688-wide hidden state, top-6),
//      where the oracle keeps the spec's FP32 score arithmetic and differs in the selection
//      algorithm only (see the oracle comment down below);
//   5. the guards: broken inputs zero out instead of NaN, a null bias reads as a zero bias,
//      and the all-scores-underflow case falls back to uniform weights.
//
// The fallback check is hand-derived on purpose: the double oracle normalizes scores the
// FP32 reference has already flushed to exactly 0, so the two disagree there by design.
#include "c3_moe_ref.hpp"

#include "../c3_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

void check_eq(int got, int want, const char* what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %d, want %d)\n", what, got, want);
    }
}

void check_near(double got, double want, double tol, const char* what) {
    ++checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %.9g, want %.9g +- %.1g)\n", what, got, want, tol);
    }
}

// Bit-exact float compare (the reference is deterministic, so exact cases hold bitwise).
void check_bitwise(const float* got, const float* want, size_t n, const char* what) {
    ++checks;
    if (got == nullptr || want == nullptr || std::memcmp(got, want, n * sizeof(float)) != 0) {
        ++failures;
        if (got && want) {
            float max_diff = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                const float d = std::fabs(got[i] - want[i]);
                if (d > max_diff) max_diff = d;
            }
            std::fprintf(stderr, "FAIL: %s (max |diff| = %.9g at/near element 0)\n", what, max_diff);
        } else {
            std::fprintf(stderr, "FAIL: %s (null buffer)\n", what);
        }
    }
}

void check_ids(const std::vector<int>& got, const std::vector<int>& want, const char* what) {
    ++checks;
    if (got.size() != want.size()) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %d ids, want %d)\n", what, (int)got.size(), (int)want.size());
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s (id %d at position %d, want %d)\n", what, got[i], (int)i,
                         want[i]);
            return;
        }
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
};

// Uniform in [-1, 1): 53 random bits over the double range, narrowed to float.
float uniform_pm1(SplitMix64& rng) {
    return (float)((double)(rng.next() >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
}

// The test's own routing oracle, written from the spec text, in double precision, with a
// different selection algorithm than the reference (one stable sort instead of K argmax
// passes; the stable sort keeps ascending ids among exact ties, the reference's tie-break).
struct OracleRoute {
    std::vector<int> ids;       // selection order, best biased score first
    std::vector<double> weights;
};

OracleRoute oracle_route(const float* x, const float* gate, const std::vector<float>& bias,
                         int hidden, int n_experts, int top_k, double routed_scale) {
    std::vector<double> scores((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) {
        double acc = 0.0;
        for (int i = 0; i < hidden; ++i)
            acc += (double)x[(size_t)i] * (double)gate[(size_t)e * (size_t)hidden + (size_t)i];
        scores[(size_t)e] = 1.0 / (1.0 + std::exp(-acc));
    }
    std::vector<int> order((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) order[(size_t)e] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double ba = scores[(size_t)a] + (bias.empty() ? 0.0 : (double)bias[(size_t)a]);
        const double bb = scores[(size_t)b] + (bias.empty() ? 0.0 : (double)bias[(size_t)b]);
        return ba > bb;
    });
    OracleRoute r;
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        r.ids.push_back(order[(size_t)k]);
        sum += scores[(size_t)order[(size_t)k]];
    }
    for (int k = 0; k < top_k; ++k) {
        const double s = sum > 0.0 ? scores[(size_t)order[(size_t)k]] / sum : 1.0 / (double)top_k;
        r.weights.push_back(s * routed_scale);
    }
    return r;
}

// The real-dims routing oracle: the spec's FP32 score arithmetic (float dot, float sigmoid)
// with the selection done differently than the reference - one stable sort instead of K
// argmax passes; the stable sort keeps ascending ids among exact ties, the reference's
// tie-break - and the weights normalized in double. The score arithmetic stays FP32 on
// purpose: two random dots over 2688 can round onto the same float or swap order within
// float rounding, and a double-precision oracle would then disagree with the FP32 spec on
// an order that is a tie at the spec's own precision.
struct OracleRouteF32 {
    std::vector<int> ids;       // selection order, best biased score first
    std::vector<double> weights;
};

OracleRouteF32 oracle_route_f32_scores(const std::vector<float>& x, const std::vector<float>& gate,
                                       const std::vector<float>& bias, int hidden, int n_experts,
                                       int top_k, double routed_scale) {
    std::vector<float> scores((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) {
        float acc = 0.0f;
        for (int i = 0; i < hidden; ++i)
            acc += x[(size_t)i] * gate[(size_t)e * (size_t)hidden + (size_t)i];
        scores[(size_t)e] = 1.0f / (1.0f + std::exp(-acc));
    }
    std::vector<int> order((size_t)n_experts);
    for (int e = 0; e < n_experts; ++e) order[(size_t)e] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float ba = scores[(size_t)a] + (bias.empty() ? 0.0f : bias[(size_t)a]);
        const float bb = scores[(size_t)b] + (bias.empty() ? 0.0f : bias[(size_t)b]);
        return ba > bb;
    });
    OracleRouteF32 r;
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        r.ids.push_back(order[(size_t)k]);
        sum += (double)scores[(size_t)order[(size_t)k]];
    }
    for (int k = 0; k < top_k; ++k) {
        const double s =
            sum > 0.0 ? (double)scores[(size_t)order[(size_t)k]] / sum : 1.0 / (double)top_k;
        r.weights.push_back(s * routed_scale);
    }
    return r;
}

// --- 1. squared-ReLU clamping ---

void test_squ_relu() {
    std::printf("test_squ_relu: negatives clamp to 0, positives square\n");
    check(c3_moe_squ_relu(0.0f) == 0.0f, "squ_relu(0) = 0");
    check(c3_moe_squ_relu(-3.5f) == 0.0f, "squ_relu(-3.5) = 0");
    check(c3_moe_squ_relu(-0.25f) == 0.0f, "squ_relu(-0.25) = 0");
    check(c3_moe_squ_relu(2.0f) == 4.0f, "squ_relu(2) = 4");
    check(c3_moe_squ_relu(0.5f) == 0.25f, "squ_relu(0.5) = 0.25");

    // The same clamping through the MLP, with an up matrix that maps one x to each probe
    // value and a down that picks the probe back out: hidden=3, n_out=4, x = (0.5, -1, 2).
    const float x[] = {0.5f, -1.0f, 2.0f};
    const float up[] = {2.0f, 0.0f, 0.0f,    // dot =  1.0   -> squ_relu 1
                        0.0f, -0.5f, 0.0f,   // dot =  0.5   -> squ_relu 0.25
                        0.0f, 0.0f, 3.0f,    // dot =  6     -> squ_relu 36
                        -0.25f, 0.0f, 0.0f}; // dot = -0.125 -> squ_relu 0 (negative clamps)
    const float down[] = {0.0f, 0.0f, 1.0f, 0.0f,   // out[0] = hidden[2] = 36
                          0.0f, 1.0f, 0.0f, 0.0f,   // out[1] = hidden[1] = 0.25
                          0.0f, 0.0f, 0.0f, 1.0f};  // out[2] = hidden[3] = 0
    float out[3] = {-1.0f, -1.0f, -1.0f};
    float scratch[4];
    c3_moe_squ_relu_mlp(x, up, down, 3, 4, out, scratch);
    const float want[] = {36.0f, 0.25f, 0.0f};
    check_bitwise(out, want, 3, "mlp clamps negatives to 0 and squares positives (dyadic exact)");
}

// --- 2. biased selection, unbiased weights ---

void test_routing_dyadic() {
    std::printf("test_routing_dyadic: scores 0.5 + 0.5 normalize to 1, x 2.5 = 1.25 each\n");
    // hidden=1, x=(1): gate rows 0, 0, -100, -100 give sigmoid scores 0.5, 0.5, 0, 0
    // (exp(100) overflows FP32, so the last two are exactly 0).
    const float x[] = {1.0f};
    const float gate[] = {0.0f, 0.0f, -100.0f, -100.0f};
    C3MoeDims d;
    d.hidden = 1;
    d.n_experts = 4;
    d.top_k = 2;
    C3MoeWeights w;
    w.gate = gate;
    int ids[2];
    float ws[2];
    check_eq(c3_moe_route(x, d, w, ids, ws), 2, "route selects top_k=2 of 4");
    check_ids({ids[0], ids[1]}, {0, 1}, "a 0.5/0.5 tie breaks to the lower expert id");
    const float want[] = {1.25f, 1.25f};
    check_bitwise(ws, want, 2, "weights are the unbiased 0.5 scores, normalized, x 2.5 (exact)");
    check_near((double)ws[0] + (double)ws[1], 2.5, 0.0, "the weights sum to routed_scaling_factor");
}

void test_routing_bias_flip() {
    std::printf("test_routing_bias_flip: the bias flips membership and order, not the weights\n");
    // hidden=2, x=(1, 0): gate rows give dots 1, 2, 3, 4 -> distinct scores, no near-ties.
    const float x[] = {1.0f, 0.0f};
    const float gate[] = {1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f};
    C3MoeDims d;
    d.hidden = 2;
    d.n_experts = 4;
    d.top_k = 2;
    C3MoeWeights w;
    w.gate = gate;

    int ids[2];
    float ws[2];
    check_eq(c3_moe_route(x, d, w, ids, ws), 2, "route runs without a bias");
    check_ids({ids[0], ids[1]}, {3, 2}, "no bias: the top-2 scores win, best first");

    const OracleRoute orc = oracle_route(x, gate, {}, d.hidden, d.n_experts, d.top_k, 2.5);
    check_ids({ids[0], ids[1]}, orc.ids, "no bias: the ids match the double oracle's order");
    for (int k = 0; k < 2; ++k)
        check_near((double)ws[k], orc.weights[(size_t)k], 1e-6, "no bias: weight vs the oracle");

    // Now a bias that lifts expert 2 (third-best score) over both 3 and 1: the selection
    // must follow the biased scores, and the weights must stay the raw scores of {2, 3}.
    const float bias[] = {0.0f, 0.0f, 0.2f, 0.0f};
    C3MoeWeights wb;
    wb.gate = gate;
    wb.e_score_correction_bias = bias;
    int ids_b[2];
    float ws_b[2];
    check_eq(c3_moe_route(x, d, wb, ids_b, ws_b), 2, "route runs with a bias");
    check_ids({ids_b[0], ids_b[1]}, {2, 3},
              "the bias lifts expert 2 into the top-2, ahead of expert 3's raw score order");
    check(ids_b[0] == 2 && ids_b[1] == 3, "selection order follows the biased scores");

    // The oracle sees the same bias: the weights still come out unbiased-normalized x 2.5.
    const OracleRoute orcb =
        oracle_route(x, gate, std::vector<float>(bias, bias + 4), d.hidden, d.n_experts, d.top_k, 2.5);
    for (int k = 0; k < 2; ++k)
        check_near((double)ws_b[k], orcb.weights[(size_t)k], 1e-6, "biased run: weight vs the oracle");

    // And the weights for {2, 3} are what an UNBIASED run on the same pair would give: identical
    // FP32 ops on identical values, so bitwise. Run that unbiased pair directly (no-bias
    // route chose {3, 2}; its weights are per expert, so reorder to compare per id).
    int ids_n[2];
    float ws_n[2];
    check_eq(c3_moe_route(x, d, w, ids_n, ws_n), 2, "the unbiased rerun runs");
    float by_id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 2; ++k) by_id[ids_n[k]] = ws_n[k];
    const float by_id_biased[4] = {0.0f, 0.0f, ws_b[0], ws_b[1]};
    check_bitwise(by_id_biased, by_id, 4,
                  "the bias changed the selection only: the weights of {2, 3} are the unbiased ones");
}

void test_routing_underflow() {
    std::printf("test_routing_underflow: all chosen scores flushed to 0 fall back to uniform\n");
    // Every gate row is -100 over hidden=1, x=(1): every sigmoid underflows to exactly 0 in
    // FP32. A nonzero bias still picks expert 5 first; the ties then break to lower ids.
    const float x[] = {1.0f};
    const float gate[6] = {-100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f};
    const float bias[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f};
    C3MoeDims d;
    d.hidden = 1;
    d.n_experts = 6;
    d.top_k = 4;
    C3MoeWeights w;
    w.gate = gate;
    w.e_score_correction_bias = bias;
    int ids[4];
    float ws[4];
    check_eq(c3_moe_route(x, d, w, ids, ws), 4, "route runs with every score underflowed");
    check_ids({ids[0], ids[1], ids[2], ids[3]}, {5, 0, 1, 2},
              "biased selection still orders: bias-picked 5 first, then ties to lower ids");
    const float want[] = {0.625f, 0.625f, 0.625f, 0.625f};
    check_bitwise(ws, want, 4, "sum-0 scores give uniform 1/4 x 2.5 = 0.625, not NaN");
    check_near((double)ws[0] + (double)ws[1] + (double)ws[2] + (double)ws[3], 2.5, 0.0,
               "the fallback weights still sum to routed_scaling_factor");
}

void test_routing_real_dims() {
    std::printf("test_routing_real_dims: 128 experts over 2688, top-6, vs the double oracle\n");
    std::vector<float> x((size_t)C3MoeDims::kHidden);
    std::vector<float> gate((size_t)C3MoeDims::kNExperts * (size_t)C3MoeDims::kHidden);
    SplitMix64 rng(0x0003045C3F00Dull);  // fixed seed: the run is deterministic
    for (float& v : x) v = uniform_pm1(rng);
    for (float& v : gate) v = uniform_pm1(rng);
    std::vector<float> zero_bias((size_t)C3MoeDims::kNExperts, 0.0f);

    C3MoeDims d;  // the real dims, untouched
    C3MoeWeights w_null, w_zero;
    w_null.gate = gate.data();
    w_zero.gate = gate.data();
    w_zero.e_score_correction_bias = zero_bias.data();

    std::vector<int> ids((size_t)d.top_k);
    std::vector<float> ws((size_t)d.top_k);
    check_eq(c3_moe_route(x.data(), d, w_null, ids.data(), ws.data()), d.top_k,
             "route runs at the real dims with a null bias");
    std::vector<int> ids_z((size_t)d.top_k);
    std::vector<float> ws_z((size_t)d.top_k);
    check_eq(c3_moe_route(x.data(), d, w_zero, ids_z.data(), ws_z.data()), d.top_k,
             "route runs at the real dims with a zero bias");
    check_bitwise(ws.data(), ws_z.data(), (size_t)d.top_k,
                  "a null bias and a zero bias are the same routing, bitwise");
    check(std::memcmp(ids.data(), ids_z.data(), (size_t)d.top_k * sizeof(int)) == 0,
          "a null bias and a zero bias pick the same experts, bitwise");

    const OracleRouteF32 orc =
        oracle_route_f32_scores(x, gate, {}, d.hidden, d.n_experts, d.top_k, 2.5);
    check_ids(ids, orc.ids, "real dims: the chosen experts and their order match the oracle");
    double sum = 0.0;
    for (int k = 0; k < d.top_k; ++k) {
        check_near((double)ws[(size_t)k], orc.weights[(size_t)k], 1e-6,
                   "real dims: weight vs the oracle");
        sum += (double)ws[(size_t)k];
    }
    check_near(sum, 2.5, 1e-5, "real dims: the weights sum to routed_scaling_factor");

    // Bias promotion: lift the 6 lowest-scoring experts into the top-6 with a +10 bias; the
    // chosen set must follow the bias while the weights stay the unbiased scores.
    std::vector<float> scores_d((size_t)C3MoeDims::kNExperts);
    for (int e = 0; e < C3MoeDims::kNExperts; ++e) {
        double acc = 0.0;
        for (int i = 0; i < C3MoeDims::kHidden; ++i)
            acc += (double)x[(size_t)i] * (double)gate[(size_t)e * (size_t)C3MoeDims::kHidden + (size_t)i];
        scores_d[(size_t)e] = 1.0 / (1.0 + std::exp(-acc));
    }
    std::vector<int> order((size_t)C3MoeDims::kNExperts);
    for (int e = 0; e < C3MoeDims::kNExperts; ++e) order[(size_t)e] = e;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return scores_d[(size_t)a] < scores_d[(size_t)b]; });
    std::vector<float> promo_bias((size_t)C3MoeDims::kNExperts, 0.0f);
    for (int k = 0; k < C3MoeDims::kTopK; ++k) promo_bias[(size_t)order[(size_t)k]] = 10.0f;
    C3MoeWeights wp;
    wp.gate = gate.data();
    wp.e_score_correction_bias = promo_bias.data();
    check_eq(c3_moe_route(x.data(), d, wp, ids.data(), ws.data()), d.top_k, "the promoted run runs");
    // Among the promoted the biased scores are 10 + s: best first means the LARGEST of the
    // six smallest scores first, so the expected order is that set sorted by score down.
    const OracleRouteF32 orcp =
        oracle_route_f32_scores(x, gate, promo_bias, d.hidden, d.n_experts, d.top_k, 2.5);
    check_ids(ids, orcp.ids, "the +10 bias puts exactly the 6 lowest-score experts in, oracle order");
    double sum_p = 0.0;
    for (int k = 0; k < d.top_k; ++k) {
        check_near((double)ws[(size_t)k], orcp.weights[(size_t)k], 1e-6,
                   "promoted run: the weights are still the unbiased scores, normalized");
        sum_p += (double)ws[(size_t)k];
    }
    check_near(sum_p, 2.5, 1e-5, "promoted run: the weights still sum to routed_scaling_factor");
}

// --- 3. the combination: routed weighted sum + shared expert ---

void test_block_exact_sum() {
    std::printf("test_block_exact_sum: output = routed weighted sum + shared, bitwise on dyadic dims\n");

    // One chosen expert, top_k=1: the normalization divides the score by itself, so the
    // weight is exactly 1 x 2.5 = 2.5 whatever the score is. Everything downstream is
    // dyadic, so every float below is exact.
    {
        const float x[] = {0.5f, -1.0f, 2.0f};
        const float gate[] = {2.0f, 0.0f, 0.0f,     // expert 0: dot = 1   -> score ~0.73
                              -2.0f, 0.0f, 0.0f};   // expert 1: dot = -1  -> score ~0.27
        const float routed_up[] = {
            1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, -3.0f, 1.0f, 1.0f, 1.0f,  // expert 0
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // expert 1 (idle)
        const float routed_down[] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float shared_up[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const float shared_down[] = {4.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f};

        C3MoeDims d;
        d.hidden = 3;
        d.n_experts = 2;
        d.top_k = 1;
        d.moe_intermediate = 4;
        d.shared_intermediate = 2;
        C3MoeWeights w;
        w.gate = gate;
        w.routed_up = routed_up;
        w.routed_down = routed_down;
        w.shared_up = shared_up;
        w.shared_down = shared_down;

        std::vector<float> scratch(c3_moe_scratch_floats(d));
        std::vector<float> out((size_t)d.hidden, -1.0f);
        check(c3_moe_block(d, w, x, out.data(), scratch.data()), "the K=1 block runs");

        // Hand-derived: expert 0 gives m = (2.5, 0, 0) (hidden (0.25, 0, 0, 2.25) through the
        // down rows), the weight is exactly 2.5, the shared expert gives s = (1.0, 0.25, 0),
        // so out = 2.5 x m + s = (7.25, 0.25, 0).
        const float want[] = {7.25f, 0.25f, 0.0f};
        check_bitwise(out.data(), want, 3, "K=1: out = 2.5 x routed + shared, bitwise");

        // The routing weight itself: the chosen score divided by itself is exactly 1.
        int ids[1];
        float ws[1];
        check_eq(c3_moe_route(x, d, w, ids, ws), 1, "the K=1 route runs");
        check(ids[0] == 0, "K=1: the better score wins");
        check(ws[0] == 2.5f, "K=1: the normalized weight is exactly routed_scaling_factor");
    }

    // Two chosen experts with exact 0.5 scores (gate rows 0 -> sigmoid 0.5): weights exactly
    // 1.25 each; expert MLP outputs integer vectors; shared expert integer vector.
    {
        const float x[] = {1.0f, 2.0f};
        const float gate[] = {0.0f, 0.0f, 0.0f, 0.0f, -100.0f, -100.0f};
        const float routed_up[] = {
            1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,   // expert 0: hidden (1, 4, 9)
            -1.0f, 0.0f, 0.0f, -1.0f, 2.0f, 2.0f  // expert 1: hidden (0, 0, 36)
        };
        const float routed_down[] = {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f,   // expert 0: (5, 9)
                                     0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f};  // expert 1: (36, 0)
        const float shared_up[] = {1.0f, 1.0f, 0.0f, -1.0f};               // hidden (9, 0)
        const float shared_down[] = {1.0f, 0.0f, 0.0f, 0.0f};

        C3MoeDims d;
        d.hidden = 2;
        d.n_experts = 3;
        d.top_k = 2;
        d.moe_intermediate = 3;
        d.shared_intermediate = 2;
        C3MoeWeights w;
        w.gate = gate;
        w.routed_up = routed_up;
        w.routed_down = routed_down;
        w.shared_up = shared_up;
        w.shared_down = shared_down;

        std::vector<float> scratch(c3_moe_scratch_floats(d));
        std::vector<float> out((size_t)d.hidden, -1.0f);
        check(c3_moe_block(d, w, x, out.data(), scratch.data()), "the K=2 block runs");

        // Hand-derived, in the documented accumulation order: acc = ((0 + 1.25 x (5, 9)) +
        // 1.25 x (36, 0)) = (51.25, 11.25); out = acc + shared(9, 0) = (60.25, 11.25).
        const float want[] = {60.25f, 11.25f};
        check_bitwise(out.data(), want, 2, "K=2: out = sum_k 1.25 x m_k + shared, bitwise");

        // The same block through the public helpers, combined in the documented order: the
        // block must match bitwise (it pins the accumulation order the doc states).
        int ids[2];
        float ws[2];
        check_eq(c3_moe_route(x, d, w, ids, ws), 2, "the K=2 route runs");
        check(ids[0] == 0 && ids[1] == 1, "K=2: the 0.5/0.5 tie picks experts 0 and 1, in order");
        const float want_ws[] = {1.25f, 1.25f};
        check_bitwise(ws, want_ws, 2, "K=2: both weights are exactly 1.25");
        std::vector<float> mirror((size_t)d.hidden, 0.0f);
        std::vector<float> obuf((size_t)d.hidden);
        std::vector<float> hbuf((size_t)d.moe_intermediate);
        for (int k = 0; k < d.top_k; ++k) {
            const size_t e = (size_t)ids[(size_t)k];
            c3_moe_squ_relu_mlp(x, routed_up + e * 3 * 2, routed_down + e * 2 * 3, d.hidden,
                                d.moe_intermediate, obuf.data(), hbuf.data());
            for (int h = 0; h < d.hidden; ++h) mirror[(size_t)h] += ws[(size_t)k] * obuf[(size_t)h];
        }
        c3_moe_squ_relu_mlp(x, shared_up, shared_down, d.hidden, d.shared_intermediate, obuf.data(),
                            hbuf.data());
        for (int h = 0; h < d.hidden; ++h) mirror[(size_t)h] += obuf[(size_t)h];
        check_bitwise(out.data(), mirror.data(), (size_t)d.hidden,
                      "the block matches its helpers combined in the documented order, bitwise");

        // And the double-precision oracle over the whole block, written from the spec text.
        double oracle[2] = {0.0, 0.0};
        const OracleRoute orc = oracle_route(x, gate, {}, d.hidden, d.n_experts, d.top_k, 2.5);
        for (size_t k = 0; k < orc.ids.size(); ++k) {
            const size_t e = (size_t)orc.ids[k];
            double h[3];
            for (int i = 0; i < d.moe_intermediate; ++i) {
                double acc = 0.0;
                for (int j = 0; j < d.hidden; ++j)
                    acc += (double)x[(size_t)j] * (double)routed_up[e * 3 * 2 + (size_t)i * 2 + (size_t)j];
                h[i] = acc > 0.0 ? acc * acc : 0.0;
            }
            for (int hh = 0; hh < d.hidden; ++hh) {
                double acc = 0.0;
                for (int i = 0; i < d.moe_intermediate; ++i)
                    acc += h[i] * (double)routed_down[e * 2 * 3 + (size_t)hh * 3 + (size_t)i];
                oracle[hh] += orc.weights[k] * acc;
            }
        }
        {
            double h[2];
            for (int i = 0; i < d.shared_intermediate; ++i) {
                double acc = 0.0;
                for (int j = 0; j < d.hidden; ++j)
                    acc += (double)x[(size_t)j] * (double)shared_up[(size_t)i * 2 + (size_t)j];
                h[i] = acc > 0.0 ? acc * acc : 0.0;
            }
            for (int hh = 0; hh < d.hidden; ++hh) {
                double acc = 0.0;
                for (int i = 0; i < d.shared_intermediate; ++i)
                    acc += h[i] * (double)shared_down[(size_t)hh * 2 + (size_t)i];
                oracle[hh] += acc;
            }
        }
        for (int h = 0; h < d.hidden; ++h)
            check_near((double)out[(size_t)h], oracle[h], 1e-9,
                       "K=2: the block matches the double oracle of the whole MoE");
    }
}

// --- 4. the guards and the config cross-check ---

void test_dims_and_guards() {
    std::printf("test_dims_and_guards: constants, scratch sizing, broken inputs zero out\n");

    // C3MoeDims' constants are c3_config.hpp's numbers (one source of truth per file, two
    // files that must never drift apart).
    C3Config cfg;
    std::string err;
    check(make_default_c3_config(cfg, err), "the Cascade-3 config builds");
    check_eq(cfg.num_moe, 23, "23 MoE blocks in the 52-block pattern");
    check(cfg.hidden_size == C3MoeDims::kHidden, "hidden_size 2688 in both files");
    check(cfg.n_experts == C3MoeDims::kNExperts, "128 routed experts in both files");
    check(cfg.n_expert_used == C3MoeDims::kTopK, "top-6 in both files");
    check(cfg.moe_intermediate == C3MoeDims::kMoeIntermediate, "routed intermediate 1856 in both files");
    check(cfg.shared_expert_intermediate == C3MoeDims::kSharedIntermediate,
          "shared intermediate 3712 in both files");
    check(cfg.routed_scale == C3MoeDims::kRoutedScale, "routed_scaling_factor 2.5 in both files");
    check(cfg.moe_sigmoid_routing, "sigmoid routing is on in the config");

    check_eq((int)c3_moe_scratch_floats(C3MoeDims{}), 2688 + 2 * 3712,
             "scratch at the real dims: hidden + 2 x max(intermediates) = 10112");
    C3MoeDims small;
    small.hidden = 3;
    small.moe_intermediate = 4;
    small.shared_intermediate = 2;
    check_eq((int)c3_moe_scratch_floats(small), 3 + 2 * 4, "scratch at the synthetic dims: 11");

    // Broken inputs: zeroes, not NaNs.
    C3MoeDims d;
    d.hidden = 2;
    d.n_experts = 2;
    d.top_k = 1;
    const float x[] = {1.0f, 1.0f};
    C3MoeWeights w;
    int ids[1];
    float ws[1];
    check_eq(c3_moe_route(x, d, w, ids, ws), 0, "a null gate routes nothing");

    C3MoeWeights partial;
    partial.gate = x;  // any non-null pointer; the shared expert is what is missing
    float out[2] = {-1.0f, -1.0f};
    float scratch[16];
    check(!c3_moe_block(d, partial, x, out, scratch), "a block without the shared expert refuses");
    check(out[0] == 0.0f && out[1] == 0.0f, "the refused block zeroes its output");

    C3MoeDims bad = d;
    bad.top_k = 3;  // > n_experts
    C3MoeWeights wg;
    wg.gate = x;
    check_eq(c3_moe_route(x, bad, wg, ids, ws), 0, "top_k over the expert count routes nothing");
}

}  // namespace

int main() {
    std::printf("c3_moe_ref_test\n");
    test_squ_relu();
    test_routing_dyadic();
    test_routing_bias_flip();
    test_routing_underflow();
    test_routing_real_dims();
    test_block_exact_sum();
    test_dims_and_guards();
    std::printf("c3_moe_ref_test: %d checks, %d failure(s)\n", checks, failures);
    return failures ? 1 : 0;
}
