// engine/src/cascade3/gpu/c3_gpu_sampling_test.cpp - standalone CPU test for the shared
// host sampler (c3_gpu_sampling.hpp), the one function the CPU engine and the GPU
// engine's sampled decode path both call.  Needs no GPU, no toolkit, no downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_gpu_sampling_test.cpp -o c3_gpu_sampling_test
//   && ./c3_gpu_sampling_test
// (the cascade3 CMakeLists.txt builds and registers the same binary as
// c3_gpu_sampling_test, so the CPU-only and the CUDA builds both run it).
//
// What it checks:
//   1. greedy is the argmax: temperature <= 0 returns c3_argmax whatever top_k / top_p
//      ask, ties to the lower index, and the greedy pick never touches the RNG;
//   2. seeded determinism: the same seed replays the same token sequence over a fixed
//      synthetic logits stream, a different seed moves it, and a re-seeded run replays
//      again (the request-replay property, across steps);
//   3. top_k=1 is greedy: temperature > 0 with top_k=1 returns the argmax at every step;
//   4. the top_p nucleus: a dominant peak keeps only itself at a small top_p, and a
//      second token joins the kept set when top_p grows past its cumulative share;
//   5. the full-vocab CDF path (top_k off, top_p 1.0) draws in range and deterministically.
#include "c3_gpu_sampling.hpp"

#include <cstdio>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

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

void check_eq(long long got, long long want, const char* what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", what, got, want);
    }
}

// A fixed synthetic logits stream (64-wide vocab, 32 steps) from a plain LCG, so every
// check below sees the same rows on every run.
constexpr int kVocab = 64;
constexpr int kSteps = 32;

void lcg_row(uint32_t& st, float* row) {
    for (int i = 0; i < kVocab; ++i) {
        st = st * 1664525u + 1013904223u;
        row[i] = static_cast<float>(static_cast<double>(st >> 8) / 16777216.0) * 4.0f - 2.0f;
    }
}

std::vector<int> sample_stream(uint64_t seed, float temperature, float top_p, int top_k) {
    uint32_t st = 20261221u;
    std::vector<float> row(static_cast<size_t>(kVocab));
    std::vector<float> prob(static_cast<size_t>(kVocab));
    std::vector<int> order;
    const C3SampleParams p{temperature, top_p, top_k};
    std::vector<int> tokens;
    for (int s = 0; s < kSteps; ++s) {
        lcg_row(st, row.data());
        tokens.push_back(c3_gpu_sample_token(row.data(), kVocab, p, seed, prob, order));
    }
    return tokens;
}

void test_greedy_is_argmax() {
    std::vector<float> r(static_cast<size_t>(kVocab), 0.0f);
    r[5] = 1.0f;
    r[41] = 3.0f;
    r[40] = 3.0f;  // a tie at the top: the lower index wins
    uint64_t rng = c3_gpu_splitmix_seed(7);
    std::vector<float> prob(static_cast<size_t>(kVocab));
    std::vector<int> order;
    const C3SampleParams greedy{0.0f, 1.0f, 0};
    check_eq(c3_gpu_sample_token(r.data(), kVocab, greedy, rng, prob, order), 40,
             "temperature 0: the argmax wins, a tie to the lower index");
    const C3SampleParams greedy_negative{-0.5f, 0.5f, 8};
    check_eq(c3_gpu_sample_token(r.data(), kVocab, greedy_negative, rng, prob, order), 40,
             "temperature <= 0 with top_k / top_p set: still the argmax");
    const uint64_t after = rng;
    (void)c3_gpu_sample_token(r.data(), kVocab, greedy, rng, prob, order);
    check_eq(static_cast<long long>(rng), static_cast<long long>(after),
             "a greedy pick leaves the RNG stream untouched");
}

void test_seeded_determinism() {
    const std::vector<int> a = sample_stream(42, 0.7f, 1.0f, 0);
    const std::vector<int> b = sample_stream(42, 0.7f, 1.0f, 0);
    check(a == b, "the same seed replays the same 32-step sampled sequence");
    const std::vector<int> c = sample_stream(43, 0.7f, 1.0f, 0);
    check(c != a, "a different seed moves the sampled sequence");
    const std::vector<int> d = sample_stream(42, 0.7f, 1.0f, 0);
    check(d == a, "re-seeding after another seed replays the first sequence again");
    int in_range = 1;
    for (const int t : a)
        if (t < 0 || t >= kVocab) in_range = 0;
    check(in_range, "every sampled token is a valid id");
}

void test_top_k_one_is_greedy() {
    uint32_t st = 777u;
    std::vector<float> row(static_cast<size_t>(kVocab));
    std::vector<float> prob(static_cast<size_t>(kVocab));
    std::vector<int> order;
    uint64_t rng = c3_gpu_splitmix_seed(424242);
    for (int s = 0; s < kSteps; ++s) {
        lcg_row(st, row.data());
        const C3SampleParams p{0.7f, 1.0f, 1};
        const int got = c3_gpu_sample_token(row.data(), kVocab, p, rng, prob, order);
        ++checks;
        if (got != runtime::c3_argmax(row.data(), kVocab)) {
            ++failures;
            std::fprintf(stderr, "FAIL: top_k=1 step %d returned %d, the argmax is %d\n", s, got,
                         runtime::c3_argmax(row.data(), kVocab));
        }
    }
}

void test_top_p_cutoff() {
    std::vector<float> r(static_cast<size_t>(kVocab), 0.0f);
    r[0] = 10.0f;  // ~72.8% of the mass; token 1 ~26.8%; the 62 zeros share the rest
    r[1] = 9.0f;
    std::vector<float> prob(static_cast<size_t>(kVocab));
    std::vector<int> order;
    // top_p 0.5: the nucleus is token 0 alone, whatever the seed draws.
    for (const uint64_t seed : {1ull, 42ull, 999999ull}) {
        uint64_t rng = c3_gpu_splitmix_seed(seed);
        const C3SampleParams p{1.0f, 0.5f, 0};
        for (int s = 0; s < 16; ++s)
            check_eq(c3_gpu_sample_token(r.data(), kVocab, p, rng, prob, order), 0,
                     "top_p 0.5 keeps only the dominant peak's token");
    }
    // top_p 0.9: token 1's cumulative share crosses the cut, so the nucleus is {0, 1}.
    for (const uint64_t seed : {1ull, 42ull, 999999ull}) {
        uint64_t rng = c3_gpu_splitmix_seed(seed);
        const C3SampleParams p{1.0f, 0.9f, 0};
        for (int s = 0; s < 16; ++s) {
            const int got = c3_gpu_sample_token(r.data(), kVocab, p, rng, prob, order);
            ++checks;
            if (got != 0 && got != 1) {
                ++failures;
                std::fprintf(stderr, "FAIL: top_p 0.9 sampled %d, outside the nucleus {0, 1}\n",
                             got);
            }
        }
    }
}

void test_full_vocab_cdf() {
    const std::vector<int> a = sample_stream(1234, 0.5f, 1.0f, 0);
    const std::vector<int> b = sample_stream(1234, 0.5f, 1.0f, 0);
    check(a == b, "the full-vocab CDF path is deterministic");
    int in_range = 1, distinct = 0;
    for (const int t : a)
        if (t < 0 || t >= kVocab) in_range = 0;
    for (int i = 1; i < kSteps; ++i)
        if (a[static_cast<size_t>(i)] != a[static_cast<size_t>(i - 1)]) ++distinct;
    check(in_range, "every full-vocab draw is a valid id");
    check(distinct > 0, "the full-vocab path really samples (not one token repeated)");
}

}  // namespace

int main() {
    std::printf("c3_gpu_sampling_test\n");
    test_greedy_is_argmax();
    test_seeded_determinism();
    test_top_k_one_is_greedy();
    test_top_p_cutoff();
    test_full_vocab_cdf();
    std::printf("c3_gpu_sampling_test: %d checks, %d failure(s) - %s\n", checks, failures,
                failures ? "FAIL" : "all checks passed");
    return failures ? 1 : 0;
}
