// engine/src/cascade3/gpu/c3_gpu_sampling.hpp - one sample from a full logits row, host
// side, plain FP32.  Header-only, standard library only, no CUDA types: the CPU engine's
// sampler and the GPU engine's sampled path are the same function, so a request's
// temperature / top_k / top_p / seed mean the same thing on both backends and the draw
// sequence is identical given the same logits.
//
// The GPU path calls this on the lm_head row copied once per generated token from the
// card (gpu/c3_gpu_engine.cu stages it into a pinned buffer); the CPU path calls it on
// its own logits_ vector.  Greedy (temperature <= 0) is the plain argmax here - but the
// GPU engine never routes greedy through it: that stays the on-card argmax kernels,
// byte-identical to what they were before sampling existed.
//
// The RNG is splitmix64, seeded per request from the GEN line's seed (c3_parse_gen);
// the same seed replays the same draw sequence, which is what makes a sampled request
// reproducible.  Everything is deterministic: same (logits, seed, temperature, top_k,
// top_p) -> the same token.
//
// Includes ../runtime/c3_forward.hpp for c3_argmax (greedy pick and the CDF-tail
// fallback; ties go to the lower index).  Takes plain parameters, not C3GenRequest, so
// gpu/ keeps no dependency on serve/.
#pragma once

#include "../runtime/c3_forward.hpp"  // strata::cascade3::runtime::c3_argmax

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace strata::cascade3::gpu {

// The request's sampling knobs, read off the C3GenRequest by whichever engine samples.
struct C3SampleParams {
    float temperature;  // <= 0 is greedy
    float top_p;        // 1.0 = off
    int top_k;          // <= 0 = off
};

inline uint64_t c3_gpu_splitmix_seed(uint64_t seed) { return seed + 0x9E3779B97F4A7C15ull; }

inline uint64_t c3_gpu_splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// One uniform double in [0, 1) off the splitmix64 stream: the top 53 bits over 2^53.
inline double c3_gpu_draw01(uint64_t& rng) {
    return static_cast<double>(c3_gpu_splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

// One sample from *logits (n floats).  `prob` and `order` are the caller's scratch
// (sized >= n when needed, reused across steps so nothing allocates per token); `rng`
// is the request's splitmix64 state, advanced only on the non-greedy paths.  Returns
// the token id in [0, n).
inline int c3_gpu_sample_token(const float* logits, int n, const C3SampleParams& p,
                               uint64_t& rng, std::vector<float>& prob,
                               std::vector<int>& order) {
    assert(n > 0 && logits != nullptr);
    assert(prob.size() >= static_cast<size_t>(n));  // the caller's scratch, reused across steps
    if (p.temperature <= 0.0f) return runtime::c3_argmax(logits, n);
    // Temperature sampling, then the top-k / top-p cutoffs on the sorted list, then one
    // draw off the request's seed.  Everything FP32; the seed makes a request replay.
    const float inv_t = 1.0f / p.temperature;
    float zmax = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        prob[static_cast<size_t>(i)] = logits[static_cast<size_t>(i)] * inv_t;
        if (prob[static_cast<size_t>(i)] > zmax) zmax = prob[static_cast<size_t>(i)];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double e = std::exp(static_cast<double>(prob[static_cast<size_t>(i)] - zmax));
        prob[static_cast<size_t>(i)] = static_cast<float>(e);
        sum += e;
    }
    for (int i = 0; i < n; ++i) prob[static_cast<size_t>(i)] /= static_cast<float>(sum);
    if (p.top_k > 0 || p.top_p < 1.0f) {
        if (order.size() != static_cast<size_t>(n)) {
            order.resize(static_cast<size_t>(n));
            std::iota(order.begin(), order.end(), 0);
        }
        std::sort(order.begin(), order.end(), [&prob](int a, int b) {
            return prob[static_cast<size_t>(a)] > prob[static_cast<size_t>(b)];
        });
        size_t kept_n = static_cast<size_t>(n);
        if (p.top_k > 0) kept_n = std::min(kept_n, static_cast<size_t>(std::max(p.top_k, 0)));
        if (p.top_p < 1.0f) {
            double cum = 0.0;
            size_t i = 0;
            for (; i < kept_n; ++i) {
                cum += prob[static_cast<size_t>(order[i])];
                if (cum >= static_cast<double>(p.top_p)) {
                    ++i;
                    break;
                }
            }
            kept_n = std::min(kept_n, std::max(i, static_cast<size_t>(1)));
        }
        double kept = 0.0;
        for (size_t i = 0; i < kept_n; ++i) kept += prob[static_cast<size_t>(order[i])];
        const double u = c3_gpu_draw01(rng) * kept;
        double acc2 = 0.0;
        for (size_t i = 0; i < kept_n; ++i) {
            acc2 += prob[static_cast<size_t>(order[i])];
            if (u < acc2) return order[i];
        }
        return order[kept_n - 1];
    }
    const double u = c3_gpu_draw01(rng);
    double acc2 = 0.0;
    for (int i = 0; i < n; ++i) {
        acc2 += prob[static_cast<size_t>(i)];
        if (u < acc2) return i;
    }
    return runtime::c3_argmax(logits, n);  // float dust at the CDF's tail
}

}  // namespace strata::cascade3::gpu
