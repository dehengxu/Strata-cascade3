// engine/src/cascade3/attn/c3_attn_ref_test.cpp - standalone CPU test for the Cascade-3 NoPE
// GQA attention FP32 reference (c3_attn_ref.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_attn_ref_test.cpp -o c3_attn_ref_test && ./c3_attn_ref_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_attn_ref_test).
//
// What it checks:
//   1. the cache facts the tickets build on: 512 elems/token/layer, 1024 B/token/layer in BF16
//      (2048 in FP32), 6144 B/token across the 6 layers; the plane layout (tokens contiguous,
//      heads, layers, then whole slots contiguous); the BF16 round-to-nearest-even conversion;
//   2. GQA 16:1 head broadcast: heads 0..15 share KV head 0 and 16..31 share KV head 1, checked
//      through the outputs (a one-token decode makes the broadcast exact: the softmax over a
//      single key is 1, so every Q head's output is its KV head's V);
//   3. slot isolation: two slots x two layers written interleaved come out byte-identical to
//      the solo runs, outputs included;
//   4. parity: causal prefill == token-by-token decode within 1e-5 (the two paths' FP32
//      accumulation orders differ: score-matrix softmax vs the online-softmax pass), in an
//      FP32 cache and in a BF16 cache; a chunked prefill (4 + 4) lands where the full prefill
//      did.
#include "c3_attn_ref.hpp"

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

// Deterministic pseudo-random values (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform_pm1() {  // uniform in [-1, 1)
        return static_cast<float>(static_cast<double>(next() >> 11) * 0x1.0p-53) * 2.0f - 1.0f;
    }
    void fill(std::vector<float>& v, float amp = 1.0f) {
        for (float& x : v) x = uniform_pm1() * amp;
    }
    void fill(float* p, size_t n, float amp = 1.0f) {
        for (size_t i = 0; i < n; ++i) p[i] = uniform_pm1() * amp;
    }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// The reference's weight set, small entries so the softmax stays soft (logit spread ~ 2).
C3AttnWeights random_weights(SplitMix64& rng, float amp) {
    C3AttnWeights w;
    w.alloc();
    rng.fill(w.wq, amp);
    rng.fill(w.wk, amp);
    rng.fill(w.wv, amp);
    rng.fill(w.wo, amp);
    return w;
}

// The bytes of one (slot, layer) plane pair (K and V, every head), compared across two caches
// (the solo caches hold their run in slot 0; the shared cache may hold it in slot 1).
bool plane_bytes_eq(const C3KVCache& a, int slot_a, const C3KVCache& b, int slot_b, int layer) {
    const size_t elems =
        2u * C3AttnDims::kNKVHeads * static_cast<size_t>(a.capacity) * C3AttnDims::kHeadDim;
    const size_t ab = a.plane_base(slot_a, layer, 0, 0) * a.elem_size();
    const size_t bb = b.plane_base(slot_b, layer, 0, 0) * b.elem_size();
    return a.elem_size() == b.elem_size() && ab + elems * a.elem_size() <= a.data.size() &&
           bb + elems * b.elem_size() <= b.data.size() &&
           std::equal(a.data.begin() + static_cast<std::ptrdiff_t>(ab),
                      a.data.begin() + static_cast<std::ptrdiff_t>(ab + elems * a.elem_size()),
                      b.data.begin() + static_cast<std::ptrdiff_t>(bb));
}

// --- 1. the cache facts ---

void test_cache_facts() {
    std::printf("c3_attn_ref_test: the slot-indexed KV cache\n");
    C3KVCache bf16;
    bf16.alloc(2, 256, C3KVDType::BF16);
    check(bf16.elems_per_token_per_layer() == 512,
          "one token of one layer: 2 (K, V) x 2 KV heads x 128 = 512 elems");
    check(bf16.bytes_per_token_per_layer() == 1024, "1024 B/token/layer in BF16");
    check(bf16.bytes_per_token() == 6144, "the 6 attention layers: 6144 B/token (6 KiB)");
    check(bf16.total_elems() == 1572864ull, "2 slots x 256 tokens: 1'572'864 elements");

    C3KVCache f32;
    f32.alloc(1, 64, C3KVDType::F32);
    check(f32.bytes_per_token_per_layer() == 2048, "2048 B/token/layer in FP32");

    // Layout: [slot][layer][K|V][kv_head][token][head_dim], planes of capacity x 128 elements.
    check(bf16.plane_base(0, 0, 0, 0) == 0, "slot 0, layer 0, K, head 0 starts at element 0");
    check(bf16.plane_base(0, 0, 0, 1) == bf16.plane_elems(), "the next KV head's plane follows");
    check(bf16.plane_base(0, 1, 0, 0) == 4 * bf16.plane_elems(),
          "the next layer follows (2 (K, V) x 2 heads = 4 planes per layer)");
    check(bf16.plane_base(1, 0, 0, 0) == 24 * bf16.plane_elems(),
          "the next slot follows (6 layers x 4 planes = 24 planes per slot)");
    check(bf16.plane_base(1, 0, 0, 0) == bf16.plane_base(0, 5, 1, 1) + bf16.plane_elems(),
          "the planes tile the cache with no gaps");

    // Round-to-nearest-even, pinned on the 1.0 neighbourhood: the exact halfway case rounds to
    // even, past-halfway rounds up, and the read-back is exact.
    check(c3_f32_to_bf16_rne(1.0f) == 0x3f80, "bf16(1.0) is 0x3f80");
    check(c3_f32_to_bf16_rne(1.00390625f) == 0x3f80, "the exact halfway case rounds to even (0x3f80)");
    check(c3_f32_to_bf16_rne(1.005859375f) == 0x3f81, "past halfway rounds up (0x3f81)");
    check(c3_bf16_to_f32(0x3f80) == 1.0f && c3_bf16_to_f32(0xbf80) == -1.0f, "bf16 -> fp32 is exact");

    // A set then a get survives the storage round-trip (BF16 loses the low bits, FP32 does not).
    bf16.set(1, 3, 1, 1, 7, 63, 0.25f);
    check(bf16.get(1, 3, 1, 1, 7, 63) == 0.25f, "a stored 0.25 reads back exactly through BF16");
    f32.set(0, 0, 0, 0, 0, 0, 1.2345678f);
    check(f32.get(0, 0, 0, 0, 0, 0) == 1.2345678f, "a stored value reads back exactly through FP32");
}

// --- 2. the GQA 16:1 broadcast ---

void test_gqa_broadcast() {
    std::printf("c3_attn_ref_test: GQA 16:1 head broadcast\n");
    bool map_ok = true;
    for (int h = 0; h < C3AttnDims::kNHeads; ++h)
        map_ok = map_ok && c3_attn_kv_head_of(h) == h / C3AttnDims::kQPerKV;
    check(map_ok && c3_attn_kv_head_of(0) == 0 && c3_attn_kv_head_of(15) == 0 &&
              c3_attn_kv_head_of(16) == 1 && c3_attn_kv_head_of(31) == 1,
          "kv_head_of: heads 0..15 -> KV 0, heads 16..31 -> KV 1");

    // Weights that make the broadcast visible in the outputs: every Q row identical (all heads
    // query alike), KV head 1's rows the negation of head 0's (K_1 = -K_0, so the two groups'
    // scores differ), and two independent V blocks.
    SplitMix64 rng(101);
    const float amp = 0.08f;
    C3AttnWeights w;
    w.alloc();
    {
        std::vector<float> row(C3AttnDims::kDModel);
        rng.fill(row, amp);
        for (int r = 0; r < C3AttnDims::kQDim; ++r)
            std::memcpy(w.wq.data() + static_cast<size_t>(r) * C3AttnDims::kDModel, row.data(),
                        C3AttnDims::kDModel * sizeof(float));
        std::vector<float> krow(C3AttnDims::kDModel);
        rng.fill(krow, amp);
        for (int r = 0; r < C3AttnDims::kKVDim; ++r) {
            const float sign = r < C3AttnDims::kHeadDim ? 1.0f : -1.0f;  // KV head 1 rows negated
            float* dst = w.wk.data() + static_cast<size_t>(r) * C3AttnDims::kDModel;
            for (int c = 0; c < C3AttnDims::kDModel; ++c) dst[c] = sign * krow[static_cast<size_t>(c)];
        }
        rng.fill(w.wv, amp);  // the two KV heads' V blocks are independent random rows
    }

    C3KVCache c;
    c.alloc(1, 8, C3KVDType::F32);
    std::vector<float> x(C3AttnDims::kDModel);
    rng.fill(x);
    std::vector<float> heads(C3AttnDims::kQDim);
    c3_attn_decode(w, c, 0, 0, x.data(), 0, heads.data(), nullptr);

    // One cached token: the softmax over a single key is exactly 1, so every Q head's output is
    // its KV head's V vector.
    std::vector<float> v0(C3AttnDims::kHeadDim), v1(C3AttnDims::kHeadDim);
    c3_attn_matvec(w.wv.data(), x.data(), v0.data(), C3AttnDims::kHeadDim, C3AttnDims::kDModel);
    c3_attn_matvec(w.wv.data() + static_cast<size_t>(C3AttnDims::kHeadDim) * C3AttnDims::kDModel, x.data(),
                   v1.data(), C3AttnDims::kHeadDim, C3AttnDims::kDModel);
    bool g0 = true, g1 = true;
    for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
        const float* oh = heads.data() + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
        const float* want = h < C3AttnDims::kQPerKV ? v0.data() : v1.data();
        for (int d = 0; d < C3AttnDims::kHeadDim; ++d) {
            if (h < C3AttnDims::kQPerKV) g0 = g0 && std::fabs(oh[d] - want[d]) <= 1e-6f;
            else g1 = g1 && std::fabs(oh[d] - want[d]) <= 1e-6f;
        }
    }
    check(g0 && g1, "one-token decode: every Q head's output is its KV head's V (the broadcast)");
    check(max_abs_diff(v0, v1) > 1e-3f, "the two KV heads' V differ (the groups are not accidentally equal)");

    // A second token (two cached keys now): heads of one group still agree with each other, and
    // the negated K separates the groups.
    std::vector<float> x2(C3AttnDims::kDModel);
    rng.fill(x2);
    c3_attn_decode(w, c, 0, 0, x2.data(), 1, heads.data(), nullptr);
    const float* oh0 = heads.data();
    const float* oh16 = heads.data() + static_cast<size_t>(16) * C3AttnDims::kHeadDim;
    bool grp0 = true, grp1 = true;
    for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
        const float* oh = heads.data() + static_cast<size_t>(h) * C3AttnDims::kHeadDim;
        const float* ref = h < C3AttnDims::kQPerKV ? oh0 : oh16;
        for (int d = 0; d < C3AttnDims::kHeadDim; ++d) {
            if (h < C3AttnDims::kQPerKV) grp0 = grp0 && std::fabs(oh[d] - ref[d]) <= 1e-7f;
            else grp1 = grp1 && std::fabs(oh[d] - ref[d]) <= 1e-7f;
        }
    }
    check(grp0 && grp1, "two-token decode: heads of a group agree (they share the KV head)");
    check(max_abs_diff(std::vector<float>(oh0, oh0 + C3AttnDims::kHeadDim),
                       std::vector<float>(oh16, oh16 + C3AttnDims::kHeadDim)) > 1e-4f,
          "the negated K of KV head 1 separates the groups");

    // The prefill path shows the same groups (score-matrix softmax, rows 0 and 1).
    C3KVCache cp;
    cp.alloc(1, 8, C3KVDType::F32);
    std::vector<float> xtwo(2 * C3AttnDims::kDModel);
    std::memcpy(xtwo.data(), x.data(), C3AttnDims::kDModel * sizeof(float));
    std::memcpy(xtwo.data() + C3AttnDims::kDModel, x2.data(), C3AttnDims::kDModel * sizeof(float));
    std::vector<float> hp(2 * C3AttnDims::kQDim), yp(2 * C3AttnDims::kDModel);
    c3_attn_prefill(w, cp, 0, 0, xtwo.data(), 2, 0, hp.data(), yp.data());
    bool pgrp = true;
    for (int t = 0; t < 2; ++t)
        for (int h = 0; h < C3AttnDims::kNHeads; ++h) {
            const float* oh = hp.data() + (static_cast<size_t>(t) * C3AttnDims::kNHeads + h) * C3AttnDims::kHeadDim;
            const float* ref = hp.data() +
                               (static_cast<size_t>(t) * C3AttnDims::kNHeads +
                                (h < C3AttnDims::kQPerKV ? 0 : 16)) * C3AttnDims::kHeadDim;
            for (int d = 0; d < C3AttnDims::kHeadDim; ++d) pgrp = pgrp && std::fabs(oh[d] - ref[d]) <= 1e-7f;
        }
    check(pgrp, "prefill: heads of a group agree on both rows");
}

// --- 3. slot isolation ---

void test_slot_isolation() {
    std::printf("c3_attn_ref_test: slot isolation (two slots x two layers, interleaved)\n");
    SplitMix64 rng(202);
    const C3AttnWeights w = random_weights(rng, 0.08f);
    const int n = 5;
    const int cap = 8;

    std::vector<float> xa(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> xb(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> xc(static_cast<size_t>(n) * C3AttnDims::kDModel);
    rng.fill(xa);
    rng.fill(xb);
    rng.fill(xc);

    // Solo runs, fresh cache each: A at (slot 0, layer 0), B and C in their own caches (so a
    // shared run's slot 1 and layer 3 have a baseline).
    C3KVCache ca, cb, cc;
    ca.alloc(1, cap, C3KVDType::F32);
    cb.alloc(1, cap, C3KVDType::F32);
    cc.alloc(1, cap, C3KVDType::F32);
    std::vector<float> ya(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> yb(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> yc(static_cast<size_t>(n) * C3AttnDims::kDModel);
    c3_attn_prefill(w, ca, 0, 0, xa.data(), n, 0, nullptr, ya.data());
    c3_attn_prefill(w, cb, 0, 0, xb.data(), n, 0, nullptr, yb.data());
    c3_attn_prefill(w, cc, 0, 3, xc.data(), n, 0, nullptr, yc.data());

    // The shared run: one cache, two slots, the same three writes interleaved.
    C3KVCache ci;
    ci.alloc(2, cap, C3KVDType::F32);
    std::vector<float> yai(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> ybi(static_cast<size_t>(n) * C3AttnDims::kDModel);
    std::vector<float> yci(static_cast<size_t>(n) * C3AttnDims::kDModel);
    c3_attn_prefill(w, ci, 0, 0, xa.data(), n, 0, nullptr, yai.data());
    c3_attn_prefill(w, ci, 1, 0, xb.data(), n, 0, nullptr, ybi.data());
    c3_attn_prefill(w, ci, 0, 3, xc.data(), n, 0, nullptr, yci.data());

    check(max_abs_diff(yai, ya) == 0.0f, "slot 0 layer 0: interleaved output == solo output (bitwise)");
    check(max_abs_diff(ybi, yb) == 0.0f, "slot 1 layer 0: interleaved output == solo output (bitwise)");
    check(max_abs_diff(yci, yc) == 0.0f, "slot 0 layer 3: interleaved output == solo output (bitwise)");
    check(plane_bytes_eq(ci, 0, ca, 0, 0), "slot 0 layer 0's planes are byte-identical to the solo cache");
    check(plane_bytes_eq(ci, 1, cb, 0, 0), "slot 1 layer 0's planes are byte-identical to the solo B cache");
    check(plane_bytes_eq(ci, 0, cc, 0, 3), "slot 0 layer 3's planes are byte-identical to the solo C cache");

    // One more token each, decoded in B, A, C order on the shared cache.
    std::vector<float> xta(C3AttnDims::kDModel), xtb(C3AttnDims::kDModel), xtc(C3AttnDims::kDModel);
    rng.fill(xta);
    rng.fill(xtb);
    rng.fill(xtc);
    std::vector<float> oda(C3AttnDims::kDModel), odb(C3AttnDims::kDModel), odc(C3AttnDims::kDModel);
    std::vector<float> oia(C3AttnDims::kDModel), oib(C3AttnDims::kDModel), oic(C3AttnDims::kDModel);
    c3_attn_decode(w, ca, 0, 0, xta.data(), n, nullptr, oda.data());
    c3_attn_decode(w, cb, 0, 0, xtb.data(), n, nullptr, odb.data());
    c3_attn_decode(w, cc, 0, 3, xtc.data(), n, nullptr, odc.data());
    c3_attn_decode(w, ci, 1, 0, xtb.data(), n, nullptr, oib.data());
    c3_attn_decode(w, ci, 0, 0, xta.data(), n, nullptr, oia.data());
    c3_attn_decode(w, ci, 0, 3, xtc.data(), n, nullptr, oic.data());
    check(max_abs_diff(oia, oda) == 0.0f && max_abs_diff(oib, odb) == 0.0f && max_abs_diff(oic, odc) == 0.0f,
          "the interleaved decodes reproduce the solo decodes (bitwise)");
    check(plane_bytes_eq(ci, 0, ca, 0, 0) && plane_bytes_eq(ci, 1, cb, 0, 0) &&
              plane_bytes_eq(ci, 0, cc, 0, 3),
          "the planes still match the solo caches after the decodes");
    check(max_abs_diff(oda, odb) > 1e-3f, "sequences A and B really differ at this layer (negative control)");
}

// --- 4. parity: prefill == token-by-token decode ---

void test_prefill_decode_parity(C3KVDType dtype, const char* label) {
    std::printf("c3_attn_ref_test: prefill == token-by-token decode (%s cache)\n", label);
    SplitMix64 rng(303);
    const C3AttnWeights w = random_weights(rng, 0.08f);
    const int n = 8;
    const int cap = 16;
    std::vector<float> x(static_cast<size_t>(n) * C3AttnDims::kDModel);
    rng.fill(x);

    C3KVCache cp;
    cp.alloc(1, cap, dtype);
    std::vector<float> hp(static_cast<size_t>(n) * C3AttnDims::kQDim);
    std::vector<float> yp(static_cast<size_t>(n) * C3AttnDims::kDModel);
    c3_attn_prefill(w, cp, 0, 0, x.data(), n, 0, hp.data(), yp.data());

    C3KVCache cd;
    cd.alloc(1, cap, dtype);
    std::vector<float> hd(static_cast<size_t>(n) * C3AttnDims::kQDim);
    std::vector<float> yd(static_cast<size_t>(n) * C3AttnDims::kDModel);
    for (int t = 0; t < n; ++t)
        c3_attn_decode(w, cd, 0, 0, x.data() + static_cast<size_t>(t) * C3AttnDims::kDModel, t,
                       hd.data() + static_cast<size_t>(t) * C3AttnDims::kQDim,
                       yd.data() + static_cast<size_t>(t) * C3AttnDims::kDModel);

    const float dh = max_abs_diff(hp, hd);
    const float dy = max_abs_diff(yp, yd);
    std::printf("    heads max |diff| = %.3g, projected max |diff| = %.3g (tolerance 1e-5)\n", dh, dy);
    check(dh <= 1e-5f && dy <= 1e-5f,
          "prefill == token-by-token decode (heads + output projection) within 1e-5");
    check(cp.data == cd.data, "both paths left the same cache bytes");

    // Chunked prefill (4 + 4) must land where the full prefill did.
    C3KVCache ck;
    ck.alloc(1, cap, dtype);
    std::vector<float> hk(static_cast<size_t>(n) * C3AttnDims::kQDim);
    std::vector<float> yk(static_cast<size_t>(n) * C3AttnDims::kDModel);
    c3_attn_prefill(w, ck, 0, 0, x.data(), 4, 0, hk.data(), yk.data());
    c3_attn_prefill(w, ck, 0, 0, x.data() + 4 * C3AttnDims::kDModel, 4, 4,
                    hk.data() + 4 * C3AttnDims::kQDim, yk.data() + 4 * C3AttnDims::kDModel);
    check(max_abs_diff(hk, hp) <= 1e-5f && max_abs_diff(yk, yp) <= 1e-5f,
          "chunked prefill (4 + 4) output == full prefill output");
    check(ck.data == cp.data, "chunked prefill wrote the same cache bytes");
}

}  // namespace

int main() {
    std::printf("c3_attn_ref_test\n");
    test_cache_facts();
    test_gqa_broadcast();
    test_slot_isolation();
    test_prefill_decode_parity(C3KVDType::F32, "FP32");
    test_prefill_decode_parity(C3KVDType::BF16, "BF16");
    std::printf("c3_attn_ref_test: %d checks, %d failure(s) - %s\n", checks, failures,
                failures ? "FAIL" : "all checks passed");
    return failures ? 1 : 0;
}
