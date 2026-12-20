// engine/src/cascade3/quant/c3_q4g32_test.cpp - standalone CPU test for the Cascade-3 Q4G32
// format and math (c3_q4g32.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_q4g32_test.cpp -o c3_q4g32_test && ./c3_q4g32_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_q4g32_test).
//
// What it checks:
//   1. FP16 decode: all 65536 bit patterns against an independent ldexp oracle (exact
//      doubles), NaN patterns by isnan;
//   2. FP16 re-pack: pack(unpack(h)) == h for every pattern (the NaN path keeps payloads);
//   3. FP16 pack = round-to-nearest-even: for every adjacent finite half pair, the exact f32
//      midpoint (built in double, where it and its +-1-ulp float neighbours are exact) packs
//      to the even-sided pattern, the below-mid neighbour to the lower, the above-mid one to
//      the higher; plus a table of hand-pinned cases (zero, -zero, the 2^-25 zero boundary,
//      the 2^-14 subnormal edge, 2049's tie, the 65520 inf boundary, NaN payloads);
//   4. FP16 pack fuzz: 200k random finite f32 land within half a grid step of the decoded
//      pack, and everything from |v| >= 65520 overflows to +-inf;
//   5. Q4G32 rows: row_bytes over every real Cascade-3 projection width (from c3_config.hpp)
//      and 0 for widths the format does not apply to; the all-zero row packs to a zero scale
//      and zero nibbles; a hand-pinned row pins the byte layout (FP16 scale low byte first,
//      lo = even column, hi = odd column, two's-complement nibbles, -7 -> 0x9);
//   6. Q4G32 quality: random Gaussian rows dequant to cosine > 0.995 on every row (the
//      per-group scale of 32 samples is what buys the margin), every dequanted element sits
//      within half a quantization step of its weight, and the extreme element of a group
//      lands on q = +-7;
//   7. dot_row_fp32: bitwise equal to the f32 column-order fmaf reference over the dequanted
//      row (the documented CPU spec), and within 1e-4 relative of a double oracle;
//   8. the .c3q container: header + entry write/read round-trip with every dtype and a
//      127-byte name, and the strict rejects (bad magic, wrong version, wrong group size,
//      non-zero reserved, truncated table, unknown dtype, pad bytes set, a name without a
//      NUL, a data_bytes that disagrees with the dtype's footprint).
#include "c3_q4g32.hpp"

#include "../c3_config.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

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

void check_eq(long long got, long long want, const std::string& what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", what.c_str(), got, want);
    }
}

void check_msg(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string hex16(uint16_t b) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "%04X", b);
    return std::string(buf);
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

// Standard normal via Box-Muller on two 53-bit uniforms in (0, 1).
float gaussian(SplitMix64& rng) {
    const double u1 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586476925286766559 * u2));
}

// ---- 1 + 2: FP16 decode / re-pack over every bit pattern ----

// The independent oracle: the exact value as a double, built from the format's definition
// (an integer significand scaled by ldexp - no bit assembly shared with c3_fp16_unpack).
double fp16_value_double(uint16_t h) {
    const unsigned s = (h >> 15) & 1u;
    const unsigned e = (h >> 10) & 0x1Fu;
    const unsigned m = h & 0x3FFu;
    double mag;
    if (e == 31u) {
        mag = (m == 0u) ? std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::quiet_NaN();
    } else if (e == 0u) {
        mag = std::ldexp(static_cast<double>(m), -24);  // m * 2^-24
    } else {
        mag = std::ldexp(static_cast<double>(m + 1024), static_cast<int>(e) - 25);
    }
    return s ? -mag : mag;
}

void test_fp16_all_patterns() {
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const double oracle = fp16_value_double(bits);
        const float got = c3_fp16_unpack(bits);
        if (std::isnan(oracle)) {
            check_msg(std::isnan(got),
                      "unpack keeps a NaN a NaN (pattern " + std::to_string(h) + ")");
        } else {
            // half -> float is exact, so the exact double widening must compare equal
            check_msg(static_cast<double>(got) == oracle,
                      "unpack matches the ldexp oracle (pattern " + std::to_string(h) + ")");
        }
        // half -> float -> half is the identity, NaN payloads included
        const uint16_t back = c3_fp16_pack(got);
        check_msg(back == bits, "pack(unpack(h)) == h (pattern " + std::to_string(h) + ")");
    }
}

// ---- 3: FP16 pack is round-to-nearest-even, exhaustively at every grid boundary ----

void test_fp16_pack_cases() {
    struct Case {
        float v;
        uint16_t want;
        const char* what;
    };
    const Case cases[] = {
        {0.0f, 0x0000, "+0"},
        {-0.0f, 0x8000, "-0"},
        {1.0f, 0x3C00, "1.0"},
        {-2.0f, 0xC000, "-2.0"},
        {0.5f, 0x3800, "0.5"},
        {2049.0f, 0x6800, "2049 (tie -> even mantissa 0)"},
        {6.1035156e-05f, 0x0400, "2^-14 (smallest normal)"},
        {6.0971536e-05f, 0x03FF, "largest half subnormal"},
        {5.9604645e-08f, 0x0001, "2^-24 (smallest half subnormal)"},
        {2.9802322e-08f, 0x0000, "2^-25 (tie -> 0, the even side)"},
        {8.9406967e-08f, 0x0002, "3*2^-25 (tie -> 2^-23, the even side)"},
        {1.5258789e-05f, 0x0100, "2^-16 (half subnormal)"},
        {3.0517578e-05f, 0x0200, "2^-15 (half subnormal)"},
        {65504.0f, 0x7BFF, "65504 (largest finite)"},
        {-65504.0f, 0xFBFF, "-65504"},
        {65520.0f, 0x7C00, "65520 (the inf boundary, even side)"},
        {-65520.0f, 0xFC00, "-65520"},
        {65536.0f, 0x7C00, "65536 overflows"},
        {1e30f, 0x7C00, "1e30 overflows"},
        {-1e30f, 0xFC00, "-1e30 overflows"},
        {std::numeric_limits<float>::infinity(), 0x7C00, "+inf"},
        {-std::numeric_limits<float>::infinity(), 0xFC00, "-inf"},
        {std::numeric_limits<float>::quiet_NaN(), 0x7E00, "quiet NaN"},
    };
    for (const Case& c : cases) {
        const uint16_t got = c3_fp16_pack(c.v);
        check_msg(got == c.want, std::string("pack(") + c.what + ") == 0x" + hex16(c.want) +
                                     ", got 0x" + hex16(got));
    }
    // a NaN keeps its sign and top payload bits (so pack(unpack(h)) stays the identity);
    // a non-quiet NaN stays a NaN instead of collapsing to inf
    check_eq(c3_fp16_pack(c3_fp16_unpack(0x7C01)), 0x7C01, "payload NaN 0x7C01 round-trips");
    check_eq(c3_fp16_pack(c3_fp16_unpack(0x7FFF)), 0x7FFF, "payload NaN 0x7FFF round-trips");
    check_eq(c3_fp16_pack(c3_fp16_unpack(0xFE01)), 0xFE01, "negative payload NaN round-trips");
    check_msg(
        std::isnan(c3_fp16_unpack(c3_fp16_pack(std::numeric_limits<float>::signaling_NaN()))),
        "a non-quiet f32 NaN packs to a NaN");
}

void test_fp16_pack_rne_midpoints() {
    // For every adjacent pair of finite half patterns (both signs; the top pair borders inf
    // and is pinned by the case table above): the f32 exactly halfway between them is exact
    // in double, representable in float, and packs to the even-sided pattern; one float ulp
    // below it packs to the lower pattern, one above to the higher.
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t base = side == 0 ? 0x0000u : 0x8000u;
        const uint32_t top = side == 0 ? 0x7BFFu : 0xFBFFu;  // the pair above borders inf
        for (uint32_t h = base; h < top; ++h) {
            const uint16_t lo = static_cast<uint16_t>(h);
            const uint16_t hi = static_cast<uint16_t>(h + 1);
            const double dlo = fp16_value_double(lo);
            const double dhi = fp16_value_double(hi);
            const double mid = (dlo + dhi) * 0.5;  // exact in double (dyadic, 53 bits)
            const float fm = static_cast<float>(mid);
            check_msg(static_cast<double>(fm) == mid,
                      "the midpoint of the pair is an exact float (pattern " +
                          std::to_string(h) + ")");
            const uint16_t want_even = (h & 1u) == 0u ? lo : hi;  // bit 0 = the mantissa LSB
            check_eq(c3_fp16_pack(fm), want_even,
                     "the midpoint packs to the even side (pattern " + std::to_string(h) + ")");
            check_eq(c3_fp16_pack(std::nextafter(fm, static_cast<float>(dlo))), lo,
                     "below the midpoint packs low (pattern " + std::to_string(h) + ")");
            check_eq(c3_fp16_pack(std::nextafter(fm, static_cast<float>(dhi))), hi,
                     "above the midpoint packs high (pattern " + std::to_string(h) + ")");
        }
    }
    // the top pair, both signs: just under the boundary stays finite, at it overflows
    check_eq(c3_fp16_pack(std::nextafter(65520.0f, 0.0f)), 0x7BFF, "just under the inf boundary");
    check_eq(c3_fp16_pack(std::nextafter(-65520.0f, 0.0f)), 0xFBFF, "just under -inf boundary");
}

// ---- 4: FP16 pack fuzz ----

void test_fp16_pack_fuzz() {
    SplitMix64 rng(0xC3C4D1A5ECB0FFEEull);
    for (int i = 0; i < 200000; ++i) {
        // any 32-bit pattern; the finite ones take the distance property, the large ones the
        // overflow rule
        uint32_t bits = static_cast<uint32_t>(rng.next());
        float v;
        std::memcpy(&v, &bits, sizeof v);
        if (!std::isfinite(v)) continue;
        if (std::fabs(v) >= 65520.0f) {
            const uint16_t h = c3_fp16_pack(v);
            check_msg(h == ((bits & 0x80000000u) != 0 ? 0xFC00u : 0x7C00u),
                      "a large finite overflows to inf (iteration " + std::to_string(i) + ")");
            continue;
        }
        const uint16_t h = c3_fp16_pack(v);
        const double w = static_cast<double>(c3_fp16_unpack(h));
        const unsigned field = (h >> 10) & 0x1Fu;
        const double step = field == 0u ? 6.103515625e-05  // 2^-24, the subnormal grid
                                        : std::ldexp(1.0, static_cast<int>(field) - 25);
        // RNE guarantees the packed value is a nearest grid point: within half a step
        check_msg(std::fabs(w - static_cast<double>(v)) <= step * 0.5,
                  "the pack sits within half a grid step (iteration " + std::to_string(i) + ")");
    }
}

// ---- 5: rows ----

void test_row_bytes() {
    C3Config cfg;
    std::string err;
    check(make_default_c3_config(cfg, err), "the default Cascade-3 config parses");
    // every real projection width divides by 32 (this is why G = 32 works at all)
    const int widths[] = {cfg.hidden_size,
                          cfg.moe_intermediate,
                          cfg.shared_expert_intermediate,
                          cfg.mamba_d_inner(),
                          cfg.mamba_conv_dim(),
                          cfg.mamba_in_proj_rows(),
                          cfg.vocab_size,
                          32};
    const long long want[] = {1512, 1044, 2088, 2304, 3456, 5796, 73728, 18};
    for (int i = 0; i < 8; ++i) {
        check_eq(static_cast<long long>(c3_q4g32_row_bytes(widths[i])), want[i],
                 "row_bytes over a real Cascade-3 width");
        check(c3_q4g32_cols_ok(widths[i]), "a real Cascade-3 width satisfies the group format");
        check_eq(widths[i] % 32, 0, "a real Cascade-3 width divides by 32");
    }
    check_eq(c3_q4g32_row_bytes(30), 0, "row_bytes is 0 for a non-multiple of 32");
    check_eq(c3_q4g32_row_bytes(0), 0, "row_bytes is 0 for 0");
    check_eq(c3_q4g32_row_bytes(-64), 0, "row_bytes is 0 for a negative width");
    check(!c3_q4g32_cols_ok(33), "33 does not satisfy the group format");
}

void test_zero_row() {
    float w[64] = {};
    uint8_t packed[2 * 18] = {};
    c3_q4g32_pack_row(w, 64, packed);
    check_eq(packed[0], 0, "a zero row's first scale byte is 0");
    check_eq(packed[1], 0, "a zero row's second scale byte is 0");
    int nonzero = 0;
    for (size_t i = 2; i < sizeof packed; ++i) nonzero += packed[i] != 0;
    check_eq(nonzero, 0, "a zero row packs to zero nibbles");
    float d[64] = {};
    c3_q4g32_dequant_row(packed, 64, d);
    int nonzero_d = 0;
    for (int i = 0; i < 64; ++i) nonzero_d += d[i] != 0.0f;
    check_eq(nonzero_d, 0, "a zero row dequants to zeros");
    const float x[64] = {};
    check(c3_q4g32_dot_row_fp32(packed, x, 64) == 0.0f, "a zero row's dot is 0");
}

void test_hand_pinned_layout() {
    // cols = 32, one group: scale = 3.5 / 7 = 0.5 (FP16 0x3800, exact), the extremes land on
    // q = +-7 and a half-step element on q = -1.  This pins: the scale's low byte first, the
    // lo = even column / hi = odd column nibble order, and the two's-complement encoding.
    float w[32] = {};
    w[0] = 3.5f;   // q = +7 -> lo nibble 0x7
    w[1] = -0.5f;  // q = -1 -> hi nibble 0xF
    w[2] = -3.5f;  // q = -7 -> lo nibble 0x9
    w[3] = 3.5f;   // q = +7 -> hi nibble 0x7
    uint8_t packed[18] = {};
    c3_q4g32_pack_row(w, 32, packed);
    check_eq(packed[0], 0x00, "the scale's low byte comes first (0.5 = 0x3800)");
    check_eq(packed[1], 0x38, "the scale's high byte comes second");
    check_eq(packed[2], 0xF7, "byte 0 = lo(0x7: col 0) | hi(0xF: col 1) << 4");
    check_eq(packed[3], 0x79, "byte 1 = lo(0x9: col 2, -7) | hi(0x7: col 3) << 4");
    int nonzero = 0;
    for (int k = 4; k < 18; ++k) nonzero += packed[k] != 0;
    check_eq(nonzero, 0, "the untouched columns pack to zero nibbles");
    float d[32] = {};
    c3_q4g32_dequant_row(packed, 32, d);
    check(d[0] == 3.5f && d[1] == -0.5f && d[2] == -3.5f && d[3] == 3.5f,
          "the extremes dequant exactly (7 * 0.5 and -1 * 0.5 are exact)");
    int nonzero_d = 0;
    for (int i = 4; i < 32; ++i) nonzero_d += d[i] != 0.0f;
    check_eq(nonzero_d, 0, "the untouched columns dequant to 0");
    float x[32] = {};
    for (int i = 0; i < 32; ++i) x[i] = 1.0f;
    check(c3_q4g32_dot_row_fp32(packed, x, 32) == 3.0f,
          "the pinned row dots to (7 - 1 - 7 + 7) * 0.5 = 3 against all-ones x");
    x[0] = 2.0f;
    check(c3_q4g32_dot_row_fp32(packed, x, 32) == 6.5f,
          "the dot tracks column 0 exactly (14 - 0.5 - 3.5 + 3.5 = 6.5)");
}

void test_extremes() {
    // the group's extreme element must quantize to q = +-7 (scale = max_abs / 7 pins it);
    // the dequant lands within one FP16 scale's relative error of the weight
    SplitMix64 rng(0xC3CE1E57ull);
    for (int row = 0; row < 32; ++row) {
        float w[2688];
        for (int i = 0; i < 2688; ++i) w[i] = gaussian(rng) * 0.01f;  // small background weights
        w[1000] = 0.7f;
        w[2000] = -0.7f;
        uint8_t packed[84 * 18];
        c3_q4g32_pack_row(w, 2688, packed);
        // group 31 (columns 992..1023) holds w[1000] = 0.7: local column 8 -> byte 2 + 4,
        // lo nibble = +7
        const uint8_t b1000 = packed[31 * 18 + 2 + (8 >> 1)];
        check_eq(b1000 & 0xFu, 7u, "the group's positive extreme quantizes to q = +7");
        // group 62 (columns 1984..2015) holds w[2000] = -0.7: local column 16 -> byte 2 + 8,
        // lo nibble = -7 -> 0x9
        const uint8_t b2000 = packed[62 * 18 + 2 + (16 >> 1)];
        check_eq(b2000 & 0xFu, 9u, "the group's negative extreme quantizes to q = -7 (0x9)");
        const float s1000 = c3_fp16_unpack(
            static_cast<uint16_t>(packed[31 * 18] | (packed[31 * 18 + 1] << 8)));
        check_msg(std::fabs(static_cast<double>(s1000) - 0.1) <= 0.001 * 0.1,
                  "the scale sits at max_abs / 7 (0.7 / 7 = 0.1)");
        float d[2688];
        c3_q4g32_dequant_row(packed, 2688, d);
        check_msg(std::fabs(static_cast<double>(d[1000]) - 0.7) <= 0.01 * 0.7,
                  "the extreme dequants to within one FP16 scale of its weight");
        check_msg(std::fabs(static_cast<double>(d[2000]) + 0.7) <= 0.01 * 0.7,
                  "the negative extreme dequants to within one FP16 scale of its weight");
    }
}

// ---- 6: quality ----

void test_gaussian_cos() {
    struct Width {
        int cols;
        int rows;
        uint64_t seed;
    };
    const Width widths[] = {
        {2688, 24, 0xC3A5526880000000ull},
        {1856, 8, 0xC3A5518560000000ull},
        {10304, 4, 0xC3A551030400ull},
    };
    for (const Width& wd : widths) {
        const size_t rb = c3_q4g32_row_bytes(wd.cols);
        std::vector<uint8_t> packed(rb);
        std::vector<float> d(static_cast<size_t>(wd.cols));
        for (int r = 0; r < wd.rows; ++r) {
            SplitMix64 rng(wd.seed + static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ull);
            std::vector<float> w(static_cast<size_t>(wd.cols));
            for (int i = 0; i < wd.cols; ++i) w[static_cast<size_t>(i)] = gaussian(rng);
            c3_q4g32_pack_row(w.data(), wd.cols, packed.data());
            c3_q4g32_dequant_row(packed.data(), wd.cols, d.data());
            double ww = 0.0, dd = 0.0, wdd = 0.0;
            for (int i = 0; i < wd.cols; ++i) {
                ww += static_cast<double>(w[static_cast<size_t>(i)]) *
                      static_cast<double>(w[static_cast<size_t>(i)]);
                dd += static_cast<double>(d[static_cast<size_t>(i)]) *
                      static_cast<double>(d[static_cast<size_t>(i)]);
                wdd += static_cast<double>(w[static_cast<size_t>(i)]) *
                       static_cast<double>(d[static_cast<size_t>(i)]);
            }
            const double cos = wdd / (std::sqrt(ww) * std::sqrt(dd));
            check_msg(cos > 0.995,
                      "Gaussian row cosine > 0.995 (cols " + std::to_string(wd.cols) + ", row " +
                          std::to_string(r) + ": " + std::to_string(cos) + ")");
            // every dequanted element sits within half a quantization step of its weight
            const int gmax = c3_q4g32_group_count(wd.cols);
            for (int g = 0; g < gmax; ++g) {
                const uint8_t* grp = packed.data() + static_cast<size_t>(g) * 18;
                const float s =
                    c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
                for (int k = 0; k < 32; ++k) {
                    const size_t c = static_cast<size_t>(g) * 32 + static_cast<size_t>(k);
                    check_msg(std::fabs(static_cast<double>(d[c] - w[c])) <= 0.51 * s,
                              "the dequant sits within half a step (cols " +
                                  std::to_string(wd.cols) + ", row " + std::to_string(r) +
                                  ", col " + std::to_string(g * 32 + k) + ")");
                }
            }
        }
    }
}

// ---- 7: dot parity ----

float dot_reference_f32(const float* d, const float* x, int cols) {
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc = std::fmaf(d[c], x[c], acc);
    return acc;
}

void test_dot_parity() {
    SplitMix64 rng(0xC3075EEDull);
    const int cols = 2688;
    std::vector<uint8_t> packed(c3_q4g32_row_bytes(cols));
    std::vector<float> d(static_cast<size_t>(cols)), x(static_cast<size_t>(cols));
    for (int row = 0; row < 16; ++row) {
        std::vector<float> w(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) {
            w[static_cast<size_t>(i)] = gaussian(rng);
            x[static_cast<size_t>(i)] = gaussian(rng);
        }
        c3_q4g32_pack_row(w.data(), cols, packed.data());
        c3_q4g32_dequant_row(packed.data(), cols, d.data());
        const float got = c3_q4g32_dot_row_fp32(packed.data(), x.data(), cols);
        const float ref = dot_reference_f32(d.data(), x.data(), cols);
        check_msg(got == ref, "dot_row_fp32 is bitwise the f32 column-order reference (row " +
                                  std::to_string(row) + ")");
        double dbl = 0.0;
        for (int c = 0; c < cols; ++c)
            dbl += static_cast<double>(d[static_cast<size_t>(c)]) *
                   static_cast<double>(x[static_cast<size_t>(c)]);
        const double rel =
            dbl != 0.0 ? std::fabs(static_cast<double>(got) - dbl) / std::fabs(dbl) : 0.0;
        check_msg(rel < 1e-4, "dot_row_fp32 tracks the double oracle (row " +
                                  std::to_string(row) + ", rel " + std::to_string(rel) + ")");
    }
    // the documented degenerate shapes return 0 rather than reading
    check(c3_q4g32_dot_row_fp32(nullptr, x.data(), cols) == 0.0f, "a null packed row dots to 0");
    check(c3_q4g32_dot_row_fp32(packed.data(), nullptr, cols) == 0.0f, "a null x dots to 0");
    check(c3_q4g32_dot_row_fp32(packed.data(), x.data(), 33) == 0.0f,
          "a cols the format does not apply to dots to 0");
}

// ---- 8: the container ----

void test_container_roundtrip() {
    std::vector<uint8_t> bytes;
    std::string err;

    c3_q4g32_pack_header_append(bytes, 3);
    check_eq(static_cast<long long>(bytes.size()), 24, "the header appends 24 bytes");

    C3Q4PackEntry e0;
    e0.name = "backbone.layers.51.mixer.experts.127.down_proj.weight";
    e0.rows = 2;
    e0.cols = 64;
    e0.data_offset = 1000;
    e0.dtype = kC3Q4DtypeQ4G32;
    e0.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeQ4G32, 2, 64);
    check_eq(static_cast<long long>(e0.data_bytes), 72,
             "a Q4G32 entry's footprint is rows * row_bytes");

    C3Q4PackEntry e1;
    e1.name.assign(127, 'x');  // the longest name the field holds
    e1.rows = 3;
    e1.cols = 32;
    e1.data_offset = 4096;
    e1.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeFP32, 3, 32);
    check_eq(static_cast<long long>(e1.data_bytes), 384,
             "an FP32 entry's footprint is rows * cols * 4");

    C3Q4PackEntry e2;
    e2.name = "lm_head.weight";
    e2.rows = 1;
    e2.cols = 32;
    e2.data_offset = 8192;
    e2.dtype = kC3Q4DtypeBF16;
    e2.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeBF16, 1, 32);
    check_eq(static_cast<long long>(e2.data_bytes), 64,
             "a BF16 entry's footprint is rows * cols * 2");

    check(c3_q4g32_pack_entry_append(bytes, e0, err), "entry 0 appends");
    check(c3_q4g32_pack_entry_append(bytes, e1, err), "entry 1 appends");
    check(c3_q4g32_pack_entry_append(bytes, e2, err), "entry 2 appends");
    check_eq(static_cast<long long>(bytes.size()), 24 + 3 * 160,
             "three entries make a 504-byte header + table");

    C3Q4PackHeader h;
    check(c3_q4g32_pack_header_parse(bytes.data(), bytes.size(), h, err), "the header parses");
    check_eq(h.version, 1, "the parsed version is 1");
    check_eq(h.n_tensors, 3, "the parsed tensor count is 3");
    check_eq(h.group_size, 32, "the parsed group size is 32");
    check_eq(std::memcmp(bytes.data(), "C3Q4", 4), 0, "the magic bytes are 'C3Q4'");

    const C3Q4PackEntry* want[3] = {&e0, &e1, &e2};
    for (size_t i = 0; i < 3; ++i) {
        C3Q4PackEntry p;
        check_msg(c3_q4g32_pack_entry_parse(bytes.data(), bytes.size(), i, p, err),
                  "entry " + std::to_string(i) + " parses");
        check_msg(p.name == want[i]->name,
                  "entry " + std::to_string(i) + "'s name round-trips");
        check_eq(p.rows, want[i]->rows, "entry rows round-trip");
        check_eq(p.cols, want[i]->cols, "entry cols round-trip");
        check_eq(static_cast<long long>(p.data_offset),
                 static_cast<long long>(want[i]->data_offset), "entry data_offset round-trips");
        check_eq(static_cast<long long>(p.data_bytes),
                 static_cast<long long>(want[i]->data_bytes), "entry data_bytes round-trips");
        check_eq(p.dtype, want[i]->dtype, "entry dtype round-trips");
    }
}

void test_container_rejects() {
    std::string err;
    std::vector<uint8_t> good;
    c3_q4g32_pack_header_append(good, 1);
    C3Q4PackEntry e;
    e.name = "t";
    e.rows = 1;
    e.cols = 32;
    e.data_offset = 184;
    e.data_bytes = 18;
    e.dtype = kC3Q4DtypeQ4G32;
    check(c3_q4g32_pack_entry_append(good, e, err), "the good entry appends");

    // header rejects
    {
        std::vector<uint8_t> b = good;
        b[0] = 'X';
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "a bad magic fails");
        check(err.find("magic") != std::string::npos, "the bad magic says so");
    }
    {
        std::vector<uint8_t> b = good;
        b[4] = 2;  // version
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "version 2 fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[12] = 64;  // group_size
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "group_size 64 fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[16] = 1;  // reserved
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err),
              "a non-zero reserved fails");
    }
    {
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(good.data(), 23, h, err),
              "a truncated header fails");
    }
    // entry rejects
    {
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(good.data(), good.size(), 1, p, err),
              "an out-of-range entry index fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 152] = 3;  // dtype
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err), "dtype 3 fails");
    }
    {
        std::vector<uint8_t> b = good;
        for (size_t i = 0; i < 128; ++i) b[24 + i] = 'z';  // no NUL anywhere in the name field
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err),
              "a name without a NUL fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 153] = 1;  // pad
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err), "set pad bytes fail");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 144] = 19;  // data_bytes low byte: 19 != 18
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err),
              "a data_bytes that disagrees with the footprint fails");
    }
    // writer-side rejects
    {
        C3Q4PackEntry long_name;
        long_name.name.assign(128, 'y');
        std::vector<uint8_t> b;
        check(!c3_q4g32_pack_entry_append(b, long_name, err),
              "a 128-byte name fails to append");
        check(b.empty(), "a failed append appends nothing");
    }
    {
        C3Q4PackEntry bad_bytes;
        bad_bytes.name = "t";
        bad_bytes.rows = 1;
        bad_bytes.cols = 32;
        bad_bytes.data_bytes = 17;  // want 18
        bad_bytes.dtype = kC3Q4DtypeQ4G32;
        std::vector<uint8_t> b;
        check(!c3_q4g32_pack_entry_append(b, bad_bytes, err),
              "a wrong data_bytes fails to append");
    }
}

}  // namespace

int main() {
    test_fp16_all_patterns();
    test_fp16_pack_cases();
    test_fp16_pack_rne_midpoints();
    test_fp16_pack_fuzz();
    test_row_bytes();
    test_zero_row();
    test_hand_pinned_layout();
    test_extremes();
    test_gaussian_cos();
    test_dot_parity();
    test_container_roundtrip();
    test_container_rejects();

    std::printf("c3_q4g32_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
