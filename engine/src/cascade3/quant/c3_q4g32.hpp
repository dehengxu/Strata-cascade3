// engine/src/cascade3/quant/c3_q4g32.hpp - Cascade-3's native 4-bit group quantization
// (Q4G32): the packed row format, the quantize / dequant math, the CPU dot product the CUDA
// GEMV transcribes, the IEEE FP16 <-> float bit math, and the flat .c3q pack container.
// Header-only, std-only, CPU-checkable: fully self-contained, no third-party code, no GPU,
// no engine dependency.
//
// Why: the 2944 routed experts (23 MoE blocks x 128 experts x up+down, ~29.37B weights) hold
// 54.7 GiB as BF16; Q4G32 holds the same weights in ~15.4 GiB (4.50 bpw), which is what lets
// ~88% of a Cascade-3 serving set fit in a 16 GB RTX 5060 Ti.
//
// ---- the row format (little-endian throughout) ----
//
// A row of `cols` weights splits into cols/32 groups of 32 consecutive weights.  Every group
// is 18 bytes (4.50 bits per weight):
//   - 2 bytes: the group's FP16 scale, the IEEE-754 binary16 bits, low byte first;
//   - 16 bytes: the group's 32 signed 4-bit nibbles, TWO PER BYTE, lo = the even column,
//     hi = the odd column (byte k of the group holds columns 2k and 2k+1).
// A nibble stores its q as a 4-bit TWO'S COMPLEMENT: q in [-7, +7] is stored as q & 0xF
// (-7 -> 0x9, -1 -> 0xF, 0 -> 0x0, +7 -> 0x7); decoding sign-extends the nibble, q =
// (nibble ^ 8) - 8.  The INT4 value -8 (stored 0x0) never appears in a pack this module
// writes (the quantizer clamps to +-7); a reader that meets one anyway dequants it as
// -8 * scale.
//
// ---- the math ----
//
// Per group: scale = max_abs / 7 (0 when every weight is 0), stored as FP16 - so a reader
// and the CUDA kernel decode exactly the scale the writer meant, on any host.  The quantizer
// takes q = clamp(round(w / scale), -7, +7), with round() = round-half-away-from-zero (C
// roundf), and dequant gives q * scale.  Two documented edge cases a caller should know:
//   - a non-finite input weight is a caller error: NaN never wins the max_abs scan (its
//     comparisons are false) and inf drives the scale to inf, which packs the group to
//     zeros; c3_quantize rejects non-finite tensors instead of packing them;
//   - a group whose max_abs/7 rounds to the FP16 zero (max_abs below ~2^-25) packs to
//     zeros; no real checkpoint sits there.
// dot_row_fp32() is the CPU spec the CUDA GEMV transcribes: acc = fmaf(q * scale, x, acc)
// accumulated in column order, where q * scale is one FP32 multiply of two exact values (an
// int in [-7, 7] times a decoded FP16 - exact, no rounding).  The CUDA kernel keeps the
// per-element math (the same exact product, the same fmaf) and differs only in the FP32
// addition order (a warp reduction), like every Cascade-3 kernel file; the CPU file is the
// spec, the GPU file is the same math in the GPU's shape.
//
// ---- the container (.c3q) ----
//
// One flat file: a 24-byte header, a table of 160-byte tensor entries, then the tensors'
// data back to back.  Every integer is little-endian.
//
//   header (24 bytes): magic 'C','3','Q','4' | version uint32 = 1 | n_tensors uint32 |
//                      group_size uint32 = 32 | 8 reserved zero bytes
//   entry  (160 bytes): name char[128] (NUL-terminated, 127 usable) | rows uint32 |
//                       cols uint32 | data_offset uint64 | data_bytes uint64 | dtype uint8 |
//                       7 zero pad bytes
//   dtype: 0 = FP32, 1 = BF16 (raw checkpoint bytes), 2 = Q4G32 (packed rows, cols/32 x 18
//          bytes per row, back to back).
//
// data_offset is the absolute file offset of the tensor's first data byte.  The writer
// starts data after the table and aligns every tensor's data to 16 bytes (the skip is pad
// the reader never sees: data_bytes is exact), so any future vectorized reader can assume
// 16-byte-aligned tensor starts.  Multi-D exact tensors are stored flattened in the
// checkpoint's own row-major order; only 2-D entries carry a rows x cols meaning.
// The parser is strict on purpose: magic, version 1, group_size 32, zero reserved and pad
// bytes, a NUL inside the name field, a known dtype, and - because every dtype has an exact
// size - data_bytes must equal the dtype's rows x cols footprint (Q4G32: rows * row_bytes).
// Entries are parsed from a caller-held buffer; bounds against the whole file size are the
// caller's check (data_offset + data_bytes <= file size).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::cascade3 {
namespace quant {

// ---- format constants ----

inline constexpr int kC3Q4GroupSize = 32;      // divides every Cascade-3 projection width
inline constexpr int kC3Q4QMax = 7;            // nibble range [-7, +7], two's-complement INT4
inline constexpr int kC3Q4GroupBytes = 18;     // 2 (FP16 scale, LE) + 16 (packed nibbles)
inline constexpr int kC3Q4NibbleBytes = 16;    // the 16 nibble bytes of one group
inline constexpr float kC3Q4BitsPerWeight = 4.5f;  // 18 * 8 / 32

// True when the group format applies: cols positive and a multiple of 32.
inline bool c3_q4g32_cols_ok(int cols) { return cols > 0 && cols % kC3Q4GroupSize == 0; }

// The packed size of one row.  0 for a cols the format does not apply to.
inline size_t c3_q4g32_row_bytes(int cols) {
    return c3_q4g32_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3Q4GroupSize) * static_cast<size_t>(kC3Q4GroupBytes)
               : 0;
}

// The group count of a row (caller checks c3_q4g32_cols_ok first).
inline int c3_q4g32_group_count(int cols) { return cols / kC3Q4GroupSize; }

// ---- IEEE 754 binary16 <-> float (exact bit math, no deps) ----

// The exact float value of a binary16 bit pattern: sign, exponent and mantissa widen
// bit-exactly (0, -0, subnormals, the smallest normal, inf and every NaN payload included).
inline float c3_fp16_unpack(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;  // +-0
        } else {
            // subnormal: value = m * 2^-24.  k is m's bit count; the value rewrites as
            // (1 + frac) * 2^(k - 1 - 24), an f32 normal with exponent field k + 102.
            int k = 0;
            for (uint32_t t = m; t != 0; t >>= 1) ++k;
            bits = sign | (static_cast<uint32_t>(k + 102) << 23) |
                   ((m - (1u << (k - 1))) << (24 - k));
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);  // +-inf / NaN (payload kept)
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);  // normal: e - 15 + 127
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// Round-to-nearest-even binary16 of a float: exact below the subnormal boundary, ties to
// even everywhere, overflow to inf from |v| >= 65520, and NaN keeps its sign and top payload
// bits (forced quiet when the truncation would empty them, so pack(unpack(h)) == h for every
// half pattern, NaNs included).
inline uint16_t c3_fp16_pack(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs > 0x7F800000u) {  // NaN
        uint32_t m10 = (abs & 0x007FFFFFu) >> 13;
        if (m10 == 0) m10 = 0x200u;  // a non-quiet NaN stays a NaN, not an inf
        return static_cast<uint16_t>(sign | 0x7C00u | m10);
    }
    if (abs >= 0x477FF800u) return static_cast<uint16_t>(sign | 0x7C00u);  // |v| >= 65520
    if (abs >= 0x38800000u) {  // 2^-14 <= |v| < 65520: half normal
        // Round-to-nearest-even on the 13 dropped mantissa bits: add half an ulp, plus the
        // dropped low bit (the round-to-odd assist that makes ties go to even), then
        // truncate.  A carry into the exponent happens only across the 65520 boundary,
        // which already returned above - and lands on exponent field 31 with mantissa 0,
        // i.e. a clean inf, never a NaN.
        const uint32_t rounded = abs + 0x0FFFu + ((abs >> 13) & 1u);
        const uint32_t field = (rounded >> 23) - 127u + 15u;
        return static_cast<uint16_t>(sign | (field << 10) | ((rounded >> 13) & 0x3FFu));
    }
    // |v| < 2^-14: half subnormal or zero.  |v| = m24 * 2^(e - 23) with the f32 implicit bit
    // folded in (m24 = the fraction for an f32 subnormal, 0x800000 | fraction otherwise), so
    // |v| * 2^24 = m24 * 2^(e + 1) with e <= -15: a right shift by s = -(e + 1) in [14, 149].
    int e;
    uint32_t m24;
    if (abs >= 0x00800000u) {
        e = static_cast<int>(abs >> 23) - 127;
        m24 = 0x00800000u | (abs & 0x007FFFFFu);
    } else {
        e = -126;
        m24 = abs & 0x007FFFFFu;
    }
    const int s = -(e + 1);
    if (s >= 25) return static_cast<uint16_t>(sign);  // below half of 2^-24: 0 (no tie here)
    uint32_t q = m24 >> s;
    const uint32_t r = m24 & ((1u << s) - 1u);
    const uint32_t half = 1u << (s - 1);
    if (r > half || (r == half && (q & 1u) != 0u)) ++q;  // round to nearest, ties to even
    if (q == 0x400u) return static_cast<uint16_t>(sign | 0x0400u);  // the carry lands on 2^-14
    return static_cast<uint16_t>(sign | q);
}

// ---- row math (the CPU spec; see the header comment) ----

// The group scale the format stores: max |w| / 7 over the row, 0 when every weight is 0.
// NaN never wins the scan; inf does (a caller error - see the header comment).
inline float c3_q4g32_row_scale(const float* w, int cols) {
    float max_abs = 0.0f;
    for (int i = 0; i < cols; ++i) {
        const float a = std::fabs(w[i]);
        if (a > max_abs) max_abs = a;
    }
    return max_abs / 7.0f;
}

// Quantize + pack one row: 18 bytes per 32 weights, in the layout at the top of this file.
// No-op unless c3_q4g32_cols_ok(cols) and both pointers are set.  Non-finite weights are a
// caller error (documented above); the tool checks before packing.
inline void c3_q4g32_pack_row(const float* w, int cols, uint8_t* packed) {
    if (!c3_q4g32_cols_ok(cols) || w == nullptr || packed == nullptr) return;
    const int gmax = c3_q4g32_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const float* wg = w + static_cast<size_t>(g) * kC3Q4GroupSize;
        uint8_t* grp = packed + static_cast<size_t>(g) * kC3Q4GroupBytes;
        const float scale = c3_q4g32_row_scale(wg, kC3Q4GroupSize);
        const uint16_t sb = c3_fp16_pack(scale);
        grp[0] = static_cast<uint8_t>(sb & 0xFFu);  // the FP16 bits, low byte first
        grp[1] = static_cast<uint8_t>(sb >> 8);
        uint8_t* nib = grp + 2;
        if (scale == 0.0f) {  // an all-zero group packs to zero nibbles (q = 0 -> 0x0)
            for (int k = 0; k < kC3Q4NibbleBytes; ++k) nib[k] = 0;
            continue;
        }
        for (int k = 0; k < kC3Q4NibbleBytes; ++k) {
            int q0 = static_cast<int>(std::round(wg[2 * k] / scale));
            int q1 = static_cast<int>(std::round(wg[2 * k + 1] / scale));
            q0 = q0 < -kC3Q4QMax ? -kC3Q4QMax : (q0 > kC3Q4QMax ? kC3Q4QMax : q0);
            q1 = q1 < -kC3Q4QMax ? -kC3Q4QMax : (q1 > kC3Q4QMax ? kC3Q4QMax : q1);
            nib[k] = static_cast<uint8_t>((static_cast<unsigned>(q0) & 0xFu) |
                                          ((static_cast<unsigned>(q1) & 0xFu) << 4));
        }
    }
}

// Dequant one packed row: out[c] = q * scale, the reader side of pack_row.  No-op unless
// c3_q4g32_cols_ok(cols) and both pointers are set.
inline void c3_q4g32_dequant_row(const uint8_t* packed, int cols, float* out) {
    if (!c3_q4g32_cols_ok(cols) || packed == nullptr || out == nullptr) return;
    const int gmax = c3_q4g32_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = packed + static_cast<size_t>(g) * kC3Q4GroupBytes;
        const float s = c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        const uint8_t* nib = grp + 2;
        float* og = out + static_cast<size_t>(g) * kC3Q4GroupSize;
        for (int k = 0; k < kC3Q4NibbleBytes; ++k) {
            const uint8_t b = nib[k];
            const int q0 = static_cast<int>((b & 0xFu) ^ 8u) - 8;  // lo = even column
            const int q1 = static_cast<int>((b >> 4) ^ 8u) - 8;    // hi = odd column
            og[2 * k] = static_cast<float>(q0) * s;
            og[2 * k + 1] = static_cast<float>(q1) * s;
        }
    }
}

// dot(packed_row, x) in FP32, the CPU spec of the CUDA GEMV: every element contributes
// fmaf(q * scale, x, acc) in column order - the same per-element math the kernel runs, in
// the order a serial CPU sum runs it (the kernel's warp reduction adds in a different
// order; see the header comment).  0.0f unless c3_q4g32_cols_ok(cols) and both pointers
// are set.
inline float c3_q4g32_dot_row_fp32(const uint8_t* packed, const float* x, int cols) {
    if (!c3_q4g32_cols_ok(cols) || packed == nullptr || x == nullptr) return 0.0f;
    float acc = 0.0f;
    const int gmax = c3_q4g32_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = packed + static_cast<size_t>(g) * kC3Q4GroupBytes;
        const float s = c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        const uint8_t* nib = grp + 2;
        const float* xg = x + static_cast<size_t>(g) * kC3Q4GroupSize;
        for (int k = 0; k < kC3Q4NibbleBytes; ++k) {
            const uint8_t b = nib[k];
            const int q0 = static_cast<int>((b & 0xFu) ^ 8u) - 8;
            const int q1 = static_cast<int>((b >> 4) ^ 8u) - 8;
            acc = std::fmaf(static_cast<float>(q0) * s, xg[2 * k], acc);
            acc = std::fmaf(static_cast<float>(q1) * s, xg[2 * k + 1], acc);
        }
    }
    return acc;
}

// ---- one routed expert's packed bytes (the engine's slot layout) ----

// The up projection's packed bytes: [moe_intermediate x hidden], one c3_q4g32_row_bytes(hidden)
// row per moe_intermediate.  0 when a width fails c3_q4g32_cols_ok (the pack writer refuses
// such a matrix too).
inline uint64_t c3_q4g32_expert_up_bytes(int hidden, int moe_intermediate) {
    if (!c3_q4g32_cols_ok(hidden) || !c3_q4g32_cols_ok(moe_intermediate)) return 0;
    return static_cast<uint64_t>(moe_intermediate) * c3_q4g32_row_bytes(hidden);
}

// One routed expert's packed bytes, up then down: the up projection first ([moe_intermediate x
// hidden] rows of row_bytes(hidden)), then the down projection ([hidden x moe_intermediate]
// rows of row_bytes(moe_intermediate)).  The same up-then-down order the BF16 layout uses, so
// the engine's pinned store and VRAM pool keep one contiguous expert per slot and only the
// stride changes.  The Cascade-3 shape (2688 x 1856) is 2,806,272 + 2,806,272 = 5,612,544
// bytes, ~5.35 MiB against the BF16 slot's 19,955,712 (~19.03 MiB); all 2944 fit in ~15.4 GiB
// against BF16's ~54.7 GiB.  0 when a width fails c3_q4g32_cols_ok.
inline uint64_t c3_q4g32_expert_bytes(int hidden, int moe_intermediate) {
    if (!c3_q4g32_cols_ok(hidden) || !c3_q4g32_cols_ok(moe_intermediate)) return 0;
    return c3_q4g32_expert_up_bytes(hidden, moe_intermediate) +
           static_cast<uint64_t>(hidden) * c3_q4g32_row_bytes(moe_intermediate);
}

// ---- the .c3q container (see the header comment for the byte layout) ----

inline constexpr char kC3Q4Magic[4] = {'C', '3', 'Q', '4'};
inline constexpr uint32_t kC3Q4PackVersion = 1;
inline constexpr size_t kC3Q4HeaderBytes = 24;
inline constexpr size_t kC3Q4EntryBytes = 160;
inline constexpr size_t kC3Q4NameBytes = 128;  // 127 usable + the NUL

enum : uint8_t {
    kC3Q4DtypeFP32 = 0,
    kC3Q4DtypeBF16 = 1,
    kC3Q4DtypeQ4G32 = 2,
};

struct C3Q4PackHeader {
    uint32_t version = 0;
    uint32_t n_tensors = 0;
    uint32_t group_size = 0;
};

struct C3Q4PackEntry {
    std::string name;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint8_t dtype = 0;
};

// The exact on-disk size of one entry's data, from its own fields (0 when the dtype, the
// shape and the group size disagree - the writer refuses such an entry, the parser flags it).
inline uint64_t c3_q4g32_entry_data_bytes(uint8_t dtype, uint64_t rows, uint64_t cols) {
    switch (dtype) {
    case kC3Q4DtypeFP32:
        return rows * cols * 4ull;
    case kC3Q4DtypeBF16:
        return rows * cols * 2ull;
    case kC3Q4DtypeQ4G32:
        return cols % kC3Q4GroupSize == 0
                   ? rows * (static_cast<uint64_t>(cols / kC3Q4GroupSize) *
                             static_cast<uint64_t>(kC3Q4GroupBytes))
                   : 0;
    default:
        return 0;
    }
}

namespace detail {

inline void store_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void store_u64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t load_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

}  // namespace detail

// Appends the 24-byte file header.  n_tensors is the entry-table count that follows.
inline void c3_q4g32_pack_header_append(std::vector<uint8_t>& out, uint32_t n_tensors) {
    const size_t base = out.size();
    out.resize(base + kC3Q4HeaderBytes, 0);
    uint8_t* p = out.data() + base;
    std::memcpy(p, kC3Q4Magic, 4);
    detail::store_u32_le(p + 4, kC3Q4PackVersion);
    detail::store_u32_le(p + 8, n_tensors);
    detail::store_u32_le(p + 12, static_cast<uint32_t>(kC3Q4GroupSize));
    // p + 16..23 stay 0 (reserved)
}

// Appends one 160-byte table entry.  Fails (err set, nothing appended) on a name the 128
// byte field cannot hold, an unknown dtype, or a data_bytes that disagrees with the dtype's
// rows x cols footprint.
inline bool c3_q4g32_pack_entry_append(std::vector<uint8_t>& out, const C3Q4PackEntry& e,
                                       std::string& err) {
    err.clear();
    if (e.name.size() >= kC3Q4NameBytes) {
        err = "tensor name is " + std::to_string(e.name.size()) +
              " bytes; the container's name field holds 127";
        return false;
    }
    if (e.dtype > kC3Q4DtypeQ4G32) {
        err = "tensor '" + e.name + "': dtype " + std::to_string(e.dtype) +
              " is not one of 0=FP32, 1=BF16, 2=Q4G32";
        return false;
    }
    const uint64_t expect = c3_q4g32_entry_data_bytes(e.dtype, e.rows, e.cols);
    if (expect == 0 || expect != e.data_bytes) {
        err = "tensor '" + e.name + "': data_bytes " + std::to_string(e.data_bytes) +
              " disagrees with the dtype's " + std::to_string(expect);
        return false;
    }
    const size_t base = out.size();
    out.resize(base + kC3Q4EntryBytes, 0);
    uint8_t* p = out.data() + base;
    std::memcpy(p, e.name.data(), e.name.size());  // the rest of the field stays 0 (NUL + pad)
    detail::store_u32_le(p + 128, e.rows);
    detail::store_u32_le(p + 132, e.cols);
    detail::store_u64_le(p + 136, e.data_offset);
    detail::store_u64_le(p + 144, e.data_bytes);
    p[152] = e.dtype;
    // p[153..159] stay 0 (pad)
    return true;
}

// Parses the 24-byte file header.  Strict: the magic, version 1, group_size 32 and zero
// reserved bytes are all required (a future version changes them and fails here loudly).
inline bool c3_q4g32_pack_header_parse(const uint8_t* data, size_t size, C3Q4PackHeader& h,
                                       std::string& err) {
    err.clear();
    if (size < kC3Q4HeaderBytes) {
        err = "the file is " + std::to_string(size) + " bytes, smaller than the 24-byte header";
        return false;
    }
    if (std::memcmp(data, kC3Q4Magic, 4) != 0) {
        err = "bad magic (want 'C3Q4')";
        return false;
    }
    h.version = detail::load_u32_le(data + 4);
    h.n_tensors = detail::load_u32_le(data + 8);
    h.group_size = detail::load_u32_le(data + 12);
    const uint64_t reserved = detail::load_u64_le(data + 16);
    if (h.version != kC3Q4PackVersion) {
        err = "version " + std::to_string(h.version) + ", this reader knows version 1";
        return false;
    }
    if (h.group_size != static_cast<uint32_t>(kC3Q4GroupSize)) {
        err = "group_size " + std::to_string(h.group_size) + ", version 1 pins 32";
        return false;
    }
    if (reserved != 0) {
        err = "the 8 reserved header bytes are not zero (a file from a newer writer?)";
        return false;
    }
    return true;
}

// Parses entry `index` of the table that follows the header.  Strict: a NUL inside the name
// field, a known dtype, and a data_bytes matching the dtype's rows x cols footprint.
inline bool c3_q4g32_pack_entry_parse(const uint8_t* data, size_t size, size_t index,
                                      C3Q4PackEntry& e, std::string& err) {
    err.clear();
    if (size < kC3Q4HeaderBytes) {
        err = "the file is " + std::to_string(size) + " bytes, smaller than the 24-byte header";
        return false;
    }
    const size_t table = size - kC3Q4HeaderBytes;
    if (index >= table / kC3Q4EntryBytes) {
        err = "entry " + std::to_string(index) + " of " +
              std::to_string(table / kC3Q4EntryBytes);
        return false;
    }
    const uint8_t* p = data + kC3Q4HeaderBytes + index * kC3Q4EntryBytes;
    size_t n = 0;
    while (n < kC3Q4NameBytes && p[n] != 0) ++n;
    if (n == kC3Q4NameBytes) {
        err = "entry " + std::to_string(index) + ": the name field has no NUL terminator";
        return false;
    }
    e.name.assign(reinterpret_cast<const char*>(p), n);
    e.rows = detail::load_u32_le(p + 128);
    e.cols = detail::load_u32_le(p + 132);
    e.data_offset = detail::load_u64_le(p + 136);
    e.data_bytes = detail::load_u64_le(p + 144);
    e.dtype = p[152];
    if (e.dtype > kC3Q4DtypeQ4G32) {
        err = "entry '" + e.name + "': dtype " + std::to_string(e.dtype) +
              " is not one of 0=FP32, 1=BF16, 2=Q4G32";
        return false;
    }
    for (size_t i = 153; i < kC3Q4EntryBytes; ++i) {
        if (p[i] != 0) {
            err = "entry '" + e.name + "': the pad bytes are not zero (a file from a newer "
                  "writer?)";
            return false;
        }
    }
    const uint64_t expect = c3_q4g32_entry_data_bytes(e.dtype, e.rows, e.cols);
    if (expect != e.data_bytes) {
        err = "entry '" + e.name + "': data_bytes " + std::to_string(e.data_bytes) +
              " disagrees with the dtype's " + std::to_string(expect);
        return false;
    }
    return true;
}

static_assert(kC3Q4HeaderBytes == 24, "the container's header is 24 bytes");
static_assert(kC3Q4EntryBytes == 160, "the container's table entry is 160 bytes");

}  // namespace quant
}  // namespace strata::cascade3
