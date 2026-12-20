// engine/src/cascade3/loader/c3_safetensors_test.cpp - standalone CPU test for the Cascade-3
// safetensors shard reader (c3_safetensors.hpp).  Needs no GPU, no model, no downloads: it
// writes its own tiny synthetic 2-shard set (plus a 13-shard set and a 6'243-entry index
// shaped like the real one) into a fresh temp dir, reads them back, and deletes them:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_safetensors_test.cpp -o c3_safetensors_test && ./c3_safetensors_test
//
// (the CMakeLists.txt beside this file builds and registers the same binary as c3_safetensors_test).
//
// What it checks:
//   1. exact header parsing: tensor count, name order, dtype / shape / data_offsets / numel /
//      buffer size / "__metadata__" and the header JSON text against what the test's own
//      writer serialized (the writer is the independent oracle); an empty shard parses with 0
//      tensors;
//   2. BF16 -> FP32 exact bit round-trip: +0, -0 (sign kept), subnormals, the smallest
//      normal, the 1.0 neighbourhood, the largest finite, +inf, -inf and three NaNs (payloads
//      kept) - widened bits == expected bits for every element; F32 tensors decode exactly;
//   3. the F32 path through an odd byte offset (the reader assembles from bytes, so alignment
//      does not matter), a scalar (empty shape), an empty tensor, a U8 tensor read as bytes,
//      and tensor_f32's refusal to silently cast other dtypes;
//   4. bounds-check rejection: truncated files (data, header, below 8 bytes), a lying header
//      length (0, huge, larger than the file), corrupt header JSON, unknown / lowercase
//      dtypes, negative / fractional / five-billion byte offsets, begin > end, element-count
//      mismatches, a bad shape, duplicate tensor names, overlapping tensors, a bad
//      "__metadata__", malformed entries, a trailing comma, trailing garbage and a 10'000-deep
//      nesting bomb - each rejected with a message, never a crash or an out-of-range read;
//   5. file-backed reads: parse_file + tensor_f32 / tensor_bytes results bitwise-equal to the
//      memory parse, the chunked file path included (65'536 and 65'537 elements, so the loop
//      takes 1 and 2 reads); a file truncated after parsing fails its next read;
//   6. the index: total_size, weight_map lookups (text and file), an index without
//      metadata.total_size, and six corrupt-index rejections;
//   7. the multi-shard model: every synthetic tensor served from the right shard, twice (the
//      lazy shard cache), plus errors for a tensor missing from the index, a listed shard file
//      missing on disk, a tensor missing from a present shard, a missing index file and a
//      corrupt index file;
//   8. the real set's shape, shrunk: an index with 6'243 entries across 13 shard file names
//      parses and every entry resolves; 13 tiny real shards each serve their tensor.
#include "c3_safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::loader;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL\n", what.c_str());
    ++g_failures;
}

uint32_t bits_of(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// The got vector against the expected BF16 bits, elementwise on the widened FP32 bits: one
// check line, the first offender printed on failure.
void check_bits(const std::vector<float>& got, const std::vector<uint16_t>& want_bits,
                const std::string& what) {
    bool ok = got.size() == want_bits.size();
    size_t first_bad = 0;
    for (size_t k = 0; ok && k < want_bits.size(); ++k) {
        if (bits_of(got[k]) != (static_cast<uint32_t>(want_bits[k]) << 16)) {
            ok = false;
            first_bad = k;
        }
    }
    if (ok) {
        check(true, what);
        return;
    }
    ++g_checks;
    const uint32_t got_bits = first_bad < got.size() ? bits_of(got[first_bad]) : 0u;
    const uint32_t want_wide =
        first_bad < want_bits.size() ? (static_cast<uint32_t>(want_bits[first_bad]) << 16) : 0u;
    std::printf("  %-84s FAIL (element %zu of %zu: got bits 0x%08X, want 0x%08X)\n", what.c_str(),
                first_bad, want_bits.size(), got_bits, want_wide);
    ++g_failures;
}

// Deterministic pseudo-random fill (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint16_t bits16() { return static_cast<uint16_t>(next() & 0xFFFFu); }
};

// ---- the test's own safetensors writer (an independent oracle for the reader) ----

struct TestTensor {
    std::string name;
    std::string dtype;           // as written to the header: "BF16", "F32", "U8", ...
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;  // the tensor's data, little-endian
};

std::string json_escape(const std::string& s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else {
            out += c;
        }
    }
    return out;
}

// Serializes one shard: the 8-byte LE header length, the canonical JSON header (an optional
// "__metadata__" first, then the tensors in order), then the data.  pad_spaces rounds the
// header up with spaces the way the official writer does (the data buffer then starts at a
// file position of 8 mod 8); offsets stay relative to the buffer either way.  The exact
// header text goes out through *header_out for the exactness checks.
std::string build_shard_bytes(const std::vector<TestTensor>& tensors,
                              const std::vector<std::pair<std::string, std::string>>& metadata,
                              bool pad_spaces, std::string* header_out) {
    std::string header = "{";
    bool first = true;
    if (!metadata.empty()) {
        header += "\"__metadata__\":{";
        for (size_t k = 0; k < metadata.size(); ++k) {
            if (k) header += ",";
            header += "\"" + json_escape(metadata[k].first) + "\":\"" +
                      json_escape(metadata[k].second) + "\"";
        }
        header += "}";
        first = false;
    }
    uint64_t offset = 0;
    for (const TestTensor& t : tensors) {
        if (!first) header += ",";
        first = false;
        const uint64_t end = offset + t.bytes.size();
        header += "\"" + json_escape(t.name) + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) {
            if (k) header += ",";
            header += std::to_string(t.shape[k]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) +
                  "]}";
        offset = end;
    }
    header += "}";
    if (pad_spaces)
        header.append(static_cast<size_t>((8 - (8 + header.size()) % 8) % 8), ' ');
    if (header_out) *header_out = header;

    std::string out;
    out.reserve(8 + header.size());
    for (int k = 0; k < 8; ++k)
        out += static_cast<char>((static_cast<uint64_t>(header.size()) >> (8 * k)) & 0xFFu);
    out += header;
    for (const TestTensor& t : tensors)
        out.append(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
    return out;
}

std::string data_section(const std::vector<TestTensor>& tensors) {
    std::string out;
    for (const TestTensor& t : tensors)
        out.append(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
    return out;
}

std::string make_file(const std::string& header, const std::string& data) {
    std::string out;
    out.reserve(8 + header.size() + data.size());
    for (int k = 0; k < 8; ++k)
        out += static_cast<char>((static_cast<uint64_t>(header.size()) >> (8 * k)) & 0xFFu);
    out += header;
    out += data;
    return out;
}

std::string build_index_text(uint64_t total_size, bool with_metadata,
                             const std::vector<std::pair<std::string, std::string>>& weight_map) {
    std::string out = "{";
    if (with_metadata) out += "\"metadata\":{\"total_size\":" + std::to_string(total_size) + "},";
    out += "\"weight_map\":{";
    for (size_t k = 0; k < weight_map.size(); ++k) {
        if (k) out += ",";
        out += "\"" + json_escape(weight_map[k].first) + "\":\"" +
               json_escape(weight_map[k].second) + "\"";
    }
    out += "}}";
    return out;
}

TestTensor bf16_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                       const std::vector<uint16_t>& bits) {
    TestTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = shape;
    t.bytes.resize(bits.size() * 2);
    for (size_t k = 0; k < bits.size(); ++k) {
        t.bytes[2 * k] = static_cast<uint8_t>(bits[k] & 0xFFu);
        t.bytes[2 * k + 1] = static_cast<uint8_t>(bits[k] >> 8);
    }
    return t;
}

TestTensor f32_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                      const std::vector<float>& vals) {
    TestTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = shape;
    t.bytes.resize(vals.size() * 4);
    for (size_t k = 0; k < vals.size(); ++k) {
        uint32_t u;
        std::memcpy(&u, &vals[k], sizeof u);  // the bits; written little-endian below
        t.bytes[4 * k] = static_cast<uint8_t>(u & 0xFFu);
        t.bytes[4 * k + 1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        t.bytes[4 * k + 2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        t.bytes[4 * k + 3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
    }
    return t;
}

TestTensor u8_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                     const std::vector<uint8_t>& vals) {
    TestTensor t;
    t.name = name;
    t.dtype = "U8";
    t.shape = shape;
    t.bytes = vals;
    return t;
}

bool replace_first(std::string& s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos) return false;
    s.replace(at, from.size(), to);
    return true;
}

bool write_file(const std::string& path, const std::string& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t wrote = bytes.empty() ? 0 : std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return wrote == bytes.size();
}

// A shard the reader must refuse: the parse fails and the error says why.
void expect_reject(const std::string& bytes, const std::string& what) {
    C3SafetensorsShard shard;
    std::string err;
    const bool parsed = shard.parse_memory(reinterpret_cast<const uint8_t*>(bytes.data()),
                                           static_cast<uint64_t>(bytes.size()), err);
    ++g_checks;
    if (!parsed && !err.empty()) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL (parsed=%d, err=\"%s\")\n", what.c_str(), parsed ? 1 : 0,
                err.c_str());
    ++g_failures;
}

// An index the reader must refuse.
void expect_reject_index(const std::string& text, const std::string& what) {
    C3ShardIndex idx;
    std::string err;
    ++g_checks;
    if (!idx.parse_text(text.data(), text.size(), err) && !err.empty()) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL (parsed, err=\"%s\")\n", what.c_str(), err.c_str());
    ++g_failures;
}

// ---- the synthetic set ----

// The 16 BF16 bit patterns the round-trip pins: every interesting class of float.
const uint16_t kRoundtripBits[16] = {
    0x0000,  // +0.0
    0x8000,  // -0.0 (keeps its sign: the check compares bits, not ==)
    0x0001,  // the smallest subnormal
    0x007F,  // the largest subnormal
    0x0080,  // the smallest normal (2^-126)
    0x0380,  // a small normal (2^-113)
    0x3F80,  // +1.0
    0xBF80,  // -1.0
    0x3F81,  // the next float above 1.0
    0x4049,  // a mid-range normal
    0x7F7F,  // the largest finite
    0x7F80,  // +inf
    0xFF80,  // -inf
    0x7FC0,  // a quiet NaN
    0x7F81,  // a NaN with a payload
    0xFFC1,  // a negative NaN with a payload
};

struct ShardSpec {
    std::string file;
    std::string bytes;
    std::string header;
    std::string data;
};

std::vector<uint16_t> in_proj_fill() {
    std::vector<uint16_t> bits(9);
    SplitMix64 rng(0xC3C3C3C3C3C3C3C3ull);
    for (uint16_t& b : bits) b = rng.bits16();
    return bits;
}

ShardSpec make_shard_a() {
    std::vector<TestTensor> tensors;
    tensors.push_back(bf16_tensor("backbone.embeddings", {4, 4},
                                  std::vector<uint16_t>(std::begin(kRoundtripBits),
                                                        std::end(kRoundtripBits))));
    tensors.push_back(bf16_tensor("backbone.layers.0.mixer.in_proj", {9}, in_proj_fill()));
    tensors.push_back(u8_tensor("test.u8.pad3", {3}, {0xDE, 0xAD, 0xBE}));
    tensors.push_back(f32_tensor("backbone.layers.0.norm", {5},
                                 {0.96875f, 1.0f, 1.03125f, 0.9921875f, -2.25f}));
    tensors.push_back(f32_tensor("test.scalar.f32", {}, {7.5f}));
    tensors.push_back(bf16_tensor("test.empty.bf16", {0}, {}));
    ShardSpec s;
    s.file = "model-00001-of-00002.safetensors";
    s.bytes = build_shard_bytes(tensors, {{"format", "pt"}, {"c3_test", "yes"}}, true, &s.header);
    s.data = data_section(tensors);
    return s;
}

ShardSpec make_shard_b() {
    std::vector<uint16_t> lm_head_bits(16);
    for (size_t k = 0; k < lm_head_bits.size(); ++k)
        lm_head_bits[k] = static_cast<uint16_t>(0x3F00u + static_cast<uint16_t>(k));
    std::vector<uint16_t> conv1d_bits(8);
    SplitMix64 rng(0xB105F00Dull);
    for (uint16_t& b : conv1d_bits) b = rng.bits16();
    std::vector<TestTensor> tensors;
    tensors.push_back(f32_tensor("backbone.norm_f", {4}, {0.96875f, 1.0f, 1.03125f, 0.9921875f}));
    tensors.push_back(bf16_tensor("lm_head", {4, 4}, lm_head_bits));
    tensors.push_back(bf16_tensor("backbone.layers.0.mixer.conv1d", {2, 4}, conv1d_bits));
    ShardSpec s;
    s.file = "model-00002-of-00002.safetensors";
    s.bytes = build_shard_bytes(tensors, {}, false, &s.header);
    s.data = data_section(tensors);
    return s;
}

ShardSpec make_shard_big(uint64_t numel_a, uint64_t numel_b, const char* name_a, const char* name_b) {
    std::vector<uint16_t> bits_a(numel_a), bits_b(numel_b);
    SplitMix64 rng(0x5AFE0FFull);
    for (uint16_t& b : bits_a) b = rng.bits16();
    for (uint16_t& b : bits_b) b = rng.bits16();
    std::vector<TestTensor> tensors;
    tensors.push_back(bf16_tensor(name_a, {numel_a}, bits_a));
    tensors.push_back(bf16_tensor(name_b, {numel_b}, bits_b));
    ShardSpec s;
    s.file = "model-big.safetensors";
    s.bytes = build_shard_bytes(tensors, {}, true, &s.header);
    s.data = data_section(tensors);
    return s;
}

// ---- 1 + 2 + 3: the memory-backed parse of the good shard ----

void test_exact_header_and_decode(const ShardSpec& a) {
    std::printf("c3_safetensors_test: exact header parsing, BF16 round-trip, F32 decode\n");
    C3SafetensorsShard shard;
    std::string err;
    const bool parsed = shard.parse_memory(reinterpret_cast<const uint8_t*>(a.bytes.data()),
                                           static_cast<uint64_t>(a.bytes.size()), err);
    check(parsed, "shard A parses from memory" + std::string(err.empty() ? "" : (": " + err)));
    check(shard.tensor_count() == 6, "6 tensors (the 6 header entries)");
    const char* want_names[6] = {
        "backbone.embeddings",    "backbone.layers.0.mixer.in_proj", "test.u8.pad3",
        "backbone.layers.0.norm", "test.scalar.f32",                 "test.empty.bf16",
    };
    bool names_ok = shard.tensor_count() == 6;
    for (size_t k = 0; names_ok && k < 6; ++k) names_ok = shard.tensors()[k].name == want_names[k];
    check(names_ok, "the tensor names come back in header order");
    check(shard.header_json() == a.header, "the parsed header JSON text is byte-exact");
    check(shard.metadata().size() == 2 && shard.metadata()[0].first == "format" &&
              shard.metadata()[0].second == "pt" && shard.metadata()[1].first == "c3_test" &&
              shard.metadata()[1].second == "yes",
          "the __metadata__ pairs come back exactly");
    check(shard.data_bytes() == 77, "the data buffer is 77 bytes (32+18+3+20+4+0)");
    check(shard.find("backbone.norm_f") == nullptr, "a name from another shard is not found");

    struct Want {
        const char* name;
        C3SfDType dtype;
        const char* dtype_name;
        std::vector<uint64_t> shape;
        uint64_t offset, end, numel;
    };
    const Want wants[6] = {
        {"backbone.embeddings", C3SfDType::BF16, "BF16", {4, 4}, 0, 32, 16},
        {"backbone.layers.0.mixer.in_proj", C3SfDType::BF16, "BF16", {9}, 32, 50, 9},
        {"test.u8.pad3", C3SfDType::U8, "U8", {3}, 50, 53, 3},
        {"backbone.layers.0.norm", C3SfDType::F32, "F32", {5}, 53, 73, 5},
        {"test.scalar.f32", C3SfDType::F32, "F32", {}, 73, 77, 1},
        {"test.empty.bf16", C3SfDType::BF16, "BF16", {0}, 77, 77, 0},
    };
    for (const Want& w : wants) {
        const C3TensorInfo* t = shard.find(w.name);
        const bool ok = t && t->dtype == w.dtype && t->dtype_name == w.dtype_name &&
                        t->shape == w.shape && t->offset == w.offset && t->end == w.end &&
                        t->numel == w.numel && t->nbytes() == w.end - w.offset;
        check(ok, std::string(w.name) + ": dtype/shape/offsets/numel exact");
    }

    const uint8_t* view = nullptr;
    uint64_t view_bytes = 0;
    check(shard.tensor_bytes_view("backbone.embeddings", view, view_bytes, err) &&
              view_bytes == 32 && std::memcmp(view, a.data.data(), 32) == 0,
          "the memory view of the embeddings is the written bytes");
    check(!shard.tensor_bytes_view("no.such.tensor", view, view_bytes, err) && !err.empty(),
          "a view of a missing tensor is an error");

    // The empty shard: 8 bytes of length + "{}", zero tensors, zero data.
    C3SafetensorsShard empty;
    const std::string empty_bytes = make_file("{}", "");
    check(empty.parse_memory(reinterpret_cast<const uint8_t*>(empty_bytes.data()),
                             static_cast<uint64_t>(empty_bytes.size()), err) &&
              empty.tensor_count() == 0 && empty.data_bytes() == 0 && empty.metadata().empty(),
          "an empty shard (\"{}\") parses with 0 tensors");
}

void test_bf16_roundtrip(const C3SafetensorsShard& shard) {
    std::printf("c3_safetensors_test: the BF16 -> FP32 bit round-trip\n");
    std::string err;
    std::vector<float> out;
    check(shard.tensor_f32("backbone.embeddings", out, err) && out.size() == 16,
          "the embeddings decode to 16 floats");
    const std::vector<uint16_t> want(std::begin(kRoundtripBits), std::end(kRoundtripBits));
    check_bits(out, want, "every one of the 16 patterns widens to its exact FP32 bits");

    // Named spot checks on top of the bitwise sweep: the float classes a bits-only check
    // cannot name.
    check(std::fpclassify(out[0]) == FP_ZERO && std::fpclassify(out[1]) == FP_ZERO,
          "0x0000 and 0x8000 are both FP_ZERO");
    check(std::signbit(out[1]) && !std::signbit(out[0]), "-0.0 keeps its sign bit");
    check(std::fpclassify(out[2]) == FP_SUBNORMAL && std::fpclassify(out[3]) == FP_SUBNORMAL,
          "0x0001 and 0x007F stay subnormal");
    check(std::fpclassify(out[4]) == FP_NORMAL && bits_of(out[4]) == 0x00800000u,
          "0x0080 is the smallest normal, 2^-126");
    check(std::isfinite(out[10]) && bits_of(out[10]) == 0x7F7F0000u,
          "0x7F7F is the largest finite");
    check(std::isinf(out[11]) && !std::signbit(out[11]), "0x7F80 is +inf");
    check(std::isinf(out[12]) && std::signbit(out[12]), "0xFF80 is -inf");
    check(std::isnan(out[13]) && std::isnan(out[14]) && std::isnan(out[15]) &&
              bits_of(out[13]) == 0x7FC00000u && bits_of(out[14]) == 0x7F810000u &&
              bits_of(out[15]) == 0xFFC10000u,
          "the three NaNs stay NaN with their payloads");
    check(out[6] == 1.0f && out[7] == -1.0f, "1.0 and -1.0 decode exactly");

    check(shard.tensor_f32("backbone.layers.0.mixer.in_proj", out, err) && out.size() == 9,
          "the 9-element in_proj decodes");
    check_bits(out, in_proj_fill(), "the splitmix-filled in_proj widens bitwise exactly");

    check(c3_sf_bf16_bits_to_f32(0x3F80) == 1.0f && c3_sf_bf16_bits_to_f32(0xBF80) == -1.0f &&
              std::isinf(c3_sf_bf16_bits_to_f32(0x7F80)) &&
              std::isnan(c3_sf_bf16_bits_to_f32(0x7FC0)),
          "c3_sf_bf16_bits_to_f32 itself: 1, -1, inf, NaN");
}

void test_f32_and_other_dtypes(const C3SafetensorsShard& shard) {
    std::printf("c3_safetensors_test: the F32 decode, a scalar, an empty tensor, U8 bytes\n");
    std::string err;
    std::vector<float> out;
    check(shard.tensor_f32("backbone.layers.0.norm", out, err) && out.size() == 5,
          "the 5-element F32 norm decodes (it starts at the odd byte 53)");
    check(out.size() == 5 && out[0] == 0.96875f && out[1] == 1.0f && out[2] == 1.03125f &&
              out[3] == 0.9921875f && out[4] == -2.25f && bits_of(out[0]) == 0x3F780000u &&
              bits_of(out[4]) == 0xC0100000u,
          "the F32 values decode bitwise exactly");
    check(shard.tensor_f32("test.scalar.f32", out, err) && out.size() == 1 && out[0] == 7.5f,
          "a scalar (empty shape) decodes to one element");
    check(shard.tensor_f32("test.empty.bf16", out, err) && out.empty(),
          "a 0-element tensor decodes to an empty vector");

    std::vector<uint8_t> bytes;
    check(shard.tensor_bytes("test.u8.pad3", bytes, err) && bytes.size() == 3 &&
              bytes[0] == 0xDE && bytes[1] == 0xAD && bytes[2] == 0xBE,
          "the U8 tensor's raw bytes read back exactly");
    check(!shard.tensor_f32("test.u8.pad3", out, err) && err.find("U8") != std::string::npos,
          "tensor_f32 refuses to cast U8 (the error names the dtype)");
}

// ---- 4: the corruption matrix ----

void test_corrupt_rejections(const ShardSpec& a) {
    std::printf("c3_safetensors_test: bounds-check and corruption rejection\n");
    const std::string good = a.bytes;

    expect_reject(good.substr(0, good.size() - 3),
                  "a file truncated by 3 data bytes is rejected");
    expect_reject(good.substr(0, 7), "a file smaller than the 8-byte header length is rejected");
    const uint64_t h_len = static_cast<uint64_t>(a.header.size());
    expect_reject(good.substr(0, static_cast<size_t>(8 + h_len - 5)),
                  "a file cut inside its header is rejected");

    std::string mutated = good;
    for (int k = 0; k < 8; ++k) mutated[static_cast<size_t>(k)] = '\0';
    expect_reject(mutated, "a header length of 0 is rejected");
    mutated = good;
    for (int k = 0; k < 8; ++k) mutated[static_cast<size_t>(k)] = static_cast<char>(0xFF);
    expect_reject(mutated, "a header length of 0xFFFF'FFFF'FFFF'FFFF is rejected");
    mutated = good;
    for (int k = 0; k < 8; ++k)
        mutated[static_cast<size_t>(k)] =
            static_cast<char>((static_cast<uint64_t>(good.size()) >> (8 * k)) & 0xFFu);
    expect_reject(mutated, "a header length equal to the whole file size is rejected");

    std::string hdr = a.header;
    hdr[hdr.size() - 1] = ']';
    expect_reject(make_file(hdr, a.data), "corrupt header JSON (']' for '}') is rejected");
    hdr = a.header + "x";
    expect_reject(make_file(hdr, a.data), "trailing garbage after the header JSON is rejected");
    hdr = a.header;
    hdr[hdr.size() - 1] = ',';
    hdr += '}';
    expect_reject(make_file(hdr, a.data), "a trailing ',' before '}' is rejected");

    const std::string emb_obj = "{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}";
    auto edited = [&](const std::string& from, const std::string& to, std::string& out_header) {
        std::string h = a.header;
        if (!replace_first(h, from, to)) return false;
        out_header = std::move(h);
        return true;
    };
    const auto reject_edit = [&](const std::string& from, const std::string& to,
                                 const std::string& what) {
        std::string h;
        if (edited(from, to, h))
            expect_reject(make_file(h, a.data), what);
        else
            check(false, "test bug: the edit target is gone (" + what + ")");
    };

    if (edited(emb_obj, "7", hdr))
        expect_reject(make_file(hdr, a.data), "a tensor entry that is not an object is rejected");
    else
        check(false, "test bug: the embeddings entry is not in the header");

    reject_edit("\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}",
                "\"shape\":[4,4],\"data_offsets\":[0,32]}",
                "a tensor entry without \"dtype\" is rejected");
    reject_edit("\"BF16\"", "\"BF32\"", "an unknown dtype (\"BF32\") is rejected");
    reject_edit("\"BF16\"", "\"bf16\"",
                "a lowercase dtype (\"bf16\") is rejected (the format spells them uppercase)");
    reject_edit("\"shape\":[4,4],", "\"shape\":4,", "a shape that is not an array is rejected");
    reject_edit("\"shape\":[4,4]", "\"shape\":[-4,4]", "a negative dimension is rejected");
    reject_edit("\"shape\":[4,4],", "", "a tensor entry without \"shape\" is rejected");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[0,32,33]",
                "a data_offsets of three numbers is rejected");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[-1,31]",
                "a negative data offset is rejected");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[0.5,32]",
                "a fractional data offset is rejected");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[0,5000000000]",
                "an end five billion bytes in is rejected (the buffer is 77 bytes)");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[5,3]",
                "a data range that ends before it starts is rejected");
    reject_edit("\"data_offsets\":[0,32]", "\"data_offsets\":[0,33]",
                "a range whose size disagrees with numel x itemsize is rejected");
    reject_edit("\"data_offsets\":[0,32]", "",
                "a tensor entry without \"data_offsets\" is rejected");
    reject_edit("\"shape\":[4,4]", "\"shape\":[4,5]",
                "a shape whose element count disagrees with the data range is rejected");

    std::vector<TestTensor> dup;
    dup.push_back(u8_tensor("t.a", {4}, {1, 2, 3, 4}));
    dup.push_back(u8_tensor("t.a", {2}, {5, 6}));
    expect_reject(build_shard_bytes(dup, {}, false, nullptr),
                  "two tensors of the same name are rejected");

    // Overlapping ranges: t.b's 8 bytes are declared over t.a's 8 bytes (both entries
    // internally consistent, so only the overlap check can catch it).
    std::vector<TestTensor> overlap;
    overlap.push_back(bf16_tensor("t.a", {4}, {0x3F80, 0x3F81, 0x3F82, 0x3F83}));
    overlap.push_back(u8_tensor("t.b", {8}, {1, 2, 3, 4, 5, 6, 7, 8}));
    std::string overlap_header;
    build_shard_bytes(overlap, {}, false, &overlap_header);
    if (replace_first(overlap_header, "\"data_offsets\":[8,16]", "\"data_offsets\":[0,8]"))
        expect_reject(make_file(overlap_header, data_section(overlap)),
                      "two tensors sharing the same 8 bytes are rejected");
    else
        check(false, "test bug: the overlap edit target is gone");

    std::string bad_meta = a.header;
    if (replace_first(bad_meta, "\"format\":\"pt\"", "\"format\":1"))
        expect_reject(make_file(bad_meta, a.data),
                      "a __metadata__ value that is not a string is rejected");
    else
        check(false, "test bug: the metadata is not in the header");

    // The nesting bomb: 10'000 '[' must trip the depth cap, not the stack.
    expect_reject(make_file(std::string(10000, '['), ""),
                  "a 10'000-deep nesting bomb is rejected (depth cap)");

    // A valid but non-decodable dtype parses (the dtype table is complete); only the decode
    // refuses it.
    TestTensor i64t;
    i64t.name = "x";
    i64t.dtype = "I64";
    i64t.shape = {4};
    i64t.bytes.assign(32, 0);  // 4 elements x 8 B, so the header itself validates
    {
        C3SafetensorsShard shard;
        std::string parse_err;
        const std::string bytes = build_shard_bytes({i64t}, {}, false, nullptr);
        const bool ok = shard.parse_memory(reinterpret_cast<const uint8_t*>(bytes.data()),
                                           static_cast<uint64_t>(bytes.size()), parse_err);
        std::vector<float> out;
        check(ok && !shard.tensor_f32("x", out, parse_err) &&
                  parse_err.find("I64") != std::string::npos,
              "an I64 tensor parses but tensor_f32 refuses it (no silent cast)");
    }
}

// ---- 5: file-backed reads ----

void test_file_backed(const std::string& dir, const ShardSpec& a, const ShardSpec& b,
                      const ShardSpec& big) {
    std::printf("c3_safetensors_test: file-backed parse and reads\n");
    std::string err;
    check(write_file(dir + "/" + a.file, a.bytes) && write_file(dir + "/" + b.file, b.bytes) &&
              write_file(dir + "/" + big.file, big.bytes),
          "the three synthetic shards write to the temp dir");

    C3SafetensorsShard fa, fb, fbig;
    check(fa.parse_file(dir + "/" + a.file, err), "shard A parses from its file");
    check(fb.parse_file(dir + "/" + b.file, err), "shard B parses from its file");
    check(fbig.parse_file(dir + "/" + big.file, err), "the big shard parses from its file");
    check(fa.header_json() == a.header && fa.data_bytes() == 77 && !fa.memory_backed(),
          "the file-backed shard carries the same header and buffer size");

    C3SafetensorsShard ma, mb, mbig;
    check(ma.parse_memory(reinterpret_cast<const uint8_t*>(a.bytes.data()),
                          static_cast<uint64_t>(a.bytes.size()), err),
          "shard A parses from memory (the oracle)");
    check(mb.parse_memory(reinterpret_cast<const uint8_t*>(b.bytes.data()),
                          static_cast<uint64_t>(b.bytes.size()), err),
          "shard B parses from memory (the oracle)");
    check(mbig.parse_memory(reinterpret_cast<const uint8_t*>(big.bytes.data()),
                            static_cast<uint64_t>(big.bytes.size()), err),
          "the big shard parses from memory (the oracle)");

    std::vector<float> via_file, via_memory;
    const char* names_a[3] = {"backbone.embeddings", "backbone.layers.0.mixer.in_proj",
                              "backbone.layers.0.norm"};
    for (const char* n : names_a) {
        check(fa.tensor_f32(n, via_file, err) && ma.tensor_f32(n, via_memory, err) &&
                  via_file.size() == via_memory.size() &&
                  std::memcmp(via_file.data(), via_memory.data(),
                              via_file.size() * sizeof(float)) == 0,
              std::string("file and memory decode of '") + n + "' agree bitwise");
    }
    check(fb.tensor_f32("lm_head", via_file, err) && mb.tensor_f32("lm_head", via_memory, err) &&
              via_file.size() == 16 &&
              std::memcmp(via_file.data(), via_memory.data(), via_file.size() * sizeof(float)) == 0,
          "shard B's lm_head: file and memory decode agree bitwise");
    check(fb.tensor_f32("lm_head", via_file, err) && via_file.size() == 16 &&
              bits_of(via_file[0]) == 0x3F000000u && bits_of(via_file[15]) == 0x3F0F0000u,
          "the lm_head pattern widens bitwise exactly");

    check(fbig.tensor_f32("test.big.65536", via_file, err) &&
              mbig.tensor_f32("test.big.65536", via_memory, err) && via_file.size() == 65536 &&
              std::memcmp(via_file.data(), via_memory.data(), via_file.size() * sizeof(float)) == 0,
          "the 65'536-element tensor (exactly one read chunk) decodes identically both ways");
    check(fbig.tensor_f32("test.big.65537", via_file, err) &&
              mbig.tensor_f32("test.big.65537", via_memory, err) && via_file.size() == 65537 &&
              std::memcmp(via_file.data(), via_memory.data(), via_file.size() * sizeof(float)) == 0,
          "the 65'537-element tensor (two read chunks) decodes identically both ways");

    std::vector<uint8_t> bytes_file, bytes_memory;
    check(fa.tensor_bytes("test.u8.pad3", bytes_file, err) &&
              ma.tensor_bytes("test.u8.pad3", bytes_memory, err) && bytes_file == bytes_memory,
          "the U8 tensor's bytes read back identically from file and memory");
    const uint8_t* view = nullptr;
    uint64_t view_bytes = 0;
    check(!fa.tensor_bytes_view("backbone.embeddings", view, view_bytes, err) && !err.empty(),
          "a memory view of a file-backed shard is refused, not undefined");

    // A file that shrinks after parsing: the header stays valid, the next read must refuse
    // (the scalar is the last 4 data bytes, so 3 cut bytes put its range past EOF).
    check(write_file(dir + "/" + a.file, a.bytes.substr(0, a.bytes.size() - 3)),
          "the test truncates shard A on disk after parsing");
    check(!fa.tensor_f32("test.scalar.f32", via_file, err) && !err.empty(),
          "a read past a shrunken file is a short-read error, not partial data");
    // The sections after this one open shard A through the model: put the good file back.
    check(write_file(dir + "/" + a.file, a.bytes),
          "the good shard A is written back for the later sections");
}

// ---- 6: the index ----

void test_index(const std::string& dir, const std::string& index_text) {
    std::printf("c3_safetensors_test: model.safetensors.index.json\n");
    std::string err;
    C3ShardIndex idx;
    check(idx.parse_text(index_text.data(), index_text.size(), err),
          "the index parses from text");
    check(idx.has_total_size && idx.total_size == 141, "total_size is the exact 141 bytes");
    check(idx.size() == 9, "the weight_map holds 9 entries");
    const char* in_a[6] = {"backbone.embeddings", "backbone.layers.0.mixer.in_proj",
                           "test.u8.pad3", "backbone.layers.0.norm", "test.scalar.f32",
                           "test.empty.bf16"};
    const char* in_b[3] = {"backbone.norm_f", "lm_head", "backbone.layers.0.mixer.conv1d"};
    bool ok = true;
    for (const char* n : in_a) {
        std::string shard;
        ok = ok && idx.find(n, shard) && shard == "model-00001-of-00002.safetensors";
    }
    for (const char* n : in_b) {
        std::string shard;
        ok = ok && idx.find(n, shard) && shard == "model-00002-of-00002.safetensors";
    }
    check(ok, "every entry resolves to the shard file the writer put it in");
    std::string shard;
    check(!idx.has("lm_head2") && !idx.find("lm_head2", shard),
          "a tensor the index does not list is not found");

    C3ShardIndex no_meta;
    const std::string no_meta_text = build_index_text(0, false, {{"t", "s.safetensors"}});
    check(no_meta.parse_text(no_meta_text.data(), no_meta_text.size(), err) &&
              !no_meta.has_total_size && no_meta.total_size == 0 && no_meta.size() == 1,
          "an index without metadata.total_size parses (0, not set)");

    expect_reject_index("{]", "a corrupt index (\"{]\") is rejected");
    expect_reject_index("{}", "an index without a weight_map is rejected");
    expect_reject_index("{\"metadata\":1,\"weight_map\":{\"t\":\"s\"}}",
                        "a non-object metadata is rejected");
    expect_reject_index("{\"metadata\":{\"total_size\":1.5},\"weight_map\":{\"t\":\"s\"}}",
                        "a fractional total_size is rejected");
    expect_reject_index("{\"metadata\":{\"total_size\":12},\"weight_map\":{\"t\":1}}",
                        "a weight_map value that is not a string is rejected");
    expect_reject_index("{\"metadata\":{\"total_size\":12},\"weight_map\":[\"t\"]}",
                        "a weight_map that is not an object is rejected");

    check(write_file(dir + "/model.safetensors.index.json", index_text),
          "the index writes to the temp dir");
    C3ShardIndex from_file;
    check(from_file.parse_file(dir + "/model.safetensors.index.json", err),
          "the index parses from its file");
    check(from_file.size() == idx.size() && from_file.total_size == idx.total_size &&
              from_file.find("lm_head", shard) &&
              shard == "model-00002-of-00002.safetensors",
          "the file-parsed index matches the text-parsed one");
}

// ---- 7: the multi-shard model ----

void test_sharded_model(const std::string& dir) {
    std::printf("c3_safetensors_test: the multi-shard model (lazy shard opens)\n");
    std::string err;
    C3ShardedSafetensors model;
    check(C3ShardedSafetensors::open(dir, "model.safetensors.index.json", model, err),
          "the model opens (the index loads, no shard data yet)");
    check(model.total_size() == 141 && model.has("backbone.embeddings") &&
              !model.has("not.a.tensor"),
          "the model carries the index's total_size and has()");

    const char* f32_names[7] = {"backbone.embeddings",
                                "backbone.layers.0.mixer.in_proj",
                                "backbone.layers.0.norm",
                                "test.scalar.f32",
                                "backbone.norm_f",
                                "lm_head",
                                "backbone.layers.0.mixer.conv1d"};
    const size_t want_sizes[7] = {16, 9, 5, 1, 4, 16, 8};
    for (int k = 0; k < 7; ++k) {
        std::vector<float> out;
        check(model.tensor_f32(f32_names[k], out, err) && out.size() == want_sizes[k],
              std::string("model.tensor_f32('") + f32_names[k] + "') serves " +
                  std::to_string(want_sizes[k]) + " floats");
    }
    for (int k = 0; k < 7; ++k) {
        std::vector<float> first, second;
        const bool ok = model.tensor_f32(f32_names[k], first, err) &&
                        model.tensor_f32(f32_names[k], second, err) &&
                        first.size() == second.size() &&
                        (first.empty() || std::memcmp(first.data(), second.data(),
                                                      first.size() * sizeof(float)) == 0);
        check(ok, std::string("a second decode of '") + f32_names[k] +
                      "' is bitwise identical (memcmp: NaNs compare equal as bits)");
    }
    std::vector<uint8_t> bytes;
    check(model.tensor_bytes("test.u8.pad3", bytes, err) && bytes.size() == 3 &&
              bytes[0] == 0xDE && bytes[1] == 0xAD && bytes[2] == 0xBE,
          "model.tensor_bytes serves the U8 tensor from its shard");
    std::vector<float> out;
    check(model.tensor_f32("test.empty.bf16", out, err) && out.empty(),
          "the empty tensor serves as empty");
    std::string shard_file;
    check(model.shard_of("lm_head", shard_file) &&
              shard_file == "model-00002-of-00002.safetensors",
          "shard_of names the file the index pointed at");

    check(!model.tensor_f32("not.a.tensor", out, err) && err.find("index") != std::string::npos,
          "a tensor missing from the index is an error naming the index");

    // The right tensor, the wrong shard: the index says lm_head lives in shard A.
    const std::string wrong_index =
        build_index_text(141, true, {{"lm_head", "model-00001-of-00002.safetensors"}});
    check(write_file(dir + "/index.wrong-shard.json", wrong_index),
          "the wrong-shard index writes");
    C3ShardedSafetensors wrong;
    check(C3ShardedSafetensors::open(dir, "index.wrong-shard.json", wrong, err),
          "the wrong-shard model opens (the index itself is valid)");
    check(!wrong.tensor_f32("lm_head", out, err) && err.find("lm_head") != std::string::npos,
          "a tensor missing from a present shard is an error naming it");

    const std::string missing_index = build_index_text(8, true, {{"t", "missing.safetensors"}});
    check(write_file(dir + "/index.missing-shard.json", missing_index),
          "the missing-shard index writes");
    C3ShardedSafetensors missing;
    check(C3ShardedSafetensors::open(dir, "index.missing-shard.json", missing, err),
          "the missing-shard model opens (the index itself is valid)");
    check(!missing.tensor_f32("t", out, err) &&
              err.find("missing.safetensors") != std::string::npos,
          "a listed shard file that is not on disk is an error naming the file");

    check(!C3ShardedSafetensors::open(dir, "no_such_index.json", missing, err) && !err.empty(),
          "a missing index file fails open()");
    check(write_file(dir + "/index.corrupt.json", "not json at all") &&
              !C3ShardedSafetensors::open(dir, "index.corrupt.json", missing, err) && !err.empty(),
          "a corrupt index file fails open()");
}

// ---- 8: the real set's shape, shrunk ----

std::string zero_pad4(uint64_t n) {
    std::string s = std::to_string(n);
    while (s.size() < 4) s = "0" + s;
    return s;
}

std::string shard_name(uint64_t ordinal, uint64_t of) {
    return "model-" + zero_pad4(ordinal + 1) + "-of-" + zero_pad4(of) + ".safetensors";
}

void test_thirteen_shard_shape(const std::string& dir) {
    std::printf("c3_safetensors_test: the real set's shape - 13 shards, 6'243 entries\n");
    std::string err;

    // The index shape: 6'243 tensor names spread over 13 shard file names (no files needed to
    // parse it - the lookup is index-driven).
    const char* parts[7] = {"norm",       "mixer.in_proj", "mixer.out_proj", "mixer.conv1d",
                            "mixer.A_log", "mixer.D",      "mixer.dt_bias"};
    std::vector<std::pair<std::string, std::string>> big_map;
    big_map.reserve(6243);
    for (uint64_t layer = 0; layer < 52 && big_map.size() < 6243; ++layer)
        for (int p = 0; p < 7 && big_map.size() < 6243; ++p)
            big_map.emplace_back(
                "backbone.layers." + std::to_string(layer) + "." + parts[p],
                shard_name(big_map.size() * 13 / 6243, 13));
    for (uint64_t layer = 0; big_map.size() < 6243; ++layer)
        for (uint64_t e = 0; e < 128 && big_map.size() < 6243; ++e)
            big_map.emplace_back("backbone.layers." + std::to_string(layer) +
                                     ".mixer.experts." + std::to_string(e) + ".gate_proj",
                                 shard_name(big_map.size() * 13 / 6243, 13));
    check(big_map.size() == 6243, "the synthetic index has exactly 6'243 entries");
    const std::string big_index_text = build_index_text(61859307520ull, true, big_map);
    C3ShardIndex big;
    check(big.parse_text(big_index_text.data(), big_index_text.size(), err),
          "the 6'243-entry index parses");
    check(big.size() == 6243 && big.total_size == 61859307520ull,
          "6'243 entries and the total_size come back");
    const std::vector<std::string> shards = big.shard_files();
    check(shards.size() == 13, "the entries spread over exactly 13 shard file names");
    bool all_thirteen = shards.size() == 13;
    for (uint64_t k = 0; all_thirteen && k < 13; ++k)
        all_thirteen = std::find(shards.begin(), shards.end(), shard_name(k, 13)) != shards.end();
    check(all_thirteen, "all 13 shard file names are present");
    bool every_entry = true;
    std::string shard_file;
    for (const auto& kv : big_map)
        every_entry = every_entry && big.find(kv.first, shard_file) && shard_file == kv.second;
    check(every_entry, "every one of the 6'243 entries resolves to its shard");
    check(big.find("backbone.layers.0.norm", shard_file) && shard_file == shard_name(0, 13) &&
              big.find("backbone.layers.51.mixer.dt_bias", shard_file) &&
              shard_file == shard_name(363 * 13 / 6243, 13) &&
              big.find("backbone.layers.45.mixer.experts.118.gate_proj", shard_file) &&
              shard_file == shard_name(6242 * 13 / 6243, 13),
          "the first, last-base and last-expert entries land where the formula put them");

    check(write_file(dir + "/index.big.json", big_index_text),
          "the big index writes to the temp dir");
    C3ShardIndex big_from_file;
    check(big_from_file.parse_file(dir + "/index.big.json", err) &&
              big_from_file.size() == 6243,
          "the 6'243-entry index parses from its file too");

    // 13 real (tiny) shard files on disk, one tensor each, served through the model.
    const uint64_t kShards = 13;
    std::vector<std::pair<std::string, std::string>> small_map;
    for (uint64_t k = 0; k < kShards; ++k) {
        const std::string file = shard_name(k, kShards);
        std::vector<uint16_t> bits(4);
        for (int e = 0; e < 4; ++e)
            bits[static_cast<size_t>(e)] =
                static_cast<uint16_t>(0x3C00u + k * 16u + static_cast<uint16_t>(e));
        const std::string bytes =
            build_shard_bytes({bf16_tensor("backbone.layers." + std::to_string(k) +
                                               ".mixer.out_proj", {4}, bits)},
                              {}, true, nullptr);
        check(write_file(dir + "/" + file, bytes),
              "shard " + std::to_string(k + 1) + " of 13 writes");
        small_map.emplace_back("backbone.layers." + std::to_string(k) + ".mixer.out_proj", file);
    }
    check(write_file(dir + "/index.13.json", build_index_text(kShards * 8, true, small_map)),
          "the 13-shard index writes");
    C3ShardedSafetensors model;
    check(C3ShardedSafetensors::open(dir, "index.13.json", model, err),
          "the 13-shard model opens");
    bool all_served = true;
    for (uint64_t k = 0; k < kShards; ++k) {
        std::vector<float> out;
        all_served = all_served &&
                     model.tensor_f32(
                         "backbone.layers." + std::to_string(k) + ".mixer.out_proj", out, err) &&
                     out.size() == 4;
    }
    check(all_served, "all 13 lazily-opened shards serve their tensor");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path temp_base = fs::temp_directory_path(ec);
    fs::path temp;
    if (!ec) {
        temp = temp_base / ("c3_safetensors_test_" +
                            std::to_string(std::chrono::steady_clock::now()
                                               .time_since_epoch()
                                               .count()));
        fs::create_directories(temp, ec);
    }
    if (ec) {
        std::printf("c3_safetensors_test: cannot create a temp dir: %s\n", ec.message().c_str());
        return 1;
    }
    struct Clean {
        fs::path p;
        ~Clean() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } clean{temp};

    std::printf("c3_safetensors_test\n");

    const ShardSpec a = make_shard_a();
    const ShardSpec b = make_shard_b();
    const ShardSpec big = make_shard_big(65536, 65537, "test.big.65536", "test.big.65537");

    C3SafetensorsShard mem_a;
    std::string err;
    if (!mem_a.parse_memory(reinterpret_cast<const uint8_t*>(a.bytes.data()),
                            static_cast<uint64_t>(a.bytes.size()), err)) {
        std::printf("c3_safetensors_test: the good shard does not parse (%s) - aborting\n",
                    err.c_str());
        return 1;
    }

    const std::string index_text = build_index_text(
        141, true,
        {{"backbone.embeddings", a.file},
         {"backbone.layers.0.mixer.in_proj", a.file},
         {"test.u8.pad3", a.file},
         {"backbone.layers.0.norm", a.file},
         {"test.scalar.f32", a.file},
         {"test.empty.bf16", a.file},
         {"backbone.norm_f", b.file},
         {"lm_head", b.file},
         {"backbone.layers.0.mixer.conv1d", b.file}});

    test_exact_header_and_decode(a);
    test_bf16_roundtrip(mem_a);
    test_f32_and_other_dtypes(mem_a);
    test_corrupt_rejections(a);
    test_file_backed(temp.string(), a, b, big);
    test_index(temp.string(), index_text);
    test_sharded_model(temp.string());
    test_thirteen_shard_shape(temp.string());

    std::printf("c3_safetensors_test: %d checks, %d failure(s) - %s\n", g_checks, g_failures,
                g_failures ? "FAIL" : "all checks passed");
    return g_failures ? 1 : 0;
}
