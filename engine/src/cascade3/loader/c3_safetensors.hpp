// engine/src/cascade3/loader/c3_safetensors.hpp - the Cascade-3 safetensors shard reader:
// the 8-byte little-endian header length, the JSON header (parsed by a minimal std-only JSON
// reader built for exactly this shape), the per-tensor dtype / shape / data_offsets with
// bounds checks against the file size, the BF16 -> FP32 decode, and the multi-shard
// model.safetensors.index.json lookup.
//
// Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe) ships 13 BF16 safetensors shards - 6'243
// tensors under backbone.layers.N.mixer.*, backbone.layers.N.norm, backbone.embeddings,
// backbone.norm_f and lm_head - plus model.safetensors.index.json.  This header reads that
// layout with no engine, no GPU, no download and no JSON dependency: header-only, std-only,
// CPU-only, and it touches nothing outside this directory (no sibling cascade3/ tree includes
// it yet).  Builds standalone (see CMakeLists.txt beside this file; the test writes its own
// tiny synthetic shards, so no real weights are needed anywhere):
//
//   cmake -S engine/src/cascade3/loader -B build-cascade3-loader
//   cmake --build build-cascade3-loader -j
//   ctest --test-dir build-cascade3-loader --output-on-failure
//
// The file format (safetensors): the first 8 bytes are the header length N as a little-endian
// uint64, the next N bytes are one JSON object (tensor name -> {"dtype", "shape",
// "data_offsets"}, plus an optional "__metadata__" object of strings), and the rest is the
// data buffer; a tensor's data_offsets are byte offsets into that buffer, whose first byte
// sits at file position 8 + N.  The reader never loads a whole shard: a file-backed shard
// parses and validates the header, then reads one tensor's bytes on demand (seek + read
// through std::ifstream); parse_memory validates the same way for a file image the caller
// already holds and hands out views into it.
//
// Every parse is strict, so a truncated or corrupt file fails with a message instead of
// reading out of range:
//   - the file is at least 8 bytes, and 8 + N is within it;
//   - the header is strict JSON (no comments, no trailing commas, no duplicate keys, no raw
//     control characters, nesting capped, integer tokens kept exact in a uint64);
//   - the top level is an object; a tensor entry is an object with a known dtype, a shape of
//     non-negative integers and a two-number data_offsets (unknown extra keys in an entry are
//     tolerated);
//   - element count x dtype size == end - begin exactly; end is within the data buffer; no two
//     tensors overlap the buffer;
//   - "__metadata__", when present, maps strings to strings.
//
// The decode side: BF16 -> FP32 is exact for every bit pattern (the 16 bits are FP32's sign,
// exponent and mantissa top, so widening is a left shift by 16) - 0, -0, subnormals, the
// smallest normal, inf, -inf and NaN (payload kept) all decode bitwise exactly; F32 tensors
// decode as an endian-explicit copy.  Every dtype of the format parses and sizes (the table is
// complete), but tensor_f32() decodes BF16 and F32 only - anything else is an error, not a
// silent cast.  Other decodes arrive with the tickets that need them.
//
// Multi-shard: model.safetensors.index.json is {"metadata": {"total_size": N}, "weight_map":
// {tensor name -> shard file name}}.  C3ShardedSafetensors opens the index, then opens each
// shard file lazily on first use and serves tensor_f32() / tensor_bytes() across shards.
//
// Little-endian: safetensors stores numbers little-endian, and every read here assembles from
// bytes, so it is correct on any host - but no big-endian host is a supported target today.
// One shard serves one caller at a time; its reads share one std::ifstream.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::cascade3::loader {

// ---- dtypes ----
//
// The complete safetensors dtype set, in the size order of the format's table.

enum class C3SfDType : uint8_t {
    BOOL, U8, I8, F8_E5M2, F8_E4M3, I16, U16, F16, BF16, I32, U32, F32, I64, U64, F64, UNKNOWN
};

inline uint32_t c3_sf_dtype_size(C3SfDType d) {
    switch (d) {
        case C3SfDType::BOOL: case C3SfDType::U8: case C3SfDType::I8:
        case C3SfDType::F8_E5M2: case C3SfDType::F8_E4M3:
            return 1;
        case C3SfDType::I16: case C3SfDType::U16: case C3SfDType::F16: case C3SfDType::BF16:
            return 2;
        case C3SfDType::I32: case C3SfDType::U32: case C3SfDType::F32:
            return 4;
        case C3SfDType::I64: case C3SfDType::U64: case C3SfDType::F64:
            return 8;
        case C3SfDType::UNKNOWN:
            break;
    }
    return 0;
}

inline bool c3_sf_dtype_from_string(const std::string& s, C3SfDType& out) {
    if (s == "BOOL") out = C3SfDType::BOOL;
    else if (s == "U8") out = C3SfDType::U8;
    else if (s == "I8") out = C3SfDType::I8;
    else if (s == "F8_E5M2") out = C3SfDType::F8_E5M2;
    else if (s == "F8_E4M3") out = C3SfDType::F8_E4M3;
    else if (s == "I16") out = C3SfDType::I16;
    else if (s == "U16") out = C3SfDType::U16;
    else if (s == "F16") out = C3SfDType::F16;
    else if (s == "BF16") out = C3SfDType::BF16;
    else if (s == "I32") out = C3SfDType::I32;
    else if (s == "U32") out = C3SfDType::U32;
    else if (s == "F32") out = C3SfDType::F32;
    else if (s == "I64") out = C3SfDType::I64;
    else if (s == "U64") out = C3SfDType::U64;
    else if (s == "F64") out = C3SfDType::F64;
    else return false;
    return true;
}

inline const char* c3_sf_dtype_name(C3SfDType d) {
    switch (d) {
        case C3SfDType::BOOL: return "BOOL";
        case C3SfDType::U8: return "U8";
        case C3SfDType::I8: return "I8";
        case C3SfDType::F8_E5M2: return "F8_E5M2";
        case C3SfDType::F8_E4M3: return "F8_E4M3";
        case C3SfDType::I16: return "I16";
        case C3SfDType::U16: return "U16";
        case C3SfDType::F16: return "F16";
        case C3SfDType::BF16: return "BF16";
        case C3SfDType::I32: return "I32";
        case C3SfDType::U32: return "U32";
        case C3SfDType::F32: return "F32";
        case C3SfDType::I64: return "I64";
        case C3SfDType::U64: return "U64";
        case C3SfDType::F64: return "F64";
        case C3SfDType::UNKNOWN: break;
    }
    return "UNKNOWN";
}

// ---- BF16 -> FP32 ----
//
// BF16 is FP32's top half: sign, 8 exponent bits and the mantissa's top 7.  Widening is the
// 16-bit left shift, and it is exact for every bit pattern: 0 stays 0, -0 keeps its sign,
// subnormals stay subnormal, 0x0080 is the smallest normal (2^-126), 0x7F7F the largest
// finite, inf stays inf, and a NaN keeps its payload (quiet bit included).

inline uint16_t c3_sf_le_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline float c3_sf_bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// Two little-endian bytes of BF16 -> FP32.
inline float c3_sf_le_bf16_to_f32(const uint8_t* p) {
    return c3_sf_bf16_bits_to_f32(c3_sf_le_u16(p));
}

// Four little-endian bytes of F32 -> FP32 (an endian-explicit copy).
inline float c3_sf_le_f32(const uint8_t* p) {
    const uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                       (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// ---- the minimal JSON reader ----
//
// Just wide enough for a safetensors header and a model.safetensors.index.json, and strict
// about everything such a header does not need.  Objects, arrays, strings (escapes including
// \uXXXX, surrogate pairs encoded to UTF-8), numbers (integer tokens kept exact in a uint64),
// booleans and null.  No comments, no trailing commas, no duplicate keys, no raw control
// characters, nesting capped.  Every failure says the byte it stopped at.

namespace detail {

inline void utf8_encode(uint32_t cp, std::string& out) {
    if (cp < 0x80u) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800u) {
        out += static_cast<char>(0xC0u | (cp >> 6));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        out += static_cast<char>(0xE0u | (cp >> 12));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else {
        out += static_cast<char>(0xF0u | (cp >> 18));
        out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    }
}

struct JValue {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;         // the value of every Number (integers included)
    bool is_integer = false;     // the token was integer syntax (no '.', 'e')
    uint64_t integer = 0;        // the value when integer_exact
    bool integer_exact = false;  // an integer token that fits uint64 without loss
    std::string string;
    std::vector<JValue> array;
    std::vector<std::pair<std::string, JValue>> object;  // in document order

    const JValue* find(const char* key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : object)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

constexpr int kJsonMaxDepth = 128;

struct JParser {
    const char* s = nullptr;
    size_t n = 0;
    size_t i = 0;
    int depth = 0;
    std::string err;

    bool fail(const std::string& what) {
        err = "at byte " + std::to_string(i) + ": " + what;
        return false;
    }
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }
    void skip_ws() {
        while (i < n) {
            const char c = s[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i;
            else break;
        }
    }
    bool literal(const char* word, size_t len) {
        if (n - i < len || std::memcmp(s + i, word, len) != 0) return false;
        i += len;
        return true;
    }

    bool parse(JValue& out) {
        if (!parse_value(out)) return false;
        skip_ws();
        if (i != n) return fail("trailing bytes after the JSON value");
        return true;
    }

    bool parse_value(JValue& v) {
        skip_ws();
        if (i >= n) return fail("the input ends where a JSON value should start");
        const char c = s[i];
        switch (c) {
            case '{': return parse_object(v);
            case '[': return parse_array(v);
            case '"':
                v = JValue{};
                v.kind = JValue::Kind::String;
                return parse_string(v.string);
            case 't':
                if (!literal("true", 4)) return fail("a bare word that is not true, false or null");
                v = JValue{};
                v.kind = JValue::Kind::Bool;
                v.boolean = true;
                return true;
            case 'f':
                if (!literal("false", 5)) return fail("a bare word that is not true, false or null");
                v = JValue{};
                v.kind = JValue::Kind::Bool;
                v.boolean = false;
                return true;
            case 'n':
                if (!literal("null", 4)) return fail("a bare word that is not true, false or null");
                v = JValue{};
                v.kind = JValue::Kind::Null;
                return true;
            default:
                if (c == '-' || is_digit(c)) return parse_number(v);
                return fail("unexpected character (byte " +
                            std::to_string(static_cast<int>(static_cast<unsigned char>(c))) + ")");
        }
    }

    bool parse_object(JValue& v) {
        if (++depth > kJsonMaxDepth) {
            --depth;
            return fail("the JSON nests deeper than " + std::to_string(kJsonMaxDepth));
        }
        ++i;  // '{'
        v = JValue{};
        v.kind = JValue::Kind::Object;
        std::unordered_set<std::string> keys;
        skip_ws();
        if (i < n && s[i] == '}') {
            ++i;
            --depth;
            return true;
        }
        while (true) {
            skip_ws();
            if (i >= n || s[i] != '"') {
                --depth;
                return fail("an object key must be a string");
            }
            std::string key;
            if (!parse_string(key)) {
                --depth;
                return false;
            }
            if (!keys.insert(key).second) {
                --depth;
                return fail("duplicate key \"" + key + "\"");
            }
            skip_ws();
            if (i >= n || s[i] != ':') {
                --depth;
                return fail("expected ':' after the key \"" + key + "\"");
            }
            ++i;
            JValue value;
            if (!parse_value(value)) {
                --depth;
                return false;
            }
            v.object.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (i < n && s[i] == ',') {
                ++i;
                continue;
            }
            if (i < n && s[i] == '}') {
                ++i;
                --depth;
                return true;
            }
            --depth;
            return fail("expected ',' or '}' in the object");
        }
    }

    bool parse_array(JValue& v) {
        if (++depth > kJsonMaxDepth) {
            --depth;
            return fail("the JSON nests deeper than " + std::to_string(kJsonMaxDepth));
        }
        ++i;  // '['
        v = JValue{};
        v.kind = JValue::Kind::Array;
        skip_ws();
        if (i < n && s[i] == ']') {
            ++i;
            --depth;
            return true;
        }
        while (true) {
            skip_ws();
            if (i < n && s[i] == ']') {
                --depth;
                return fail("a trailing ',' before ']'");
            }
            JValue item;
            if (!parse_value(item)) {
                --depth;
                return false;
            }
            v.array.push_back(std::move(item));
            skip_ws();
            if (i < n && s[i] == ',') {
                ++i;
                continue;
            }
            if (i < n && s[i] == ']') {
                ++i;
                --depth;
                return true;
            }
            --depth;
            return fail("expected ',' or ']' in the array");
        }
    }

    bool parse_string(std::string& out) {
        ++i;  // the opening quote (the caller checked it)
        out.clear();
        while (true) {
            if (i >= n) return fail("the string runs past the end of the input");
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '"') {
                ++i;
                return true;
            }
            if (c == '\\') {
                ++i;
                if (i >= n) return fail("the string ends inside an escape");
                const char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        // Written only when parse_hex4 succeeds; the init keeps g++ 13's
                        // -Wmaybe-uninitialized (seen under CUDA 13.0) quiet.
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (n - i < 2 || s[i] != '\\' || s[i + 1] != 'u')
                                return fail("a high surrogate without the low surrogate after it");
                            i += 2;
                            uint32_t lo;
                            if (!parse_hex4(lo)) return false;
                            if (lo < 0xDC00u || lo > 0xDFFFu)
                                return fail("the low surrogate is out of range");
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail("a lone low surrogate");
                        }
                        utf8_encode(cp, out);
                        break;
                    }
                    default:
                        return fail("unknown string escape");
                }
                continue;
            }
            if (c < 0x20u) return fail("a raw control character inside a string");
            out += static_cast<char>(c);
            ++i;
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (n - i < 4) return fail("a \\u escape needs 4 hex digits");
        uint32_t v = 0;
        for (size_t k = 0; k < 4; ++k) {
            const char h = s[i + k];
            uint32_t d;
            if (h >= '0' && h <= '9') d = static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') d = static_cast<uint32_t>(h - 'a') + 10u;
            else if (h >= 'A' && h <= 'F') d = static_cast<uint32_t>(h - 'A') + 10u;
            else return fail("a \\u escape needs 4 hex digits");
            v = (v << 4) | d;
        }
        i += 4;
        out = v;
        return true;
    }

    bool parse_number(JValue& v) {
        const size_t start = i;
        if (s[i] == '-') ++i;
        if (i >= n || !is_digit(s[i])) return fail("a number needs a digit");
        if (s[i] == '0') {
            ++i;
        } else {
            while (i < n && is_digit(s[i])) ++i;
        }
        bool is_int = true;
        if (i < n && s[i] == '.') {
            is_int = false;
            ++i;
            if (i >= n || !is_digit(s[i])) return fail("a '.' needs digits after it");
            while (i < n && is_digit(s[i])) ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            is_int = false;
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= n || !is_digit(s[i])) return fail("an exponent needs digits after it");
            while (i < n && is_digit(s[i])) ++i;
        }
        const std::string token(s + start, i - start);
        v = JValue{};
        v.kind = JValue::Kind::Number;
        v.is_integer = is_int;
        v.number = std::strtod(token.c_str(), nullptr);
        if (is_int) {
            if (token[0] == '-') {
                v.integer_exact = false;  // negative: never a valid uint64 offset or dimension
            } else {
                uint64_t acc = 0;
                bool overflow = false;
                for (const char c : token) {
                    const uint64_t d = static_cast<uint64_t>(c - '0');
                    if (acc > ((std::numeric_limits<uint64_t>::max)() - d) / 10u) {
                        overflow = true;
                        break;
                    }
                    acc = acc * 10u + d;
                }
                if (!overflow) {
                    v.integer = acc;
                    v.integer_exact = true;
                }
            }
        }
        return true;
    }
};

inline bool json_parse(const char* s, size_t n, JValue& out, std::string& err) {
    JParser p;
    p.s = s;
    p.n = n;
    if (!p.parse(out)) {
        err = std::move(p.err);
        return false;
    }
    return true;
}

}  // namespace detail

// The JSON value must be an integer token that names an exact uint64: a negative, fractional
// or overflowing number is rejected (data offsets and dimensions are never any of those).
inline bool json_as_u64(const detail::JValue& v, uint64_t& out) {
    if (v.kind != detail::JValue::Kind::Number || !v.is_integer || !v.integer_exact) return false;
    out = v.integer;
    return true;
}

// ---- one tensor's header entry ----

struct C3TensorInfo {
    C3SfDType dtype = C3SfDType::UNKNOWN;
    std::string dtype_name;       // as the header spells it, e.g. "BF16"
    std::vector<uint64_t> shape;  // one uint64 per dimension (may be empty: a scalar)
    uint64_t offset = 0;          // first byte in the data buffer (file position 8 + header_len + offset)
    uint64_t end = 0;             // one past the last byte
    uint64_t numel = 0;           // the product of the shape
    uint64_t nbytes() const { return end - offset; }
};

// ---- one shard ----
//
// A parsed safetensors file: the header validated against the file size, the tensors listed in
// header order, and reads of single tensors.  Memory-backed (parse_memory: reads are views)
// or file-backed (parse_file: reads seek through the open std::ifstream).

struct C3SafetensorsShard {
    struct Entry {
        std::string name;
        C3TensorInfo info;
    };

    // -- parse --
    //
    // The whole file image already in memory (the test's synthetic shards; a caller that read
    // or mapped the file itself).  The buffer must outlive the shard: tensor_bytes_view()
    // points into it.
    bool parse_memory(const uint8_t* data, uint64_t size, std::string& err) {
        *this = C3SafetensorsShard{};
        if (size < 8) {
            err = "the file is " + std::to_string(size) +
                  " bytes, smaller than the 8-byte header length";
            return false;
        }
        const uint64_t h_len = le_u64(data);
        if (h_len == 0) {
            err = "the header length is 0 (an empty header is 2 bytes, \"{}\")";
            return false;
        }
        if (h_len > size - 8) {
            err = "the header length " + std::to_string(h_len) + " runs past the end of the " +
                  std::to_string(size) + "-byte file";
            return false;
        }
        header_.assign(reinterpret_cast<const char*>(data + 8), static_cast<size_t>(h_len));
        data_ = data;
        data_start_ = 8 + h_len;
        buffer_size_ = size - 8 - h_len;
        return parse_header(header_, buffer_size_, err);
    }

    // A file on disk: parses and validates the header, keeps the file open for the reads
    // below.  A failed parse leaves only an empty shell behind.
    bool parse_file(const std::string& path, std::string& err) {
        *this = C3SafetensorsShard{};
        path_ = path;
        file_.clear();
        file_.open(path, std::ios::in | std::ios::binary);
        if (!file_.is_open()) {
            err = "cannot open '" + path + "'";
            return false;
        }
        file_.seekg(0, std::ios::end);
        const std::streamoff end_pos = file_.tellg();
        if (end_pos < 0) {
            err = "cannot size '" + path + "'";
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        file_.clear();
        file_.seekg(0, std::ios::beg);
        uint8_t len_bytes[8];
        if (!file_.read(reinterpret_cast<char*>(len_bytes), 8)) {
            err = "'" + path + "' is smaller than the 8-byte header length";
            file_.clear();
            return false;
        }
        const uint64_t h_len = le_u64(len_bytes);
        if (h_len == 0) {
            err = "'" + path + "': the header length is 0";
            return false;
        }
        if (h_len > file_size - 8) {
            err = "'" + path + "': the header length " + std::to_string(h_len) +
                  " runs past the end of the " + std::to_string(file_size) + "-byte file";
            return false;
        }
        header_.resize(static_cast<size_t>(h_len));
        file_.read(header_.data(), static_cast<std::streamsize>(h_len));
        if (!file_ || file_.gcount() != static_cast<std::streamsize>(h_len)) {
            err = "'" + path + "': the file ends inside its " + std::to_string(h_len) +
                  "-byte header";
            file_.clear();
            return false;
        }
        data_start_ = 8 + h_len;
        buffer_size_ = file_size - 8 - h_len;
        return parse_header(header_, buffer_size_, err);
    }

    // -- lookups --

    size_t tensor_count() const { return entries_.size(); }
    const std::vector<Entry>& tensors() const { return entries_; }  // in header order
    const C3TensorInfo* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second].info;
    }
    bool has(const std::string& name) const { return find(name) != nullptr; }
    uint64_t data_bytes() const { return buffer_size_; }
    const std::string& header_json() const { return header_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return metadata_; }
    const std::string& path() const { return path_; }
    bool memory_backed() const { return data_ != nullptr; }

    // -- reads --

    // The tensor's raw bytes, little-endian as stored (a copy; empty for an empty tensor).
    bool tensor_bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        out.clear();
        const C3TensorInfo* t = find(name);
        if (!t) {
            err = "no tensor named '" + name + "' in this shard";
            return false;
        }
        const uint64_t bytes = t->nbytes();
        out.resize(static_cast<size_t>(bytes));
        if (bytes == 0) return true;
        if (data_) {
            std::memcpy(out.data(), data_ + data_start_ + t->offset, static_cast<size_t>(bytes));
            return true;
        }
        return read_at(data_start_ + t->offset, out.data(), bytes, err);
    }

    // A view of the raw bytes (memory-backed shards only; valid while the buffer lives).
    bool tensor_bytes_view(const std::string& name, const uint8_t*& ptr, uint64_t& bytes,
                           std::string& err) const {
        const C3TensorInfo* t = find(name);
        if (!t) {
            err = "no tensor named '" + name + "' in this shard";
            return false;
        }
        if (!data_) {
            err = "tensor_bytes_view needs a memory-backed shard (parse_memory)";
            return false;
        }
        ptr = data_ + data_start_ + t->offset;
        bytes = t->nbytes();
        return true;
    }

    // BF16 and F32 tensors -> FP32: exact for BF16 (the bits widen), an endian-explicit copy
    // for F32.  Any other dtype is an error, not a silent cast.
    bool tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        out.clear();
        const C3TensorInfo* t = find(name);
        if (!t) {
            err = "no tensor named '" + name + "' in this shard";
            return false;
        }
        if (t->dtype != C3SfDType::BF16 && t->dtype != C3SfDType::F32) {
            err = "tensor '" + name + "' is " + t->dtype_name +
                  "; tensor_f32 decodes BF16 and F32 only";
            return false;
        }
        out.resize(static_cast<size_t>(t->numel));
        if (t->numel == 0) return true;
        const uint32_t itemsize = c3_sf_dtype_size(t->dtype);
        if (data_) {
            const uint8_t* p = data_ + data_start_ + t->offset;
            if (t->dtype == C3SfDType::BF16) {
                for (uint64_t e = 0; e < t->numel; ++e)
                    out[static_cast<size_t>(e)] = c3_sf_le_bf16_to_f32(p + e * 2u);
            } else {
                for (uint64_t e = 0; e < t->numel; ++e)
                    out[static_cast<size_t>(e)] = c3_sf_le_f32(p + e * 4u);
            }
            return true;
        }
        // File-backed: chunked reads, so a big tensor never holds its raw bytes and its floats
        // at full size at the same time.
        constexpr uint64_t kChunkElems = 1u << 16;  // 64 Ki elements per read
        std::vector<uint8_t> scratch(static_cast<size_t>(kChunkElems * itemsize));
        uint64_t done = 0;
        while (done < t->numel) {
            const uint64_t take = (t->numel - done) < kChunkElems ? (t->numel - done) : kChunkElems;
            if (!read_at(data_start_ + t->offset + done * itemsize, scratch.data(),
                         take * itemsize, err))
                return false;
            const uint8_t* p = scratch.data();
            if (t->dtype == C3SfDType::BF16) {
                for (uint64_t k = 0; k < take; ++k)
                    out[static_cast<size_t>(done + k)] = c3_sf_le_bf16_to_f32(p + k * 2u);
            } else {
                for (uint64_t k = 0; k < take; ++k)
                    out[static_cast<size_t>(done + k)] = c3_sf_le_f32(p + k * 4u);
            }
            done += take;
        }
        return true;
    }

  private:
    static uint64_t le_u64(const uint8_t* p) {
        uint64_t v = 0;
        for (int k = 7; k >= 0; --k)
            v = (v << 8) | static_cast<uint64_t>(p[k]);
        return v;
    }

    // The shared validation core: the header JSON of a shard whose data buffer is buffer_size
    // bytes.  On success the entries, the by-name index and the metadata are filled.
    bool parse_header(const std::string& header_text, uint64_t buffer_size, std::string& err) {
        detail::JValue root;
        if (!detail::json_parse(header_text.data(), header_text.size(), root, err)) {
            err = "the header JSON does not parse (" + err + ")";
            return false;
        }
        if (root.kind != detail::JValue::Kind::Object) {
            err = "the header is not a JSON object";
            return false;
        }
        if (const detail::JValue* meta = root.find("__metadata__")) {
            if (meta->kind != detail::JValue::Kind::Object) {
                err = "\"__metadata__\" is not a JSON object";
                return false;
            }
            for (const auto& kv : meta->object) {
                if (kv.second.kind != detail::JValue::Kind::String) {
                    err = "\"__metadata__\" value \"" + kv.first + "\" is not a string";
                    return false;
                }
                metadata_.emplace_back(kv.first, kv.second.string);
            }
        }
        for (const auto& kv : root.object) {
            if (kv.first == "__metadata__") continue;
            const std::string& name = kv.first;
            const detail::JValue& entry = kv.second;
            C3TensorInfo info;
            if (entry.kind != detail::JValue::Kind::Object) {
                err = "tensor '" + name + "': the entry is not a JSON object";
                return false;
            }
            const detail::JValue* dtype = entry.find("dtype");
            if (!dtype || dtype->kind != detail::JValue::Kind::String) {
                err = "tensor '" + name + "': no \"dtype\" string";
                return false;
            }
            info.dtype_name = dtype->string;
            if (!c3_sf_dtype_from_string(dtype->string, info.dtype)) {
                err = "tensor '" + name + "': unknown dtype \"" + dtype->string + "\"";
                return false;
            }
            const uint64_t itemsize = c3_sf_dtype_size(info.dtype);
            const detail::JValue* shape = entry.find("shape");
            if (!shape || shape->kind != detail::JValue::Kind::Array) {
                err = "tensor '" + name + "': no \"shape\" array";
                return false;
            }
            info.shape.reserve(shape->array.size());
            uint64_t numel = 1;
            bool numel_overflow = false;
            for (const detail::JValue& dim : shape->array) {
                uint64_t d;
                if (!json_as_u64(dim, d)) {
                    err = "tensor '" + name +
                          "': the shape holds something that is not a non-negative integer";
                    return false;
                }
                if (!numel_overflow && d != 0 &&
                    numel > (std::numeric_limits<uint64_t>::max)() / d)
                    numel_overflow = true;
                if (!numel_overflow) numel *= d;
                info.shape.push_back(d);
            }
            if (numel_overflow) {
                err = "tensor '" + name + "': the shape's product overflows uint64";
                return false;
            }
            info.numel = numel;
            const detail::JValue* offs = entry.find("data_offsets");
            if (!offs || offs->kind != detail::JValue::Kind::Array || offs->array.size() != 2) {
                err = "tensor '" + name + "': \"data_offsets\" is not an array of two integers";
                return false;
            }
            if (!json_as_u64(offs->array[0], info.offset) ||
                !json_as_u64(offs->array[1], info.end)) {
                err = "tensor '" + name +
                      "': \"data_offsets\" holds something that is not a non-negative integer";
                return false;
            }
            if (info.offset > info.end) {
                err = "tensor '" + name + "': the data range ends at byte " +
                      std::to_string(info.end) + ", before its start at " +
                      std::to_string(info.offset);
                return false;
            }
            if (info.end > buffer_size) {
                err = "tensor '" + name + "': the data range [" + std::to_string(info.offset) +
                      ", " + std::to_string(info.end) + ") runs past the end of the " +
                      std::to_string(buffer_size) + "-byte data buffer";
                return false;
            }
            if (numel > (std::numeric_limits<uint64_t>::max)() / itemsize ||
                numel * itemsize != info.end - info.offset) {
                err = "tensor '" + name + "': " + std::to_string(numel) + " elements x " +
                      std::to_string(itemsize) + " B is not the " +
                      std::to_string(info.end - info.offset) + " B the data range holds";
                return false;
            }
            if (!by_name_.emplace(name, entries_.size()).second) {
                err = "duplicate tensor name '" + name + "'";
                return false;
            }
            entries_.push_back(Entry{name, std::move(info)});
        }
        // No two tensors share a byte (empty ranges occupy nothing).
        std::vector<std::pair<uint64_t, uint64_t>> ranges;  // (offset, end), non-empty only
        ranges.reserve(entries_.size());
        for (const Entry& e : entries_)
            if (e.info.end > e.info.offset) ranges.emplace_back(e.info.offset, e.info.end);
        std::sort(ranges.begin(), ranges.end());
        for (size_t k = 1; k < ranges.size(); ++k) {
            if (ranges[k].first < ranges[k - 1].second) {
                err = "two tensors overlap the data buffer (one starts at byte " +
                      std::to_string(ranges[k].first) + " before another ends at byte " +
                      std::to_string(ranges[k - 1].second) + ")";
                return false;
            }
        }
        return true;
    }

    bool read_at(uint64_t file_offset, uint8_t* dst, uint64_t bytes, std::string& err) const {
        if (!file_.is_open()) {
            err = "the shard file is not open";
            return false;
        }
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
        if (!file_) {
            err = "cannot seek to file position " + std::to_string(file_offset);
            return false;
        }
        if (bytes == 0) return true;
        file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!file_ || file_.gcount() != static_cast<std::streamsize>(bytes)) {
            err = "short read at file position " + std::to_string(file_offset) + " (" +
                  std::to_string(static_cast<uint64_t>(file_.gcount())) + " of " +
                  std::to_string(bytes) + " bytes)";
            file_.clear();
            return false;
        }
        return true;
    }

    std::vector<Entry> entries_;
    std::unordered_map<std::string, size_t> by_name_;
    std::vector<std::pair<std::string, std::string>> metadata_;
    std::string header_;
    std::string path_;
    uint64_t buffer_size_ = 0;  // data bytes: file size - 8 - header length
    uint64_t data_start_ = 0;   // file position of the buffer's first byte (8 + header length)
    const uint8_t* data_ = nullptr;  // memory-backed
    mutable std::ifstream file_;     // file-backed reads
};

// ---- model.safetensors.index.json ----

struct C3ShardIndex {
    // {"metadata": {"total_size": N}, "weight_map": {tensor name -> shard file name}}
    bool parse_text(const char* text, size_t bytes, std::string& err) {
        weight_map_.clear();
        total_size = 0;
        has_total_size = false;
        detail::JValue root;
        if (!detail::json_parse(text, bytes, root, err)) {
            err = "the index JSON does not parse (" + err + ")";
            return false;
        }
        if (root.kind != detail::JValue::Kind::Object) {
            err = "the index is not a JSON object";
            return false;
        }
        if (const detail::JValue* md = root.find("metadata")) {
            if (md->kind != detail::JValue::Kind::Object) {
                err = "\"metadata\" is not a JSON object";
                return false;
            }
            if (const detail::JValue* ts = md->find("total_size")) {
                if (!json_as_u64(*ts, total_size)) {
                    err = "\"metadata.total_size\" is not a non-negative integer";
                    return false;
                }
                has_total_size = true;
            }
        }
        const detail::JValue* wm = root.find("weight_map");
        if (!wm || wm->kind != detail::JValue::Kind::Object) {
            err = "the index has no \"weight_map\" object";
            return false;
        }
        for (const auto& kv : wm->object) {
            if (kv.second.kind != detail::JValue::Kind::String) {
                err = "weight_map[\"" + kv.first + "\"] is not a string (a shard file name)";
                return false;
            }
            weight_map_.emplace(kv.first, kv.second.string);
        }
        return true;
    }

    bool parse_file(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::in | std::ios::binary);
        if (!f.is_open()) {
            err = "cannot open '" + path + "'";
            return false;
        }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return parse_text(text.data(), text.size(), err);
    }

    bool has(const std::string& tensor) const { return weight_map_.count(tensor) != 0; }
    // The shard file name that holds the tensor (false when the index does not list it).
    bool find(const std::string& tensor, std::string& shard_file) const {
        const auto it = weight_map_.find(tensor);
        if (it == weight_map_.end()) return false;
        shard_file = it->second;
        return true;
    }
    const std::unordered_map<std::string, std::string>& weight_map() const { return weight_map_; }
    size_t size() const { return weight_map_.size(); }
    // The distinct shard file names the map points at (first-seen order).
    std::vector<std::string> shard_files() const {
        std::vector<std::string> out;
        std::unordered_set<std::string> seen;
        for (const auto& kv : weight_map_)
            if (seen.insert(kv.second).second) out.push_back(kv.second);
        return out;
    }

    uint64_t total_size = 0;  // metadata.total_size (0 when the index has none)
    bool has_total_size = false;

  private:
    std::unordered_map<std::string, std::string> weight_map_;
};

// ---- the sharded model ----
//
// The index plus its shards, opened lazily (one shard file on the first tensor it serves).
// One caller at a time: the lazily opened shards share no locks.

struct C3ShardedSafetensors {
    // dir + the index file inside it (e.g. "model.safetensors.index.json").  A shard file is
    // dir/<weight_map value>.
    static bool open(const std::string& dir, const std::string& index_filename,
                     C3ShardedSafetensors& out, std::string& err) {
        out = C3ShardedSafetensors{};
        out.dir_ = dir;
        const std::string index_path = dir + "/" + index_filename;
        if (!out.index_.parse_file(index_path, err)) {
            err = index_path + ": " + err;
            return false;
        }
        return true;
    }

    bool has(const std::string& tensor) const { return index_.has(tensor); }
    const C3ShardIndex& index() const { return index_; }
    uint64_t total_size() const { return index_.total_size; }

    // The shard file name that holds the tensor (false when the index does not list it).
    bool shard_of(const std::string& tensor, std::string& shard_file) const {
        return index_.find(tensor, shard_file);
    }

    bool tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        out.clear();
        std::string shard_file;
        if (!index_.find(name, shard_file)) {
            err = "no tensor named '" + name + "' in the index";
            return false;
        }
        const C3SafetensorsShard* shard = open_shard(shard_file, err);
        if (!shard) return false;
        return shard->tensor_f32(name, out, err);
    }

    bool tensor_bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        out.clear();
        std::string shard_file;
        if (!index_.find(name, shard_file)) {
            err = "no tensor named '" + name + "' in the index";
            return false;
        }
        const C3SafetensorsShard* shard = open_shard(shard_file, err);
        if (!shard) return false;
        return shard->tensor_bytes(name, out, err);
    }

    // The opened shard (opening it lazily on the first call); nullptr on failure.
    const C3SafetensorsShard* shard(const std::string& shard_file, std::string& err) const {
        return open_shard(shard_file, err);
    }

  private:
    const C3SafetensorsShard* open_shard(const std::string& shard_file, std::string& err) const {
        const auto it = open_.find(shard_file);
        if (it != open_.end()) return &it->second;
        C3SafetensorsShard shard;
        if (!shard.parse_file(dir_ + "/" + shard_file, err)) {
            err = "shard '" + shard_file + "': " + err;
            return nullptr;
        }
        return &open_.emplace(shard_file, std::move(shard)).first->second;
    }

    std::string dir_;
    C3ShardIndex index_;
    mutable std::unordered_map<std::string, C3SafetensorsShard> open_;  // lazily, one per file
};

}  // namespace strata::cascade3::loader
