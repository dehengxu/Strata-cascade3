// engine/src/cascade3/c3_parity_check.cpp - the Cascade-3 real-weights parity check.
//
// Loads a real nvidia/Nemotron-Labs-Cascade-3-30B-A3B checkpoint (BF16 safetensors shards
// with model.safetensors.index.json, through loader/c3_safetensors.hpp) and runs a prompt
// token by token through the real C++ references: the 52-block trunk (runtime/c3_forward.hpp,
// c3_forward_step), the Mamba-2 block (mamba2/c3_mamba2_ref.hpp), the NoPE GQA attention
// block (attn/c3_attn_ref.hpp) and the MoE block (moe/c3_moe_ref.hpp).  Every block's
// residual stream and the final logits are compared against the Step 1 reference files a
// Python/HF pass saved as .npy in uint16 BF16 bits:
//
//   token_ids.npy    [T]                 int (i1/i2/i4/i8/u1/u2/u4), the prompt the refs
//                                        were made from
//   logits_last.npy  [131072] or [1, V]  uint16 BF16 bits, the last token's logits
//   hidden_XX.npy    [T, 2688] or [2688] uint16 BF16 bits, per block (and one more file)
//
// Two hidden-file conventions exist and the tool auto-detects which one the reference dir
// uses, at the first block whose comparison is due:
//   A  hidden_XX = the residual stream after block XX, and the 53rd file hidden_52 = the
//      post-norm_f hidden (what the lm_head reads);
//   B  hidden_00 = the embedding output and hidden_XX = the residual stream after block
//      XX-1 (torch's output_hidden_states layout, whose entry 0 is the embedding); the
//      53rd file hidden_52 is the post-norm_f hidden under this convention too, not block
//      51's output - the real-weights run measured cos 0.6793 for the pre-norm comparison
//      against a file whose logits still matched at cos 0.999561.  Under either mapping
//      hidden_52 is compared against the post-norm_f vector.
// The decision prints both candidates' max_abs, so a wrong save shows itself immediately.
// A hidden file with T rows is compared token by token; a single-row file is compared at
// the last token only.  The reference values are BF16-rounded, so a perfect match still
// shows a max_abs of about half a BF16 ulp of the largest magnitude (about 0.03 at a
// magnitude of 16) - the cosine, not max_abs, is the headline number.
//
// CLI:
//   c3_parity_check --model-dir DIR --ref-dir DIR [--max-layers K] [--tokens 1,1784,...]
//                   [--expert-cache-mb N] [--min-cos X] [--max-abs X]
//
// --max-layers K runs only the first K of the 52 blocks (layer-0/layer-1 debugging without
// the 60 GB of routed experts).  The logits comparison needs the whole trunk and is skipped
// for K < 52: the truncated trunk's tail is not the model's tail, so for K < 52 the lm_head
// runs on an 8-row stub (the plan's vocab shrinks to 8, the way c3_e2e_test shrinks it) and
// the real lm_head is not loaded at all.
//
// Memory: nothing close to the checkpoint's 63 GB is ever held.  The routed experts (about
// 60 GB BF16) stream: a MoE block reads its gate and the token's top-6 experts only, and
// keeps decoded expert pairs in an LRU cache (--expert-cache-mb, default 2048 MB; a pair is
// 40 MB FP32).  The Mamba-2 and attention weights and the shared experts stay resident in
// FP32 (about 6 GB - every token reads every one of them), the embedding table stays as
// BF16 bits (704 MB, one row decoded per token) and the lm_head is FP32 (1.4 GB, only for
// a K == 52 run).  Peak RSS lands near 10 GB with the defaults, and a long prompt trades
// expert-cache misses for disk reads rather than RAM.
//
// Exit codes: 0 compared and within the thresholds, 1 compared but a threshold tripped,
// 2 an operational error (missing files, wrong shapes, bad arguments).
//
// No GPU, no toolkit, no network, no dependency beyond the standard library:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_parity_check.cpp -o c3_parity_check
//   ./c3_parity_check --model-dir /models/Cascade-3-30B-A3B --ref-dir /refs/step1
#include "c3_config.hpp"
#include "runtime/c3_forward.hpp"
#include "mamba2/c3_mamba2_ref.hpp"
#include "attn/c3_attn_ref.hpp"
#include "moe/c3_moe_ref.hpp"
#include "loader/c3_safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace strata::cascade3;
using strata::cascade3::loader::C3ShardedSafetensors;
using strata::cascade3::loader::C3SafetensorsShard;
using strata::cascade3::loader::C3TensorInfo;
using strata::cascade3::loader::c3_sf_le_bf16_to_f32;
using strata::cascade3::loader::c3_sf_le_f32;
using strata::cascade3::runtime::C3CaptureFn;
using strata::cascade3::runtime::C3ForwardPlan;
using strata::cascade3::runtime::C3ForwardWeights;
using strata::cascade3::runtime::C3Mixers;
using strata::cascade3::runtime::c3_argmax;
using strata::cascade3::runtime::c3_forward_step;
using strata::cascade3::runtime::c3_rmsnorm;

namespace {

// ---- exit paths -------------------------------------------------------------

[[noreturn]] void die(const std::string& msg) {
    std::printf("c3_parity_check: error: %s\n", msg.c_str());
    std::fflush(stdout);
    std::exit(2);
}

void usage() {
    std::printf(
        "c3_parity_check - compare the Cascade-3 C++ references against Step 1 reference files\n"
        "\n"
        "usage:\n"
        "  c3_parity_check --model-dir DIR --ref-dir DIR [options]\n"
        "\n"
        "required:\n"
        "  --model-dir DIR        the checkpoint directory: model.safetensors.index.json plus the\n"
        "                         BF16 shards, or a single model.safetensors\n"
        "  --ref-dir DIR          the Step 1 reference directory: token_ids.npy, logits_last.npy\n"
        "                         and hidden_00.npy .. hidden_52.npy, uint16 BF16 bits\n"
        "\n"
        "options:\n"
        "  --max-layers K         run only the first K of the 52 blocks (1..52).  The logits\n"
        "                         comparison is skipped for K < 52.\n"
        "  --tokens 1,1784,...    the prompt's token ids as a comma list; default: token_ids.npy\n"
        "  --expert-cache-mb N    the routed-expert LRU budget in MB (default 2048; a top-6\n"
        "                         selection is 240 MB, so 2048 holds about 8 layers' worth)\n"
        "  --min-cos X            the cosine every comparison must reach (default 0.99)\n"
        "  --max-abs X            also fail when a comparison's max_abs exceeds X (default: off)\n"
        "  --help                 this text\n"
        "\n"
        "exit: 0 compared and within the thresholds, 1 a threshold tripped, 2 an operational\n"
        "error.  See the file header for the hidden-file conventions and the memory notes.\n");
}

// ---- arguments --------------------------------------------------------------

struct Args {
    std::string model_dir;
    std::string ref_dir;
    int max_layers = 52;
    bool have_tokens = false;
    std::vector<int> tokens;
    double expert_cache_mb = 2048.0;
    double min_cos = 0.99;
    bool have_max_abs = false;
    double max_abs = 0.0;
};

int parse_int(const char* text, const std::string& what) {
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || v < -2147483648L || v > 2147483647L)
        die(what + ": '" + std::string(text) + "' is not an integer");
    return static_cast<int>(v);
}

double parse_double(const char* text, const std::string& what) {
    char* end = nullptr;
    const double v = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(v))
        die(what + ": '" + std::string(text) + "' is not a finite number");
    return v;
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string name = arg, inline_value;
        bool has_inline = false;
        if (const auto eq = arg.find('='); eq != std::string::npos) {
            name = arg.substr(0, eq);
            inline_value = arg.substr(eq + 1);
            has_inline = true;
        }
        auto value = [&](const std::string& flag) -> const char* {
            if (has_inline) return inline_value.c_str();
            if (i + 1 >= argc) die(flag + " needs a value");
            return argv[++i];
        };
        if (name == "--help") {
            usage();
            std::exit(0);
        } else if (name == "--model-dir") {
            a.model_dir = value(name);
        } else if (name == "--ref-dir") {
            a.ref_dir = value(name);
        } else if (name == "--max-layers") {
            a.max_layers = parse_int(value(name), "--max-layers");
        } else if (name == "--tokens") {
            a.have_tokens = true;
            a.tokens.clear();
            const std::string list = value(name);
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t comma = list.find(',', pos);
                const std::string item =
                    list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!item.empty())
                    a.tokens.push_back(parse_int(item.c_str(), "--tokens"));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (a.tokens.empty()) die("--tokens: the list is empty");
        } else if (name == "--expert-cache-mb") {
            a.expert_cache_mb = parse_double(value(name), "--expert-cache-mb");
            if (a.expert_cache_mb < 0.0) die("--expert-cache-mb must not be negative");
        } else if (name == "--min-cos") {
            a.min_cos = parse_double(value(name), "--min-cos");
        } else if (name == "--max-abs") {
            a.have_max_abs = true;
            a.max_abs = parse_double(value(name), "--max-abs");
            if (a.max_abs < 0.0) die("--max-abs must not be negative");
        } else {
            die("unknown argument '" + arg + "' (try --help)");
        }
    }
    if (a.model_dir.empty()) die("--model-dir is required (try --help)");
    if (a.ref_dir.empty()) die("--ref-dir is required (try --help)");
    if (a.max_layers < 1 || a.max_layers > 52)
        die("--max-layers must be in 1..52 (the trunk has 52 blocks)");
    return a;
}

// ---- the tiny .npy reader ---------------------------------------------------
//
// Enough of numpy's format for the Step 1 files: the magic, the major version (the header
// length is 2 bytes little-endian for major version 1, 4 bytes for 2 and 3), and the three
// keys numpy writes into the header dict ('descr', 'fortran_order', 'shape').  Little-endian
// files only, C order only, 1-D and 2-D only.  Rows stream straight off the file, so a
// [1784, 2688] reference never sits in RAM all at once.

struct NpyFile {
    std::string path;
    std::string descr;
    std::vector<size_t> shape;  // 1 or 2 entries
    uint64_t data_off = 0;      // file position of element 0
    uint64_t item_size = 0;
    uint64_t numel = 0;
    std::ifstream f;

    bool open_and_parse(const std::string& p, std::string& err) {
        path = p;
        f.clear();
        f.open(p, std::ios::in | std::ios::binary);
        if (!f.is_open()) {
            err = "cannot open '" + p + "'";
            return false;
        }
        char magic[8];
        if (!f.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
            err = "'" + p + "' does not start with the .npy magic";
            return false;
        }
        const unsigned major = static_cast<unsigned>(static_cast<unsigned char>(magic[6]));
        if (major < 1 || major > 3) {
            err = "'" + p + "': .npy major version " + std::to_string(major) + " is not read";
            return false;
        }
        uint64_t hlen = 0;
        if (major == 1) {
            unsigned char b[2];
            if (!f.read(reinterpret_cast<char*>(b), 2)) {
                err = "'" + p + "': the file ends inside the header length";
                return false;
            }
            hlen = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8);
        } else {
            unsigned char b[4];
            if (!f.read(reinterpret_cast<char*>(b), 4)) {
                err = "'" + p + "': the file ends inside the header length";
                return false;
            }
            hlen = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8) |
                   (static_cast<uint64_t>(b[2]) << 16) | (static_cast<uint64_t>(b[3]) << 24);
        }
        if (hlen == 0 || hlen > (1ull << 30)) {
            err = "'" + p + "': the header length " + std::to_string(hlen) + " is not plausible";
            return false;
        }
        std::string hdr(static_cast<size_t>(hlen), '\0');
        if (!f.read(hdr.data(), static_cast<std::streamsize>(hlen))) {
            err = "'" + p + "': the file ends inside its " + std::to_string(hlen) + "-byte header";
            return false;
        }
        // magic (6) + version (2) + the header-length field (2 or 4) + the header itself
        data_off = 8 + (major == 1 ? 2u : 4u) + hlen;

        if (!dict_string(hdr, "descr", descr, err)) return false;
        bool fortran = false;
        if (!dict_bool(hdr, "fortran_order", fortran, err)) return false;
        if (fortran) {
            err = "'" + p + "': fortran_order is True; the references are saved in C order";
            return false;
        }
        if (!dict_shape(hdr, shape, err)) return false;
        if (shape.empty() || shape.size() > 2) {
            err = "'" + p + "': only 1-D and 2-D .npy files are read (this one has " +
                  std::to_string(shape.size()) + " dimensions)";
            return false;
        }
        if (!descr_item_size(descr, item_size, err)) return false;
        numel = 1;
        for (const size_t d : shape) numel *= d;
        f.seekg(0, std::ios::end);
        const std::streamoff end = f.tellg();
        if (end < 0 || data_off + numel * item_size > static_cast<uint64_t>(end)) {
            err = "'" + p + "': the file is too small for " + std::to_string(numel) +
                  " elements of " + descr;
            return false;
        }
        return true;
    }

    // The dict's string / bool / tuple-of-int values, found by key (numpy writes a python
    // dict literal, not JSON, so the scan is textual).
    static bool dict_string(const std::string& hdr, const char* key, std::string& out,
                            std::string& err) {
        const std::string pat = std::string("'") + key + "'";
        const auto k = hdr.find(pat);
        if (k == std::string::npos) {
            err = std::string("the .npy header has no '") + key + "' key";
            return false;
        }
        const auto colon = hdr.find(':', k + pat.size());
        if (colon == std::string::npos) {
            err = std::string("the .npy header's '") + key + "' has no value";
            return false;
        }
        const auto q0 = hdr.find('\'', colon);
        if (q0 == std::string::npos) {
            err = std::string("the .npy header's '") + key + "' is not a quoted string";
            return false;
        }
        const auto q1 = hdr.find('\'', q0 + 1);
        if (q1 == std::string::npos) {
            err = std::string("the .npy header's '") + key + "' string never closes";
            return false;
        }
        out = hdr.substr(q0 + 1, q1 - q0 - 1);
        return true;
    }

    static bool dict_bool(const std::string& hdr, const char* key, bool& out, std::string& err) {
        const std::string pat = std::string("'") + key + "'";
        const auto k = hdr.find(pat);
        if (k == std::string::npos) {
            err = std::string("the .npy header has no '") + key + "' key";
            return false;
        }
        const auto colon = hdr.find(':', k + pat.size());
        if (colon == std::string::npos) {
            err = std::string("the .npy header's '") + key + "' has no value";
            return false;
        }
        const auto t = hdr.find("True", colon);
        const auto f = hdr.find("False", colon);
        if (t == std::string::npos && f == std::string::npos) {
            err = std::string("the .npy header's '") + key + "' is not True or False";
            return false;
        }
        out = t != std::string::npos && (f == std::string::npos || t < f);
        return true;
    }

    static bool dict_shape(const std::string& hdr, std::vector<size_t>& out, std::string& err) {
        const auto k = hdr.find("'shape'");
        if (k == std::string::npos) {
            err = "the .npy header has no 'shape' key";
            return false;
        }
        const auto p0 = hdr.find('(', k);
        const auto p1 = hdr.find(')', p0 == std::string::npos ? k : p0);
        if (p0 == std::string::npos || p1 == std::string::npos) {
            err = "the .npy header's 'shape' is not a tuple";
            return false;
        }
        out.clear();
        const std::string body = hdr.substr(p0 + 1, p1 - p0 - 1);
        size_t pos = 0;
        while (pos <= body.size()) {
            const size_t comma = body.find(',', pos);
            std::string item =
                body.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            while (!item.empty() && (item.front() == ' ' || item.front() == '\t'))
                item.erase(item.begin());
            while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
            if (!item.empty()) out.push_back(static_cast<size_t>(parse_ll(item, err)));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return err.empty();
    }

    static long long parse_ll(const std::string& text, std::string& err) {
        if (text.empty()) {
            err = "the .npy header's 'shape' holds an empty dimension";
            return 0;
        }
        char* end = nullptr;
        const long long v = std::strtoll(text.c_str(), &end, 10);
        if (end != text.c_str() + text.size() || v < 0) {
            err = "the .npy header's 'shape' holds '" + text + "', not a dimension";
            return 0;
        }
        return v;
    }

    static bool descr_item_size(const std::string& d, uint64_t& out, std::string& err) {
        if (d.size() < 2) {
            err = "the .npy dtype '" + d + "' is not understood";
            return false;
        }
        if (d[0] == '>') {
            err = "the .npy dtype '" + d + "' is big-endian; the references are little-endian";
            return false;
        }
        const char kind = d[1];
        const long width = std::strtol(d.c_str() + 2, nullptr, 10);
        if ((kind == 'u' || kind == 'i') &&
            (width == 1 || width == 2 || width == 4 || width == 8)) {
            out = static_cast<uint64_t>(width);
            return true;
        }
        if (kind == 'f' && (width == 4 || width == 8)) {
            out = static_cast<uint64_t>(width);
            return true;
        }
        if (kind == 'b' && width == 1) {  // '|b1'
            out = 1;
            return true;
        }
        err = "the .npy dtype '" + d + "' is not one of u1/u2/u4/u8/i1/i2/i4/i8/f4/f8/b1";
        return false;
    }

    bool f16() const { return descr == "<u2"; }  // the references' storage dtype: BF16 bits

    // One row of a C-order array: 2-D reads row `row`, 1-D reads the only row.
    bool row_bytes(size_t row, std::vector<uint8_t>& dst, std::string& err) {
        const size_t cols = shape.back();
        dst.resize(static_cast<size_t>(cols * item_size));
        if (dst.empty()) return true;
        const uint64_t at = data_off + static_cast<uint64_t>(row) * cols * item_size;
        f.clear();
        f.seekg(static_cast<std::streamoff>(at), std::ios::beg);
        if (!f) {
            err = "'" + path + "': cannot seek to row " + std::to_string(row);
            return false;
        }
        f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size()));
        if (!f || f.gcount() != static_cast<std::streamsize>(dst.size())) {
            err = "'" + path + "': short read of row " + std::to_string(row);
            return false;
        }
        return true;
    }

    bool read_bytes(std::vector<uint8_t>& dst, std::string& err) {
        dst.resize(static_cast<size_t>(numel * item_size));
        if (dst.empty()) return true;
        f.clear();
        f.seekg(static_cast<std::streamoff>(data_off), std::ios::beg);
        f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size()));
        if (!f || f.gcount() != static_cast<std::streamsize>(dst.size())) {
            err = "'" + path + "': short read of the array body";
            return false;
        }
        return true;
    }
};

// token_ids.npy: any little-endian integer dtype, values into long long.
bool npy_read_ints(NpyFile& f, std::vector<long long>& out, std::string& err) {
    out.clear();
    std::vector<uint8_t> raw;
    if (!f.read_bytes(raw, err)) return false;
    const size_t n = raw.size() / static_cast<size_t>(f.item_size);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = raw.data() + i * static_cast<size_t>(f.item_size);
        uint64_t u = 0;
        for (unsigned b = 0; b < f.item_size; ++b) u |= static_cast<uint64_t>(p[b]) << (8 * b);
        if (f.descr[1] == 'i' && f.item_size < 8) {
            // a signed int narrower than 64 bits: sign-extend through its own width
            const unsigned bits = static_cast<unsigned>(f.item_size) * 8u;
            const uint64_t sign = 1ull << (bits - 1);
            if (u & sign) u |= ~((sign << 1) - 1);
        }
        out[i] = static_cast<long long>(u);
    }
    return true;
}

// ---- the checkpoint ---------------------------------------------------------

// One tensor source for both layouts: a sharded checkpoint (model.safetensors.index.json
// plus its shards, the real model's layout) or a single model.safetensors.  The first info()
// call on the sharded path parses every shard's header, so a wrong name or shape fails
// before any compute.
struct WeightSource {
    bool sharded = false;
    C3ShardedSafetensors sh;
    C3SafetensorsShard single;

    bool open(const std::string& dir, std::string& err) {
        const std::string idx_path = dir + "/model.safetensors.index.json";
        if (std::ifstream(idx_path, std::ios::in | std::ios::binary).good()) {
            sharded = true;
            if (!C3ShardedSafetensors::open(dir, "model.safetensors.index.json", sh, err)) {
                err = dir + "/model.safetensors.index.json: " + err;
                return false;
            }
            return true;
        }
        const std::string single_path = dir + "/model.safetensors";
        if (std::ifstream(single_path, std::ios::in | std::ios::binary).good())
            return single.parse_file(single_path, err);
        err = "no model.safetensors.index.json and no model.safetensors in '" + dir + "'";
        return false;
    }

    // The tensor's header entry; nullptr when the checkpoint does not have the name.
    const C3TensorInfo* info(const std::string& name, std::string& err) const {
        if (!sharded) return single.find(name);
        std::string shard_file;
        if (!sh.shard_of(name, shard_file)) return nullptr;
        const C3SafetensorsShard* s = sh.shard(shard_file, err);
        if (!s) return nullptr;
        return s->find(name);
    }

    // BF16 or F32 tensor -> FP32 (exact for BF16; the checkpoints are BF16).
    bool f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        if (sharded) return sh.tensor_f32(name, out, err);
        return single.tensor_f32(name, out, err);
    }

    // The raw little-endian bytes (the embedding table stays as bits and decodes per row).
    bool bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        if (sharded) return sh.tensor_bytes(name, out, err);
        return single.tensor_bytes(name, out, err);
    }
};

// The HF tensor names, exactly as the model ships them.
std::string block_prefix(int b) { return "backbone.layers." + std::to_string(b); }

std::string tensor_name(int block, const char* leaf) {
    std::string n = block_prefix(block);
    n += leaf;
    return n;
}

// ---- the routed-expert LRU cache --------------------------------------------
//
// The 23 MoE blocks' 128 experts each are about 60 GB BF16 together - the one thing that
// must never load whole.  A MoE block routes first (the gate is resident), and only the
// token's top-6 experts are read, decoded to FP32 and cached here under (block, expert).
// Eviction is plain LRU over the byte budget.

struct ExpertKey {
    int block;
    int expert;
    bool operator==(const ExpertKey& o) const { return block == o.block && expert == o.expert; }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const {
        return (static_cast<size_t>(static_cast<unsigned>(k.block)) << 16) ^
               static_cast<size_t>(static_cast<unsigned>(k.expert));
    }
};

struct ExpertNode {
    ExpertKey key{};
    std::vector<float> up;    // [moe_intermediate x hidden]
    std::vector<float> down;  // [hidden x moe_intermediate]
    size_t bytes() const { return (up.size() + down.size()) * sizeof(float); }
};

class ExpertCache {
public:
    explicit ExpertCache(size_t budget_bytes) : budget_(budget_bytes) {}

    // The decoded pair for (block, expert), loaded through the source on a miss.  The
    // returned pointers stay valid until a later ensure() evicts them.
    const ExpertNode* ensure(int block, int expert, const std::string& up_name,
                             const std::string& down_name, WeightSource& src, std::string& err) {
        ++needs_;
        const ExpertKey key{block, expert};
        const auto it = by_key_.find(key);
        if (it != by_key_.end()) {
            ++hits_;
            lru_.splice(lru_.begin(), lru_, it->second);
            return &*it->second;
        }
        ++misses_;
        ExpertNode fresh;
        fresh.key = key;
        if (!src.f32(up_name, fresh.up, err) || !src.f32(down_name, fresh.down, err)) {
            err = "loading '" + up_name + "' / '" + down_name + "': " + err;
            return nullptr;
        }
        bytes_loaded_ += fresh.bytes();
        used_ += fresh.bytes();
        lru_.push_front(std::move(fresh));
        by_key_[key] = lru_.begin();
        while (used_ > budget_ && lru_.size() > 1) {
            used_ -= lru_.back().bytes();
            by_key_.erase(lru_.back().key);
            lru_.pop_back();
        }
        return &lru_.front();
    }

    uint64_t needs() const { return needs_; }
    uint64_t hits() const { return hits_; }
    uint64_t pairs_loaded() const { return misses_; }
    uint64_t bytes_loaded() const { return bytes_loaded_; }

private:
    size_t budget_;
    size_t used_ = 0;
    std::list<ExpertNode> lru_;
    std::unordered_map<ExpertKey, typename std::list<ExpertNode>::iterator, ExpertKeyHash> by_key_;
    uint64_t needs_ = 0, hits_ = 0, misses_ = 0;
    uint64_t bytes_loaded_ = 0;
};

// ---- per-layer weights ------------------------------------------------------

// One Mamba-2 block's weights, owned, with the state pool (this run is its own single slot).
struct MambaLayer {
    std::vector<float> in_proj;      // [10304 x d_model]
    std::vector<float> out_proj;     // [d_model x 4096]
    std::vector<float> conv_weight;  // [6144 x 4] (the checkpoint's [6144, 1, 4] flattens to this)
    std::vector<float> conv_bias;    // [6144]
    std::vector<float> a_log;        // [64]
    std::vector<float> dt_bias;      // [64]
    std::vector<float> d_skip;       // [64]
    std::vector<float> norm;         // [4096]
    C3Mamba2States state{1};
};

// One MoE block's always-needed weights: the router and the shared expert.  The routed
// experts live in the ExpertCache.
struct MoeLayerStatic {
    std::vector<float> gate;       // [128 x d_model]
    std::vector<float> bias;       // [128] (e_score_correction_bias)
    std::vector<float> shared_up;  // [3712 x d_model]
    std::vector<float> shared_down;
};

// ---- the three mixers, as the trunk's injected interfaces --------------------
//
// Each operator() is the reference's own decode entry with the weights wired from the
// checkpoint.  Pool indexes (mamba_idx / attn_idx / moe_idx) map to block numbers through
// the loader-filled vectors, which is what the HF tensor names need.

class ParityMamba final : public runtime::MambaFn {
public:
    std::vector<MambaLayer> layers;  // sized once (one per mamba_idx), then filled
    C3Mamba2Scratch scratch;         // calls are sequential, so one scratch serves all layers

    void operator()(int mamba_idx, const float* x_norm, float* out) override {
        MambaLayer& l = layers[static_cast<size_t>(mamba_idx)];
        C3Mamba2Weights w;
        w.d_model = static_cast<int>(l.in_proj.size() / 10304);
        w.in_proj = l.in_proj.data();
        w.conv_weight = l.conv_weight.data();
        w.conv_bias = l.conv_bias.data();
        w.a_log = l.a_log.data();
        w.dt_bias = l.dt_bias.data();
        w.d_skip = l.d_skip.data();
        w.norm_weight = l.norm.data();
        w.out_proj = l.out_proj.data();
        c3_mamba2_decode_step(w, l.state, 0, x_norm, out, scratch);
    }
};

class ParityAttn final : public runtime::AttnFn {
public:
    std::vector<C3AttnWeights> layers;  // owns the q/k/v/o vectors, one per attn_idx
    C3KVCache kv;                       // this run's single slot
    int pos = 0;                        // the current token's cache position

    void alloc_cache(int n_tokens) { kv.alloc(1, n_tokens > 0 ? n_tokens : 1, C3KVDType::F32); }

    void operator()(int attn_idx, const float* x_norm, float* out) override {
        c3_attn_decode(layers[static_cast<size_t>(attn_idx)], kv, 0, attn_idx, x_norm, pos, nullptr,
                       out);
    }
};

class ParityMoe final : public runtime::MoeFn {
public:
    C3MoeDims dims;                      // the real MoE geometry
    std::vector<MoeLayerStatic> layers;  // gate + bias + shared expert, one per moe_idx
    std::vector<int> block_of_idx;       // moe_idx -> block number (the HF names need it)
    ExpertCache* cache = nullptr;
    WeightSource* src = nullptr;
    std::vector<float> acc, hbuf, obuf;  // the block's scratch (2688 / 3712 / 3712)
    std::vector<int> ids;
    std::vector<float> ws;

    explicit ParityMoe(int n_moe)
        : dims(), layers(static_cast<size_t>(n_moe > 0 ? n_moe : 1)),
          block_of_idx(static_cast<size_t>(n_moe > 0 ? n_moe : 1), -1) {
        acc.resize(static_cast<size_t>(dims.hidden));
        hbuf.resize(static_cast<size_t>(std::max(dims.moe_intermediate, dims.shared_intermediate)));
        obuf.resize(hbuf.size());
        ids.resize(static_cast<size_t>(dims.top_k));
        ws.resize(static_cast<size_t>(dims.top_k));
    }

    void operator()(int moe_idx, const float* x_norm, float* out) override {
        const int H = dims.hidden, I = dims.moe_intermediate, S = dims.shared_intermediate;
        const MoeLayerStatic& l = layers[static_cast<size_t>(moe_idx)];
        C3MoeWeights w;
        w.gate = l.gate.data();
        w.e_score_correction_bias = l.bias.data();
        // c3_moe_route reads only the gate and the bias; the expert matrices come out of the
        // cache below instead of a resident [128 x I x H] table.
        if (c3_moe_route(x_norm, dims, w, ids.data(), ws.data()) != dims.top_k) {
            for (int h = 0; h < H; ++h) out[h] = 0.0f;  // c3_moe_block's broken-input contract
            return;
        }
        for (int h = 0; h < H; ++h) acc[static_cast<size_t>(h)] = 0.0f;
        // The routed experts, in selection order - the routed-sum lines of c3_moe_block,
        // with expert e's weights faulted in by id rather than addressed out of a table.
        const int block = block_of_idx[static_cast<size_t>(moe_idx)];
        for (int k = 0; k < dims.top_k; ++k) {
            const int e = ids[static_cast<size_t>(k)];
            const ExpertNode* n =
                cache->ensure(block, e,
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".up_proj.weight",
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".down_proj.weight",
                              *src, load_err_);
            if (!n) die(load_err_);
            c3_moe_squ_relu_mlp(x_norm, n->up.data(), n->down.data(), H, I, obuf.data(),
                                hbuf.data());
            for (int h = 0; h < H; ++h)
                acc[static_cast<size_t>(h)] += ws[static_cast<size_t>(k)] * obuf[static_cast<size_t>(h)];
        }
        // The shared expert, added last (c3_moe_block's order).
        c3_moe_squ_relu_mlp(x_norm, l.shared_up.data(), l.shared_down.data(), H, S, obuf.data(),
                            hbuf.data());
        for (int h = 0; h < H; ++h)
            out[h] = acc[static_cast<size_t>(h)] + obuf[static_cast<size_t>(h)];
    }

    std::string load_err_;
};

// ---- the comparison ----------------------------------------------------------
//
// One accumulator per compared file: rows stream in token by token, the stats pool across
// the whole run, and the cosine is taken over every compared element (with the last token's
// row reported separately, which is the number that tracks a single decode step).

struct LayerStats {
    uint64_t rows = 0;
    uint64_t count = 0;
    double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, ours2 = 0.0, ref2 = 0.0;
    int worst_token = -1;
    size_t worst_elem = 0;
    double worst_diff = 0.0, worst_ours = 0.0, worst_ref = 0.0;

    void add(const float* ours, const uint8_t* ref_bits, int n, int token) {
        ++rows;
        for (int i = 0; i < n; ++i) {
            const double o = static_cast<double>(ours[i]);
            const double r = static_cast<double>(c3_sf_le_bf16_to_f32(ref_bits + 2 * i));
            const double d = std::fabs(o - r);
            sum_abs += d;
            dot += o * r;
            ours2 += o * o;
            ref2 += r * r;
            if (d > max_abs) {
                max_abs = d;
                worst_token = token;
                worst_elem = static_cast<size_t>(i);
                worst_ours = ours[i];
                worst_ref = static_cast<float>(r);
            }
            if (d > worst_diff) worst_diff = d;
        }
        count += static_cast<uint64_t>(n);
    }

    double mean_abs() const { return count > 0 ? sum_abs / static_cast<double>(count) : 0.0; }

    double cos() const {
        const double denom = std::sqrt(ours2 * ref2);
        return denom > 0.0 ? dot / denom : 0.0;
    }
};

// ---- the reference set ------------------------------------------------------

struct HiddenRef {
    NpyFile f;
    int rows = 0;         // a 1-D file reads as one row
    bool warned = false;  // the rows-vs-tokens mismatch warning prints once
};

// The hidden_XX.npy files of --ref-dir, opened lazily: a file's header parses the first
// time a comparison needs it, and its rows stream off disk per token.  A name is tried
// zero-padded first (hidden_07.npy), then plain (hidden_7.npy).
class RefSet {
public:
    explicit RefSet(std::string dir) : dir_(std::move(dir)) {}

    // nullptr when the file is not there (err stays empty), or when it is there but broken
    // (err says why).
    HiddenRef* open(int idx, std::string& err) {
        const auto it = slots_.find(idx);
        if (it != slots_.end()) {
            if (it->second.broken) {
                err = it->second.err;
                return nullptr;
            }
            return &it->second.ref;
        }
        Slot& s = slots_[idx];
        for (int attempt = 0; attempt < 2; ++attempt) {
            char name[32];
            std::snprintf(name, sizeof name, attempt == 0 ? "/hidden_%02d.npy" : "/hidden_%d.npy",
                          idx);
            const std::string path = dir_ + name;
            std::ifstream probe(path, std::ios::in | std::ios::binary);
            if (!probe.good()) continue;  // absent under this spelling: try the other one
            probe.close();
            std::string e;
            if (!s.ref.f.open_and_parse(path, e)) {
                s.broken = true;
                s.err = e;
                err = e;
                return nullptr;
            }
            s.ref.rows = s.ref.f.shape.size() == 2 ? static_cast<int>(s.ref.f.shape[0]) : 1;
            return &s.ref;
        }
        return nullptr;
    }

private:
    struct Slot {
        HiddenRef ref;
        bool broken = false;
        std::string err;
    };
    std::unordered_map<int, Slot> slots_;
    std::string dir_;
};

// ---- the run ----------------------------------------------------------------

enum class Map { Undetected, A, B };

struct Parity {
    Args args;
    C3Config cfg;
    int K = 0;  // trunk blocks actually run (1..52)
    int T = 0;  // tokens
    std::vector<int> tokens;

    WeightSource src;
    RefSet refs;

    // global weights
    std::vector<uint8_t> embed_bits;  // [vocab x d] little-endian BF16 bits (or F32 bytes)
    uint64_t embed_elem = 2;          // bytes per element (2 = BF16, 4 = F32)
    std::vector<float> norm_f;        // [d]
    std::vector<float> block_norms;   // [K x d], stacked in block order
    std::vector<float> lm_head;       // [vocab x d] FP32 (K == 52 runs only)
    std::vector<float> lm_head_stub;  // [8 x d] zeros, for the truncated-tail steps

    // mixers (each owns its own weights and state)
    ParityMamba mamba_mixer;
    ParityAttn attn_mixer;
    ParityMoe moe_mixer;
    ExpertCache experts;

    C3ForwardPlan plan;       // blocks 0..K-1, the real vocab
    C3ForwardPlan plan_stub;  // the same blocks with vocab 8 (the lm_head tail is skipped)
    C3ForwardWeights w_real{};
    C3ForwardWeights w_stub{};
    C3Mixers mixers{};

    // comparison state
    std::vector<LayerStats> agg;       // one per block, indexed by block_idx
    std::vector<LayerStats> agg_last;  // the same, last token only
    LayerStats anchor_final;           // hidden_52 vs the post-norm_f hidden (both mappings)
    LayerStats anchor_final_last;
    LayerStats anchor_embed;           // mapping B: hidden_00 vs the embedding output
    LayerStats anchor_embed_last;
    LayerStats logits_stats;           // logits_last.npy vs the final step's logits
    Map map = Map::Undetected;

    // per-step scratch
    std::vector<float> x;          // the token's embedding row (the detection's candidate B)
    std::vector<float> logits;     // [vocab]
    std::vector<float> last_res;   // the last block's residual (the final norm's input)
    std::vector<float> fn_out;     // the post-norm_f hidden
    std::vector<uint8_t> ref_row;  // the reference row currently being compared
    int cur_token = 0;

    size_t d() const { return static_cast<size_t>(cfg.hidden_size); }
    bool full_trunk() const { return K == cfg.num_blocks(); }

    Parity(const Args& a, const C3Config& c)
        : args(a), cfg(c), refs(a.ref_dir),
          moe_mixer(c.num_moe), experts(static_cast<size_t>(a.expert_cache_mb * 1024.0 * 1024.0)) {
        K = a.max_layers < c.num_blocks() ? a.max_layers : c.num_blocks();
        agg.assign(static_cast<size_t>(K), LayerStats{});
        agg_last.assign(static_cast<size_t>(K), LayerStats{});
    }

    // ---- loading ----

    void want_shape(const C3TensorInfo& t, const std::string& name,
                    std::initializer_list<uint64_t> dims) {
        bool ok = t.shape.size() == dims.size();
        {
            size_t i = 0;
            for (const uint64_t want : dims)
                ok = ok && i < t.shape.size() && t.shape[i++] == want;
        }
        if (ok) return;
        std::string got;
        for (const uint64_t g : t.shape) got += (got.empty() ? "" : " x ") + std::to_string(g);
        std::string want;
        for (const uint64_t w : dims) want += (want.empty() ? "" : " x ") + std::to_string(w);
        die("'" + name + "' has shape [" + got + "]; the run needs [" + want + "]");
    }

    void want_fp(const C3TensorInfo& t, const std::string& name) {
        if (t.dtype != loader::C3SfDType::BF16 && t.dtype != loader::C3SfDType::F32)
            die("'" + name + "' is " + t.dtype_name + "; the reader decodes BF16 and F32 only");
    }

    const C3TensorInfo* require_info(const std::string& name) {
        std::string err;
        const C3TensorInfo* t = src.info(name, err);
        if (!t) die(err.empty() ? "the checkpoint has no tensor '" + name + "'" : err);
        return t;
    }

    std::vector<float> load_f32(const std::string& name, std::initializer_list<uint64_t> dims) {
        const C3TensorInfo* t = require_info(name);
        want_shape(*t, name, dims);
        want_fp(*t, name);
        std::vector<float> out;
        std::string err;
        if (!src.f32(name, out, err)) die(err);
        return out;
    }

    void load_tokens() {
        if (args.have_tokens) {
            tokens = args.tokens;
        } else {
            NpyFile ids;
            std::string err;
            const std::string path = args.ref_dir + "/token_ids.npy";
            if (!ids.open_and_parse(path, err)) die(err);
            std::vector<long long> vals;
            if (!npy_read_ints(ids, vals, err)) die(err);
            tokens.clear();
            tokens.reserve(vals.size());
            for (const long long v : vals) tokens.push_back(static_cast<int>(v));
        }
        T = static_cast<int>(tokens.size());
        if (T == 0) die("the prompt is empty");
        for (const int tok : tokens)
            if (tok < 0 || static_cast<uint64_t>(tok) >= static_cast<uint64_t>(cfg.vocab_size))
                die("token id " + std::to_string(tok) + " is outside the vocabulary (0.." +
                    std::to_string(cfg.vocab_size - 1) + ")");
        // When --tokens overrides a token_ids.npy, say so if the two disagree: the
        // recurrent layers make any comparison against a differently-sequenced reference
        // meaningless beyond the first block.
        if (args.have_tokens) {
            NpyFile ids;
            std::string err;
            if (ids.open_and_parse(args.ref_dir + "/token_ids.npy", err)) {
                std::vector<long long> vals;
                if (npy_read_ints(ids, vals, err)) {
                    bool differs = vals.size() != tokens.size();
                    for (size_t i = 0; !differs && i < tokens.size(); ++i)
                        differs = static_cast<int>(vals[i]) != tokens[static_cast<size_t>(i)];
                    if (differs)
                        std::printf(
                            "c3_parity_check: warning: --tokens does not match token_ids.npy "
                            "(%d ids here, %zu there); the reference files were presumably "
                            "saved for the other sequence\n",
                            T, vals.size());
                    std::fflush(stdout);
                }
            }
        }
    }

    void load_everything() {
        std::string err;
        if (!src.open(args.model_dir, err)) die(err);
        const auto t0 = std::chrono::steady_clock::now();
        load_globals();
        load_blocks();
        build_plans();
        const auto t1 = std::chrono::steady_clock::now();
        const double secs =
            std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
        std::printf("c3_parity_check: weights loaded in %.1fs\n", secs);
        std::fflush(stdout);
    }

    void load_globals() {
        // The embedding table stays as bits (704 MB BF16); one row decodes per token.
        {
            const std::string name = "backbone.embeddings.weight";
            const C3TensorInfo* t = require_info(name);
            want_shape(*t, name, {static_cast<uint64_t>(cfg.vocab_size),
                                  static_cast<uint64_t>(cfg.hidden_size)});
            want_fp(*t, name);
            embed_elem = t->dtype == loader::C3SfDType::BF16 ? 2 : 4;
            std::string err;
            if (!src.bytes(name, embed_bits, err)) die(err);
        }
        norm_f = load_f32("backbone.norm_f.weight", {static_cast<uint64_t>(cfg.hidden_size)});
        block_norms.assign(static_cast<size_t>(K) * d(), 0.0f);
        for (int b = 0; b < K; ++b) {
            std::vector<float> v =
                load_f32(tensor_name(b, ".norm.weight"), {static_cast<uint64_t>(cfg.hidden_size)});
            std::copy(v.begin(), v.end(),
                      block_norms.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * d()));
        }
        if (full_trunk())
            lm_head = load_f32("lm_head.weight", {static_cast<uint64_t>(cfg.vocab_size),
                                                  static_cast<uint64_t>(cfg.hidden_size)});
        else
            lm_head_stub.assign(8 * d(), 0.0f);
    }

    void load_blocks() {
        // The pool slots among the first K blocks are a prefix of each kind's own sequence
        // (the pattern numbers them in order of appearance), so the layer vectors resize to
        // the full pool counts once and only the first K blocks' slots get filled.
        mamba_mixer.layers.resize(static_cast<size_t>(cfg.num_mamba));
        attn_mixer.layers.resize(static_cast<size_t>(cfg.num_attention));
        attn_mixer.alloc_cache(T);
        moe_mixer.layers.resize(static_cast<size_t>(cfg.num_moe));
        moe_mixer.block_of_idx.assign(static_cast<size_t>(cfg.num_moe), -1);
        for (int b = 0; b < K; ++b) {
            const BlockSpec& blk = cfg.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2:
                load_mamba(b);
                break;
            case BlockKind::ATTENTION:
                load_attn(b);
                break;
            case BlockKind::MOE:
                load_moe_static(b);
                break;
            }
        }
        // The MoE mixer's pool-index -> block-number map is what its HF tensor names need;
        // the Mamba-2 and attention mixers address their layers by pool index directly.
        for (int b = 0; b < cfg.num_blocks(); ++b) {
            const BlockSpec& blk = cfg.blocks[static_cast<size_t>(b)];
            if (blk.kind == BlockKind::MOE)
                moe_mixer.block_of_idx[static_cast<size_t>(blk.moe_idx)] = b;
        }
    }

    void load_mamba(int b) {
        const int mamba_idx = cfg.blocks[static_cast<size_t>(b)].mamba_idx;
        MambaLayer& l = mamba_mixer.layers[static_cast<size_t>(mamba_idx)];
        const uint64_t dd = static_cast<uint64_t>(cfg.hidden_size);
        l.in_proj =
            load_f32(tensor_name(b, ".mixer.in_proj.weight"),
                     {static_cast<uint64_t>(cfg.mamba_in_proj_rows()), dd});
        l.out_proj = load_f32(tensor_name(b, ".mixer.out_proj.weight"),
                              {dd, static_cast<uint64_t>(cfg.mamba_d_inner())});
        l.conv_weight = load_f32(tensor_name(b, ".mixer.conv1d.weight"),
                                 {static_cast<uint64_t>(cfg.mamba_conv_dim()), 1,
                                  static_cast<uint64_t>(cfg.mamba_d_conv)});
        l.conv_bias = load_f32(tensor_name(b, ".mixer.conv1d.bias"),
                               {static_cast<uint64_t>(cfg.mamba_conv_dim())});
        // The checkpoint carries one A per SSM head: A = -exp(A_log), [64] here.  A [64, 128]
        // A_log would be a different Mamba-2 formulation than the reference implements, and
        // the shape check below says so plainly instead of mis-reading it.
        l.a_log = load_f32(tensor_name(b, ".mixer.A_log"),
                           {static_cast<uint64_t>(cfg.mamba_n_heads)});
        l.dt_bias = load_f32(tensor_name(b, ".mixer.dt_bias"),
                             {static_cast<uint64_t>(cfg.mamba_n_heads)});
        l.d_skip = load_f32(tensor_name(b, ".mixer.D"), {static_cast<uint64_t>(cfg.mamba_n_heads)});
        l.norm = load_f32(tensor_name(b, ".mixer.norm.weight"),
                          {static_cast<uint64_t>(cfg.mamba_d_inner())});
    }

    void load_attn(int b) {
        const int attn_idx = cfg.blocks[static_cast<size_t>(b)].attn_idx;
        const uint64_t dd = static_cast<uint64_t>(cfg.hidden_size);
        const uint64_t qd = static_cast<uint64_t>(cfg.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg.attn_kv_dim());
        C3AttnWeights w;
        w.wq = load_f32(tensor_name(b, ".mixer.q_proj.weight"), {qd, dd});
        w.wk = load_f32(tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd});
        w.wv = load_f32(tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd});
        w.wo = load_f32(tensor_name(b, ".mixer.o_proj.weight"), {dd, qd});
        attn_mixer.layers[static_cast<size_t>(attn_idx)] = std::move(w);
    }

    void load_moe_static(int b) {
        const int moe_idx = cfg.blocks[static_cast<size_t>(b)].moe_idx;
        moe_mixer.block_of_idx[static_cast<size_t>(moe_idx)] = b;
        MoeLayerStatic& l = moe_mixer.layers[static_cast<size_t>(moe_idx)];
        const uint64_t dd = static_cast<uint64_t>(cfg.hidden_size);
        l.gate = load_f32(tensor_name(b, ".mixer.gate.weight"),
                          {static_cast<uint64_t>(cfg.n_experts), dd});
        l.bias = load_f32(tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                          {static_cast<uint64_t>(cfg.n_experts)});
        l.shared_up = load_f32(tensor_name(b, ".mixer.shared_experts.up_proj.weight"),
                               {static_cast<uint64_t>(cfg.shared_expert_intermediate), dd});
        l.shared_down = load_f32(tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                                 {dd, static_cast<uint64_t>(cfg.shared_expert_intermediate)});
        // Every expert's name and shape validates up front (header entries only, no tensor
        // reads): a wrong checkpoint fails before minutes of compute, not mid-token.
        for (int e = 0; e < cfg.n_experts; ++e) {
            const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
            want_shape(*require_info(ex + ".up_proj.weight"),
                       ex + ".up_proj.weight",
                       {static_cast<uint64_t>(cfg.moe_intermediate), dd});
            want_shape(*require_info(ex + ".down_proj.weight"),
                       ex + ".down_proj.weight",
                       {dd, static_cast<uint64_t>(cfg.moe_intermediate)});
        }
    }

    void build_plans() {
        plan.blocks.assign(cfg.blocks.begin(), cfg.blocks.begin() + K);
        plan.d_model = cfg.hidden_size;
        plan.vocab_size = cfg.vocab_size;
        plan.norm_eps = cfg.norm_eps;
        plan_stub = plan;
        plan_stub.vocab_size = 8;  // the truncated trunk's tail is not the model's tail
        lm_head_stub.assign(8 * d(), 0.0f);
        w_real.block_norms = block_norms.data();
        w_real.final_norm = norm_f.data();
        w_real.lm_head = lm_head.empty() ? lm_head_stub.data() : lm_head.data();
        w_stub.block_norms = block_norms.data();
        w_stub.final_norm = norm_f.data();
        w_stub.lm_head = lm_head_stub.data();
        mixers.mamba = &mamba_mixer;
        mixers.attn = &attn_mixer;
        mixers.moe = &moe_mixer;
        moe_mixer.cache = &experts;
        moe_mixer.src = &src;
    }

    // ---- the run ----

    void decode_embed_row(int token, std::vector<float>& out) {
        out.resize(d());
        const size_t off = static_cast<size_t>(token) * d();
        if (embed_elem == 2) {
            for (size_t i = 0; i < d(); ++i)
                out[i] = c3_sf_le_bf16_to_f32(embed_bits.data() + (off + i) * 2);
        } else {
            for (size_t i = 0; i < d(); ++i)
                out[i] = c3_sf_le_f32(embed_bits.data() + (off + i) * 4);
        }
    }

    void run_prompt() {
        const C3CaptureFn capture = [this](int b, const float* hid) { on_block(b, hid); };
        logits.assign(static_cast<size_t>(cfg.vocab_size), 0.0f);
        last_res.assign(d(), 0.0f);
        fn_out.assign(d(), 0.0f);
        const auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < T; ++t) {
            cur_token = t;
            decode_embed_row(tokens[static_cast<size_t>(t)], x);
            // The real lm_head tail runs only where its logits are used: the last token of a
            // full-trunk run.  Every other step rides the stub tail (vocab 8), which leaves
            // the blocks, the final norm and the comparisons untouched.
            const bool real_tail = full_trunk() && t == T - 1;
            c3_forward_step(real_tail ? plan : plan_stub, real_tail ? w_real : w_stub, mixers,
                            x.data(), logits.data(), capture);
            if (map == Map::B) compare_embed_anchor(t);  // once per token, not per block
            if (full_trunk()) compare_final_norm(t);
            attn_mixer.pos = t + 1;
            if (T <= 8 || t % 16 == 0 || t == T - 1) {
                const double secs = std::chrono::duration_cast<std::chrono::duration<double>>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
                std::printf("c3_parity_check: token %d/%d (id %d) done in %.1fs\n", t + 1, T,
                            tokens[static_cast<size_t>(t)], secs);
                std::fflush(stdout);
            }
        }
    }

    // ---- the capture-side comparison ----

    // Whether this token has a reference row in this file, and which row that is.
    bool row_due(HiddenRef& h, int t) {
        if (h.rows == 1) return t == T - 1;
        if (h.rows == T) return true;
        if (!h.warned) {
            h.warned = true;
            std::printf(
                "c3_parity_check: warning: '%s' has %d rows but the run has %d tokens; "
                "comparing the last token against the last row\n",
                h.f.path.c_str(), h.rows, T);
            std::fflush(stdout);
        }
        return t == T - 1;
    }

    size_t row_index(const HiddenRef& h, int t) const {
        if (h.rows == 1) return 0;
        return h.rows == T ? static_cast<size_t>(t) : static_cast<size_t>(h.rows - 1);
    }

    void require_dtype_cols(const HiddenRef& h, const std::string& what) {
        if (!h.f.f16())
            die(what + " ('" + h.f.path + "') is stored as " + h.f.descr +
                "; the Step 1 references are uint16 BF16 bits ('<u2')");
        if (h.f.shape.back() != d())
            die(what + " ('" + h.f.path + "') has " +
                std::to_string(h.f.shape.back()) + " columns; the hidden width is " +
                std::to_string(cfg.hidden_size));
    }

    // The first block-0 capture whose token has a hidden_00 row: is that row block 0's
    // output (convention A) or the token's embedding output (convention B)?  Both
    // candidates print, so a wrong save shows itself instead of silently skewing everything.
    bool detect(const float* hid) {
        std::string err;
        HiddenRef* h = refs.open(0, err);
        if (!h) {
            if (!err.empty()) die(err);
            die("hidden_00.npy not found in '" + args.ref_dir +
                "' (both conventions compare it)");
        }
        require_dtype_cols(*h, "hidden_00");
        if (!row_due(*h, cur_token)) return false;
        if (!h->f.row_bytes(row_index(*h, cur_token), ref_row, err)) die(err);
        double a_max = 0.0, a_sum = 0.0, b_max = 0.0, b_sum = 0.0;
        for (size_t i = 0; i < d(); ++i) {
            const double r = static_cast<double>(c3_sf_le_bf16_to_f32(ref_row.data() + 2 * i));
            const double da = std::fabs(static_cast<double>(hid[i]) - r);
            const double db = std::fabs(static_cast<double>(x[i]) - r);
            if (da > a_max) a_max = da;
            if (db > b_max) b_max = db;
            a_sum += da;
            b_sum += db;
        }
        map = a_max <= b_max ? Map::A : Map::B;
        std::printf(
            "c3_parity_check: mapping %s: hidden_00.npy is %s (candidate A post-block-0: "
            "max_abs %.4g, mean %.4g; candidate B embedding: max_abs %.4g, mean %.4g)\n",
            map == Map::A ? "A" : "B",
            map == Map::A ? "the residual stream after block 0 (hidden_XX = post-block-XX, "
                          "hidden_52 = post-norm_f)"
                          : "the token's embedding output (torch output_hidden_states; "
                            "hidden_XX = post-block-(XX-1), hidden_52 = post-norm_f)",
            a_max, a_sum / static_cast<double>(d()), b_max, b_sum / static_cast<double>(d()));
        std::fflush(stdout);
        require_ref_files();
        return true;
    }

    // Every file the chosen mapping needs must be present and well-formed; this runs once,
    // right after the detection, so a half-saved reference dir fails before the long blocks.
    void require_ref_files() {
        for (int b = 0; b < K; ++b) {
            // Under mapping B a full trunk's last block has no body file of its own:
            // hidden_52 is the post-norm_f anchor, and the gate below checks it.
            if (map == Map::B && full_trunk() && b == K - 1) continue;
            const int idx = map == Map::B ? b + 1 : b;
            std::string err;
            HiddenRef* h = refs.open(idx, err);
            if (!h) {
                if (!err.empty()) die(err);
                char name[32];
                std::snprintf(name, sizeof name, "hidden_%02d.npy", idx);
                die(std::string(name) + " (needed for block " + std::to_string(b) +
                    " under mapping " + (map == Map::B ? "B" : "A") + ") is missing in '" +
                    args.ref_dir + "'");
            }
            require_dtype_cols(*h, "hidden_" + std::to_string(idx));
        }
        if (full_trunk()) {
            std::string err;
            HiddenRef* h = refs.open(52, err);
            if (!h) {
                if (!err.empty()) die(err);
                die("hidden_52.npy (the post-norm_f anchor) is missing in '" + args.ref_dir +
                    "'");
            }
            require_dtype_cols(*h, "hidden_52");
        }
    }

    void on_block(int b, const float* hid) {
        if (map == Map::Undetected) {
            // Detection is pending (this token has no hidden_00 row yet): nothing is compared
            // for any block until it lands, at the latest at the last token.
            if (b != 0) return;
            if (!detect(hid)) return;
        }
        // Under mapping B a full trunk's last block has no body file: hidden_52 is the
        // post-norm_f anchor (see the header), not block 51's output, so block 51 is not
        // compared here.  A truncated trunk keeps the plain b + 1 comparison.
        if (map == Map::B && full_trunk() && b == K - 1) {
            last_res.assign(hid, hid + static_cast<std::ptrdiff_t>(d()));
            return;
        }
        const int idx = map == Map::B ? b + 1 : b;
        compare_hidden(b, idx, hid, cur_token);
        if (b == K - 1)
            last_res.assign(hid, hid + static_cast<std::ptrdiff_t>(d()));
    }

    void compare_hidden(int b, int idx, const float* hid, int t) {
        std::string err;
        HiddenRef* h = refs.open(idx, err);
        if (!h) {
            if (!err.empty()) die(err);
            die("hidden_" + std::to_string(idx) + ".npy vanished mid-run");
        }
        if (!row_due(*h, t)) return;
        if (!h->f.row_bytes(row_index(*h, t), ref_row, err)) die(err);
        const bool last = t == T - 1;
        agg[static_cast<size_t>(b)].add(hid, ref_row.data(), cfg.hidden_size, t);
        if (last) agg_last[static_cast<size_t>(b)].add(hid, ref_row.data(), cfg.hidden_size, t);
    }

    // Mapping B's anchor: hidden_00 is the embedding output, i.e. exactly what this token's
    // step was fed.
    void compare_embed_anchor(int t) {
        std::string err;
        HiddenRef* h = refs.open(0, err);
        if (!h) return;  // detection already required it
        if (!row_due(*h, t)) return;
        if (!h->f.row_bytes(row_index(*h, t), ref_row, err)) die(err);
        const bool last = t == T - 1;
        anchor_embed.add(x.data(), ref_row.data(), cfg.hidden_size, t);
        if (last) anchor_embed_last.add(x.data(), ref_row.data(), cfg.hidden_size, t);
    }

    // The hidden_52 anchor (both mappings): the post-norm_f hidden, recomputed from the
    // last block's residual with the trunk's own rmsnorm (the same function, the same
    // inputs).  Under mapping B block 51's own output has no body file (see on_block).
    void compare_final_norm(int t) {
        std::string err;
        HiddenRef* h = refs.open(52, err);
        if (!h) return;
        if (!row_due(*h, t)) return;
        c3_rmsnorm(last_res.data(), norm_f.data(), cfg.hidden_size, cfg.norm_eps, fn_out.data());
        if (!h->f.row_bytes(row_index(*h, t), ref_row, err)) die(err);
        const bool last = t == T - 1;
        anchor_final.add(fn_out.data(), ref_row.data(), cfg.hidden_size, t);
        if (last) anchor_final_last.add(fn_out.data(), ref_row.data(), cfg.hidden_size, t);
    }

    // ---- the report ----

    void print_line(const char* label, const char* ref_name, const LayerStats& s,
                    const LayerStats& last) {
        std::printf("%-42s vs %-15s rows %3d/%d  max_abs %.4g  mean_abs %.4g  cos %.9f", label,
                    ref_name, static_cast<int>(s.rows), T, s.max_abs, s.mean_abs(), s.cos());
        if (last.rows > 0 && T > 1)
            std::printf("  [last: max %.4g  cos %.9f]", last.max_abs, last.cos());
        std::printf("\n");
    }

    const char* block_label(int b) {
        const BlockSpec& blk = cfg.blocks[static_cast<size_t>(b)];
        static char buf[64];
        switch (blk.kind) {
        case BlockKind::MAMBA2:
            std::snprintf(buf, sizeof buf, "block %2d (M mamba %d)", b, blk.mamba_idx);
            break;
        case BlockKind::ATTENTION:
            std::snprintf(buf, sizeof buf, "block %2d (* attn %d)", b, blk.attn_idx);
            break;
        case BlockKind::MOE:
            std::snprintf(buf, sizeof buf, "block %2d (E moe %d)", b, blk.moe_idx);
            break;
        }
        return buf;
    }

    // Five descending selections; ties break to the lower index, like c3_argmax.
    void top5(const float* v, int n, int out_idx[5], float out_val[5]) {
        for (int k = 0; k < 5; ++k) {
            int best = -1;
            for (int i = 0; i < n; ++i) {
                bool taken = false;
                for (int j = 0; j < k; ++j) taken = taken || out_idx[j] == i;
                if (taken) continue;
                if (best < 0 || v[i] > v[best]) best = i;
            }
            out_idx[k] = best;
            out_val[k] = v[best];
        }
    }

    int report() {
        if (map == Map::Undetected) die("internal: no comparison ever ran");
        std::printf("\n== per-layer comparison (rows compared / tokens, then max_abs, mean_abs "
                    "and cosine over every compared element) ==\n");
        for (int b = 0; b < K; ++b) {
            if (agg[static_cast<size_t>(b)].rows == 0)
                continue;  // mapping B, full trunk: block 51 has no body file (see on_block)
            char name[32];
            const int idx = map == Map::B ? b + 1 : b;
            std::snprintf(name, sizeof name, "hidden_%02d.npy", idx);
            print_line(block_label(b), name, agg[static_cast<size_t>(b)],
                       agg_last[static_cast<size_t>(b)]);
        }
        if (full_trunk())
            print_line("final norm_f", "hidden_52.npy", anchor_final, anchor_final_last);
        if (map == Map::B)
            print_line("embeddings", "hidden_00.npy", anchor_embed, anchor_embed_last);

        std::string breach;
        auto check = [&](const char* label, const LayerStats& s) {
            if (s.count == 0) return;
            if (s.cos() < args.min_cos)
                breach += std::string(breach.empty() ? "" : ", ") + label + " (cos " +
                          std::to_string(s.cos()) + " < " + std::to_string(args.min_cos) + ")";
            if (args.have_max_abs && s.max_abs > args.max_abs)
                breach += std::string(breach.empty() ? "" : ", ") + label + " (max_abs " +
                          std::to_string(s.max_abs) + " > " + std::to_string(args.max_abs) + ")";
        };
        for (int b = 0; b < K; ++b) check(block_label(b), agg[static_cast<size_t>(b)]);
        if (full_trunk()) check("final norm_f", anchor_final);
        if (map == Map::B) check("embeddings", anchor_embed);

        double min_cos = std::numeric_limits<double>::infinity();
        double max_abs_seen = 0.0;
        std::string worst_cos_label, worst_abs_label;
        auto track = [&](const char* label, const LayerStats& s) {
            if (s.count == 0) return;
            if (s.cos() < min_cos) {
                min_cos = s.cos();
                worst_cos_label = label;
            }
            if (s.max_abs > max_abs_seen) {
                max_abs_seen = s.max_abs;
                worst_abs_label = label;
            }
        };
        for (int b = 0; b < K; ++b) track(block_label(b), agg[static_cast<size_t>(b)]);
        if (full_trunk()) track("final norm_f", anchor_final);
        if (map == Map::B) track("embeddings", anchor_embed);

        std::printf("\n== logits (logits_last.npy) ==\n");
        if (full_trunk()) {
            std::vector<float> ref_logits(static_cast<size_t>(cfg.vocab_size));
            {
                NpyFile lf;
                std::string err;
                const std::string path = args.ref_dir + "/logits_last.npy";
                if (!lf.open_and_parse(path, err)) die(err);
                if (!lf.f16())
                    die("logits_last.npy ('" + path + "') is " + lf.descr +
                        "; the Step 1 references are uint16 BF16 bits ('<u2')");
                if (lf.shape.back() != static_cast<size_t>(cfg.vocab_size))
                    die("logits_last.npy has " + std::to_string(lf.shape.back()) +
                        " columns; the vocabulary is " + std::to_string(cfg.vocab_size));
                std::vector<uint8_t> raw;
                if (!lf.read_bytes(raw, err)) die(err);
                for (size_t i = 0; i < ref_logits.size(); ++i)
                    ref_logits[i] = c3_sf_le_bf16_to_f32(raw.data() + 2 * i);
                logits_stats.add(logits.data(), raw.data(), cfg.vocab_size, T - 1);
            }
            int oi[5], ri[5];
            float ov[5], rv[5];
            top5(logits.data(), cfg.vocab_size, oi, ov);
            top5(ref_logits.data(), cfg.vocab_size, ri, rv);
            std::printf("ours top-5: ");
            for (int k = 0; k < 5; ++k) std::printf("%s%d (%.4f)", k ? "  " : "", oi[k], ov[k]);
            std::printf("\nref  top-5: ");
            for (int k = 0; k < 5; ++k) std::printf("%s%d (%.4f)", k ? "  " : "", ri[k], rv[k]);
            std::printf("\n");
            const int am_o = c3_argmax(logits.data(), cfg.vocab_size);
            const int am_r = c3_argmax(ref_logits.data(), cfg.vocab_size);
            std::printf("argmax: ours %d, ref %d -> %s\n", am_o, am_r,
                        am_o == am_r ? "match" : "MISMATCH");
            std::printf("all-argmax max_abs %.4g  mean_abs %.4g  cos %.9f\n", logits_stats.max_abs,
                        logits_stats.mean_abs(), logits_stats.cos());
            bool ids_match = true;
            for (int k = 0; k < 5; ++k) ids_match = ids_match && oi[k] == ri[k];
            if (!ids_match)
                std::printf("note: the top-5 token ids differ (the tails of a BF16-rounded "
                            "distribution can reorder)\n");
            check("logits", logits_stats);
            track("logits", logits_stats);
        } else {
            std::printf("skipped: --max-layers %d < %d, so this run's tail is not the model's "
                        "tail (the lm_head ran on an 8-row stub)\n",
                        K, cfg.num_blocks());
        }

        std::printf("\n== verdict ==\n");
        std::printf("thresholds: min_cos %.4g%s\n", args.min_cos,
                    args.have_max_abs ? "" : " (max_abs ungated)");
        if (min_cos < std::numeric_limits<double>::infinity())
            std::printf("min cosine %.9f (%s); max max_abs %.4g (%s)\n", min_cos,
                        worst_cos_label.c_str(), max_abs_seen, worst_abs_label.c_str());
        std::printf("expert cache: %llu needs, %llu hits, %llu pairs loaded "
                    "(%.2f GB decoded, budget %d MB)\n",
                    (unsigned long long)moe_mixer.cache->needs(),
                    (unsigned long long)moe_mixer.cache->hits(),
                    (unsigned long long)moe_mixer.cache->pairs_loaded(),
                    static_cast<double>(moe_mixer.cache->bytes_loaded()) / 1073741824.0,
                    static_cast<int>(args.expert_cache_mb));
#if defined(__linux__)
        {
            std::ifstream status("/proc/self/status", std::ios::in);
            std::string key;
            long hwm_kb = 0;
            while (status >> key) {
                if (key == "VmHWM:") {
                    status >> hwm_kb;
                    break;
                }
            }
            if (hwm_kb > 0)
                std::printf("peak RSS: %.2f GB\n", static_cast<double>(hwm_kb) / 1048576.0);
        }
#endif
        if (!breach.empty()) {
            std::printf("PARITY MISMATCH: %s\n", breach.c_str());
            std::fflush(stdout);
            return 1;
        }
        std::printf("PARITY OK\n");
        std::fflush(stdout);
        return 0;
    }
};

// ---- entry ------------------------------------------------------------------

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) die(err);

    // The references' fixed geometry must be the config's geometry; any drift is a build bug
    // worth stopping on, not a comparison worth fudging.
    if (cfg.hidden_size != C3MoeDims::kHidden)
        die("hidden_size is " + std::to_string(cfg.hidden_size) + ", the references expect " +
            std::to_string(C3MoeDims::kHidden));
    if (cfg.n_heads != C3AttnDims::kNHeads || cfg.n_kv_heads != C3AttnDims::kNKVHeads ||
        cfg.head_dim != C3AttnDims::kHeadDim)
        die("attention geometry drifted from the C3AttnDims constants");
    if (cfg.mamba_n_heads != C3Mamba2Dims::kNHeads || cfg.mamba_d_head != C3Mamba2Dims::kHeadDim ||
        cfg.mamba_d_state != C3Mamba2Dims::kDState || cfg.mamba_n_groups != C3Mamba2Dims::kNGroups ||
        cfg.mamba_d_conv != C3Mamba2Dims::kDConv)
        die("Mamba-2 geometry drifted from the C3Mamba2Dims constants");
    if (cfg.n_experts != C3MoeDims::kNExperts || cfg.n_expert_used != C3MoeDims::kTopK ||
        cfg.moe_intermediate != C3MoeDims::kMoeIntermediate ||
        cfg.shared_expert_intermediate != C3MoeDims::kSharedIntermediate ||
        cfg.routed_scale != C3MoeDims::kRoutedScale)
        die("MoE geometry drifted from the C3MoeDims constants");

    Parity run(args, cfg);
    run.load_tokens();
    std::printf("c3_parity_check: model '%s', refs '%s'\n", args.model_dir.c_str(),
                args.ref_dir.c_str());
    std::printf("c3_parity_check: %d blocks (%d M, %d E, %d *), hidden %d, vocab %d, eps %.3g; "
                "running K=%d blocks over %d tokens\n",
                cfg.num_blocks(), cfg.num_mamba, cfg.num_moe, cfg.num_attention, cfg.hidden_size,
                cfg.vocab_size, cfg.norm_eps, run.K, run.T);
    std::fflush(stdout);

    run.load_everything();
    run.run_prompt();
    return run.report();
}
