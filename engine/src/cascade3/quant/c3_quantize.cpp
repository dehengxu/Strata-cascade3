// engine/src/cascade3/quant/c3_quantize.cpp - the Cascade-3 BF16 -> Q4G32 pack builder: it
// reads NVIDIA's BF16 safetensors shards (via ../loader/c3_safetensors.hpp), quantizes the
// projection matrices to Q4G32 (c3_q4g32.hpp), and writes one flat cascade3-q4g32.c3q pack
// file. Standalone: no engine, no GPU, no toolkit, no third-party quantization code; the
// pack a run writes is what the engine's Q4G32 GEMV kernel reads straight from VRAM.
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_quantize.cpp -o c3_quantize
//   ./c3_quantize <model-dir-or-shard> [--out FILE] [--keep-bf16-trunk] [--dry-run]
//
// Input: a model directory holding model.safetensors.index.json + its shards (the 13-shard
// Cascade-3 release), or a single .safetensors shard file.
//
// What gets quantized (see classify() below for the name rules):
//   - routed-expert projections (*.experts.N.{up,down}_proj.weight): always Q4G32 - the 2944
//     matrices that take 54.7 GiB as BF16 and ~15.4 GiB packed;
//   - trunk projections (attention q/k/v/o, Mamba in/out_proj, the shared expert's up/down,
//     embeddings, lm_head): Q4G32 too, or raw BF16 with --keep-bf16-trunk (the flag keeps
//     embed / lm_head / Mamba / attention / shared exact while the routed experts quantize);
//   - everything else - norms, biases, the router gate, A_log, dt_bias, D, conv1d - stays
//     exact FP32 (a BF16 value widened to FP32 loses nothing).
// Every 2-D projection's column count must divide by the group size 32; a tensor that
// claims a projection's name but cannot satisfy the format is an error, not a silent
// downgrade. Non-finite weights are rejected the same way.
//
// Multi-D exact tensors are stored flattened, in the checkpoint's own row-major order; the
// pack's exact entries carry rows = the element count and cols = 1. Only 2-D entries carry a
// rows x cols meaning. Every tensor's data starts 16-byte aligned (pad the reader never
// sees: data_bytes stays exact).
//
// One tensor is in memory at a time. The largest (embeddings / lm_head, 131072 x 2688) peaks
// around 2.1 GB with its FP32 staging buffer on the Q4G32 path; everything else is far
// smaller. A full-model run needs the ~55 GB of shards on disk and writes ~18 GB.
#include "c3_q4g32.hpp"

#include "../loader/c3_safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

using loader::C3ShardedSafetensors;
using loader::C3SafetensorsShard;
using loader::C3TensorInfo;

// std::string::contains is C++23; this file is C++20.
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

struct Options {
    std::string input;
    std::string out = "cascade3-q4g32.c3q";
    bool keep_bf16_trunk = false;
    bool dry_run = false;
};

int usage(int rc) {
    std::fputs(
        "c3_quantize - build a Cascade-3 Q4G32 pack from NVIDIA BF16 safetensors\n"
        "\n"
        "usage: c3_quantize <model-dir-or-shard> [options]\n"
        "\n"
        "  <model-dir-or-shard>  a model directory holding model.safetensors.index.json and\n"
        "                        its shards, or a single .safetensors shard file\n"
        "  --out FILE            the pack file to write (default cascade3-q4g32.c3q)\n"
        "  --keep-bf16-trunk     keep embeddings, lm_head, the Mamba and attention\n"
        "                        projections and the shared expert in BF16; only the routed\n"
        "                        experts quantize (default: the trunk quantizes too)\n"
        "  --dry-run             classify and size everything, write nothing\n"
        "  -h, --help            this text\n"
        "\n"
        "Routed-expert projections always quantize to Q4G32; norms, biases, the router gate,\n"
        "A_log, dt_bias, D and conv1d stay exact FP32.\n",
        stderr);
    return rc;
}

// A name sorts in natural order: digit runs compare as numbers, so layer.2 comes before
// layer.10 and the pack's table reads in block order.
bool natural_less(const std::string& a, const std::string& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const bool da = std::isdigit(static_cast<unsigned char>(a[i])) != 0;
        const bool db = std::isdigit(static_cast<unsigned char>(b[j])) != 0;
        if (da && db) {
            size_t i2 = i, j2 = j;
            while (i2 < a.size() && std::isdigit(static_cast<unsigned char>(a[i2])) != 0) ++i2;
            while (j2 < b.size() && std::isdigit(static_cast<unsigned char>(b[j2])) != 0) ++j2;
            size_t ai = i, bj = j;  // strip leading zeros, then the longer run beats the shorter
            while (ai + 1 < i2 && a[ai] == '0') ++ai;
            while (bj + 1 < j2 && b[bj] == '0') ++bj;
            const size_t la = i2 - ai, lb = j2 - bj;
            if (la != lb) return la < lb;
            const int c = a.compare(ai, la, b, bj, lb);
            if (c != 0) return c < 0;
            i = i2;
            j = j2;
        } else {
            if (a[i] != b[j])
                return static_cast<unsigned char>(a[i]) < static_cast<unsigned char>(b[j]);
            ++i;
            ++j;
        }
    }
    return a.size() - i < b.size() - j;
}

// The classification rules, in the order they apply (see the file header comment):
//   1. a 2-D *.experts.N.{up,down}_proj.weight is a routed expert: always Q4G32;
//   2. any 1-D tensor is exact;
//   3. these names are exact wherever they appear: *.bias, *.conv1d.*, *.A_log, *.dt_bias,
//      *.D, the router (*.gate.weight / *.gate_inp.weight), norms;
//   4. the trunk projections (attention q/k/v/o, Mamba in/out, the shared expert's up/down,
//      embeddings, lm_head) and - as the catch-all - any other 2-D tensor with cols >= 2688
//      quantize (the router gate above is the one 2-D x 2688 tensor that must stay exact);
//   5. anything else is exact FP32.
enum class Role { kExpertQ4, kTrunk, kExactFp32 };

Role classify(const std::string& name, bool is_2d, uint64_t cols) {
    const bool up_down =
        name.ends_with(".up_proj.weight") || name.ends_with(".down_proj.weight");
    if (is_2d && up_down && has(name, ".experts.") && !has(name, ".shared_experts."))
        return Role::kExpertQ4;
    if (!is_2d) return Role::kExactFp32;
    if (name.ends_with(".bias") || has(name, ".conv1d.") || name.ends_with(".A_log") ||
        name.ends_with(".dt_bias") || name.ends_with(".D") || name.ends_with(".gate.weight") ||
        name.ends_with(".gate_inp.weight") || name.ends_with(".norm.weight") ||
        name.ends_with("norm_f.weight"))
        return Role::kExactFp32;
    if (name.ends_with("embeddings.weight") || name.ends_with("embed_tokens.weight") ||
        name.ends_with(".lm_head.weight") || name == "lm_head.weight")
        return Role::kTrunk;
    if (up_down || name.ends_with(".q_proj.weight") || name.ends_with(".k_proj.weight") ||
        name.ends_with(".v_proj.weight") || name.ends_with(".o_proj.weight") ||
        name.ends_with(".in_proj.weight") || name.ends_with(".out_proj.weight"))
        return Role::kTrunk;
    if (cols >= 2688) return Role::kTrunk;  // the generic 2-D projection rule
    return Role::kExactFp32;
}

struct Job {
    std::string name;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t numel = 0;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint8_t dtype = kC3Q4DtypeFP32;
};

// What the pack holds, computed straight from the job list (no write needed).
struct Stats {
    size_t tensors[3] = {0, 0, 0};
    uint64_t bytes[3] = {0, 0, 0};
    uint64_t expert_matrices = 0;
    uint64_t expert_params = 0;
    uint64_t expert_bf16_bytes = 0;
    uint64_t expert_q4_bytes = 0;
};

Stats stats_of(const std::vector<Job>& jobs) {
    Stats st;
    for (const Job& j : jobs) {
        const size_t d = static_cast<size_t>(j.dtype <= kC3Q4DtypeQ4G32 ? j.dtype : 0);
        st.tensors[d] += 1;
        st.bytes[d] += j.data_bytes;
        const bool expert = j.dtype == kC3Q4DtypeQ4G32 && has(j.name, ".experts.") &&
                            !has(j.name, ".shared_experts.");
        if (expert) {
            st.expert_matrices += 1;
            st.expert_params += j.rows * j.cols;
            st.expert_bf16_bytes += j.rows * j.cols * 2;
            st.expert_q4_bytes += j.data_bytes;
        }
    }
    return st;
}

// The two ways to reach a tensor's bytes: one shard, or the index + its shards (opened
// lazily and cached by the loader).
struct Source {
    const C3SafetensorsShard* single = nullptr;
    const C3ShardedSafetensors* sharded = nullptr;

    bool info(const std::string& name, const C3TensorInfo*& out, std::string& err) const {
        if (single != nullptr) {
            out = single->find(name);
            if (out == nullptr) {
                err = "no tensor named '" + name + "' in this shard";
                return false;
            }
            return true;
        }
        std::string file;
        if (!sharded->shard_of(name, file)) {
            err = "no tensor named '" + name + "' in the index";
            return false;
        }
        const C3SafetensorsShard* sh = sharded->shard(file, err);
        if (sh == nullptr) return false;
        out = sh->find(name);
        if (out == nullptr) {
            err = "shard '" + file + "' no longer lists tensor '" + name + "'";
            return false;
        }
        return true;
    }

    bool f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        return single != nullptr ? single->tensor_f32(name, out, err)
                                 : sharded->tensor_f32(name, out, err);
    }

    bool raw(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        return single != nullptr ? single->tensor_bytes(name, out, err)
                                 : sharded->tensor_bytes(name, out, err);
    }
};

bool write_all(std::ofstream& f, const void* p, size_t n, const std::string& what,
               std::string& err) {
    f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!f) {
        err = "the write of " + what + " failed";
        return false;
    }
    return true;
}

// FP32 as little-endian bytes, chunked so the staging buffer stays bounded.
bool write_f32_le(std::ofstream& f, const std::vector<float>& v, const std::string& name,
                  std::string& err) {
    std::vector<uint8_t> chunk;
    chunk.reserve(4 * 65536);
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &v[i], sizeof bits);
        uint8_t le[4];
        le[0] = static_cast<uint8_t>(bits & 0xFFu);
        le[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        le[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
        le[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
        chunk.insert(chunk.end(), le, le + 4);
        if (chunk.size() >= 4 * 65536) {
            if (!write_all(f, chunk.data(), chunk.size(), name, err)) return false;
            chunk.clear();
        }
    }
    return chunk.empty() || write_all(f, chunk.data(), chunk.size(), name, err);
}

const char* dtype_name(uint8_t dtype) {
    switch (dtype) {
    case kC3Q4DtypeFP32: return "FP32";
    case kC3Q4DtypeBF16: return "BF16";
    case kC3Q4DtypeQ4G32: return "Q4G32";
    default: return "?";
    }
}

std::string gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", static_cast<double>(bytes) / 1073741824.0);
    return std::string(buf);
}

// Fetches one tensor and writes its (possibly quantized) bytes. One tensor in memory at a
// time; a failure leaves the message in err and the caller cleans up.
bool write_tensor(std::ofstream& f, const Job& j, const Source& src, std::string& err) {
    if (j.dtype == kC3Q4DtypeBF16) {
        std::vector<uint8_t> raw;
        if (!src.raw(j.name, raw, err)) return false;
        if (raw.size() != j.data_bytes) {
            err = "tensor '" + j.name + "': the shard holds " + std::to_string(raw.size()) +
                  " BF16 bytes, the job sized " + std::to_string(j.data_bytes);
            return false;
        }
        return write_all(f, raw.data(), raw.size(), j.name, err);
    }
    std::vector<float> v;  // exact widening for BF16, an endian-explicit copy for F32
    if (!src.f32(j.name, v, err)) return false;
    if (v.size() != j.numel) {
        err = "tensor '" + j.name + "': the shard holds " + std::to_string(v.size()) +
              " elements, the header claims " + std::to_string(j.numel);
        return false;
    }
    if (j.dtype == kC3Q4DtypeFP32) return write_f32_le(f, v, j.name, err);
    // Q4G32: a non-finite weight would poison its group, so reject the tensor up front
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            err = "tensor '" + j.name + "': element " + std::to_string(i) +
                  " is not finite; quantizing it would be garbage";
            return false;
        }
    }
    const int cols = static_cast<int>(j.cols);
    const size_t rb = c3_q4g32_row_bytes(cols);
    std::vector<uint8_t> row(rb);
    for (uint64_t r = 0; r < j.rows; ++r) {
        c3_q4g32_pack_row(v.data() + r * j.cols, cols, row.data());
        if (!write_all(f, row.data(), rb, j.name, err)) return false;
    }
    return true;
}

int fail(const std::string& msg) {
    std::fprintf(stderr, "c3_quantize: error: %s\n", msg.c_str());
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    bool have_input = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") return usage(0);
        if (arg == "--out") {
            if (i + 1 >= argc) return usage(2);
            opt.out = argv[++i];
        } else if (arg == "--keep-bf16-trunk") {
            opt.keep_bf16_trunk = true;
        } else if (arg == "--dry-run") {
            opt.dry_run = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "c3_quantize: unknown option '%s'\n", arg.c_str());
            return usage(2);
        } else if (!have_input) {
            opt.input = arg;
            have_input = true;
        } else {
            std::fprintf(stderr, "c3_quantize: a second input ('%s') makes no sense\n",
                         arg.c_str());
            return usage(2);
        }
    }
    if (!have_input) return usage(2);

    std::string err;
    std::error_code ec;
    C3ShardedSafetensors sharded;
    C3SafetensorsShard single;
    Source src;
    const bool sharded_mode = std::filesystem::is_directory(opt.input, ec);
    if (sharded_mode) {
        if (!C3ShardedSafetensors::open(opt.input, "model.safetensors.index.json", sharded, err))
            return fail(err);
        src.sharded = &sharded;
    } else if (std::filesystem::is_regular_file(opt.input, ec)) {
        if (!single.parse_file(opt.input, err)) return fail(opt.input + ": " + err);
        src.single = &single;
    } else {
        return fail("'" + opt.input +
                    "' is neither a model directory with a model.safetensors.index.json nor a "
                    ".safetensors file");
    }

    // every tensor name, in natural order
    std::vector<std::string> names;
    if (sharded_mode) {
        for (const auto& kv : sharded.index().weight_map()) names.push_back(kv.first);
    } else {
        for (const auto& t : single.tensors()) names.push_back(t.name);
    }
    if (names.empty()) return fail("no tensors in '" + opt.input + "'");
    std::sort(names.begin(), names.end(), natural_less);

    // classify everything, validate shapes and dtypes, size the data section
    std::vector<Job> jobs;
    jobs.reserve(names.size());
    for (const std::string& name : names) {
        const C3TensorInfo* t = nullptr;
        if (!src.info(name, t, err)) return fail(err);
        const bool is_2d = t->shape.size() == 2;
        const uint64_t cols = is_2d ? t->shape[1] : 0;
        const Role role = classify(name, is_2d, cols);

        // a routed-expert name on a non-2-D tensor is a checkpoint problem, not a downgrade
        if (!is_2d && has(name, ".experts.") && !has(name, ".shared_experts.") &&
            (name.ends_with(".up_proj.weight") || name.ends_with(".down_proj.weight"))) {
            std::fprintf(stderr,
                         "c3_quantize: error: '%s' looks like a routed-expert projection but "
                         "has %d dims\n",
                         name.c_str(), static_cast<int>(t->shape.size()));
            return 1;
        }

        Job j;
        j.name = name;
        j.numel = t->numel;
        if (t->dtype != loader::C3SfDType::BF16 && t->dtype != loader::C3SfDType::F32)
            return fail("tensor '" + name + "' is " + t->dtype_name +
                        "; this tool reads BF16 and F32 checkpoints");
        if (role == Role::kExactFp32) {
            j.dtype = kC3Q4DtypeFP32;
            j.rows = t->numel;  // exact entries are flat: rows = the element count, cols = 1
            j.cols = 1;
            j.data_bytes = t->numel * 4ull;
        } else {
            if (!is_2d)
                return fail("'" + name + "' quantizes but has " +
                            std::to_string(t->shape.size()) + " dims (want 2)");
            j.rows = t->shape[0];
            j.cols = t->shape[1];
            if (j.rows == 0 || j.rows > 0xFFFFFFFFull || j.cols > 0xFFFFFFFFull ||
                !c3_q4g32_cols_ok(static_cast<int>(j.cols)))
                return fail("tensor '" + name + "' is " + std::to_string(j.rows) + "x" +
                            std::to_string(j.cols) +
                            "; the column count must be positive and a multiple of the group "
                            "size 32");
            if (role == Role::kExpertQ4) {
                j.dtype = kC3Q4DtypeQ4G32;
            } else if (opt.keep_bf16_trunk) {
                // never lossy: a BF16 source stays BF16, an F32 source stays FP32
                j.dtype =
                    t->dtype == loader::C3SfDType::BF16 ? kC3Q4DtypeBF16 : kC3Q4DtypeFP32;
            } else {
                j.dtype = kC3Q4DtypeQ4G32;
            }
            j.data_bytes =
                j.dtype == kC3Q4DtypeBF16
                    ? t->numel * 2ull
                    : (j.dtype == kC3Q4DtypeFP32
                           ? t->numel * 4ull
                           : static_cast<uint64_t>(j.rows) *
                                 c3_q4g32_row_bytes(static_cast<int>(j.cols)));
        }
        jobs.push_back(std::move(j));
    }

    // the layout: header, table, then 16-byte-aligned data runs
    uint64_t off = kC3Q4HeaderBytes + static_cast<uint64_t>(jobs.size()) * kC3Q4EntryBytes;
    for (Job& j : jobs) {
        j.data_offset = (off + 15ull) & ~15ull;
        off = j.data_offset + j.data_bytes;
    }

    // the header + entry table
    std::vector<uint8_t> head;
    head.reserve(static_cast<size_t>(kC3Q4HeaderBytes) +
                 jobs.size() * static_cast<size_t>(kC3Q4EntryBytes));
    c3_q4g32_pack_header_append(head, static_cast<uint32_t>(jobs.size()));
    for (const Job& j : jobs) {
        C3Q4PackEntry e;
        e.name = j.name;
        e.rows = static_cast<uint32_t>(j.rows);
        e.cols = static_cast<uint32_t>(j.cols);
        e.data_offset = j.data_offset;
        e.data_bytes = j.data_bytes;
        e.dtype = j.dtype;
        if (!c3_q4g32_pack_entry_append(head, e, err)) return fail(err);
    }

    // the accounting (printed for a dry run too - it sizes the pack without touching a byte)
    const Stats st = stats_of(jobs);
    uint64_t total = head.size();
    for (const Job& j : jobs) total += j.data_bytes;
    std::printf("c3_quantize: %s -> %s%s\n", opt.input.c_str(), opt.out.c_str(),
                opt.dry_run ? " (dry run: nothing written)" : "");
    std::printf("  tensors: %zu total:", jobs.size());
    for (int d = 0; d < 3; ++d)
        std::printf(" %d x %s / %s B", static_cast<int>(st.tensors[static_cast<size_t>(d)]),
                    dtype_name(static_cast<uint8_t>(d)),
                    gib(st.bytes[static_cast<size_t>(d)]).c_str());
    std::printf("\n");
    const double ratio = st.expert_q4_bytes != 0
                             ? static_cast<double>(st.expert_bf16_bytes) /
                                   static_cast<double>(st.expert_q4_bytes)
                             : 0.0;
    std::printf("  routed experts: %llu matrices, %llu weights: BF16 %s GiB -> Q4G32 %s GiB "
                "(%.2fx smaller)\n",
                static_cast<unsigned long long>(st.expert_matrices),
                static_cast<unsigned long long>(st.expert_params),
                gib(st.expert_bf16_bytes).c_str(), gib(st.expert_q4_bytes).c_str(), ratio);
    std::printf("  pack size: %s B (header %d B + table %d B/entry + data)\n", gib(total).c_str(),
                static_cast<int>(kC3Q4HeaderBytes), static_cast<int>(kC3Q4EntryBytes));

    if (opt.dry_run) return 0;

    std::ofstream f(opt.out, std::ios::binary | std::ios::trunc);
    if (!f) return fail("cannot open '" + opt.out + "' for writing");
    if (!write_all(f, head.data(), head.size(), "the pack header + table", err)) {
        f.close();
        std::remove(opt.out.c_str());  // never leave a partial pack behind
        return fail(err);
    }
    size_t done = 0;
    uint64_t pos = head.size();  // the stream position; the table's offsets are 16-aligned
    static const char zeros[16] = {0};
    for (const Job& j : jobs) {
        if (j.data_offset > pos) {  // the alignment pad between the table / tensors
            const uint64_t pad = j.data_offset - pos;
            if (!write_all(f, zeros, static_cast<size_t>(pad), "the alignment pad", err)) {
                f.close();
                std::remove(opt.out.c_str());
                return fail(err);
            }
        }
        if (!write_tensor(f, j, src, err)) {
            f.close();
            std::remove(opt.out.c_str());
            return fail(err);
        }
        pos = j.data_offset + j.data_bytes;
        if (++done % 512 == 0)
            std::fprintf(stderr, "c3_quantize: %zu / %zu tensors\n", done, jobs.size());
    }
    f.close();
    if (!f) {
        std::remove(opt.out.c_str());
        return fail("closing '" + opt.out + "' failed (disk full?)");
    }
    std::printf("  written\n");
    return 0;
}
