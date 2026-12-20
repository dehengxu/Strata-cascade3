// engine/src/cascade3/c3_main.cpp - the Cascade-3 engine binary (strata-cascade3): the whole
// merged tree in one runnable engine.
//
// It combines the six merged modules around one binary: the config layer (c3_config.hpp, the
// 52-letter pattern and the per-slot sizing), the memory planner (plan/c3_memory_plan.hpp, the
// [c3] PLAN startup line), the safetensors loader (loader/c3_safetensors.hpp, the BF16 shard
// reader), the three block references (mamba2/, attn/, moe/, plain FP32) behind the runtime's
// injected-mixer trunk (runtime/c3_forward.hpp) and the stdin/stdout line protocol
// (serve/c3_serve_proto.hpp).  The weight-source, expert-cache and mixer shapes below mirror
// c3_parity_check.cpp - the same verified structures, changed to return errors instead of
// die()ing so a serving engine can fail one request cleanly.  Hoisting the shared shapes into
// a header both files include is a later refactor; this file keeps the parity check untouched.
//
// CLI:
//   strata-cascade3 --plan-only [--ctx N] [--slots N]
//   strata-cascade3 --serve [--model-dir DIR] [--backend cpu|cuda] [--ctx N] [--slots N]
//                   [--expert-cache-mb N]
//   strata-cascade3 --help
//
//   --model-dir DIR      the checkpoint directory: model.safetensors.index.json plus the BF16
//                        shards, or a single model.safetensors.  Optional: without it the
//                        session serves the protocol with weights unloaded and every GEN
//                        answers ERR model_not_loaded.  With it, the weights load before the
//                        READY banner and a load failure exits 2 before serving.
//   --ctx N              the context ceiling per slot, in tokens (default 131072).  The
//                        session caps every request at it; the plan line prints the KV cost.
//   --slots N            parallel slots, each with its own Mamba-2 state and KV slice
//                        (default 1).  A GEN takes the next slot round-robin and resets it:
//                        the protocol has no conversation cache, so a request never reads a
//                        slot's stale state.
//   --plan-only          print the real '[c3] PLAN ...' line for --ctx/--slots and exit 0.
//                        No weights are read, no GPU is touched.
//   --backend cpu|cuda   what the binary reaches for at startup (default: cuda when compiled
//                        with the kernels, cpu otherwise; --backend cpu on a CUDA build skips
//                        the GPU entirely).  cpu: the verified FP32 references with the
//                        streaming routed-expert LRU cache, exactly c3_parity_check's path.
//                        cuda: the binary links the three kernel libraries and at startup
//                        launches one decode of each family on zero data (a real launch, the
//                        result copied back and checked) - and then serves on the CPU
//                        references, because the full GPU path is still being wired: the
//                        BF16/quant trunk matmuls, the embedding row decode, the lm_head GEMV
//                        and a card-side expert cache have no CUDA implementation yet.  The
//                        binary claims exactly that, on the [c3] gpu: lines, and INFO reports
//                        backend=cpu (what computes) with a gpu= field (what the GPU does).
//   --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096; a top-6 selection
//                        is 240 MB FP32, so 4096 holds about 16 layers' worth).
//
// Protocol (--serve): the session prints INFO engine=strata-cascade3-0 arch=nemotron_h_moe
// backend=cpu max_ctx=<ctx> blocks=52 vocab=131072 slots=<n> weights=<loaded|unloaded> gpu=<...>
// then READY <ctx> stop, then answers GEN with T lines and a 5-field DONE (or ERR, and stays
// alive), STOP mid-request, QUIT/EXIT/EOF a clean exit 0.  EOS ids 2 and 11 (the config's
// eos_token_ids).  The [c3] ... startup logs share stdout with the protocol lines and all come
// before the INFO; the plan line is the first line printed, the way the family's engines log
// their startup.
//
// Memory (cpu backend, a loaded model): nothing close to the checkpoint's 63 GB is ever held.
// The routed experts (about 60 GB BF16) stream through the LRU cache, the Mamba-2 and
// attention weights and the shared experts stay resident in FP32 (about 6 GB), the embedding
// table stays as BF16 bits (704 MB, one row decoded per token) and the lm_head is FP32
// (1.4 GB, read by every step).  The KV cache (FP32, the verified dtype, twice the plan's
// BF16 KV rate) grows with the requests up to --ctx.  A bare --serve holds none of this.
//
// Exit codes: 0 ran as asked (--plan-only printed its line, --serve ended on QUIT, EXIT or
// EOF), 2 an operational error (bad arguments, a missing or wrong checkpoint, a load failure
// before the banner).
//
// Build (the CMakeLists.txt beside this file): an optional target, built whenever this tree
// configures, with the CUDA kernels linked in under -DSTRATA_CASCADE3_CUDA=ON (needs a CUDA
// toolkit; the CPU-only build stays the default, and the eight ctest targets never change):
//
//   cmake -S engine/src/cascade3 -B build-cascade3
//   cmake --build build-cascade3 --target strata-cascade3
//
// By hand, CPU-only:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_main.cpp -o strata-cascade3
#include "c3_config.hpp"
#include "plan/c3_memory_plan.hpp"
#include "loader/c3_safetensors.hpp"
#include "runtime/c3_forward.hpp"
#include "mamba2/c3_mamba2_ref.hpp"
#include "attn/c3_attn_ref.hpp"
#include "moe/c3_moe_ref.hpp"
#include "serve/c3_serve_proto.hpp"

#if C3_MAIN_WITH_CUDA
#include "mamba2/c3_mamba2_cuda.cuh"
#include "attn/c3_attn_cuda.cuh"
#include "moe/c3_moe_cuda.cuh"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <numeric>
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
using strata::cascade3::runtime::c3_argmax;
using strata::cascade3::runtime::c3_forward_step;
namespace c3plan = strata::cascade3::plan;
namespace c3serve = strata::cascade3::serve;

namespace {

// ---- constants ----------------------------------------------------------------

// Compiled with the CUDA kernels (the CMakeLists.txt defines C3_MAIN_WITH_CUDA=1); the
// preprocessor reads an undefined identifier as 0, so the plain g++ line stays CPU-only.
#if C3_MAIN_WITH_CUDA
constexpr bool kCompiledWithCuda = true;
#else
constexpr bool kCompiledWithCuda = false;
#endif
constexpr long long kDefaultCtx = 131072;            // the config's context_length
constexpr double kDefaultExpertCacheMb = 4096.0;     // the serve default (the parity check's is 2048)

// ---- exit paths ---------------------------------------------------------------

[[noreturn]] void die(const std::string& msg) {
    std::printf("strata-cascade3: error: %s\n", msg.c_str());
    std::fflush(stdout);
    std::exit(2);
}

// The [c3] channel: the startup logs, one line each, all before the protocol banner.
void log_line(const std::string& msg) {
    std::printf("[c3] %s\n", msg.c_str());
    std::fflush(stdout);
}

// ---- arguments ----------------------------------------------------------------

struct Args {
    std::string model_dir;
    long long ctx = kDefaultCtx;
    int slots = 1;
    bool plan_only = false;
    bool serve = false;
    std::string backend;  // "", "cpu" or "cuda"; "" is the compiled default
    double expert_cache_mb = kDefaultExpertCacheMb;
};

void usage() {
    std::printf(
        "strata-cascade3 - the Cascade-3 engine binary: plan, serve, the merged tree in one process\n"
        "\n"
        "usage:\n"
        "  strata-cascade3 --plan-only [--ctx N] [--slots N]\n"
        "  strata-cascade3 --serve [--model-dir DIR] [--backend cpu|cuda] [--ctx N] [--slots N]\n"
        "                  [--expert-cache-mb N]\n"
        "  strata-cascade3 --help\n"
        "\n"
        "  --model-dir DIR      the checkpoint directory (model.safetensors.index.json plus its\n"
        "                       BF16 shards, or a single model.safetensors).  Optional: without\n"
        "                       it --serve runs with weights unloaded and GEN answers ERR\n"
        "                       model_not_loaded.\n"
        "  --ctx N              the context ceiling per slot, tokens (default 131072)\n"
        "  --slots N            parallel slots (default 1); a GEN takes the next slot round-robin\n"
        "  --plan-only          print the '[c3] PLAN ...' line for --ctx/--slots and exit 0\n"
        "  --backend cpu|cuda   the startup backend (default cuda when compiled with the CUDA\n"
        "                       kernels, cpu otherwise); either way the model computes on the\n"
        "                       verified CPU references in this version, and the [c3] gpu: lines\n"
        "                       say exactly what the GPU part does\n"
        "  --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096)\n"
        "\n"
        "exit: 0 ran as asked, 2 an operational error.\n");
}

int parse_int(const char* text, const std::string& what) {
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE) die(what + ": '" + text + "' is not an integer");
    if (v > 2147483647LL || v < -2147483648LL) die(what + ": '" + text + "' is out of range");
    return static_cast<int>(v);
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
        auto int_value = [&](const std::string& flag) -> int {
            return parse_int(value(flag), flag);
        };
        if (name == "--help" || name == "-h") {
            usage();
            std::exit(0);
        } else if (name == "--model-dir") {
            a.model_dir = value(name);
        } else if (name == "--ctx") {
            const long long v = int_value(name);
            if (v < 1) die("--ctx must be at least 1 token");
            if (v > 2147483647LL) die("--ctx: the session's context is an int, 2147483647 at most");
            a.ctx = v;
        } else if (name == "--slots") {
            a.slots = int_value(name);
            if (a.slots < 1) die("--slots must be at least 1");
        } else if (name == "--plan-only") {
            a.plan_only = true;
        } else if (name == "--serve") {
            a.serve = true;
        } else if (name == "--backend") {
            a.backend = value(name);
            if (a.backend != "cpu" && a.backend != "cuda") die("--backend is cpu or cuda, not '" + a.backend + "'");
        } else if (name == "--expert-cache-mb") {
            errno = 0;
            char* end = nullptr;
            const double v = std::strtod(value(name), &end);
            if (end == nullptr || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0)
                die("--expert-cache-mb: a finite number of MB, 0 or more");
            a.expert_cache_mb = v;
        } else {
            die("unknown argument '" + arg + "' (try --help)");
        }
    }
    if (a.plan_only && a.serve) die("--plan-only and --serve are two modes; pick one");
    if (!a.plan_only && !a.serve) die("pick a mode: --plan-only or --serve (try --help)");
    return a;
}

// ---- the plan line ------------------------------------------------------------

// The startup line, the way the server logs it at [c3] PLAN - the e2e test's scenario, the one
// the fork serves on: 4.5/4.5 bpw (Q4_K_M), the plan's 16 GiB card defaults with the 512 MiB
// reserve, and 64 GiB of host to pin the overflow experts into, shaped by --ctx/--slots.
std::string plan_line(const Args& a) {
    c3plan::C3PlanInput in;
    in.max_ctx = a.ctx;
    in.n_slots = a.slots;
    in.host_ram_bytes = static_cast<uint64_t>(64) << 30;
    const c3plan::C3MemoryPlan p = c3plan::plan_c3_memory(in);
    return c3plan::format_plan_line(in, p);
}

// ---- the checkpoint -----------------------------------------------------------
//
// The parity check's WeightSource, unchanged in behavior: one tensor source for both layouts -
// a sharded checkpoint (model.safetensors.index.json plus its shards, the real model's layout)
// or a single model.safetensors.  The first info() call on the sharded path parses every
// shard's header, so a wrong name or shape fails before any compute.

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

std::string tensor_name(int block, const char* leaf) { return block_prefix(block) + leaf; }

// ---- the routed-expert LRU cache ----------------------------------------------
//
// The parity check's ExpertCache, unchanged: a MoE block routes first (the gate is resident)
// and only the token's top-6 experts are read, decoded to FP32 and cached here under
// (block, expert).  Eviction is plain LRU over the byte budget.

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

// ---- per-layer weights --------------------------------------------------------

// One Mamba-2 block's weights, owned, with the slot pool (the engine serves n_slots slots).
struct MambaLayer {
    explicit MambaLayer(int n_slots) : states(n_slots) {}

    std::vector<float> in_proj;      // [10304 x d_model]
    std::vector<float> out_proj;     // [d_model x 4096]
    std::vector<float> conv_weight;  // [6144 x 4] (the checkpoint's [6144, 1, 4] flattens to this)
    std::vector<float> conv_bias;    // [6144]
    std::vector<float> a_log;        // [64]
    std::vector<float> dt_bias;      // [64]
    std::vector<float> d_skip;       // [64]
    std::vector<float> norm;         // [4096]
    C3Mamba2States states;           // one pool entry per serving slot
};

// One MoE block's always-needed weights: the router and the shared expert.  The routed
// experts live in the ExpertCache.
struct MoeLayerStatic {
    std::vector<float> gate;       // [128 x d_model]
    std::vector<float> bias;       // [128] (e_score_correction_bias)
    std::vector<float> shared_up;  // [3712 x d_model]
    std::vector<float> shared_down;
};

// ---- the three mixers, as the trunk's injected interfaces ----------------------
//
// The parity check's three, wired to the serving engine's slot/position state: the runtime's
// MambaFn/AttnFn/MoeFn interfaces carry no slot argument, so the engine sets the request's
// slot and the token's cache position before each c3_forward_step, the way c3_e2e_test sets
// seq_slot.  Calls are sequential (one GEN at a time), so one scratch serves all layers.

class ServeMamba final : public runtime::MambaFn {
public:
    std::vector<MambaLayer> layers;  // one per mamba_idx
    int slot = 0;                    // the request's slot, set by the engine before each step

    ServeMamba(int n_layers, int n_slots)
        : layers(static_cast<size_t>(n_layers > 0 ? n_layers : 1), MambaLayer(n_slots)) {}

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
        c3_mamba2_decode_step(w, l.states, slot, x_norm, out, scratch);
    }

    C3Mamba2Scratch scratch;  // calls are sequential, so one scratch serves all layers
};

class ServeAttn final : public runtime::AttnFn {
public:
    std::vector<C3AttnWeights> layers;  // owns the q/k/v/o vectors, one per attn_idx
    C3KVCache kv;                       // n_slots slots, one pool
    int slot = 0;                       // the request's slot, set by the engine before each step
    int pos = 0;                        // the current token's cache position, same

    explicit ServeAttn(int n_layers) : layers(static_cast<size_t>(n_layers > 0 ? n_layers : 1)) {}

    void operator()(int attn_idx, const float* x_norm, float* out) override {
        c3_attn_decode(layers[static_cast<size_t>(attn_idx)], kv, slot, attn_idx, x_norm, pos,
                       nullptr, out);
    }
};

class ServeMoe final : public runtime::MoeFn {
public:
    C3MoeDims dims;                      // the real MoE geometry
    std::vector<MoeLayerStatic> layers;  // gate + bias + shared expert, one per moe_idx
    std::vector<int> block_of_idx;       // moe_idx -> block number (the HF names need it)
    ExpertCache* cache = nullptr;
    WeightSource* src = nullptr;
    std::string load_err;  // an expert-load failure: the engine fails the request with it
    std::vector<float> acc, hbuf, obuf;  // the block's scratch (2688 / 3712 / 3712)
    std::vector<int> ids;
    std::vector<float> ws;

    explicit ServeMoe(int n_moe)
        : dims(), layers(static_cast<size_t>(n_moe > 0 ? n_moe : 1)),
          block_of_idx(static_cast<size_t>(n_moe > 0 ? n_moe : 1), -1) {
        acc.resize(static_cast<size_t>(dims.hidden));
        hbuf.resize(static_cast<size_t>(std::max(dims.moe_intermediate, dims.shared_intermediate)));
        obuf.resize(hbuf.size());
        ids.resize(static_cast<size_t>(dims.top_k));
        ws.resize(static_cast<size_t>(dims.top_k));
    }

    void operator()(int moe_idx, const float* x_norm, float* out) override {
        if (!load_err.empty()) {  // the request is already failing: spend nothing on it
            for (int h = 0; h < dims.hidden; ++h) out[h] = 0.0f;
            return;
        }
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
        // The routed experts, in selection order - the routed-sum lines of c3_moe_block, with
        // expert e's weights faulted in by id rather than addressed out of a table.
        const int block = block_of_idx[static_cast<size_t>(moe_idx)];
        for (int k = 0; k < dims.top_k; ++k) {
            const int e = ids[static_cast<size_t>(k)];
            cache_err_.clear();
            const ExpertNode* n =
                cache->ensure(block, e,
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".up_proj.weight",
                              tensor_name(block, ".mixer.experts.") + std::to_string(e) +
                                  ".down_proj.weight",
                              *src, cache_err_);
            if (!n) {
                load_err = "block " + std::to_string(block) + ", expert " + std::to_string(e) +
                           ": " + cache_err_;
                for (int h = 0; h < H; ++h) out[h] = 0.0f;
                return;
            }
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

private:
    std::string cache_err_;
};

// ---- the CPU engine -----------------------------------------------------------
//
// The loaded model plus the one step the protocol's C3StepFn needs.  The step is the parity
// check's run_prompt shape, one token at a time, with the request's slot picked round-robin
// and reset at the request's first call: a recurrent state must never leak across requests.

class CpuEngine {
public:
    CpuEngine(const C3Config& cfg, int n_slots, long long max_ctx, double expert_cache_mb)
        : cfg_(cfg),
          n_slots_(n_slots),
          max_ctx_(max_ctx),
          mamba_(cfg_.num_mamba, n_slots_),
          attn_(cfg_.num_attention),
          moe_(cfg_.num_moe),
          experts_(static_cast<size_t>(expert_cache_mb * 1024.0 * 1024.0)) {
        x_.assign(static_cast<size_t>(cfg_.hidden_size), 0.0f);
        logits_.assign(static_cast<size_t>(cfg_.vocab_size), 0.0f);
        prob_.assign(static_cast<size_t>(cfg_.vocab_size), 0.0f);
    }

    bool loaded() const { return loaded_; }

    bool load(const std::string& model_dir, std::string& err) {
        if (!src_.open(model_dir, err)) {
            err = model_dir + ": " + err;
            return false;
        }
        if (!load_globals(err)) return false;
        if (!load_blocks(err)) return false;
        build_plan();
        loaded_ = true;
        return true;
    }

    // The protocol's decode step: the first call of a request (generated empty) prefills the
    // whole prompt and samples the first token; every later call feeds the last generated
    // token and samples the next one.
    bool step(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
              std::string& err) {
        try {
            return step_impl(req, generated, next_id, err);
        } catch (const std::bad_alloc&) {
            err = "out of host memory";
            return false;
        }
    }

    // The routed-expert cache's counters, for the startup log after the first requests.
    uint64_t expert_bytes_loaded() const { return experts_.bytes_loaded(); }
    uint64_t expert_pairs_loaded() const { return experts_.pairs_loaded(); }

private:
    bool step_impl(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                   std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        if (generated.empty()) {
            // ---- a new request: the next slot round-robin, its state reset, its KV sized ----
            cur_slot_ = requests_ % n_slots_;
            ++requests_;
            cur_pos_ = 0;
            for (MambaLayer& l : mamba_.layers) l.states.reset(cur_slot_);
            rng_ = splitmix_seed(req.seed);
            // The KV the whole request can touch: the prompt plus the cap, bounded by ctx.
            // The cache grows on demand (FP32, twice the plan's BF16 KV rate); a shorter
            // request reuses what fits, and every request only reads what it wrote.
            const long long need = static_cast<long long>(req.prompt.size()) + req.max_new + 1;
            if (!ensure_kv(std::min(need, max_ctx_), err)) return false;
            if (req.prompt.empty()) {  // the parser rejects an empty prompt; belt and braces
                err = "empty_prompt";
                return false;
            }
            for (const int tok : req.prompt)
                if (!run_token(tok, err)) return false;
            next_id = sample(req);
            return true;
        }
        if (!run_token(generated.back(), err)) return false;
        next_id = sample(req);
        return true;
    }

    // One token through the trunk: the embedding row, the 52 blocks, the logits.  The moe
    // mixer's load_err (a failed expert read) fails the request with it.
    bool run_token(int token, std::string& err) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        decode_embed_row(token, x_);
        mamba_.slot = cur_slot_;
        attn_.slot = cur_slot_;
        attn_.pos = cur_pos_;
        moe_.load_err.clear();
        c3_forward_step(plan_, w_, mixers_, x_.data(), logits_.data());
        ++cur_pos_;
        if (!moe_.load_err.empty()) {
            err = moe_.load_err;
            return false;
        }
        for (const float v : logits_)
            if (!std::isfinite(v)) {
                err = "non_finite_logits";
                return false;
            }
        return true;
    }

    void decode_embed_row(int token, std::vector<float>& out) {
        const size_t d = static_cast<size_t>(cfg_.hidden_size);
        const size_t off = static_cast<size_t>(token) * d;
        if (embed_elem_ == 2) {
            for (size_t i = 0; i < d; ++i)
                out[i] = c3_sf_le_bf16_to_f32(embed_bits_.data() + (off + i) * 2);
        } else {
            for (size_t i = 0; i < d; ++i)
                out[i] = c3_sf_le_f32(embed_bits_.data() + (off + i) * 4);
        }
    }

    // The KV cache: grown on demand, slot-indexed.  A realloc wipes the pool, which is safe
    // only because one request runs at a time and every request writes before it reads.
    bool ensure_kv(long long want, std::string& err) {
        if (want < 1) want = 1;
        if (want > max_ctx_) want = max_ctx_;
        if (attn_.kv.n_slots == n_slots_ && attn_.kv.capacity >= want) return true;
        attn_.kv.alloc(n_slots_, static_cast<int>(want), C3KVDType::F32);
        if (attn_.kv.data.size() != attn_.kv.total_elems() * attn_.kv.elem_size()) {
            err = "out of host memory (the KV cache)";
            return false;
        }
        return true;
    }

    // ---- loading ----

    bool want_shape(const C3TensorInfo& t, const std::string& name,
                    std::initializer_list<uint64_t> dims, std::string& err) const {
        bool ok = t.shape.size() == dims.size();
        {
            size_t i = 0;
            for (const uint64_t want : dims)
                ok = ok && i < t.shape.size() && t.shape[i++] == want;
        }
        if (ok) return true;
        std::string got, want_s;
        for (const uint64_t g : t.shape) got += (got.empty() ? "" : " x ") + std::to_string(g);
        for (const uint64_t w : dims) want_s += (want_s.empty() ? "" : " x ") + std::to_string(w);
        err = "'" + name + "' has shape [" + got + "]; the run needs [" + want_s + "]";
        return false;
    }

    bool want_fp(const C3TensorInfo& t, const std::string& name, std::string& err) const {
        if (t.dtype == loader::C3SfDType::BF16 || t.dtype == loader::C3SfDType::F32) return true;
        err = "'" + name + "' is " + t.dtype_name + "; the reader decodes BF16 and F32 only";
        return false;
    }

    const C3TensorInfo* require_info(const std::string& name, std::string& err) const {
        std::string e;
        const C3TensorInfo* t = src_.info(name, e);
        if (!t) {
            err = e.empty() ? "the checkpoint has no tensor '" + name + "'" : e;
            return nullptr;
        }
        return t;
    }

    bool load_f32(const std::string& name, std::initializer_list<uint64_t> dims,
                  std::vector<float>& out, std::string& err) {
        const C3TensorInfo* t = require_info(name, err);
        if (!t) return false;
        if (!want_shape(*t, name, dims, err)) return false;
        if (!want_fp(*t, name, err)) return false;
        if (!src_.f32(name, out, err)) return false;
        return true;
    }

    bool load_globals(std::string& err) {
        // The embedding table stays as bits (704 MB BF16); one row decodes per token.
        {
            const std::string name = "backbone.embeddings.weight";
            const C3TensorInfo* t = require_info(name, err);
            if (!t) return false;
            if (!want_shape(*t, name,
                            {static_cast<uint64_t>(cfg_.vocab_size),
                             static_cast<uint64_t>(cfg_.hidden_size)},
                            err))
                return false;
            if (!want_fp(*t, name, err)) return false;
            embed_elem_ = t->dtype == loader::C3SfDType::BF16 ? 2 : 4;
            if (!src_.bytes(name, embed_bits_, err)) return false;
        }
        if (!load_f32("backbone.norm_f.weight", {static_cast<uint64_t>(cfg_.hidden_size)}, norm_f_,
                      err))
            return false;
        block_norms_.assign(static_cast<size_t>(cfg_.num_blocks()) *
                                static_cast<size_t>(cfg_.hidden_size),
                            0.0f);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            std::vector<float> v;
            if (!load_f32(tensor_name(b, ".norm.weight"),
                          {static_cast<uint64_t>(cfg_.hidden_size)}, v, err))
                return false;
            std::copy(v.begin(), v.end(),
                      block_norms_.begin() + static_cast<std::ptrdiff_t>(
                                                 static_cast<size_t>(b) *
                                                 static_cast<size_t>(cfg_.hidden_size)));
        }
        // The real lm_head: serve runs the real tail on every step (the parity check loads it
        // only for a full-trunk comparison; the engine has no truncated-trunk mode).
        return load_f32("lm_head.weight",
                        {static_cast<uint64_t>(cfg_.vocab_size),
                         static_cast<uint64_t>(cfg_.hidden_size)},
                        lm_head_, err);
    }

    bool load_blocks(std::string& err) {
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                MambaLayer& l = mamba_.layers[static_cast<size_t>(blk.mamba_idx)];
                if (!load_f32(tensor_name(b, ".mixer.in_proj.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_in_proj_rows()), dd}, l.in_proj, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.out_proj.weight"), {dd, static_cast<uint64_t>(cfg_.mamba_d_inner())},
                              l.out_proj, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.conv1d.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_conv_dim()), 1,
                               static_cast<uint64_t>(cfg_.mamba_d_conv)},
                              l.conv_weight, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.conv1d.bias"),
                              {static_cast<uint64_t>(cfg_.mamba_conv_dim())}, l.conv_bias, err))
                    return false;
                // One A per SSM head: A = -exp(A_log), [64].  A [64, 128] A_log would be a
                // different Mamba-2 formulation than the reference implements; the shape check
                // says so plainly instead of mis-reading it.
                if (!load_f32(tensor_name(b, ".mixer.A_log"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.a_log, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.dt_bias"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.dt_bias, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.D"), {static_cast<uint64_t>(cfg_.mamba_n_heads)},
                              l.d_skip, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.norm.weight"),
                              {static_cast<uint64_t>(cfg_.mamba_d_inner())}, l.norm, err))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                C3AttnWeights w;
                if (!load_f32(tensor_name(b, ".mixer.q_proj.weight"), {qd, dd}, w.wq, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd}, w.wk, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd}, w.wv, err)) return false;
                if (!load_f32(tensor_name(b, ".mixer.o_proj.weight"), {dd, qd}, w.wo, err)) return false;
                attn_.layers[static_cast<size_t>(blk.attn_idx)] = std::move(w);
                break;
            }
            case BlockKind::MOE: {
                MoeLayerStatic& l = moe_.layers[static_cast<size_t>(blk.moe_idx)];
                if (!load_f32(tensor_name(b, ".mixer.gate.weight"),
                              {static_cast<uint64_t>(cfg_.n_experts), dd}, l.gate, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                              {static_cast<uint64_t>(cfg_.n_experts)}, l.bias, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.shared_experts.up_proj.weight"),
                              {static_cast<uint64_t>(cfg_.shared_expert_intermediate), dd},
                              l.shared_up, err))
                    return false;
                if (!load_f32(tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                              {dd, static_cast<uint64_t>(cfg_.shared_expert_intermediate)},
                              l.shared_down, err))
                    return false;
                break;
            }
            }
        }
        // The moe mixer's pool-index -> block-number map is what its HF tensor names need.
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind == BlockKind::MOE)
                moe_.block_of_idx[static_cast<size_t>(blk.moe_idx)] = b;
        }
        // Every routed expert's name and shape validates up front (header entries only, no
        // tensor reads): a wrong checkpoint fails here, before the first request.
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const C3TensorInfo* up = require_info(ex + ".up_proj.weight", err);
                if (!up) return false;
                if (!want_shape(*up, ex + ".up_proj.weight",
                                {static_cast<uint64_t>(cfg_.moe_intermediate), dd}, err))
                    return false;
                const C3TensorInfo* down = require_info(ex + ".down_proj.weight", err);
                if (!down) return false;
                if (!want_shape(*down, ex + ".down_proj.weight",
                                {dd, static_cast<uint64_t>(cfg_.moe_intermediate)}, err))
                    return false;
            }
        }
        return true;
    }

    void build_plan() {
        // The real vocab: serve runs the real tail on every step.
        plan_ = runtime::c3_forward_plan_from_config(cfg_);
        w_.block_norms = block_norms_.data();
        w_.final_norm = norm_f_.data();
        w_.lm_head = lm_head_.data();
        mixers_.mamba = &mamba_;
        mixers_.attn = &attn_;
        mixers_.moe = &moe_;
        moe_.cache = &experts_;
        moe_.src = &src_;
    }

    // ---- sampling ----

    int sample(const c3serve::C3GenRequest& req) {
        const int V = cfg_.vocab_size;
        if (req.temperature <= 0.0f) return c3_argmax(logits_.data(), V);
        // Temperature sampling, then the top-k / top-p cutoffs on the sorted list, then one
        // draw off the request's seed.  Everything FP32; the seed makes a request replay.
        const float inv_t = 1.0f / req.temperature;
        float zmax = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            prob_[static_cast<size_t>(i)] = logits_[static_cast<size_t>(i)] * inv_t;
            if (prob_[static_cast<size_t>(i)] > zmax) zmax = prob_[static_cast<size_t>(i)];
        }
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
            const double p = std::exp(static_cast<double>(prob_[static_cast<size_t>(i)] - zmax));
            prob_[static_cast<size_t>(i)] = static_cast<float>(p);
            sum += p;
        }
        for (int i = 0; i < V; ++i) prob_[static_cast<size_t>(i)] /= static_cast<float>(sum);
        if (req.top_k > 0 || req.top_p < 1.0f) {
            if (order_.size() != static_cast<size_t>(V)) {
                order_.resize(static_cast<size_t>(V));
                std::iota(order_.begin(), order_.end(), 0);
            }
            std::sort(order_.begin(), order_.end(), [this](int a, int b) {
                return prob_[static_cast<size_t>(a)] > prob_[static_cast<size_t>(b)];
            });
            size_t n = static_cast<size_t>(V);
            if (req.top_k > 0) n = std::min(n, static_cast<size_t>(std::max(req.top_k, 0)));
            if (req.top_p < 1.0f) {
                double cum = 0.0;
                size_t i = 0;
                for (; i < n; ++i) {
                    cum += prob_[static_cast<size_t>(order_[i])];
                    if (cum >= static_cast<double>(req.top_p)) {
                        ++i;
                        break;
                    }
                }
                n = std::min(n, std::max(i, static_cast<size_t>(1)));
            }
            double kept = 0.0;
            for (size_t i = 0; i < n; ++i) kept += prob_[static_cast<size_t>(order_[i])];
            const double u = draw01() * kept;
            double acc2 = 0.0;
            for (size_t i = 0; i < n; ++i) {
                acc2 += prob_[static_cast<size_t>(order_[i])];
                if (u < acc2) return order_[i];
            }
            return order_[n - 1];
        }
        const double u = draw01();
        double acc2 = 0.0;
        for (int i = 0; i < V; ++i) {
            acc2 += prob_[static_cast<size_t>(i)];
            if (u < acc2) return i;
        }
        return c3_argmax(logits_.data(), V);  // float dust at the CDF's tail
    }

    double draw01() {
        return static_cast<double>(splitmix64(rng_) >> 11) * (1.0 / 9007199254740992.0);
    }

    static uint64_t splitmix_seed(uint64_t seed) { return seed + 0x9E3779B97F4A7C15ull; }

    static uint64_t splitmix64(uint64_t& s) {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    // ---- state ----

    C3Config cfg_;
    int n_slots_ = 1;
    long long max_ctx_ = kDefaultCtx;

    WeightSource src_;
    uint64_t embed_elem_ = 2;  // bytes per element: 2 = BF16 bits, 4 = F32
    std::vector<uint8_t> embed_bits_;
    std::vector<float> norm_f_;
    std::vector<float> block_norms_;
    std::vector<float> lm_head_;

    ServeMamba mamba_;
    ServeAttn attn_;
    ServeMoe moe_;
    ExpertCache experts_;

    runtime::C3ForwardPlan plan_;
    runtime::C3ForwardWeights w_{};
    runtime::C3Mixers mixers_{};

    // the request in flight
    int cur_slot_ = 0;
    int cur_pos_ = 0;
    int requests_ = 0;
    uint64_t rng_ = 0;
    std::vector<float> x_;
    std::vector<float> logits_;
    std::vector<float> prob_;   // the sampling workspace (one per step, reused)
    std::vector<int> order_;    // the top-k/top-p sort workspace (lazily sized)
    bool loaded_ = false;
};

#if C3_MAIN_WITH_CUDA

// ---- the GPU probe ------------------------------------------------------------
//
// One launch per kernel family on zero data, the output copied back and checked: the honest
// form of "linked" - the binary's kernels really run on the card the binary finds.  Nothing
// here reads the model and nothing claims a GPU engine; the next line the binary prints says
// the full GPU path is still being wired.

struct GpuProbe {
    int devices = -1;
    std::string mamba;  // empty = that family's launch checked out
    std::string attn;
    std::string moe;
    bool all_ok() const { return mamba.empty() && attn.empty() && moe.empty(); }
    bool any_attempted() const { return devices > 0; }
};

std::string c3_probe_alloc(cudaStream_t stream, float** dst, size_t n) {
    const cudaError_t rc = cudaMalloc(dst, n * sizeof(float));
    if (rc != cudaSuccess) return std::string("device alloc: ") + cudaGetErrorString(rc);
    if (cudaMemsetAsync(*dst, 0, n * sizeof(float), stream) != cudaSuccess)
        return std::string("zero fill: ") + cudaGetErrorString(cudaGetLastError());
    return {};
}

std::string c3_probe_check_zeros(cudaStream_t stream, const float* dev, size_t n,
                                 const char* what) {
    std::vector<float> host(n, 1.0f);  // 1.0 so a silent no-copy shows up
    const cudaError_t rc =
        cudaMemcpyAsync(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (rc != cudaSuccess) return std::string("copy back (") + what + "): " + cudaGetErrorString(rc);
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return std::string("sync (") + what + "): " + cudaGetErrorString(cudaGetLastError());
    for (size_t i = 0; i < n; ++i)
        if (host[i] != 0.0f) {
            return std::string(what) + ": nonzero output at " + std::to_string(i);
        }
    return {};
}

std::string c3_probe_mamba(cudaStream_t stream) {
    // The real geometry, zero weights: zero in, zero out, five kernels launched.
    constexpr int D_MODEL = 2688;
    constexpr size_t IN_PROJ = 10304 * D_MODEL, OUT_PROJ = D_MODEL * 4096, CONV_W = 6144 * 4,
                     CONV_B = 6144, SMALL = 64, NORM = 4096, D_IN = D_MODEL;
    float *in_proj = nullptr, *out_proj = nullptr, *conv_weight = nullptr, *conv_bias = nullptr,
          *a_log = nullptr, *dt_bias = nullptr, *d_skip = nullptr, *norm = nullptr,
          *conv_state = nullptr, *ssm_state = nullptr, *scratch = nullptr, *in = nullptr,
          *out = nullptr;
    std::string err = c3_probe_alloc(stream, &in_proj, IN_PROJ);
    if (err.empty()) err = c3_probe_alloc(stream, &out_proj, OUT_PROJ);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_weight, CONV_W);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_bias, CONV_B);
    if (err.empty()) err = c3_probe_alloc(stream, &a_log, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &dt_bias, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &d_skip, SMALL);
    if (err.empty()) err = c3_probe_alloc(stream, &norm, NORM);
    if (err.empty()) err = c3_probe_alloc(stream, &conv_state, C3Mamba2Dims::kConvStatePerSlot);
    if (err.empty()) err = c3_probe_alloc(stream, &ssm_state, C3Mamba2Dims::kSsmStatePerSlot);
    if (err.empty()) err = c3_probe_alloc(stream, &scratch, kC3Mamba2DeviceScratchFloats);
    if (err.empty()) err = c3_probe_alloc(stream, &in, D_IN);
    if (err.empty()) err = c3_probe_alloc(stream, &out, D_MODEL);
    if (err.empty()) {
        const C3Mamba2DeviceWeights dw{in_proj, conv_weight, conv_bias, a_log, dt_bias, d_skip,
                                       norm, out_proj};
        const cudaError_t rc =
            c3_mamba2_decode_device(dw, D_MODEL, in, out, conv_state, ssm_state, scratch, stream);
        if (rc != cudaSuccess)
            err = std::string("decode launch: ") + cudaGetErrorString(rc);
        else if (cudaStreamSynchronize(stream) != cudaSuccess)
            err = std::string("sync: ") + cudaGetErrorString(cudaGetLastError());
        else
            err = c3_probe_check_zeros(stream, out, D_MODEL, "mamba2");
    }
    cudaFree(in_proj);
    cudaFree(out_proj);
    cudaFree(conv_weight);
    cudaFree(conv_bias);
    cudaFree(a_log);
    cudaFree(dt_bias);
    cudaFree(d_skip);
    cudaFree(norm);
    cudaFree(conv_state);
    cudaFree(ssm_state);
    cudaFree(scratch);
    cudaFree(in);
    cudaFree(out);
    return err;
}

std::string c3_probe_attn(cudaStream_t stream) {
    // One decode launch on a zero cache (capacity 4, slot 0, layer 0): q = 0, V = 0 -> out = 0.
    constexpr int CAP = 4;
    constexpr size_t CACHE =
        static_cast<size_t>(C3AttnDims::kNLayers) * 2 * C3AttnDims::kNKVHeads * CAP *
        C3AttnDims::kHeadDim;  // one slot's F32 cache
    constexpr size_t Q = C3AttnDims::kQDim;
    float *cache = nullptr, *q = nullptr, *out = nullptr;
    std::string err = c3_probe_alloc(stream, &cache, CACHE);
    if (err.empty()) err = c3_probe_alloc(stream, &q, Q);
    if (err.empty()) err = c3_probe_alloc(stream, &out, Q);
    if (err.empty()) {
        C3AttnDecodeArgs a;
        a.cache = cache;
        a.dtype = C3KVDType::F32;
        a.q = q;
        a.out = out;
        a.slot = 0;
        a.layer = 0;
        a.cache_pos = 1;
        a.capacity = CAP;
        const cudaError_t rc = c3_attn_decode_launch(a, stream);
        if (rc != cudaSuccess)
            err = std::string("decode launch: ") + cudaGetErrorString(rc);
        else
            err = c3_probe_check_zeros(stream, out, Q, "attn");
    }
    cudaFree(cache);
    cudaFree(q);
    cudaFree(out);
    return err;
}

std::string c3_probe_moe(cudaStream_t stream) {
    // The expert MLP's projection primitive: one GEMV on a zero [k x m] matrix.
    constexpr int K = 64, M = 64;
    float *w = nullptr, *x = nullptr, *out = nullptr;
    std::string err = c3_probe_alloc(stream, &w, static_cast<size_t>(K) * M);
    if (err.empty()) err = c3_probe_alloc(stream, &x, K);
    if (err.empty()) err = c3_probe_alloc(stream, &out, M);
    if (err.empty()) {
        const cudaError_t rc = c3_moe_cuda_gemv(w, x, out, K, M, stream);
        if (rc != cudaSuccess)
            err = std::string("gemv launch: ") + cudaGetErrorString(rc);
        else
            err = c3_probe_check_zeros(stream, out, M, "moe");
    }
    cudaFree(w);
    cudaFree(x);
    cudaFree(out);
    return err;
}

GpuProbe probe_gpu() {
    GpuProbe p;
    const cudaError_t rc = cudaGetDeviceCount(&p.devices);
    if (rc != cudaSuccess) {
        const std::string e = cudaGetErrorString(rc);
        p.mamba = p.attn = p.moe = "no CUDA device count: " + e;
        return p;
    }
    if (p.devices < 1) {
        p.mamba = p.attn = p.moe = "no CUDA device visible";
        return p;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        const std::string e = cudaGetErrorString(cudaGetLastError());
        p.mamba = p.attn = p.moe = "stream create: " + e;
        return p;
    }
    p.mamba = c3_probe_mamba(stream);
    p.attn = c3_probe_attn(stream);
    p.moe = c3_probe_moe(stream);
    cudaStreamDestroy(stream);  // best effort; the probe's result is already set
    return p;
}

// The gpu= INFO field and the startup lines the cuda backend prints.  The compute backend
// stays cpu in this version; the honest reporting lives in these lines.
std::string backend_diagnostics() {
    const GpuProbe p = probe_gpu();
    if (!p.any_attempted()) {  // no device to launch on: one line, the probe's shared reason
        log_line("gpu: kernels linked (mamba2, attn, moe); probe: " + p.mamba);
    } else {
        std::string summary;
        summary += p.mamba.empty() ? "mamba2 decode OK" : "mamba2 FAILED (" + p.mamba + ")";
        summary += ", ";
        summary += p.attn.empty() ? "attn decode OK" : "attn FAILED (" + p.attn + ")";
        summary += ", ";
        summary += p.moe.empty() ? "moe gemv OK" : "moe FAILED (" + p.moe + ")";
        log_line("gpu: kernels linked (mamba2, attn, moe); probe: " + summary);
    }
    if (p.all_ok())
        log_line("gpu: the full GPU path is still being wired (BF16/quant trunk matmuls, the "
                 "embedding row decode, the lm_head GEMV, the card-side expert cache); serving "
                 "on the CPU references");
    return p.all_ok() ? "kernels-only" : "none";
}

#endif  // C3_MAIN_WITH_CUDA

// ---- the plan-only mode -------------------------------------------------------

int run_plan_only(const Args& a) {
    if (!a.model_dir.empty())
        log_line("note: --model-dir ignored by --plan-only (no weights are read)");
    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);
    return 0;
}

// ---- main ---------------------------------------------------------------------

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse_args(argc, argv);

    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) die("the config: " + err);
    // The planner restates the arch's constants; if they drift from the config's, the plan no
    // longer describes the model the config parses (the e2e test checks the same pairs).
    if (c3plan::NUM_BLOCKS != cfg.num_blocks() || c3plan::NUM_MAMBA != cfg.num_mamba ||
        c3plan::NUM_ATTENTION != cfg.num_attention || c3plan::NUM_MOE != cfg.num_moe ||
        c3plan::HIDDEN_SIZE != cfg.hidden_size || c3plan::VOCAB_SIZE != cfg.vocab_size ||
        c3plan::MAMBA2_STATE_BYTES_PER_SLOT != cfg.mamba2_state_bytes_per_slot() ||
        c3plan::KV_BYTES_PER_TOKEN != cfg.kv_bytes_per_token())
        die("the planner's constants disagree with the config's");

    if (a.plan_only) return run_plan_only(a);

    // ---- --serve ----

    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);

    // The backend: what the binary reaches for, and the honest lines about what it found.
    // The compute path is the CPU references either way in this version; INFO reports that.
    std::string gpu_field = "none";
    const std::string want = a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
    if (want == "cuda") {
#if C3_MAIN_WITH_CUDA
        gpu_field = backend_diagnostics();
#else
        log_line("gpu: --backend cuda asked, but this binary was compiled without the CUDA "
                 "kernels (cmake -DSTRATA_CASCADE3_CUDA=ON); serving on the CPU references");
#endif
    }

    CpuEngine engine(cfg, a.slots, a.ctx, a.expert_cache_mb);
    if (!a.model_dir.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!engine.load(a.model_dir, err)) die("the checkpoint: " + err);
        const double secs =
            std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - t0)
                .count();
        char buf[96];
        std::snprintf(buf, sizeof buf, "weights loaded in %.1fs (expert cache %.0f MB, experts "
                                        "stream on demand)",
                      secs, a.expert_cache_mb);
        log_line(buf);
    } else {
        log_line("no --model-dir: weights stay unloaded; GEN answers ERR model_not_loaded");
    }

    c3serve::C3SessionOptions opts;
    opts.engine_name = "strata-cascade3-0";
    opts.arch = "nemotron_h_moe";
    opts.backend = "cpu";  // what computes; the [c3] gpu: lines above say what the GPU does
    opts.max_ctx = static_cast<int>(a.ctx);
    opts.eos_token_ids = cfg.eos_token_ids;
    opts.extra_info.push_back("blocks=" + std::to_string(cfg.num_blocks()));
    opts.extra_info.push_back("vocab=" + std::to_string(cfg.vocab_size));
    opts.extra_info.push_back("slots=" + std::to_string(a.slots));
    opts.extra_info.push_back(std::string("weights=") + (engine.loaded() ? "loaded" : "unloaded"));
    opts.extra_info.push_back("gpu=" + gpu_field);

    c3serve::C3ServeSession session(
        std::cin, std::cout, opts,
        [&engine](const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                  std::string& err) { return engine.step(req, generated, next_id, err); });
    return session.run();
}
