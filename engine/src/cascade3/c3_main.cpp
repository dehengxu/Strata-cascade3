// engine/src/cascade3/c3_main.cpp - the Cascade-3 engine binary (strata-cascade3): the whole
// merged tree in one runnable engine.
//
// It combines the six merged modules around one binary: the config layer (c3_config.hpp, the
// 52-letter pattern and the per-slot sizing), the memory planner (plan/c3_memory_plan.hpp, the
// [c3] PLAN startup line), the safetensors loader (loader/c3_safetensors.hpp, the BF16 shard
// reader), the three block references (mamba2/, attn/, moe/, plain FP32) behind the runtime's
// injected-mixer trunk (runtime/c3_forward.hpp) and the stdin/stdout line protocol
// (serve/c3_serve_proto.hpp).  Under -DSTRATA_CASCADE3_CUDA=ON the GPU execution engine joins
// them (gpu/c3_gpu_engine.{hpp,cu}, through the C++-linkable facade c3_gpu_bridge.{hpp,cu}):
// --backend cuda then runs the real BF16/cuBLAS decode_step on the card instead of serving on
// the CPU references.  The weight-source, expert-cache and mixer shapes below mirror
// c3_parity_check.cpp - the same verified structures, changed to return errors instead of
// die()ing so a serving engine can fail one request cleanly.  Hoisting the shared shapes into
// a header both files include is a later refactor; this file keeps the parity check untouched.
//
// CLI:
//   strata-cascade3 --plan-only [--ctx N] [--slots N]
//   strata-cascade3 --serve [--model-dir DIR | --pack FILE.c3q] [--backend cpu|cuda] [--ctx N]
//                   [--slots N] [--expert-cache-mb N] [--vram-experts-mb N] [--cpu-fallback]
//   strata-cascade3 --help
//
//   --model-dir DIR      the checkpoint directory: model.safetensors.index.json plus the BF16
//                        shards, or a single model.safetensors.  Optional: without a weight
//                        source the session serves the protocol with weights unloaded and
//                        every GEN answers ERR model_not_loaded.  With one, the weights load
//                        before the READY banner and a load failure exits 2 before serving.
//   --pack FILE          a .c3q weight pack from c3_quantize (quant/c3_q4g32.hpp owns the
//                        format), instead of --model-dir: the two are one weight source each,
//                        pass exactly one.  The routed experts keep the pack's Q4G32 bytes
//                        byte for byte (5.35 MiB an expert against BF16's 19 MiB - the VRAM
//                        pool on a 16 GB card holds about 2000 of the 2944 instead of about
//                        500) and the expert GEMV is the Q4G32 warp-per-row kernel, not
//                        cuBLAS.  The trunk rides the card in the engine's forms - BF16 stays
//                        BF16 (a --keep-bf16-trunk pack), FP32 stays FP32, Q4G32 dequantizes
//                        on the host at load (the card's trunk path never changes).  A
//                        --backend cuda knob: --backend cpu, --cpu-fallback, or a binary
//                        without the GPU engine exits 2 (the CPU references cannot read a
//                        pack).
//   --ctx N              the context ceiling per slot, in tokens (default 131072).  The
//                        session caps every request at it; the plan line prints the KV cost.
//                        A cuda serve caps it at the model's trained ceiling (1048576, the
//                        card-side KV planes are sized up front, not grown on demand) and
//                        says so.  The card's free VRAM decides how much of the expert pool
//                        survives that choice, so a larger --ctx costs decode speed.
//   --slots N            parallel slots, each with its own Mamba-2 state and KV slice
//                        (default 1).  A GEN takes the next slot round-robin and resets it:
//                        the protocol has no conversation cache, so a request never reads a
//                        slot's stale state.
//   --plan-only          print the real '[c3] PLAN ...' line for --ctx/--slots and exit 0.
//                        No weights are read, no GPU is touched.
//   --backend cpu|cuda   what the binary reaches for at startup (default: cuda when compiled
//                        with the GPU side, cpu otherwise).  cpu: the verified FP32
//                        references with the streaming routed-expert LRU cache, exactly
//                        c3_parity_check's path.  cuda (a STRATA_CASCADE3_CUDA build): the
//                        GPU engine serves - the trunk loads to the card as the checkpoint's
//                        BF16 bytes (the vectors the kernels read decode to FP32 first), all
//                        2944 routed experts fill the engine's pinned host RAM store, and
//                        every decode_step is one token through the 52-block trunk on one
//                        stream (cuBLAS GEMVs in BF16 with FP32 accumulate, the sibling
//                        kernels, the expert pool as an LRU read cache over the pinned
//                        store).  Sampling: greedy (temperature <= 0) keeps the on-card
//                        argmax path; a GEN with temperature > 0 copies the lm_head logits
//                        row to a pinned host buffer once per generated token and samples on
//                        the host with the request's top-k/top-p and seed (the CPU engine's
//                        sampler).  No card
//                        or driver, or a failed engine start: exit 2 with the reason, or
//                        serve on the CPU references when --cpu-fallback asked for that.
//   --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096; a top-6 selection
//                        is 240 MB FP32, so 4096 holds about 16 layers' worth).  A cpu-backend
//                        knob: the cuda backend pins the whole expert set in host RAM and
//                        says so once, on a [c3] gpu: line.
//   --vram-experts-mb N  the cuda backend's VRAM expert-pool budget in MB.  Default -1: the
//                        count is computed to fit - the card's free VRAM after the trunk, minus
//                        the KV planes, the per-slot Mamba-2 states, a scratch and cuBLAS
//                        workspace allowance and the plan's 512 MiB reserve, divided by one
//                        expert's bytes.  Given, it caps that count (0 empties the pool, and
//                        every routed-expert step then fails).
//   --cpu-fallback       on a failed cuda start (no GPU or driver, a failed engine init or
//                        load), serve on the CPU references with an honest [c3] line instead
//                        of exiting 2.
//
// Protocol (--serve): the session prints INFO engine=strata-cascade3-0 arch=nemotron_h_moe
// backend=<cpu|cuda> max_ctx=<ctx> blocks=52 vocab=131072 slots=<n> weights=<loaded|unloaded>
// gpu=<...> - the cuda path's gpu= field is cublas-bf16, or cublas-bf16+q4g32-experts when a
// --pack serve loaded the quant experts - then READY <ctx> stop, then answers
// GEN with T lines and a 5-field DONE (or ERR, and stays alive), STOP mid-request, QUIT/EXIT/EOF
// a clean exit 0.  EOS ids 2 and 11 (the config's eos_token_ids).  The [c3] ... startup logs
// share stdout with the protocol lines and all come before the INFO; the plan line is the first
// line printed, the way the family's engines log their startup.
//
// Memory (cpu backend, a loaded model): nothing close to the checkpoint's 63 GB is ever held.
// The routed experts (about 60 GB BF16) stream through the LRU cache, the Mamba-2 and
// attention weights and the shared experts stay resident in FP32 (about 6 GB), the embedding
// table stays as BF16 bits (704 MB, one row decoded per token) and the lm_head is FP32
// (1.4 GB, read by every step).  The KV cache (FP32, the verified dtype, twice the plan's
// BF16 KV rate) grows with the requests up to --ctx.  A bare --serve holds none of this.
//
// Memory (cuda backend, a loaded model): the trunk rides the card as BF16 (about 4.1 GiB: the
// embedding table and the untied lm_head at 704 MB each, the Mamba-2 and attention matrices,
// the shared experts, the router and the norms), plus the engine's own allocations - the KV
// planes in BF16 (6144 B/token/slot at full context), the Mamba-2 states in FP32 (about
// 48 MB/slot) and the step scratch.  All 2944 routed experts (about 54.7 GiB) pin into the
// engine's host RAM store at load; the VRAM slot pool over it (the plan's resident_experts,
// about 500 slots on a 16 GB card after the trunk and the caches) is an LRU read cache, and a
// miss streams one expert up on the serve stream.  --ctx below the arch's 131072 shrinks the
// KV planes; --vram-experts-mb caps the pool.
//
// Memory (cuda backend, --pack): the routed experts pin as the pack's Q4G32 bytes (about
// 15.4 GiB, 5.35 MiB an expert), so the VRAM pool over the pinned store holds about 2000 of
// the 2944 on a 16 GB card instead of BF16's about 500.  The card-side trunk is the same
// either way (BF16 and the FP32 vectors; a Q4G32-stored trunk dequantizes on the host at
// load), so the pack's trunk storage changes the file's size and the load time, not the VRAM.
//
// Exit codes: 0 ran as asked (--plan-only printed its line, --serve ended on QUIT, EXIT or
// EOF), 2 an operational error (bad arguments, a missing or wrong checkpoint, a load failure
// before the banner, a cuda start the binary was asked for and could not deliver and
// --cpu-fallback did not waive).
//
// Build (the CMakeLists.txt beside this file): an optional target, built whenever this tree
// configures, CPU-only by default (the eight ctest targets never change).  Under
// -DSTRATA_CASCADE3_CUDA=ON the gpu/ directory folds in, the binary links the
// libc3_gpu_engine.a engine library plus the bridge TU, and STRATA_CASCADE3_HAS_GPU_ENGINE=1
// turns the --backend cuda serve path on:
//
//   cmake -S engine/src/cascade3 -B build-cascade3
//   cmake --build build-cascade3 --target strata-cascade3
//
// By hand, CPU-only:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_main.cpp -o strata-cascade3
#include "c3_config.hpp"
#include "c3_prefix_cache.hpp"
#include "plan/c3_memory_plan.hpp"
#include "loader/c3_safetensors.hpp"
#include "runtime/c3_forward.hpp"
#include "mamba2/c3_mamba2_ref.hpp"
#include "attn/c3_attn_ref.hpp"
#include "moe/c3_moe_ref.hpp"
#include "serve/c3_serve_proto.hpp"
#include "gpu/c3_gpu_sampling.hpp"  // the shared host sampler (both engines sample with it)

#if C3_MAIN_WITH_CUDA
#include "mamba2/c3_mamba2_cuda.cuh"
#include "attn/c3_attn_cuda.cuh"
#include "moe/c3_moe_cuda.cuh"

#include <cuda_runtime.h>
#endif

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
#include "c3_gpu_bridge.hpp"  // the C++-linkable facade over the nvcc-only engine class
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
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
// STRATA_CASCADE3_HAS_GPU_ENGINE (defined beside it, with the gpu/ engine library linked)
// turns the --backend cuda serve path on; without it a CUDA build keeps the probe-only
// backend of the versions before the engine landed.
#if C3_MAIN_WITH_CUDA
constexpr bool kCompiledWithCuda = true;
#else
constexpr bool kCompiledWithCuda = false;
#endif
constexpr long long kDefaultCtx = 131072;            // the default working context (the ceiling is the model's 1048576)
constexpr double kDefaultExpertCacheMb = 4096.0;     // the serve default (the parity check's is 2048)
constexpr double kDefaultVramExpertsMb = -1.0;       // -1: the pool fits the free VRAM (see the gpu section)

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
    std::string pack_path;  // a .c3q pack; the alternative weight source to --model-dir
    long long ctx = kDefaultCtx;
    int slots = 1;
    bool plan_only = false;
    bool serve = false;
    std::string backend;  // "", "cpu" or "cuda"; "" is the compiled default
    double expert_cache_mb = kDefaultExpertCacheMb;
    double vram_experts_mb = kDefaultVramExpertsMb;  // -1: derive the VRAM pool from free VRAM
    bool cpu_fallback = false;  // a failed cuda start serves on the CPU references instead of exiting
    long long prefill_parity = 0;       // > 0: the --prefill-parity mode's prompt token count
    std::string parity_tokens_file;     // the parity prompt's ids (default: a deterministic LCG)
};

void usage() {
    std::printf(
        "strata-cascade3 - the Cascade-3 engine binary: plan, serve, the merged tree in one process\n"
        "\n"
        "usage:\n"
        "  strata-cascade3 --plan-only [--ctx N] [--slots N]\n"
        "  strata-cascade3 --serve [--model-dir DIR | --pack FILE.c3q] [--backend cpu|cuda] [--ctx N]"
        "\n"
        "                  [--slots N] [--expert-cache-mb N] [--vram-experts-mb N] [--cpu-fallback]\n"
        "  strata-cascade3 --prefill-parity N [--model-dir DIR | --pack FILE.c3q] [--ctx N]"
        " [--slots N]\n"
        "                  [--parity-tokens-file FILE]\n"
        "  strata-cascade3 --help\n"
        "\n"
        "  --model-dir DIR      the checkpoint directory (model.safetensors.index.json plus its\n"
        "                       BF16 shards, or a single model.safetensors).  Optional: without a\n"
        "                       weight source --serve runs with weights unloaded and GEN answers\n"
        "                       ERR model_not_loaded.\n"
        "  --pack FILE          a .c3q weight pack from c3_quantize, instead of --model-dir (pass\n"
        "                       one weight source).  The routed experts keep their Q4G32 bytes\n"
        "                       (5.35 MiB an expert, not 19 - a 16 GB card's VRAM pool holds about\n"
        "                       2000 of the 2944) and the trunk rides the card as the engine reads\n"
        "                       it (BF16 as stored, Q4G32 dequantized at load).  A --backend cuda\n"
        "                       knob: --backend cpu, --cpu-fallback, or a binary without the GPU\n"
        "                       engine exits 2\n"
        "  --ctx N              the context ceiling per slot, tokens (default 131072)\n"
        "  --slots N            parallel slots (default 1); a GEN takes the next slot round-robin\n"
        "  --plan-only          print the '[c3] PLAN ...' line for --ctx/--slots and exit 0\n"
        "  --backend cpu|cuda   the startup backend (default cuda when compiled with the GPU\n"
        "                       side, cpu otherwise).  cpu: the verified FP32 references with\n"
        "                       the streaming routed-expert LRU cache.  cuda (a CUDA build): the\n"
        "                       GPU engine serves the trunk on the card in BF16/cuBLAS; greedy\n"
        "                       stays the on-card argmax, and temperature > 0 samples on the\n"
        "                       host from the copied logits row (top-k/top-p/seed included); no card or\n"
        "                       driver exits 2 unless --cpu-fallback waived it\n"
        "  --expert-cache-mb N  the routed-expert LRU budget in MB (default 4096); a cpu-backend\n"
        "                       knob, the cuda backend pins the whole expert set instead\n"
        "  --vram-experts-mb N  the cuda backend's VRAM expert-pool budget in MB (default: fit\n"
        "                       the free VRAM after the trunk, the KV planes and the states)\n"
        "  --cpu-fallback       a failed cuda start serves on the CPU references instead of\n"
        "                       exiting 2\n"
        "  --prefill-parity N   the parity mode: prefill N prompt tokens through the GPU\n"
        "                       engine twice - once token-by-token (decode_step), once in\n"
        "                       chunks (prefill_chunk) - and print the comparisons (the\n"
        "                       first argmax, the hidden state, the Mamba-2 states, an 8-token\n"
        "                       greedy continuation).  Needs a weight source and a card;\n"
        "                       exit 0 on PASS, 1 on FAIL\n"
        "  --parity-tokens-file FILE  the parity prompt's token ids, whitespace-separated\n"
        "                       (default: a deterministic pseudo-random spread over the vocab)\n"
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
        } else if (name == "--version") {
            std::printf("strata-cascade3 0.1.88\n");
            std::exit(0);
        } else if (name == "--model-dir") {
            a.model_dir = value(name);
        } else if (name == "--pack") {
            a.pack_path = value(name);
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
        } else if (name == "--vram-experts-mb") {
            errno = 0;
            char* end = nullptr;
            const double v = std::strtod(value(name), &end);
            if (end == nullptr || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0)
                die("--vram-experts-mb: a finite number of MB, 0 or more");
            a.vram_experts_mb = v;
        } else if (name == "--cpu-fallback") {
            a.cpu_fallback = true;
        } else if (name == "--prefill-parity") {
            a.prefill_parity = int_value(name);
            if (a.prefill_parity < 2) die("--prefill-parity needs at least 2 prompt tokens");
        } else if (name == "--parity-tokens-file") {
            a.parity_tokens_file = value(name);
        } else {
            die("unknown argument '" + arg + "' (try --help)");
        }
    }
    if (a.plan_only && a.serve) die("--plan-only and --serve are two modes; pick one");
    if (!a.plan_only && !a.serve && a.prefill_parity <= 0)
        die("pick a mode: --plan-only, --serve or --prefill-parity (try --help)");
    if (a.prefill_parity > 0 && (a.plan_only || a.serve))
        die("--prefill-parity is its own mode; drop --serve/--plan-only");
    if (a.prefill_parity > 0 && a.model_dir.empty() && a.pack_path.empty())
        die("--prefill-parity needs a weight source: --model-dir or --pack");
    if (!a.pack_path.empty() && !a.model_dir.empty())
        die("--pack and --model-dir are two weight sources; pass exactly one");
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
          experts_(static_cast<size_t>(expert_cache_mb * 1024.0 * 1024.0)),
          slot_ckpts_(static_cast<size_t>(n_slots > 0 ? n_slots : 1)) {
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

    // The host's prefill hooks (call once, before the session runs).  stop: polled between chunks
    // of kC3PrefillChunk prompt tokens - true aborts the read, the step answers kC3StoppedErr and
    // the request ends DONE 0 ... stopped.  progress: fired at the same chunk boundaries and once
    // when the prompt ends - the host prints the PP line and the [c3] log twin there.  An empty
    // stop never stops (the tests' default); an empty progress prints nothing.
    void set_prefill_hooks(std::function<bool()> stop,
                           std::function<void(size_t done, size_t total, double ms, double tok_s)> progress) {
        prefill_stop_ = std::move(stop);
        prefill_progress_ = std::move(progress);
    }

private:
    bool step_impl(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                   std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        if (generated.empty()) {
            if (req.prompt.empty()) {  // the parser rejects an empty prompt; belt and braces
                err = "empty_prompt";
                return false;
            }
            // ---- a new request: the next slot round-robin; the slot's checkpoint, when the
            // ---- prompt strictly extends it, carries the shared prefix over ----
            cur_slot_ = requests_ % n_slots_;
            ++requests_;
            rng_ = gpu::c3_gpu_splitmix_seed(req.seed);
            // The KV the whole request can touch: the prompt plus the cap, bounded by ctx.
            // The cache grows on demand (FP32, twice the plan's BF16 KV rate); growing
            // preserves the old planes, so a hit keeps the checkpointed prefix.
            const long long need = static_cast<long long>(req.prompt.size()) + req.max_new + 1;
            if (!ensure_kv(std::min(need, max_ctx_), err)) return false;
            C3PrefixCheckpoint& ck = slot_ckpts_[static_cast<size_t>(cur_slot_)];
            size_t reuse = 0;
            size_t start = 0;
            if (c3_prefix_cache_hit(ck, req.prompt, reuse)) {
                restore_slot_checkpoint_(reuse);
                start = reuse;
                std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens\n", reuse,
                             req.prompt.size());
            } else {
                const size_t lcp = ck.valid ? c3_prefix_lcp(ck.tokens, req.prompt) : 0;
                drop_slot_checkpoint_(ck);
                cur_pos_ = 0;
                for (MambaLayer& l : mamba_.layers) l.states.reset(cur_slot_);
                std::fprintf(stderr, "[c3] prefix_cache: miss lcp=%zu/%zu tokens\n", lcp,
                             req.prompt.size());
            }
            const size_t n_prompt = req.prompt.size();
            const auto pp_t0 = std::chrono::steady_clock::now();
            auto pp_fire = [&](size_t done) {
                if (!prefill_progress_) return;
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - pp_t0).count();
                const size_t computed = done > start ? done - start : 0;
                prefill_progress_(done, n_prompt, ms,
                                  ms > 0.0 ? static_cast<double>(computed) * 1000.0 / ms : 0.0);
            };
            size_t pp_done = start;
            for (size_t i = start; i < n_prompt; ++i) {
                if (prefill_stop_ && prefill_stop_()) {
                    err = c3serve::kC3StoppedErr;
                    return false;
                }
                if (!run_token(req.prompt[i], err)) return false;
                if ((i + 1) % c3serve::kC3PrefillChunk == 0) {
                    pp_fire(i + 1);
                    pp_done = i + 1;
                }
            }
            if (pp_done != n_prompt) pp_fire(n_prompt);
            save_slot_checkpoint_(req.prompt);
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

    // The KV cache: grown on demand, slot-indexed.  A realloc used to wipe the pool - safe only
    // because one request ran at a time and every request rewrote what it read - but a
    // prefix-cache hit reads the checkpointed prefix it did not write, so growing now carries
    // the old planes' overlapping token range over; the tail (never yet written) stays zero.
    bool ensure_kv(long long want, std::string& err) {
        if (want < 1) want = 1;
        if (want > max_ctx_) want = max_ctx_;
        if (attn_.kv.n_slots == n_slots_ && attn_.kv.capacity >= want) return true;
        C3KVCache grown;
        grown.alloc(n_slots_, static_cast<int>(want), C3KVDType::F32);
        if (grown.data.size() != grown.total_elems() * grown.elem_size()) {
            err = "out of host memory (the KV cache)";
            return false;
        }
        if (attn_.kv.n_slots == n_slots_ && attn_.kv.capacity > 0) {
            const int keep = std::min(attn_.kv.capacity, static_cast<int>(want));
            const size_t plane_bytes =
                static_cast<size_t>(keep) * C3AttnDims::kHeadDim * attn_.kv.elem_size();
            for (int s = 0; s < n_slots_; ++s)
                for (int l = 0; l < attn_.kv.n_layers; ++l)
                    for (int kv = 0; kv < 2; ++kv)
                        for (int h = 0; h < C3AttnDims::kNKVHeads; ++h)
                            std::memcpy(grown.data.data() +
                                            grown.plane_base(s, l, kv, h) * grown.elem_size(),
                                        attn_.kv.data.data() + attn_.kv.plane_base(s, l, kv, h) *
                                                                   attn_.kv.elem_size(),
                                        plane_bytes);
        }
        attn_.kv = std::move(grown);
        return true;
    }

    // ---- the per-slot prompt-prefix checkpoint ----
    //
    // One checkpoint per slot, saved after every completed prefill (a prefill=1 warm-up
    // included): the prompt's tokens, the KV position, and the layers' conv/SSM floats as they
    // stood at the end of the prefill.  The float pools are per slot and layer-major - about
    // 47.6 MiB of host RAM per slot (the plan's MAMBA2_STATE_BYTES_PER_SLOT) - allocated on the
    // first save and kept for the next one.  A save is a copy: the slot keeps generating after
    // it, and a later restore puts the boundary's states back exactly.

    void drop_slot_checkpoint_(C3PrefixCheckpoint& ck) { ck = C3PrefixCheckpoint{}; }

    void save_slot_checkpoint_(const std::vector<int>& tokens) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        if (ckpt_conv_.empty()) {
            ckpt_conv_.resize(slot_ckpts_.size());
            ckpt_ssm_.resize(slot_ckpts_.size());
        }
        const size_t nl = mamba_.layers.size();
        const size_t nc = static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ns = static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        std::vector<float>& conv = ckpt_conv_[slot];
        std::vector<float>& ssm = ckpt_ssm_[slot];
        conv.assign(nl * nc, 0.0f);
        ssm.assign(nl * ns, 0.0f);
        for (size_t li = 0; li < nl; ++li)
            c3_mamba2_layer_save(mamba_.layers[li].states, cur_slot_, conv.data() + li * nc,
                                 ssm.data() + li * ns);
        C3PrefixCheckpoint& ck = slot_ckpts_[slot];
        ck.tokens = tokens;
        ck.kv_pos = cur_pos_;
        ck.valid = true;
    }

    void restore_slot_checkpoint_(size_t reuse) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        const size_t nl = mamba_.layers.size();
        const size_t nc = static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot);
        const size_t ns = static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot);
        const std::vector<float>& conv = ckpt_conv_[slot];
        const std::vector<float>& ssm = ckpt_ssm_[slot];
        for (size_t li = 0; li < nl; ++li)
            c3_mamba2_layer_restore(mamba_.layers[li].states, cur_slot_, conv.data() + li * nc,
                                    ssm.data() + li * ns);
        cur_pos_ = static_cast<int>(reuse);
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

    // One sample from the step's logits row: the shared host sampler (gpu/c3_gpu_sampling.hpp)
    // is the CPU engine's sampler too, so both backends' temperature / top_k / top_p / seed
    // mean the same thing.  The scratch and the seed stream are this engine's own.
    int sample(const c3serve::C3GenRequest& req) {
        const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
        return gpu::c3_gpu_sample_token(logits_.data(), cfg_.vocab_size, p, rng_, prob_, order_);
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

    // the prefill's host hooks (set_prefill_hooks)
    std::function<bool()> prefill_stop_;
    std::function<void(size_t, size_t, double, double)> prefill_progress_;
    std::vector<float> x_;
    std::vector<float> logits_;
    std::vector<float> prob_;   // the sampling workspace (one per step, reused)
    std::vector<int> order_;    // the top-k/top-p sort workspace (lazily sized)

    // the per-slot prompt-prefix checkpoints (c3_prefix_cache.hpp): the tokens + kv_pos
    // bookkeeping here, the Mamba-2 floats in the two pools (per slot, layer-major, ~47.6 MiB
    // of host RAM per slot, allocated on the first save)
    std::vector<C3PrefixCheckpoint> slot_ckpts_;
    std::vector<std::vector<float>> ckpt_conv_;  // [slot][layer * kConvStatePerSlot]
    std::vector<std::vector<float>> ckpt_ssm_;   // [slot][layer * kSsmStatePerSlot]
    bool loaded_ = false;
};

#if C3_MAIN_WITH_CUDA && !defined(STRATA_CASCADE3_HAS_GPU_ENGINE)

// ---- the GPU probe ------------------------------------------------------------
//
// One launch per kernel family on zero data, the output copied back and checked: the honest
// form of "linked" - the binary's kernels really run on the card the binary finds.  Nothing
// here reads the model and nothing claims a GPU engine; the next line the binary prints says
// the full GPU path is still being wired.  A build with the GPU execution engine linked
// (STRATA_CASCADE3_HAS_GPU_ENGINE, the gpu/ directory) replaces this whole section with the
// serving path further down: --backend cuda runs the engine, and the probe's reason to exist
// - proving the kernels launch - is the engine's warmup decode.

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

#endif  // C3_MAIN_WITH_CUDA && !STRATA_CASCADE3_HAS_GPU_ENGINE (the probe-only CUDA backend)

// The serve loop with a STOP reader ------------------------------------------------
//
// C3ServeSession::run() is single-threaded - it reads stdin itself - so a STOP written while a GEN runs would sit
// in the pipe until the request ends.  The shipped engine's shape is the family's (nc_main.cpp run_serve): one
// reader thread owns stdin; a STOP calls session.request_stop() the moment it arrives (the running request's
// prefill loop polls that flag between its 64-token chunks, and the session checks it between decode steps);
// every other line is queued for the main loop, which drives session.handle_line() - the header's documented
// threaded-host mode.  A QUIT/EXIT cancels the running request first (the STOP the reader sets), then ends the
// session from the queue; an EOF ends it after the running request, as run()'s own getline would.  Returns what
// run() returns: 0 on QUIT, EXIT or EOF; a bad line only errors.
//
// Both serve paths use it (the CPU references and the GPU engine), so it sits outside the GPU block below.
int run_session_with_stop_reader(c3serve::C3ServeSession& session) {
    session.print_banner();

    struct Queue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
    } q;

    std::thread reader([&q, &session]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {                      // never queued: it must reach the running request now
                session.request_stop();
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {      // cancel the running request, then end the session
                session.request_stop();
                {
                    std::lock_guard<std::mutex> lk(q.mu);
                    q.cmds.push_back(std::move(ln));
                }
                q.cv.notify_one();
                break;
            }
            {
                std::lock_guard<std::mutex> lk(q.mu);
                q.cmds.push_back(std::move(ln));
            }
            q.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(q.mu);
            q.eof = true;
        }
        q.cv.notify_all();
    });

    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) {                    // EOF: the clean end (handle_eof is run()'s own exit)
                session.handle_eof();
                break;
            }
            line = std::move(q.cmds.front());
            q.cmds.pop_front();
        }
        if (!session.handle_line(line)) break;       // QUIT/EXIT: run()'s 0
    }
    reader.join();
    return 0;
}

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)

// ---- the GPU engine (backend=cuda) --------------------------------------------
//
// The CUDA-side execution engine (gpu/c3_gpu_engine.{hpp,cu}, linked as libc3_gpu_engine.a)
// runs the whole 52-block trunk on the card: one decode_step is one token through the
// pre-norm -> mixer -> residual-add chain - cuBLAS GEMVs in BF16 with FP32 accumulate, the
// sibling Mamba-2 / attention / MoE kernels, the final norm and the lm_head GEMV, closed by
// the greedy argmax or (a sampled request) the full logits row staged back to pinned host
// memory - all on the one stream this side hands it.  The bridge (c3_gpu_bridge.{hpp,cu}) is
// the C++-linkable facade: this file is compiled by the C++ compiler and the engine class
// only exists under nvcc.
//
// What loads where (the plan's split, measured at load, not restated from the plan line):
//   - the trunk (the embedding table and the untied lm_head, the Mamba-2 and attention
//     matrices, the shared experts, the router and the norms) as the checkpoint's BF16 bytes
//     straight to device memory; the vectors the sibling kernels read (the conv weight and
//     bias, A_log, dt_bias, D, the Mamba norm and the router's selection bias) decode to
//     FP32 first, where C3GpuTrunkDeviceWeights expects them.  Every tensor's header
//     validates before the first byte moves, exactly the CPU path's checks;
//   - all 2944 routed experts as BF16 bytes into the engine's pinned host RAM store
//     (cudaHostAlloc, about 54.7 GiB for this arch); the VRAM slot pool over it is the LRU
//     read cache, and a miss streams one expert up on the serve stream.  The engine's
//     contract is the whole set pinned - the store is sized to every expert at init, so the
//     load reads all of it before the first decode (the plan line's 64 GiB host budget);
//   - the KV planes (BF16) and the Mamba-2 states (FP32) are the engine's own allocations,
//     sized by init, never grown.
//
// The --pack serve is the same shape with c3_quantize's .c3q container as the weight source
// (PackSource below): the routed experts are Q4G32, pin as stored (about 15.4 GiB), and run
// the Q4G32 warp-per-row GEMV on the card (the engine's expert_dtype); the trunk tensors
// upload in the engine's forms - BF16 as stored, FP32 as stored or rounded to BF16, a
// Q4G32-stored trunk dequantized on the host at load (the card's trunk path never changes).
//
// The resident slot count (the plan's resident_experts) is computed, not guessed: the card's
// free VRAM after the trunk is up, minus the KV the config sizes, the per-slot states, a
// scratch and cuBLAS workspace allowance and the plan's 512 MiB reserve, divided by one
// expert's bytes - and --vram-experts-mb caps that count when given.  0 lands as a startup
// error through the warmup (every routed-expert step would fail) with the reason in the line.
//
// Sampling: greedy (temperature <= 0) keeps the on-card argmax path; a GEN with temperature > 0
// copies the lm_head logits row to a pinned host buffer once per generated token and samples on
// the host with the request's top-k/top-p and seed - the same sampler the CPU engine uses
// (gpu/c3_gpu_sampling.hpp).  Everything else about a request (the prefill, the slot round-robin and
// reset, the length cap, EOS, STOP) is the same shape the CPU engine serves; the session's
// own length cap keeps every write inside the KV planes it sized.

constexpr int kGpuFallBack = -1;  // run_serve_gpu's "serve on the CPU references" return
constexpr uint64_t kGpuVramReserveBytes = static_cast<uint64_t>(512) << 20;  // the plan's reserve
// The step scratch, the chunked prefill's scratch (the engine allocates its 256-token
// chunk scratch up front, 86.7 MiB at this arch's widths) and the cuBLAS workspace.
constexpr uint64_t kGpuScratchBytes =
    static_cast<uint64_t>(112) << 20;
constexpr size_t kGpuStageBytes = static_cast<size_t>(16) << 20;  // the pinned H2D stage

// The serve loop's prefill chunk size, in prompt tokens (the engine clamps every ask to
// its own cap; 128 keeps the chunk scratch and the per-chunk readbacks comfortably sized
// on a 16 GB card).
constexpr int kC3ServePrefillChunk = 128;

// The plan line's one unit is GiB; the pool and the per-expert numbers read better in MiB.
std::string mib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f MiB", (double)bytes / (1024.0 * 1024.0));
    return std::string(buf);
}

// The pinned staging buffer every host->device tensor copy chunks through.  Every
// cudaMemcpyAsync names the serve stream, and each chunk synchronizes before the next
// chunk's host memcpy reuses the stage (the copies are in flight between the calls).
struct GpuUploader {
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    cudaStream_t stream = nullptr;

    GpuUploader() = default;
    GpuUploader(const GpuUploader&) = delete;
    GpuUploader& operator=(const GpuUploader&) = delete;
    ~GpuUploader() { destroy(); }

    bool init(size_t bytes, cudaStream_t s, std::string& err) {
        stage_bytes = bytes;
        stream = s;
        if (cudaHostAlloc((void**)&stage, bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "pinning the " + std::to_string(bytes) + "-byte upload stage failed: " +
                  cudaGetErrorString(cudaGetLastError());
            stage = nullptr;
            return false;
        }
        return true;
    }

    void destroy() {
        if (stage != nullptr) cudaFreeHost(stage);
        stage = nullptr;
    }

    cudaError_t h2d(void* dev, const void* host, size_t bytes) const {
        const uint8_t* src = static_cast<const uint8_t*>(host);
        uint8_t* dst = static_cast<uint8_t*>(dev);
        size_t off = 0;
        while (off < bytes) {
            const size_t n = std::min(stage_bytes, bytes - off);
            std::memcpy(stage, src + off, n);
            const cudaError_t rc =
                cudaMemcpyAsync(dst + off, stage, n, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) return rc;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return cudaGetLastError();
            off += n;
        }
        return cudaSuccess;
    }
};

// The card-side trunk: every buffer is owned here (freed at teardown, after the engine that
// borrows them); the mirror block arrays are the host side of C3GpuTrunkDeviceWeights.
struct GpuTrunk {
    std::vector<void*> owned;                          // the device allocations
    std::vector<gpu::bridge::BridgeMambaBlock> mamba;  // [num_mamba]
    std::vector<gpu::bridge::BridgeAttnBlock> attn;    // [num_attention]
    std::vector<gpu::bridge::BridgeMoeBlock> moe;      // [num_moe]
    gpu::bridge::BridgeTrunkWeights trunk{};
    size_t bytes = 0;  // what the trunk holds (the allocations' sum)

    GpuTrunk() = default;
    GpuTrunk(const GpuTrunk&) = delete;
    GpuTrunk& operator=(const GpuTrunk&) = delete;
    ~GpuTrunk() { destroy(); }

    void* alloc(size_t n, std::string& err, const std::string& what) {
        void* p = nullptr;
        const cudaError_t rc = cudaMalloc(&p, n);
        if (rc != cudaSuccess) {
            err = what + ": device alloc of " + std::to_string(n) + " bytes failed: " +
                  cudaGetErrorString(rc);
            return nullptr;
        }
        owned.push_back(p);
        bytes += n;
        return p;
    }

    void destroy() {
        for (void* p : owned) cudaFree(p);
        owned.clear();
        mamba.clear();
        attn.clear();
        moe.clear();
        trunk = gpu::bridge::BridgeTrunkWeights{};
        bytes = 0;
    }
};

// ---- the checkpoint side: the CPU path's checks, retargeted at the device uploads ----

const C3TensorInfo* gpu_require_info(WeightSource& src, const std::string& name,
                                     std::string& err) {
    std::string e;
    const C3TensorInfo* t = src.info(name, e);
    if (!t) {
        err = e.empty() ? "the checkpoint has no tensor '" + name + "'" : e;
        return nullptr;
    }
    return t;
}

bool gpu_want_shape(const C3TensorInfo& t, const std::string& name,
                    std::initializer_list<uint64_t> dims, std::string& err) {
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

bool gpu_want_fp(const C3TensorInfo& t, const std::string& name, std::string& err) {
    if (t.dtype == loader::C3SfDType::BF16 || t.dtype == loader::C3SfDType::F32) return true;
    err = "'" + name + "' is " + t.dtype_name + "; the reader decodes BF16 and F32 only";
    return false;
}

// One tensor as FP32 host bytes (the shape check, then the reader's decode).
bool gpu_load_f32_host(WeightSource& src, const std::string& name,
                       std::initializer_list<uint64_t> dims, std::vector<float>& out,
                       std::string& err) {
    const C3TensorInfo* t = gpu_require_info(src, name, err);
    if (!t) return false;
    if (!gpu_want_shape(*t, name, dims, err)) return false;
    if (!gpu_want_fp(*t, name, err)) return false;
    if (!src.f32(name, out, err)) {
        err = "'" + name + "': " + err;
        return false;
    }
    return true;
}

// One big matrix as the checkpoint's BF16 bytes straight to a device allocation.  BF16 ships
// as raw bits (the GEMV reads __nv_bfloat16); an F32 tensor converts, round to nearest even,
// the cache helper's form.
bool gpu_load_bf16_dev(WeightSource& src, const std::string& name,
                       std::initializer_list<uint64_t> dims, GpuTrunk& trunk, GpuUploader& up,
                       const void** dev_out, std::string& err) {
    const C3TensorInfo* t = gpu_require_info(src, name, err);
    if (!t) return false;
    if (!gpu_want_shape(*t, name, dims, err)) return false;
    if (!gpu_want_fp(*t, name, err)) return false;
    std::vector<uint8_t> raw;
    if (!src.bytes(name, raw, err)) {
        err = "'" + name + "': " + err;
        return false;
    }
    if (t->dtype == loader::C3SfDType::F32) {
        const size_t n = raw.size() / 4;
        std::vector<uint8_t> bf(n * 2);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(raw.data() + i * 4));
            bf[i * 2] = static_cast<uint8_t>(h & 0xffu);
            bf[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
        }
        raw.swap(bf);
    }
    void* dev = trunk.alloc(raw.size(), err, "'" + name + "'");
    if (dev == nullptr) return false;
    const cudaError_t rc = up.h2d(dev, raw.data(), raw.size());
    if (rc != cudaSuccess) {
        err = "'" + name + "': the host-to-device copy failed: " + cudaGetErrorString(rc);
        return false;
    }
    *dev_out = dev;
    return true;
}

// One vector as FP32 device bytes (the sibling kernels' float* inputs).
bool gpu_load_f32_dev(WeightSource& src, const std::string& name,
                      std::initializer_list<uint64_t> dims, GpuTrunk& trunk, GpuUploader& up,
                      const void** dev_out, std::string& err) {
    std::vector<float> v;
    if (!gpu_load_f32_host(src, name, dims, v, err)) return false;
    void* dev = trunk.alloc(v.size() * sizeof(float), err, "'" + name + "'");
    if (dev == nullptr) return false;
    const cudaError_t rc = up.h2d(dev, v.data(), v.size() * sizeof(float));
    if (rc != cudaSuccess) {
        err = "'" + name + "': the host-to-device copy failed: " + cudaGetErrorString(rc);
        return false;
    }
    *dev_out = dev;
    return true;
}

// ---- the .c3q pack as the weight source (the --pack serve) --------------------
//
// c3_quantize's container (quant/c3_q4g32.hpp owns the format): a 24-byte header ('C3Q4',
// version 1, the tensor count), a table of 160-byte entries, then every tensor's bytes back
// to back.  The header and the table sit in memory (about 1 MB for the whole arch); a
// tensor's bytes read on demand straight into the caller's buffer (the pinned expert store)
// or a staging vector - a whole-file read would double a ~20 GB pack's footprint for
// nothing, and each tensor is read once.

class PackSource {
public:
    // Opens the file, reads and strictly parses the header and the whole table, and bounds
    // every entry's data range against the file size.  A malformed pack fails here with a
    // one-line reason, before any weight byte moves.
    bool open(const std::string& path, std::string& err) {
        file_.open(path, std::ios::binary);
        if (!file_) {
            err = "cannot open the pack";
            return false;
        }
        file_.seekg(0, std::ios::end);
        const std::streamoff end = file_.tellg();
        if (end <= 0) {
            err = "cannot size the pack (empty or unseekable)";
            return false;
        }
        file_size_ = static_cast<uint64_t>(end);
        if (file_size_ < quant::kC3Q4HeaderBytes + quant::kC3Q4EntryBytes) {
            err = std::to_string(file_size_) + " bytes: smaller than a header and one entry";
            return false;
        }
        quant::C3Q4PackHeader h;
        {
            std::vector<uint8_t> head(quant::kC3Q4HeaderBytes);
            file_.seekg(0);
            file_.read(reinterpret_cast<char*>(head.data()),
                       static_cast<std::streamsize>(head.size()));
            if (!file_ || !quant::c3_q4g32_pack_header_parse(head.data(), head.size(), h, err)) {
                if (file_ && err.empty()) err = "the pack header did not parse";
                return false;
            }
        }
        const uint64_t table_bytes =
            static_cast<uint64_t>(h.n_tensors) * quant::kC3Q4EntryBytes;
        if (file_size_ < quant::kC3Q4HeaderBytes + table_bytes) {
            err = "the table of " + std::to_string(h.n_tensors) + " tensors does not fit in " +
                  std::to_string(file_size_) + " bytes";
            return false;
        }
        // One buffer: the header in front, the table after it - the entry parser's shape.
        std::vector<uint8_t> head_table(
            static_cast<size_t>(quant::kC3Q4HeaderBytes + table_bytes));
        file_.seekg(0);
        file_.read(reinterpret_cast<char*>(head_table.data()),
                   static_cast<std::streamsize>(head_table.size()));
        if (!file_) {
            err = "reading the " + std::to_string(head_table.size()) + "-byte table failed";
            return false;
        }
        entries_.reserve(static_cast<size_t>(h.n_tensors));
        for (uint32_t i = 0; i < h.n_tensors; ++i) {
            quant::C3Q4PackEntry e;
            if (!quant::c3_q4g32_pack_entry_parse(head_table.data(), head_table.size(), i, e,
                                                  err)) {
                err = "tensor entry " + std::to_string(i) + ": " + err;
                return false;
            }
            if (e.data_offset > file_size_ || e.data_bytes > file_size_ - e.data_offset) {
                err = "tensor '" + e.name + "': its " + std::to_string(e.data_bytes) +
                      " bytes at " + std::to_string(e.data_offset) + " do not fit in " +
                      std::to_string(file_size_) + " bytes";
                return false;
            }
            if (!by_name_.emplace(e.name, entries_.size()).second) {
                err = "tensor '" + e.name + "' appears twice in the table";
                return false;
            }
            entries_.push_back(std::move(e));
        }
        path_ = path;
        return true;
    }

    const std::string& path() const { return path_; }
    size_t n_tensors() const { return entries_.size(); }
    // True when a Q4G32 trunk tensor dequantized at load (the serve line reports it).
    bool trunk_dequant() const { return trunk_dequant_; }

    const quant::C3Q4PackEntry* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries_[it->second];
    }

    static const char* dtype_name(uint8_t dtype) {
        switch (dtype) {
        case quant::kC3Q4DtypeFP32: return "FP32";
        case quant::kC3Q4DtypeBF16: return "BF16";
        case quant::kC3Q4DtypeQ4G32: return "Q4G32";
        default: return "unknown";
        }
    }

    // The tensor's bytes as the engine's BF16: BF16 copies as stored, FP32 rounds to BF16
    // (round to nearest even, the cache helper's form), Q4G32 dequantizes row-wise then
    // rounds.  The shape check is the same gate the checkpoint path runs per tensor.
    bool bf16_bytes(const std::string& name, std::initializer_list<uint64_t> dims,
                    std::vector<uint8_t>& out, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr || !shape_ok(*e, name, dims, err)) return false;
        if (e->dtype == quant::kC3Q4DtypeBF16) return bytes(name, out, err);
        if (e->dtype == quant::kC3Q4DtypeFP32) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            const size_t n = raw.size() / 4;
            out.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(raw.data() + i * 4));
                out[i * 2] = static_cast<uint8_t>(h & 0xffu);
                out[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        }
        // Q4G32: the rows sit back to back, c3_q4g32_row_bytes(cols) each; dequantize one
        // row at a time (the rows' packed bytes come straight from the file).
        const int cols = static_cast<int>(e->cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        if (e->rows == 0 || row_b == 0 || e->data_bytes != static_cast<uint64_t>(e->rows) * row_b) {
            err = "'" + name + "': a Q4G32 tensor needs rows x row_bytes(" +
                  std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
            return false;
        }
        std::vector<uint8_t> raw;
        if (!bytes(name, raw, err)) return false;
        out.resize(static_cast<size_t>(e->rows) * static_cast<size_t>(cols) * 2u);
        std::vector<float> row(static_cast<size_t>(cols));
        for (uint32_t r = 0; r < e->rows; ++r) {
            quant::c3_q4g32_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                        row.data());
            uint8_t* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) * 2u;
            for (int c = 0; c < cols; ++c) {
                const uint16_t h = c3_f32_to_bf16_rne(row[static_cast<size_t>(c)]);
                dst[c * 2] = static_cast<uint8_t>(h & 0xffu);
                dst[c * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
        }
        trunk_dequant_ = true;
        return true;
    }

    // The tensor as FP32 floats: FP32 copies as stored (the pack is little-endian, as the
    // host), BF16 widens, Q4G32 dequantizes.
    bool f32_vec(const std::string& name, std::initializer_list<uint64_t> dims,
                 std::vector<float>& out, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr || !shape_ok(*e, name, dims, err)) return false;
        const uint64_t numel =
            e->cols == 1 ? static_cast<uint64_t>(e->rows)
                         : static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols);
        if (e->dtype == quant::kC3Q4DtypeFP32) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            if (raw.size() != static_cast<size_t>(numel) * 4u) {
                err = "'" + name + "': " + std::to_string(raw.size()) + " bytes is not " +
                      std::to_string(numel) + " FP32 elements";
                return false;
            }
            out.resize(static_cast<size_t>(numel));
            std::memcpy(out.data(), raw.data(), raw.size());
            return true;
        }
        if (e->dtype == quant::kC3Q4DtypeBF16) {
            std::vector<uint8_t> raw;
            if (!bytes(name, raw, err)) return false;
            if (raw.size() != static_cast<size_t>(numel) * 2u) {
                err = "'" + name + "': " + std::to_string(raw.size()) + " bytes is not " +
                      std::to_string(numel) + " BF16 elements";
                return false;
            }
            out.resize(static_cast<size_t>(numel));
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = c3_sf_le_bf16_to_f32(raw.data() + i * 2);
            return true;
        }
        // Q4G32, as bf16_bytes above: rows of row_bytes(cols) bytes, dequantized one row at
        // a time.  The entry parser already pinned data_bytes to the row footprint.
        const int cols = static_cast<int>(e->cols);
        const size_t row_b = quant::c3_q4g32_row_bytes(cols);
        if (e->rows == 0 || row_b == 0 ||
            e->data_bytes != static_cast<uint64_t>(e->rows) * row_b ||
            numel != static_cast<uint64_t>(e->rows) * static_cast<uint64_t>(e->cols)) {
            err = "'" + name + "': a Q4G32 tensor needs rows x row_bytes(" +
                  std::to_string(cols) + ") bytes, has " + std::to_string(e->data_bytes);
            return false;
        }
        std::vector<uint8_t> raw;
        if (!bytes(name, raw, err)) return false;
        out.resize(static_cast<size_t>(numel));
        std::vector<float> row(static_cast<size_t>(cols));
        for (uint32_t r = 0; r < e->rows; ++r)
            quant::c3_q4g32_dequant_row(raw.data() + static_cast<size_t>(r) * row_b, cols,
                                        out.data() + static_cast<size_t>(r) * row.size());
        trunk_dequant_ = true;
        return true;
    }

    // The tensor's bytes as stored, straight into the caller's buffer (the pinned expert
    // store's slot slice): a verbatim read, no conversion anywhere.
    bool read_into(const std::string& name, uint8_t* dst, size_t want, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        if (e->data_bytes != want) {
            err = "'" + name + "': the pack holds " + std::to_string(e->data_bytes) +
                  " bytes, the slot wants " + std::to_string(want);
            return false;
        }
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(e->data_offset));
        file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(want));
        if (!file_) {
            err = "'" + name + "': reading " + std::to_string(want) + " bytes at " +
                  std::to_string(e->data_offset) + " failed";
            return false;
        }
        return true;
    }

private:
    const quant::C3Q4PackEntry* find_checked(const std::string& name, std::string& err) const {
        const quant::C3Q4PackEntry* e = find(name);
        if (e == nullptr) err = "'" + name + "': no tensor in the pack";
        return e;
    }

    // The pack's two shapes: a 2-D entry stores the matrix as rows x cols (the checkpoint's
    // own row-major order); an exact entry is flat (rows = the element count, cols = 1) and
    // matches any layout whose element count it equals - the bytes are the same order.
    static bool shape_ok(const quant::C3Q4PackEntry& e, const std::string& name,
                         std::initializer_list<uint64_t> dims, std::string& err) {
        uint64_t want_numel = 1;
        for (const uint64_t d : dims) want_numel *= d;
        if (e.cols == 1) {
            if (static_cast<uint64_t>(e.rows) == want_numel) return true;
            err = "'" + name + "' is " + std::to_string(e.rows) + " elements flat; the run needs " +
                  std::to_string(want_numel);
            return false;
        }
        if (dims.size() == 2 && static_cast<uint64_t>(e.rows) == *dims.begin() &&
            static_cast<uint64_t>(e.cols) == *(dims.begin() + 1))
            return true;
        std::string want_s;
        for (const uint64_t d : dims)
            want_s += (want_s.empty() ? "" : " x ") + std::to_string(d);
        err = "'" + name + "' is [" + std::to_string(e.rows) + " x " + std::to_string(e.cols) +
              "]; the run needs [" + want_s + "]";
        return false;
    }

    bool bytes(const std::string& name, std::vector<uint8_t>& out, std::string& err) {
        const quant::C3Q4PackEntry* e = find_checked(name, err);
        if (e == nullptr) return false;
        out.resize(static_cast<size_t>(e->data_bytes));
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(e->data_offset));
        file_.read(reinterpret_cast<char*>(out.data()),
                   static_cast<std::streamsize>(out.size()));
        if (!file_) {
            err = "'" + name + "': reading " + std::to_string(e->data_bytes) + " bytes at " +
                  std::to_string(e->data_offset) + " failed";
            return false;
        }
        return true;
    }

    std::ifstream file_;
    std::string path_;
    uint64_t file_size_ = 0;
    std::vector<quant::C3Q4PackEntry> entries_;
    std::unordered_map<std::string, size_t> by_name_;
    bool trunk_dequant_ = false;
};

// ---- the serving engine -------------------------------------------------------

class GpuEngine {
public:
    GpuEngine(const C3Config& cfg, int n_slots, long long ctx_asked)
        : cfg_(cfg), n_slots_(n_slots),
          slot_ckpts_(static_cast<size_t>(n_slots > 0 ? n_slots : 1)) {
        // --ctx is the working context; the model's trained ceiling (cfg.context_length, 1048576)
        // is the hard cap.  The old constant here was 131072, which clamped every serve at 128k
        // no matter what --ctx asked for.
        kv_cap_ = ctx_asked < static_cast<long long>(cfg.context_length)
                      ? static_cast<int>(ctx_asked)
                      : cfg.context_length;
        ctx_clamped_ = static_cast<long long>(kv_cap_) < ctx_asked;
        ckpt_conv_dev_.resize(static_cast<size_t>(n_slots_), nullptr);
        ckpt_ssm_dev_.resize(static_cast<size_t>(n_slots_), nullptr);
    }

    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;
    ~GpuEngine() {
        if (eng_ != nullptr) gpu::bridge::c3_gpu_bridge_destroy(eng_);  // frees the engine's pools and pinned store
        eng_ = nullptr;
        trunk_.destroy();  // the trunk's device buffers, after the engine that borrowed them
        for (float* p : ckpt_conv_dev_)
            if (p != nullptr) cudaFree(p);
        for (float* p : ckpt_ssm_dev_)
            if (p != nullptr) cudaFree(p);
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
    }

    bool loaded() const { return loaded_; }
    bool pack_mode() const { return pack_mode_; }
    // The pack's trunk storage needed a dequant at load (the serve line reports it).
    bool pack_trunk_dequant() const { return pack_.trunk_dequant(); }
    uint64_t expert_bytes() const { return expert_bytes_; }

    // The host's prefill hooks - the CPU engine's set_prefill_hooks, the same contract (see there).
    void set_prefill_hooks(std::function<bool()> stop,
                           std::function<void(size_t done, size_t total, double ms, double tok_s)> progress) {
        prefill_stop_ = std::move(stop);
        prefill_progress_ = std::move(progress);
    }

    // The checkpoint -> the card: validate every header, upload the trunk, size the expert
    // pool from the free VRAM, init the engine, attach, and fill the pinned expert store.
    bool load(const std::string& model_dir, double vram_experts_mb, std::string& err) {
        if (!src_.open(model_dir, err)) {
            err = model_dir + ": " + err;
            return false;
        }
        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            err = std::string("cudaStreamCreate: ") + cudaGetErrorString(cudaGetLastError());
            stream_ = nullptr;
            return false;
        }
        if (!validate_experts(err)) return false;
        if (!load_trunk(err)) return false;
        int resident = 0;
        if (!compute_resident_slots(vram_experts_mb, resident, err)) return false;
        if (!init_engine(resident, err)) return false;
        if (!fill_pinned_experts(err)) return false;
        loaded_ = true;
        return true;
    }

    // The .c3q pack -> the card: the same shape as load(), the pack as the weight source.
    // The routed experts keep the pack's Q4G32 bytes (the engine's pool and pinned store
    // hold them as stored; the expert GEMV is the Q4G32 warp-per-row kernel); the trunk
    // tensors upload in the engine's forms - BF16 as stored, FP32 as stored or rounded to
    // BF16, a Q4G32-stored trunk dequantized on the host at load (the card's trunk path
    // never changes).
    bool load_pack(const std::string& pack_path, double vram_experts_mb, std::string& err) {
        if (!pack_.open(pack_path, err)) {
            err = pack_path + ": " + err;
            return false;
        }
        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            err = std::string("cudaStreamCreate: ") + cudaGetErrorString(cudaGetLastError());
            stream_ = nullptr;
            return false;
        }
        pack_mode_ = true;
        expert_dtype_ = gpu::C3GpuExpertDtype::Q4G32;
        if (!validate_experts(err)) return false;
        if (!load_trunk(err)) return false;
        int resident = 0;
        if (!compute_resident_slots(vram_experts_mb, resident, err)) return false;
        if (!init_engine(resident, err)) return false;
        if (!fill_pinned_experts(err)) return false;
        loaded_ = true;
        return true;
    }
    // prefills the whole prompt (chunked expert-grouped prefill on the uncached suffix;
    // prefix cache reuses exact Mamba-2/KV checkpoints across turns) and every later call
    // feeds the last generated token.  Greedy (temperature <= 0) keeps the on-card argmax
    // path; temperature > 0 samples on the host from the pinned logits row.
    bool step(const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
              std::string& err) {
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        const bool sampled = req.temperature > 0.0f;
        if (generated.empty()) {
            if (req.prompt.empty()) {  // the parser rejects an empty prompt; belt and braces
                err = "empty_prompt";
                return false;
            }
            cur_slot_ = requests_ % n_slots_;
            ++requests_;
            reset_perf_stats();  // the request's DONE perf line reports this request alone
            rng_ = gpu::c3_gpu_splitmix_seed(req.seed);  // the draw stream this request replays
            C3PrefixCheckpoint& ck = slot_ckpts_[static_cast<size_t>(cur_slot_)];
            size_t reuse = 0;
            size_t start = 0;
            if (c3_prefix_cache_hit(ck, req.prompt, reuse)) {
                // The checkpoint's device snapshot is exactly the prompt's [0, reuse): copy
                // it back over the slot's pools (device to device), rewind the KV position
                // to the boundary, and feed only the new suffix.
                const int rc = gpu::bridge::c3_gpu_bridge_restore_slot_states(
                    eng_, cur_slot_, ckpt_conv_dev_[static_cast<size_t>(cur_slot_)],
                    ckpt_ssm_dev_[static_cast<size_t>(cur_slot_)], stream_);
                if (rc != 0) {
                    err = std::string("gpu prefix-cache restore: ") +
                          cudaGetErrorString(static_cast<cudaError_t>(rc));
                    return false;
                }
                gpu::bridge::c3_gpu_bridge_set_kv_pos(eng_, cur_slot_, static_cast<int>(reuse));
                start = reuse;
                std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens\n", reuse,
                             req.prompt.size());
            } else {
                // A miss's full prefill rewrites the KV the checkpoint's prefix validity rests
                // on: drop the checkpoint before the reset.  A hit's failed prefill leaves the
                // old one in place - it is self-contained, restores come from the snapshot.
                const size_t lcp = ck.valid ? c3_prefix_lcp(ck.tokens, req.prompt) : 0;
                drop_slot_checkpoint_(ck);
                if (!reset_slot_(cur_slot_, err)) return false;
                std::fprintf(stderr, "[c3] prefix_cache: miss lcp=%zu/%zu tokens\n", lcp,
                             req.prompt.size());
            }
            int tok = 0;
            const size_t n_prompt = req.prompt.size();
            const auto pp_t0 = std::chrono::steady_clock::now();
            auto pp_fire = [&](size_t done) {   // the CPU path's pp_fire, the same shape
                if (!prefill_progress_) return;
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - pp_t0).count();
                const size_t computed = done > start ? done - start : 0;
                prefill_progress_(done, n_prompt, ms,
                                  ms > 0.0 ? static_cast<double>(computed) * 1000.0 / ms : 0.0);
            };
            size_t pp_done = start;
            const size_t batch_end = sampled ? (n_prompt - 1) : n_prompt;
            const size_t rem = batch_end > start ? (batch_end - start) : 0;
            if (rem > 1 && prefill_chunk_cap_ > 1) {
                const int chunk = kC3ServePrefillChunk < prefill_chunk_cap_
                                      ? kC3ServePrefillChunk
                                      : prefill_chunk_cap_;
                size_t i = start;
                while (i < batch_end) {
                    if (prefill_stop_ && prefill_stop_()) {
                        cudaStreamSynchronize(stream_);
                        err = c3serve::kC3StoppedErr;
                        return false;
                    }
                    const size_t take = std::min<size_t>(static_cast<size_t>(chunk), batch_end - i);
                    const bool need_logits = (!sampled && (i + take == n_prompt));
                    if (!prefill_chunk_(cur_slot_, req.prompt.data() + i, static_cast<int>(take),
                                        tok, err, need_logits))
                        return false;
                    i += take;
                    pp_fire(i);
                    pp_done = i;
                }
            } else {
                for (size_t i = start; i < batch_end; ++i) {
                    if (prefill_stop_ && prefill_stop_()) {
                        cudaStreamSynchronize(stream_);
                        err = c3serve::kC3StoppedErr;
                        return false;
                    }
                    const bool need_logits = (!sampled && (i + 1 == n_prompt));
                    if (!decode_tok_(cur_slot_, req.prompt[i], tok, err, need_logits)) return false;
                    if ((i + 1) % c3serve::kC3PrefillChunk == 0) {
                        pp_fire(i + 1);
                        pp_done = i + 1;
                    }
                }
            }
            if (sampled) {
                if (!sample_next_(cur_slot_, req.prompt.back(), req, tok, err)) return false;
            }
            if (pp_done != n_prompt) pp_fire(n_prompt);
            if (!save_slot_checkpoint_(req.prompt, err)) return false;
            next_id = tok;
            return true;
        }
        if (sampled) return sample_next_(cur_slot_, generated.back(), req, next_id, err);
        int tok = 0;
        if (!decode_tok_(cur_slot_, generated.back(), tok, err)) return false;
        next_id = tok;
        return true;
    }

    // One decode on the sampled path: the token goes through the whole trunk, the full
    // logits row comes back into the engine's pinned stage (the argmax is skipped), and
    // the host samples from it with the request's temperature / top_k / top_p off rng_.
    bool sample_next_(int slot, int token, const c3serve::C3GenRequest& req, int& out,
                      std::string& err) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) >= kv_cap_) {
            err = "gpu decode_step: the slot's KV planes are full";
            return false;
        }
        const int rc = gpu::bridge::c3_gpu_bridge_decode_step_sample(eng_, slot, token, stream_);
        if (rc != 0) {
            err = std::string("gpu decode_step: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            return false;
        }
        if (prob_.size() < static_cast<size_t>(cfg_.vocab_size)) prob_.resize(cfg_.vocab_size);
        const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
        out = gpu::c3_gpu_sample_token(gpu::bridge::c3_gpu_bridge_host_logits(eng_),
                                       cfg_.vocab_size, p, rng_, prob_, order_);
        return true;
    }

    // One token (the config's BOS) through the whole trunk on slot 0: the honest form of "the
    // engine runs" - every mixer family, the routing and the expert streaming, the lm_head and
    // the argmax.  Leaves slot 0 one token into its KV; a request resets its slot before its
    // first step.
    bool warmup(double& ms, int& token, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!reset_slot_(0, err)) return false;
        int tok = 0;
        if (!decode_tok_(0, cfg_.bos_token_id, tok, err)) return false;
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        token = tok;
        return true;
    }

    // The chunked-vs-sequential parity check (--prefill-parity's engine side): the same
    // prompt through both prefill paths from a reset slot, then the measured numbers -
    // the post-prefill first argmax token, the last token's pre-final-norm hidden state,
    // the slot's whole Mamba-2 conv and SSM state, and an 8-token greedy continuation off
    // each path's end state.  Prints one row per comparison (max_abs / mean_abs / cos) and
    // a PASS/FAIL verdict; `pass` carries the verdict.  Returns false only on an engine
    // error (err says which) - a parity miss is the tool's output, not an error.
    bool prefill_parity(int n_tokens, const std::string& tokens_file, bool& pass, std::string& err) {
        using D = C3Mamba2Dims;
        pass = false;
        if (!loaded_) {
            err = "model_not_loaded";
            return false;
        }
        const size_t d_model = static_cast<size_t>(cfg_.hidden_size);

        // The prompt: a file's whitespace-separated ids, or a deterministic LCG over the vocab.
        std::vector<int> prompt(static_cast<size_t>(n_tokens));
        if (!tokens_file.empty()) {
            std::ifstream in(tokens_file);
            if (!in) {
                err = "parity tokens file: " + tokens_file + ": cannot open";
                return false;
            }
            size_t i = 0;
            long long v = 0;
            while (i < prompt.size() && (in >> v)) prompt[i++] = static_cast<int>(v);
            if (i < prompt.size()) {
                err = "parity tokens file: " + tokens_file + ": " + std::to_string(i) +
                      " ids, want " + std::to_string(n_tokens);
                return false;
            }
        } else {
            unsigned long long lcg = 0x2545F4914F6CDD1Dull;
            for (size_t i = 0; i < prompt.size(); ++i) {
                lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                prompt[i] = static_cast<int>(
                    (lcg >> 33) % static_cast<unsigned long long>(cfg_.vocab_size));
            }
        }

        const int chunk = kC3ServePrefillChunk < prefill_chunk_cap_ ? kC3ServePrefillChunk
                                                                    : prefill_chunk_cap_;
        const int n_chunks = static_cast<int>((prompt.size() + static_cast<size_t>(chunk) - 1) /
                                              static_cast<size_t>(chunk));

        // One comparison row's math over two same-length host buffers.
        auto row = [](const char* label, const std::vector<float>& a, const std::vector<float>& b,
                      double* cos_out) {
            double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                const double ad = d < 0 ? -d : d;
                if (ad > max_abs) max_abs = ad;
                sum_abs += ad;
                dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            const double cs =
                (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
            std::printf("[c3] parity: %-14s max_abs %.4g  mean_abs %.4g  cos %.9f\n", label,
                        max_abs, sum_abs / static_cast<double>(a.size()), cs);
            if (cos_out) *cos_out = cs;
        };

        // The snapshot buffers (the conv pool is ~1.7 MiB a slot, the SSM pool ~48 MiB).
        std::vector<float> conv_a(static_cast<size_t>(cfg_.num_mamba) *
                                  static_cast<size_t>(D::kConvStatePerSlot));
        std::vector<float> ssm_a(static_cast<size_t>(cfg_.num_mamba) *
                                 static_cast<size_t>(D::kSsmStatePerSlot));
        std::vector<float> conv_b(conv_a.size()), ssm_b(ssm_a.size());
        std::vector<float> hid_a(d_model), hid_b(d_model);

        int first_a = 0, first_b = 0;
        std::vector<int> cont_a, cont_b;
        cont_a.reserve(8);
        cont_b.reserve(8);

        // Path A: the sequential prefill, one decode_step per token (need_logits on the
        // last only, PR #118's shape), then its snapshots and its continuation.
        if (!reset_slot_(0, err)) return false;
        {
            int tok = 0;
            for (size_t i = 0; i + 1 < prompt.size(); ++i)
                if (!decode_tok_(0, prompt[i], tok, err, false)) return false;
            if (!decode_tok_(0, prompt.back(), tok, err, true)) return false;
            first_a = tok;
        }
        if (gpu::bridge::c3_gpu_bridge_debug_read_hidden(eng_, 0, hid_a.data(), stream_) != 0 ||
            gpu::bridge::c3_gpu_bridge_debug_read_states(eng_, 0, conv_a.data(), ssm_a.data(),
                                                         stream_) != 0) {
            err = "gpu parity: the sequential snapshot failed";
            return false;
        }
        for (int g = 0; g < 8; ++g) {
            int tok = 0;
            if (!decode_tok_(0, g == 0 ? first_a : cont_a.back(), tok, err)) return false;
            cont_a.push_back(tok);
        }

        // Path B: the chunked prefill, then its snapshots and its continuation.
        if (!reset_slot_(0, err)) return false;
        {
            size_t i = 0;
            int tok = 0;
            while (i < prompt.size()) {
                const size_t take = std::min<size_t>(static_cast<size_t>(chunk),
                                                     prompt.size() - i);
                const bool need_logits = (i + take == prompt.size());
                if (!prefill_chunk_(0, prompt.data() + i, static_cast<int>(take), tok, err,
                                    need_logits))
                    return false;
                i += take;
            }
            first_b = tok;
        }
        if (gpu::bridge::c3_gpu_bridge_debug_read_hidden(eng_, 0, hid_b.data(), stream_) != 0 ||
            gpu::bridge::c3_gpu_bridge_debug_read_states(eng_, 0, conv_b.data(), ssm_b.data(),
                                                         stream_) != 0) {
            err = "gpu parity: the chunked snapshot failed";
            return false;
        }
        for (int g = 0; g < 8; ++g) {
            int tok = 0;
            if (!decode_tok_(0, g == 0 ? first_b : cont_b.back(), tok, err)) return false;
            cont_b.push_back(tok);
        }

        // The numbers.
        std::printf("[c3] parity: n=%d tokens, chunk=%d (%d chunk%s), vocab %d\n", n_tokens,
                    chunk, n_chunks, n_chunks == 1 ? "" : "s", cfg_.vocab_size);
        std::printf("[c3] parity: first argmax   seq=%d chunked=%d %s\n", first_a, first_b,
                    first_a == first_b ? "MATCH" : "DIFFER");
        double cos_h = 0.0, cos_conv = 0.0, cos_s = 0.0;
        row("hidden", hid_a, hid_b, &cos_h);
        row("mamba conv", conv_a, conv_b, &cos_conv);
        row("mamba ssm", ssm_a, ssm_b, &cos_s);
        const bool cont_match = cont_a == cont_b;
        std::printf("[c3] parity: continuation  8 tokens %s\n", cont_match ? "MATCH" : "DIFFER");
        if (!cont_match) {
            std::printf("[c3] parity:   seq     ");
            for (int t : cont_a) std::printf("%d ", t);
            std::printf("\n[c3] parity:   chunked ");
            for (int t : cont_b) std::printf("%d ", t);
            std::printf("\n");
        }
        pass = first_a == first_b && cont_match && cos_h >= 0.999 && cos_conv >= 0.999 &&
               cos_s >= 0.999;
        std::printf("[c3] parity: %s (gates: argmax equal, continuation equal, hidden/conv/ssm "
                    "cos >= 0.999)\n",
                    pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        return true;
    }

    // ---- the startup log's numbers ----

    int kv_capacity() const { return kv_cap_; }
    bool ctx_clamped() const { return ctx_clamped_; }
    int prefill_chunk_cap() const { return prefill_chunk_cap_; }
    size_t trunk_bytes() const { return trunk_.bytes; }
    size_t engine_vram_bytes() const { return gpu::bridge::c3_gpu_bridge_vram_bytes(eng_); }
    size_t engine_pinned_bytes() const { return gpu::bridge::c3_gpu_bridge_pinned_bytes(eng_); }
    int resident_experts() const { return gpu::bridge::c3_gpu_bridge_resident_experts(eng_); }
    int pool_slots() const { return gpu::bridge::c3_gpu_bridge_pool_slots(eng_); }
    int total_experts() const { return gpu::bridge::c3_gpu_bridge_total_experts(eng_); }
    gpu::C3GpuPerfStats perf() const { return gpu::bridge::c3_gpu_bridge_perf_stats(eng_); }
    void reset_perf_stats() { gpu::bridge::c3_gpu_bridge_reset_perf_stats(eng_); }
    uint64_t pool_bytes() const { return pool_bytes_; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    uint64_t state_bytes() const { return state_bytes_; }

private:
    // Every routed expert's header, before anything allocates: a wrong checkpoint fails
    // here instead of after the 54.7 GiB pinned store exists.  The pack path runs the same
    // gate over the pack's table (validate_experts_pack below).
    bool validate_experts(std::string& err) {
        if (pack_mode_) return validate_experts_pack(err);
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t ii = static_cast<uint64_t>(cfg_.moe_intermediate);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const C3TensorInfo* up = gpu_require_info(src_, ex + ".up_proj.weight", err);
                if (!up) return false;
                if (!gpu_want_shape(*up, ex + ".up_proj.weight", {ii, dd}, err)) return false;
                if (!gpu_want_fp(*up, ex + ".up_proj.weight", err)) return false;
                const C3TensorInfo* down = gpu_require_info(src_, ex + ".down_proj.weight", err);
                if (!down) return false;
                if (!gpu_want_shape(*down, ex + ".down_proj.weight", {dd, ii}, err)) return false;
                if (!gpu_want_fp(*down, ex + ".down_proj.weight", err)) return false;
            }
        }
        return true;
    }

    // The routed expert set's entries, before anything allocates: the same gate as the
    // checkpoint path, over the pack's table.  Every routed expert must be Q4G32 - a matrix
    // the pack did not quantize is an error, not a silent mixed serve (c3_quantize never
    // writes one).
    bool validate_experts_pack(std::string& err) {
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t ii = static_cast<uint64_t>(cfg_.moe_intermediate);
        const uint64_t up_want =
            quant::c3_q4g32_expert_up_bytes(cfg_.hidden_size, cfg_.moe_intermediate);
        const uint64_t down_want = static_cast<uint64_t>(cfg_.hidden_size) *
                                   quant::c3_q4g32_row_bytes(cfg_.moe_intermediate);
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            if (blk.kind != BlockKind::MOE) continue;
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                const std::string up_name = ex + ".up_proj.weight";
                const quant::C3Q4PackEntry* up = pack_.find(up_name);
                if (up == nullptr) {
                    err = "'" + up_name + "': no tensor in the pack";
                    return false;
                }
                if (up->dtype != quant::kC3Q4DtypeQ4G32) {
                    err = "'" + up_name + "' is " + PackSource::dtype_name(up->dtype) +
                          "; the routed experts are Q4G32 in a .c3q pack";
                    return false;
                }
                if (up->rows != ii || up->cols != dd) {
                    err = "'" + up_name + "' is [" + std::to_string(up->rows) + " x " +
                          std::to_string(up->cols) + "]; the run needs [" + std::to_string(ii) +
                          " x " + std::to_string(dd) + "]";
                    return false;
                }
                if (up->data_bytes != up_want) {
                    err = "'" + up_name + "' is " + std::to_string(up->data_bytes) +
                          " bytes; the Q4G32 shape needs " + std::to_string(up_want);
                    return false;
                }
                const std::string down_name = ex + ".down_proj.weight";
                const quant::C3Q4PackEntry* down = pack_.find(down_name);
                if (down == nullptr) {
                    err = "'" + down_name + "': no tensor in the pack";
                    return false;
                }
                if (down->dtype != quant::kC3Q4DtypeQ4G32) {
                    err = "'" + down_name + "' is " + PackSource::dtype_name(down->dtype) +
                          "; the routed experts are Q4G32 in a .c3q pack";
                    return false;
                }
                if (down->rows != dd || down->cols != ii) {
                    err = "'" + down_name + "' is [" + std::to_string(down->rows) + " x " +
                          std::to_string(down->cols) + "]; the run needs [" + std::to_string(dd) +
                          " x " + std::to_string(ii) + "]";
                    return false;
                }
                if (down->data_bytes != down_want) {
                    err = "'" + down_name + "' is " + std::to_string(down->data_bytes) +
                          " bytes; the Q4G32 shape needs " + std::to_string(down_want);
                    return false;
                }
            }
        }
        return true;
    }

    bool load_trunk(std::string& err) {
        if (pack_mode_) return load_trunk_pack(err);
        GpuUploader up;
        if (!up.init(kGpuStageBytes, stream_, err)) return false;
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t vv = static_cast<uint64_t>(cfg_.vocab_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        const uint64_t ipr = static_cast<uint64_t>(cfg_.mamba_in_proj_rows());
        const uint64_t di = static_cast<uint64_t>(cfg_.mamba_d_inner());
        const uint64_t cd = static_cast<uint64_t>(cfg_.mamba_conv_dim());
        const uint64_t dc = static_cast<uint64_t>(cfg_.mamba_d_conv);
        const uint64_t nh = static_cast<uint64_t>(cfg_.mamba_n_heads);
        const uint64_t si = static_cast<uint64_t>(cfg_.shared_expert_intermediate);
        const void* dev = nullptr;

        if (!gpu_load_bf16_dev(src_, "backbone.embeddings.weight", {vv, dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.embed = dev;

        // The 52 block pre-norms, one device buffer, one slice per block (block-major, what
        // C3GpuTrunkDeviceWeights.block_norms documents).
        void* norms = trunk_.alloc(static_cast<size_t>(cfg_.num_blocks()) * static_cast<size_t>(dd) *
                                       sizeof(float),
                                   err, "the 52 block pre-norms");
        if (norms == nullptr) return false;
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            std::vector<float> v;
            if (!gpu_load_f32_host(src_, tensor_name(b, ".norm.weight"), {dd}, v, err)) return false;
            const cudaError_t rc =
                up.h2d(static_cast<uint8_t*>(norms) + static_cast<size_t>(b) * static_cast<size_t>(dd) *
                                                            sizeof(float),
                       v.data(), v.size() * sizeof(float));
            if (rc != cudaSuccess) {
                err = "'" + tensor_name(b, ".norm.weight") + "': the host-to-device copy failed: " +
                      cudaGetErrorString(rc);
                return false;
            }
        }
        trunk_.trunk.block_norms = norms;

        if (!gpu_load_f32_dev(src_, "backbone.norm_f.weight", {dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.final_norm = dev;
        if (!gpu_load_bf16_dev(src_, "lm_head.weight", {vv, dd}, trunk_, up, &dev, err))
            return false;
        trunk_.trunk.lm_head = dev;

        trunk_.mamba.assign(static_cast<size_t>(cfg_.num_mamba), gpu::bridge::BridgeMambaBlock{});
        trunk_.attn.assign(static_cast<size_t>(cfg_.num_attention), gpu::bridge::BridgeAttnBlock{});
        trunk_.moe.assign(static_cast<size_t>(cfg_.num_moe), gpu::bridge::BridgeMoeBlock{});
        moe_block_of_idx_.assign(static_cast<size_t>(cfg_.num_moe), -1);

        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                gpu::bridge::BridgeMambaBlock& m = trunk_.mamba[static_cast<size_t>(blk.mamba_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.in_proj.weight"), {ipr, dd},
                                       trunk_, up, &m.in_proj, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.conv1d.weight"), {cd, 1, dc},
                                      trunk_, up, &m.conv_weight, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.conv1d.bias"), {cd}, trunk_, up,
                                      &m.conv_bias, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.A_log"), {nh}, trunk_, up,
                                      &m.a_log, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.dt_bias"), {nh}, trunk_, up,
                                      &m.dt_bias, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.D"), {nh}, trunk_, up, &m.d_skip, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.norm.weight"), {di}, trunk_, up,
                                      &m.norm_weight, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.out_proj.weight"), {dd, di},
                                       trunk_, up, &m.out_proj, err))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                gpu::bridge::BridgeAttnBlock& a = trunk_.attn[static_cast<size_t>(blk.attn_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.q_proj.weight"), {qd, dd},
                                       trunk_, up, &a.wq, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd},
                                       trunk_, up, &a.wk, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd},
                                       trunk_, up, &a.wv, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.o_proj.weight"), {dd, qd},
                                       trunk_, up, &a.wo, err))
                    return false;
                break;
            }
            case BlockKind::MOE: {
                gpu::bridge::BridgeMoeBlock& e = trunk_.moe[static_cast<size_t>(blk.moe_idx)];
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.gate.weight"),
                                       {static_cast<uint64_t>(cfg_.n_experts), dd}, trunk_, up,
                                       &e.gate, err))
                    return false;
                if (!gpu_load_f32_dev(src_, tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                                      {static_cast<uint64_t>(cfg_.n_experts)}, trunk_, up,
                                      &e.e_score_correction_bias, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.shared_experts.up_proj.weight"),
                                       {si, dd}, trunk_, up, &e.shared_up, err))
                    return false;
                if (!gpu_load_bf16_dev(src_, tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                                       {dd, si}, trunk_, up, &e.shared_down, err))
                    return false;
                moe_block_of_idx_[static_cast<size_t>(blk.moe_idx)] = b;
                break;
            }
            }
        }

        trunk_.trunk.mamba = trunk_.mamba.data();
        trunk_.trunk.attn = trunk_.attn.data();
        trunk_.trunk.moe = trunk_.moe.data();
        return true;
    }

    // The upload tail the pack's trunk helpers share: one device allocation (tracked in
    // trunk_.bytes) and one chunked pinned-stage copy on the serve stream - the same shape
    // gpu_load_bf16_dev / gpu_load_f32_dev run over the checkpoint.
    bool gpu_upload_dev(const std::string& name, const void* data, size_t bytes, GpuUploader& up,
                        const void** dev_out, std::string& err) {
        void* dev = trunk_.alloc(bytes, err, "'" + name + "'");
        if (dev == nullptr) return false;
        const cudaError_t rc = up.h2d(dev, data, bytes);
        if (rc != cudaSuccess) {
            err = "'" + name + "': the host-to-device copy failed: " + cudaGetErrorString(rc);
            return false;
        }
        *dev_out = dev;
        return true;
    }

    // One trunk tensor from the pack as the engine's BF16 device bytes (PackSource::bf16_bytes
    // carries the dtype rules), and one as FP32 device bytes.
    bool pack_bf16_dev(const std::string& name, std::initializer_list<uint64_t> dims,
                       GpuUploader& up, const void** dev_out, std::string& err) {
        std::vector<uint8_t> raw;
        if (!pack_.bf16_bytes(name, dims, raw, err)) return false;
        return gpu_upload_dev(name, raw.data(), raw.size(), up, dev_out, err);
    }

    bool pack_f32_dev(const std::string& name, std::initializer_list<uint64_t> dims,
                      GpuUploader& up, const void** dev_out, std::string& err) {
        std::vector<float> v;
        if (!pack_.f32_vec(name, dims, v, err)) return false;
        return gpu_upload_dev(name, v.data(), v.size() * sizeof(float), up, dev_out, err);
    }

    // The trunk from the pack: the same tensor list as the checkpoint path above, the pack's
    // dtype rules (bf16_bytes / f32_vec), the same shapes and the same device layout.
    bool load_trunk_pack(std::string& err) {
        GpuUploader up;
        if (!up.init(kGpuStageBytes, stream_, err)) return false;
        const uint64_t dd = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t vv = static_cast<uint64_t>(cfg_.vocab_size);
        const uint64_t qd = static_cast<uint64_t>(cfg_.attn_q_dim());
        const uint64_t kvd = static_cast<uint64_t>(cfg_.attn_kv_dim());
        const uint64_t ipr = static_cast<uint64_t>(cfg_.mamba_in_proj_rows());
        const uint64_t di = static_cast<uint64_t>(cfg_.mamba_d_inner());
        const uint64_t cd = static_cast<uint64_t>(cfg_.mamba_conv_dim());
        const uint64_t dc = static_cast<uint64_t>(cfg_.mamba_d_conv);
        const uint64_t nh = static_cast<uint64_t>(cfg_.mamba_n_heads);
        const uint64_t si = static_cast<uint64_t>(cfg_.shared_expert_intermediate);
        const void* dev = nullptr;

        if (!pack_bf16_dev("backbone.embeddings.weight", {vv, dd}, up, &dev, err)) return false;
        trunk_.trunk.embed = dev;

        // The 52 block pre-norms, one device buffer, one slice per block (block-major, what
        // C3GpuTrunkDeviceWeights.block_norms documents).
        void* norms = trunk_.alloc(static_cast<size_t>(cfg_.num_blocks()) * static_cast<size_t>(dd) *
                                       sizeof(float),
                                   err, "the 52 block pre-norms");
        if (norms == nullptr) return false;
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            std::vector<float> v;
            if (!pack_.f32_vec(tensor_name(b, ".norm.weight"), {dd}, v, err)) return false;
            const cudaError_t rc =
                up.h2d(static_cast<uint8_t*>(norms) + static_cast<size_t>(b) * static_cast<size_t>(dd) *
                                                            sizeof(float),
                       v.data(), v.size() * sizeof(float));
            if (rc != cudaSuccess) {
                err = "'" + tensor_name(b, ".norm.weight") + "': the host-to-device copy failed: " +
                      cudaGetErrorString(rc);
                return false;
            }
        }
        trunk_.trunk.block_norms = norms;

        if (!pack_f32_dev("backbone.norm_f.weight", {dd}, up, &dev, err)) return false;
        trunk_.trunk.final_norm = dev;
        if (!pack_bf16_dev("lm_head.weight", {vv, dd}, up, &dev, err)) return false;
        trunk_.trunk.lm_head = dev;

        trunk_.mamba.assign(static_cast<size_t>(cfg_.num_mamba), gpu::bridge::BridgeMambaBlock{});
        trunk_.attn.assign(static_cast<size_t>(cfg_.num_attention), gpu::bridge::BridgeAttnBlock{});
        trunk_.moe.assign(static_cast<size_t>(cfg_.num_moe), gpu::bridge::BridgeMoeBlock{});
        moe_block_of_idx_.assign(static_cast<size_t>(cfg_.num_moe), -1);

        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            const BlockSpec& blk = cfg_.blocks[static_cast<size_t>(b)];
            switch (blk.kind) {
            case BlockKind::MAMBA2: {
                gpu::bridge::BridgeMambaBlock& m = trunk_.mamba[static_cast<size_t>(blk.mamba_idx)];
                if (!pack_bf16_dev(tensor_name(b, ".mixer.in_proj.weight"), {ipr, dd}, up,
                                   &m.in_proj, err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.conv1d.weight"), {cd, 1, dc}, up,
                                  &m.conv_weight, err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.conv1d.bias"), {cd}, up, &m.conv_bias,
                                  err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.A_log"), {nh}, up, &m.a_log, err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.dt_bias"), {nh}, up, &m.dt_bias, err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.D"), {nh}, up, &m.d_skip, err)) return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.norm.weight"), {di}, up, &m.norm_weight,
                                  err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.out_proj.weight"), {dd, di}, up,
                                   &m.out_proj, err))
                    return false;
                break;
            }
            case BlockKind::ATTENTION: {
                gpu::bridge::BridgeAttnBlock& a = trunk_.attn[static_cast<size_t>(blk.attn_idx)];
                if (!pack_bf16_dev(tensor_name(b, ".mixer.q_proj.weight"), {qd, dd}, up, &a.wq,
                                   err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.k_proj.weight"), {kvd, dd}, up, &a.wk,
                                   err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.v_proj.weight"), {kvd, dd}, up, &a.wv,
                                   err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.o_proj.weight"), {dd, qd}, up, &a.wo,
                                   err))
                    return false;
                break;
            }
            case BlockKind::MOE: {
                gpu::bridge::BridgeMoeBlock& e = trunk_.moe[static_cast<size_t>(blk.moe_idx)];
                if (!pack_bf16_dev(tensor_name(b, ".mixer.gate.weight"),
                                   {static_cast<uint64_t>(cfg_.n_experts), dd}, up, &e.gate, err))
                    return false;
                if (!pack_f32_dev(tensor_name(b, ".mixer.gate.e_score_correction_bias"),
                                  {static_cast<uint64_t>(cfg_.n_experts)}, up,
                                  &e.e_score_correction_bias, err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.shared_experts.up_proj.weight"), {si, dd},
                                   up, &e.shared_up, err))
                    return false;
                if (!pack_bf16_dev(tensor_name(b, ".mixer.shared_experts.down_proj.weight"),
                                   {dd, si}, up, &e.shared_down, err))
                    return false;
                moe_block_of_idx_[static_cast<size_t>(blk.moe_idx)] = b;
                break;
            }
            }
        }

        trunk_.trunk.mamba = trunk_.mamba.data();
        trunk_.trunk.attn = trunk_.attn.data();
        trunk_.trunk.moe = trunk_.moe.data();
        return true;
    }

    // The expert pool: the card's free VRAM after the trunk is up, minus the KV planes the
    // config sizes, the per-slot Mamba-2 states, the scratch/workspace allowance and the
    // plan's reserve, in whole experts - the plan's resident_experts, measured where it can
    // be.  --vram-experts-mb caps the count when given (0 empties the pool).
    bool compute_resident_slots(double vram_experts_mb, int& resident, std::string& err) {
        size_t free_b = 0, total_b = 0;
        const cudaError_t rc = cudaMemGetInfo(&free_b, &total_b);
        if (rc != cudaSuccess) {
            err = std::string("cudaMemGetInfo: ") + cudaGetErrorString(rc);
            return false;
        }
        // One expert's bytes in the serve's storage dtype (the checkpoint's BF16, or the
        // pack's Q4G32) - the pool slot's stride and the pinned store's per-expert stride.
        expert_bytes_ = gpu::c3_gpu_routed_expert_bytes_of(expert_dtype_, cfg_.hidden_size,
                                                           cfg_.moe_intermediate);
        kv_bytes_ = c3plan::KV_BYTES_PER_TOKEN * static_cast<uint64_t>(kv_cap_) *
                    static_cast<uint64_t>(n_slots_);
        state_bytes_ = c3plan::MAMBA2_STATE_BYTES_PER_SLOT * static_cast<uint64_t>(n_slots_);
        // cudaMemGetInfo() is called AFTER trunk_ is already allocated on device, so do not subtract trunk_.bytes twice.
        const uint64_t fixed = kv_bytes_ + state_bytes_ +
                               kGpuScratchBytes + kGpuVramReserveBytes;
        uint64_t room = 0;
        if (static_cast<uint64_t>(free_b) > fixed) room = static_cast<uint64_t>(free_b) - fixed;
        const uint64_t int_max = static_cast<uint64_t>(std::numeric_limits<int>::max());
        uint64_t slots = room / expert_bytes_;
        if (slots > int_max) slots = int_max;
        int count = static_cast<int>(slots);
        const int total = cfg_.num_moe * cfg_.n_experts;
        if (count > total) count = total;
        if (vram_experts_mb >= 0.0) {
            const uint64_t budget = static_cast<uint64_t>(vram_experts_mb * 1024.0 * 1024.0);
            const int by_budget = static_cast<int>(std::min<uint64_t>(budget / expert_bytes_, int_max));
            if (by_budget < count) count = by_budget;
        }
        resident = count;
        pool_bytes_ = static_cast<uint64_t>(count) * expert_bytes_;
        return true;
    }

    bool init_engine(int resident, std::string& err) {
        gpu::C3GpuConfig gcfg;
        gcfg.n_slots = n_slots_;
        gcfg.kv_capacity = kv_cap_;
        gcfg.expert_dtype = expert_dtype_;
        gcfg.block_kinds.reserve(static_cast<size_t>(cfg_.num_blocks()));
        for (const BlockSpec& b : cfg_.blocks) gcfg.block_kinds.push_back(b.kind);
        std::string gerr;
        eng_ = gpu::bridge::c3_gpu_bridge_init(gcfg, resident, stream_, gerr);
        if (eng_ == nullptr) {
            err = "the gpu engine: " + gerr;
            return false;
        }
        gpu::bridge::c3_gpu_bridge_attach_weights(eng_, trunk_.trunk);
        prefill_chunk_cap_ = gpu::bridge::c3_gpu_bridge_prefill_chunk_max(eng_);
        return true;
    }

    // One routed expert matrix (up or down) into the pinned store slot the engine handed
    // out: BF16 ships as raw bits, an F32 tensor converts, round to nearest even.
    bool copy_expert_matrix(const std::string& name, size_t elems, uint8_t* dst,
                            std::vector<uint8_t>& buf, std::string& err) {
        if (!src_.bytes(name, buf, err)) {
            err = "'" + name + "': " + err;
            return false;
        }
        if (buf.size() == elems * 2u) {
            std::memcpy(dst, buf.data(), buf.size());
            return true;
        }
        if (buf.size() == elems * 4u) {
            for (size_t i = 0; i < elems; ++i) {
                const uint16_t h = c3_f32_to_bf16_rne(c3_sf_le_f32(buf.data() + i * 4));
                dst[i * 2] = static_cast<uint8_t>(h & 0xffu);
                dst[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
            }
            return true;
        }
        err = "'" + name + "': " + std::to_string(buf.size()) + " bytes is neither " +
              std::to_string(elems * 2u) + " (BF16) nor " + std::to_string(elems * 4u) + " (F32)";
        return false;
    }

    // The whole routed set, byte by byte, into the pinned store: up first, then down, the
    // layout c3_gpu_routed_expert_bytes documents and decode_step's offsets assume.
    bool fill_pinned_experts(std::string& err) {
        if (pack_mode_) return fill_pinned_experts_pack(err);
        const size_t expert_bytes = gpu::bridge::c3_gpu_bridge_expert_bytes(eng_);
        const size_t up_bytes =
            static_cast<size_t>(cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden_size) * 2u;
        const size_t up_elems =
            static_cast<size_t>(cfg_.moe_intermediate) * static_cast<size_t>(cfg_.hidden_size);
        if (expert_bytes != up_bytes * 2u) {
            err = "the pinned expert store: one expert is " + std::to_string(expert_bytes) +
                  " bytes, not the " + std::to_string(up_bytes * 2u) + " the geometry says";
            return false;
        }
        std::vector<uint8_t> buf;
        for (int m = 0; m < cfg_.num_moe; ++m) {
            const int b = moe_block_of_idx_[static_cast<size_t>(m)];
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const int gid = gpu::c3_gpu_expert_gid(m, e, cfg_.n_experts);
                uint8_t* dst = gpu::bridge::c3_gpu_bridge_pinned_expert_bytes(eng_, gid);
                if (dst == nullptr) {
                    err = "the pinned expert store: gid " + std::to_string(gid) + " is out of range";
                    return false;
                }
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                if (!copy_expert_matrix(ex + ".up_proj.weight", up_elems, dst, buf, err))
                    return false;
                if (!copy_expert_matrix(ex + ".down_proj.weight", up_elems, dst + up_bytes, buf, err))
                    return false;
            }
            if ((m + 1) % 8 == 0 || m + 1 == cfg_.num_moe) {
                char buf2[96];
                std::snprintf(buf2, sizeof buf2, "gpu: pinned experts %d/%d",
                              (m + 1) * cfg_.n_experts, cfg_.num_moe * cfg_.n_experts);
                log_line(buf2);
            }
        }
        return true;
    }

    // The whole routed set from the pack, byte by byte, as stored: the up matrix's packed
    // rows then the down matrix's, the layout quant::c3_q4g32_expert_bytes documents and
    // decode_step's Q4G32 offsets assume.  No conversion anywhere - the Q4G32 bytes go
    // straight from the file into the pinned store.
    bool fill_pinned_experts_pack(std::string& err) {
        const uint64_t expert_bytes =
            gpu::c3_gpu_routed_expert_bytes_q4g32(cfg_.hidden_size, cfg_.moe_intermediate);
        const uint64_t up_bytes =
            quant::c3_q4g32_expert_up_bytes(cfg_.hidden_size, cfg_.moe_intermediate);
        if (gpu::bridge::c3_gpu_bridge_expert_bytes(eng_) != static_cast<size_t>(expert_bytes)) {
            err = "the pinned expert store: one expert is " +
                  std::to_string(gpu::bridge::c3_gpu_bridge_expert_bytes(eng_)) +
                  " bytes, not the " + std::to_string(expert_bytes) +
                  " the pack's Q4G32 shape says";
            return false;
        }
        for (int m = 0; m < cfg_.num_moe; ++m) {
            const int b = moe_block_of_idx_[static_cast<size_t>(m)];
            for (int e = 0; e < cfg_.n_experts; ++e) {
                const int gid = gpu::c3_gpu_expert_gid(m, e, cfg_.n_experts);
                uint8_t* dst = gpu::bridge::c3_gpu_bridge_pinned_expert_bytes(eng_, gid);
                if (dst == nullptr) {
                    err = "the pinned expert store: gid " + std::to_string(gid) + " is out of range";
                    return false;
                }
                const std::string ex = tensor_name(b, ".mixer.experts.") + std::to_string(e);
                if (!pack_.read_into(ex + ".up_proj.weight", dst, static_cast<size_t>(up_bytes), err))
                    return false;
                if (!pack_.read_into(ex + ".down_proj.weight", dst + up_bytes,
                                     static_cast<size_t>(expert_bytes - up_bytes), err))
                    return false;
            }
            if ((m + 1) % 8 == 0 || m + 1 == cfg_.num_moe) {
                char buf2[96];
                std::snprintf(buf2, sizeof buf2, "gpu: pinned experts %d/%d",
                              (m + 1) * cfg_.n_experts, cfg_.num_moe * cfg_.n_experts);
                log_line(buf2);
            }
        }
        return true;
    }

    bool reset_slot_(int slot, std::string& err) {
        const int rc = gpu::bridge::c3_gpu_bridge_reset_slot(eng_, slot, stream_);
        if (rc != 0) {
            err = "gpu reset_slot: " + std::string(cudaGetErrorString(static_cast<cudaError_t>(rc)));
            return false;
        }
        return true;
    }

    // ---- the per-slot prompt-prefix checkpoint (device side) ----
    //
    // Bookkeeping (tokens + kv_pos) here; the Mamba-2 floats in one lazily-allocated device
    // buffer pair per slot (n_mamba x kConvStatePerSlot and n_mamba x kSsmStatePerSlot floats,
    // ~47.6 MiB per slot), caller-owned like the trunk's mirrors so the engine's vram_bytes and
    // the plan check stay untouched.  A save copies the slot's pools into the buffers (device
    // to device, sub-millisecond); a drop frees nothing - the buffers wait for the slot's next
    // save, and the destructor frees them.

    void drop_slot_checkpoint_(C3PrefixCheckpoint& ck) { ck = C3PrefixCheckpoint{}; }

    bool save_slot_checkpoint_(const std::vector<int>& tokens, std::string& err) {
        const size_t slot = static_cast<size_t>(cur_slot_);
        float*& conv = ckpt_conv_dev_[slot];
        float*& ssm = ckpt_ssm_dev_[slot];
        if (conv == nullptr) {
            const size_t conv_bytes = static_cast<size_t>(cfg_.num_mamba) *
                                      static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot) *
                                      sizeof(float);
            const size_t ssm_bytes = static_cast<size_t>(cfg_.num_mamba) *
                                     static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot) *
                                     sizeof(float);
            cudaError_t rc = cudaMalloc(&conv, conv_bytes);
            if (rc == cudaSuccess) rc = cudaMalloc(&ssm, ssm_bytes);
            if (rc != cudaSuccess) {
                err = std::string("gpu prefix-cache checkpoint alloc: ") +
                      cudaGetErrorString(rc);
                return false;
            }
        }
        const int rc =
            gpu::bridge::c3_gpu_bridge_save_slot_states(eng_, cur_slot_, conv, ssm, stream_);
        if (rc != 0) {
            err = std::string("gpu prefix-cache save: ") +
                  cudaGetErrorString(static_cast<cudaError_t>(rc));
            return false;
        }
        C3PrefixCheckpoint& ck = slot_ckpts_[slot];
        ck.tokens = tokens;
        ck.kv_pos = gpu::bridge::c3_gpu_bridge_kv_pos(eng_, cur_slot_);
        ck.valid = true;
        return true;
    }

    bool decode_tok_(int slot, int token, int& out, std::string& err, bool need_logits = true) {
        if (token < 0 || static_cast<long long>(token) >= static_cast<long long>(cfg_.vocab_size)) {
            err = "token_out_of_range";
            return false;
        }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) >= kv_cap_) {
            err = "gpu decode_step: the slot's KV planes are full";
            return false;
        }
        const int rc = gpu::bridge::c3_gpu_bridge_decode_step_ex(eng_, slot, token, &out, stream_,
                                                                 need_logits);
        if (rc != 0) {
            err = std::string("gpu decode_step: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            return false;
        }
        return true;
    }

    // The chunked prefill's serve-side shape of prefill_chunk: the same token and KV
    // checks decode_tok_ makes (over the whole chunk), the same error shapes.
    bool prefill_chunk_(int slot, const int* tokens, int n_tokens, int& out, std::string& err,
                        bool need_logits) {
        for (int i = 0; i < n_tokens; ++i)
            if (tokens[i] < 0 ||
                static_cast<long long>(tokens[i]) >= static_cast<long long>(cfg_.vocab_size)) {
                err = "token_out_of_range";
                return false;
            }
        if (gpu::bridge::c3_gpu_bridge_kv_pos(eng_, slot) + n_tokens > kv_cap_) {
            err = "gpu prefill_chunk: the slot's KV planes are full";
            return false;
        }
        const int rc = gpu::bridge::c3_gpu_bridge_prefill_chunk(eng_, slot, tokens, n_tokens,
                                                                need_logits ? &out : nullptr,
                                                                stream_, need_logits);
        if (rc != 0) {
            err = std::string("gpu prefill_chunk: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            if (pool_slots() == 0)
                err += " (the VRAM expert pool is empty: --vram-experts-mb 0 leaves no slot for a "
                       "routed expert)";
            return false;
        }
        return true;
    }

    // ---- state ----

    C3Config cfg_;
    int n_slots_ = 1;
    int kv_cap_ = 1048576;         // the model's trained ceiling; --ctx lowers it
    bool ctx_clamped_ = false;
    int prefill_chunk_cap_ = 0;    // the engine's chunk cap, queried once init_engine returns

    WeightSource src_;
    PackSource pack_;                         // the --pack weight source (the quant serve)
    cudaStream_t stream_ = nullptr;
    gpu::bridge::C3GpuBridge eng_ = nullptr;  // owns the engine's pools and pinned store
    GpuTrunk trunk_;                          // owns the trunk's device buffers and the mirrors
    std::vector<int> moe_block_of_idx_;       // moe_idx -> block number (the HF names need it)

    gpu::C3GpuExpertDtype expert_dtype_ = gpu::C3GpuExpertDtype::BF16;  // BF16 or the pack's Q4G32
    bool pack_mode_ = false;

    // The host sampler's state (the sampled path only): the request's splitmix64 stream
    // (seeded from the GEN line's seed at the prefill, so a seed replays the request) and
    // its scratch, reused across steps.  Greedy never touches any of it.
    uint64_t rng_ = 0;
    std::vector<float> prob_;
    std::vector<int> order_;

    uint64_t expert_bytes_ = 0;
    uint64_t kv_bytes_ = 0;
    uint64_t state_bytes_ = 0;
    uint64_t pool_bytes_ = 0;

    // the request in flight
    int cur_slot_ = 0;
    int requests_ = 0;
    bool loaded_ = false;

    // the prefill's host hooks (set_prefill_hooks)
    std::function<bool()> prefill_stop_;
    std::function<void(size_t, size_t, double, double)> prefill_progress_;

    // the per-slot prompt-prefix checkpoints (c3_prefix_cache.hpp): the tokens + kv_pos
    // bookkeeping here, the Mamba-2 floats in the device buffer pairs (per slot, lazily
    // cudaMalloc'd on the first save)
    std::vector<C3PrefixCheckpoint> slot_ckpts_;
    std::vector<float*> ckpt_conv_dev_;  // [slot], nullptr until the first save
    std::vector<float*> ckpt_ssm_dev_;   // [slot], nullptr until the first save
};

// The cuda serve path: the card check, the engine load, the warmup decode, then the same
// protocol loop the CPU path serves.  Returns the session's exit code, or kGpuFallBack when
// --cpu-fallback asked to serve the CPU references instead of dying on a failed start.
int run_serve_gpu(const Args& a, const C3Config& cfg) {
    const auto gpu_fail = [](const std::string& why, bool fallback) -> int {
        if (fallback) {
            log_line("gpu: " + why + "; --cpu-fallback: serving on the CPU references");
            return kGpuFallBack;
        }
        die("backend cuda: " + why);
    };

    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess)
        return gpu_fail(std::string("no CUDA device count: ") + cudaGetErrorString(drc),
                        a.cpu_fallback);
    if (devices < 1)
        return gpu_fail("no CUDA device visible", a.cpu_fallback);

    {
        int major = 0, minor = 0;
        size_t free_b = 0, total_b = 0;
        (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        (void)cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
        (void)cudaMemGetInfo(&free_b, &total_b);
        char buf[128];
        std::snprintf(buf, sizeof buf, "gpu: device 0: cc %d.%d, %.2f GiB free of %.2f GiB",
                      major, minor, (double)free_b / (1024.0 * 1024.0 * 1024.0),
                      (double)total_b / (1024.0 * 1024.0 * 1024.0));
        log_line(buf);
    }

    GpuEngine engine(cfg, a.slots, a.ctx);
    if (engine.ctx_clamped())
        log_line("gpu: --ctx " + std::to_string(a.ctx) + " is past the arch's context_length " +
                 std::to_string(cfg.context_length) + ": the card-side KV planes size to " +
                 std::to_string(engine.kv_capacity()) + " and the session caps every request there");
    std::string err;
    if (!a.pack_path.empty() || !a.model_dir.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        bool loaded = false;
        if (!a.pack_path.empty())
            loaded = engine.load_pack(a.pack_path, a.vram_experts_mb, err);
        else
            loaded = engine.load(a.model_dir, a.vram_experts_mb, err);
        if (!loaded) return gpu_fail("the engine start failed: " + err, a.cpu_fallback);
        const double secs =
            std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - t0)
                .count();
        {
            char buf[128];
            std::snprintf(buf, sizeof buf, "gpu: trunk uploaded: %.2f GiB in %.1fs",
                          (double)engine.trunk_bytes() / (1024.0 * 1024.0 * 1024.0), secs);
            log_line(buf);
        }
        if (engine.pack_mode())
            log_line("gpu: pack " + a.pack_path + ": the trunk " +
                     (engine.pack_trunk_dequant()
                          ? "dequantized on the host at load (the pack's trunk is Q4G32; the card's "
                            "trunk path is unchanged)"
                          : "rode the card as the pack stores it"));
        {
            char buf[192];
            std::snprintf(buf, sizeof buf,
                          "gpu: engine init ok: %.2f GiB device buffers (the step scratch, the KV "
                          "planes %.2f GiB, the Mamba-2 states %.2f GiB, the expert pool %.2f GiB), "
                          "%.2f GiB pinned host RAM",
                          (double)engine.engine_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.kv_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.state_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.pool_bytes() / (1024.0 * 1024.0 * 1024.0),
                          (double)engine.engine_pinned_bytes() / (1024.0 * 1024.0 * 1024.0));
            log_line(buf);
        }
        {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "gpu: resident_experts=%d/%d (pool %s = %d slots x %s; the pinned host store "
                          "holds all %d, a miss streams one expert up on the serve stream)",
                          engine.resident_experts(), engine.total_experts(),
                          mib(engine.pool_bytes()).c_str(), engine.pool_slots(),
                          mib(engine.expert_bytes()).c_str(),
                          engine.total_experts());
            log_line(buf);
        }
        if (a.expert_cache_mb != kDefaultExpertCacheMb)
            log_line("gpu: --expert-cache-mb sizes the cpu backend's FP32 streaming cache and does "
                     "not apply here: the cuda backend pins the whole routed set and --vram-experts-mb "
                     "caps the VRAM residency");

        double ms = 0.0;
        int token = 0;
        if (!engine.warmup(ms, token, err))
            return gpu_fail("the warmup decode failed: " + err, a.cpu_fallback);
        {
            char buf[96];
            std::snprintf(buf, sizeof buf, "gpu: warmup decode (slot 0, 1 token) in %.1f ms -> token %d",
                          ms, token);
            log_line(buf);
        }
    } else {
        log_line("no --model-dir: the GPU engine is not started (init needs the weights; the pinned "
                 "expert store alone is the whole routed set); GEN answers ERR model_not_loaded");
    }
    log_line("gpu: greedy decode = the on-card argmax; temperature > 0 samples on the host "
             "from the copied logits row (top-k/top-p/seed included)");

    c3serve::C3SessionOptions opts;
    opts.engine_name = "0.1.88";
    opts.arch = "nemotron_h_moe";
    opts.backend = "cuda";  // what computes
    opts.max_ctx = engine.kv_capacity();
    opts.eos_token_ids = cfg.eos_token_ids;
    opts.extra_info.push_back("blocks=" + std::to_string(cfg.num_blocks()));
    opts.extra_info.push_back("vocab=" + std::to_string(cfg.vocab_size));
    opts.extra_info.push_back("slots=" + std::to_string(a.slots));
    opts.extra_info.push_back(std::string("weights=") + (engine.loaded() ? "loaded" : "unloaded"));
    opts.extra_info.push_back(std::string("gpu=") +
                              (engine.loaded() ? (engine.pack_mode() ? "cublas-bf16+q4g32-experts"
                                                                     : "cublas-bf16")
                                               : "none"));

    // One [c3] perf line per completed GEN, on stderr (the protocol's stdout stays the session's): the DONE's
    // decode rate beside the expert cache's window - the counters GpuEngine::step clears at the request's prefill.
    // decode_tok_s is the decode phase's own rate (the DONE's decode_ms carried made - 1 steps; the first token
    // came out of the prefill); the hit rate and the streamed bytes cover the whole request's steps.
    opts.on_gen_done = [&engine](int made, size_t prompt_tokens, double decode_ms) {
        const gpu::C3GpuPerfStats st = engine.perf();
        const uint64_t acquires = st.expert_hits + st.expert_misses;
        const double hit_rate =
            acquires > 0 ? 100.0 * static_cast<double>(st.expert_hits) / static_cast<double>(acquires) : 0.0;
        const double decode_toks = made > 1 ? static_cast<double>(made - 1) : 0.0;
        const double tok_s = decode_ms > 0.0 ? decode_toks / (decode_ms / 1000.0) : 0.0;
        const uint64_t steps =
            static_cast<uint64_t>(prompt_tokens) + (made > 0 ? static_cast<uint64_t>(made) - 1u : 0u);
        const double h2d_mib_per_tok =
            steps > 0 ? static_cast<double>(st.h2d_bytes) / (1024.0 * 1024.0) / static_cast<double>(steps) : 0.0;
        std::fprintf(stderr, "[c3] perf: decode_tok_s=%.2f hit_rate=%.1f%% hits=%llu misses=%llu "
                             "h2d_mib_per_tok=%.2f\n",
                     tok_s, hit_rate, (unsigned long long)st.expert_hits,
                     (unsigned long long)st.expert_misses, h2d_mib_per_tok);
        std::fflush(stderr);
    };

    c3serve::C3ServeSession session(
        std::cin, std::cout, opts,
        [&engine](const c3serve::C3GenRequest& req, const std::vector<int>& generated, int& next_id,
                  std::string& err) { return engine.step(req, generated, next_id, err); });
    // The prefill's progress and prompt-stop: the session's own STOP flag is the one flag - the STOP line the
    // loop reads and the reader thread's STOP (run_session_with_stop_reader above) both land on it.  The
    // progress printer puts the protocol's PP line on stdout (serve's parser) and the [c3] twin on stderr
    // (where the [c3] perf line goes; the protocol's stdout stays the session's).
    engine.set_prefill_hooks(
        [&session] { return session.stop_requested(); },
        [](size_t done, size_t total, double ms, double tok_s) {
            std::printf("%s\n", c3serve::c3_pp_line(done, total, ms, tok_s).c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", c3serve::c3_pp_log_line(done, total, ms, tok_s).c_str());
            std::fflush(stderr);
        });
    return run_session_with_stop_reader(session);
}

// The --prefill-parity mode: the serve path's card check and engine load, then the
// chunked-vs-sequential parity run over a synthetic (or file-fed) prompt.  Exit 0 on
// PASS, 1 on FAIL; an operational error dies (exit 2) like the serve path's.
int run_parity_gpu(const Args& a, const C3Config& cfg) {
    int devices = 0;
    const cudaError_t drc = cudaGetDeviceCount(&devices);
    if (drc != cudaSuccess || devices < 1)
        die("backend cuda: the parity check needs a visible CUDA device (" +
            std::string(cudaGetErrorString(drc)) + ")");

    GpuEngine engine(cfg, a.slots, a.ctx);
    std::string err;
    const bool loaded = a.pack_path.empty()
                            ? engine.load(a.model_dir, a.vram_experts_mb, err)
                            : engine.load_pack(a.pack_path, a.vram_experts_mb, err);
    if (!loaded) die("the engine start failed: " + err);
    {
        char buf[160];
        std::snprintf(buf, sizeof buf,
                      "gpu: engine loaded: %.2f GiB device buffers, %.2f GiB pinned host RAM, "
                      "prefill chunk cap %d",
                      (double)engine.engine_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                      (double)engine.engine_pinned_bytes() / (1024.0 * 1024.0 * 1024.0),
                      engine.prefill_chunk_cap());
        log_line(buf);
    }
    bool pass = false;
    if (!engine.prefill_parity(static_cast<int>(a.prefill_parity), a.parity_tokens_file, pass, err))
        die("the parity run: " + err);
    return pass ? 0 : 1;
}

#endif  // STRATA_CASCADE3_HAS_GPU_ENGINE

// ---- the plan-only mode -------------------------------------------------------

int run_plan_only(const Args& a) {
    if (!a.model_dir.empty())
        log_line("note: --model-dir ignored by --plan-only (no weights are read)");
    if (!a.pack_path.empty())
        log_line("note: --pack ignored by --plan-only (no weights are read)");
    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);
    return 0;
}

// ---- the cpu serve path -------------------------------------------------------

// The CPU references' serve path, unchanged from the pre-engine binary: the FP32 trunk, the
// streaming routed-expert LRU cache, the probe diagnostics on a CUDA build without the
// engine.  gpu_field_in presets the gpu= INFO field when a failed cuda start fell back here
// (the reason is already logged; no second probe runs).
int run_serve_cpu(const Args& a, const C3Config& cfg, const std::string& gpu_field_in = "") {
    // gpu_field_in presets the field when a failed cuda start fell back here ("none": the GPU
    // part does nothing, and the reason is already logged); without it the field starts at
    // "none" and a CUDA build's probe replaces it.
    std::string gpu_field = "none";
    const bool fell_back = !gpu_field_in.empty();
    if (fell_back) gpu_field = gpu_field_in;
    const std::string want = a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
    if (want == "cuda" && !fell_back) {
#if C3_MAIN_WITH_CUDA && !defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
        gpu_field = backend_diagnostics();
#else
        log_line("gpu: --backend cuda asked, but this binary was compiled without the CUDA "
                 "kernels (cmake -DSTRATA_CASCADE3_CUDA=ON); serving on the CPU references");
#endif
    }

    CpuEngine engine(cfg, a.slots, a.ctx, a.expert_cache_mb);
    if (!a.model_dir.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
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
    opts.engine_name = "0.1.88";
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
    // The CPU path's wiring of the same two hooks (see the GPU path above for the shape).
    engine.set_prefill_hooks(
        [&session] { return session.stop_requested(); },
        [](size_t done, size_t total, double ms, double tok_s) {
            std::printf("%s\n", c3serve::c3_pp_line(done, total, ms, tok_s).c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", c3serve::c3_pp_log_line(done, total, ms, tok_s).c_str());
            std::fflush(stderr);
        });
    return run_session_with_stop_reader(session);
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

    // The pack serves on the card: the CPU references read a --model-dir checkpoint, not a
    // .c3q pack, and a fallback there would strand the serve without a weight source.
    if (!a.pack_path.empty()) {
#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
        const std::string want_pack =
            a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
        if (want_pack != "cuda")
            die("--pack serves on --backend cuda: the GPU engine runs the pack's Q4G32 experts; "
                "--backend cpu runs the FP32 references over a --model-dir checkpoint");
        if (a.cpu_fallback)
            die("--pack and --cpu-fallback do not combine: a failed start would hand the serve "
                "to the CPU references, which cannot read a .c3q pack");
#else
        die("--pack needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON); this binary was "
            "compiled without it");
#endif
    }

#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
    // ---- --prefill-parity ----

    if (a.prefill_parity > 0) return run_parity_gpu(a, cfg);
#else
    if (a.prefill_parity > 0)
        die("--prefill-parity needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON); this "
            "binary was compiled without it");
#endif

    // ---- --serve ----

    std::printf("%s\n", plan_line(a).c_str());
    std::fflush(stdout);

    // The backend: what the binary reaches for.  With the GPU engine linked (the gpu/
    // directory, STRATA_CASCADE3_HAS_GPU_ENGINE), --backend cuda runs it - a real BF16/
    // cuBLAS decode_step on the card - or, on --cpu-fallback, hands the serve to the CPU
    // references below with the gpu= field at "none" (the GPU part did nothing, and the
    // failure's reason is already logged); without the engine the CPU path keeps the
    // probe-only backend.
#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)
    const std::string want = a.backend.empty() ? (kCompiledWithCuda ? "cuda" : "cpu") : a.backend;
    std::string gpu_field_carry;
    if (want == "cuda") {
        const int rc = run_serve_gpu(a, cfg);
        if (rc != kGpuFallBack) return rc;
        gpu_field_carry = "none";
    }
    return run_serve_cpu(a, cfg, gpu_field_carry);
#else
    return run_serve_cpu(a, cfg);
#endif
}
