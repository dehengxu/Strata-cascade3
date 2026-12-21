// engine/src/cascade3/c3_e2e_test.cpp - the Cascade-3 CPU end-to-end test: the config, the 16 GB
// memory plan, the full 52-block trunk and greedy generation, in one binary.  No GPU, no model,
// no toolkit, no network:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_e2e_test.cpp -o c3_e2e_test && ./c3_e2e_test
//
// (the CMakeLists.txt beside this file builds and registers the same binary as c3_e2e_test, beside
// the six merged subdirs' tests).
//
// What it runs, everything on the CPU:
//   1. the real config (make_default_c3_config): the 52-letter pattern as 52 blocks, 23 M / 6 * /
//      23 E, with the per-slot state sizing the planner and the engine agree on;
//   2. the real 16 GB plan: the RTX 5060 Ti scenario (Q4_K_M 4.5/4.5 bpw, ctx 131072, 1 slot,
//      16 GiB - 512 MiB reserve), cross-checked against the config's own sizing, and the exact
//      '[c3] PLAN ...' startup line, printed the way the server logs it;
//   3. the full 52-block trunk (c3_forward_step) at the real hidden width 2688: the driver's own
//      RMSNorm (eps 1e-5), untied lm_head and per-block capture, checked against an independent
//      double recompute of the wiring.  The only synthetic width is the lm_head's vocab: the real
//      untied head is 131072 x 2688 FP32, about 1.4 GB - a loader concern, not a wiring one;
//   4. four greedy steps: the argmax token feeds back through the embedding table, the tokens are
//      deterministic, a fresh-state rerun is bitwise identical, and a warm slot mixes differently
//      from a fresh slot on the same input;
//   5. slot-indexed state isolation: two sequences share the mixers, run solo and interleaved;
//      both schedules give bitwise-identical per-step logits, and the token sequences differ.
//
// The mixers sit behind the trunk's injected interfaces (MambaFn / AttnFn / MoeFn) as
// deterministic, stateful stubs - seeded gains plus one FP32 state per (sequence slot, pool slot) -
// so the state isolation is real while the mixer dimensions stay out of the test: the driver
// treats the three as opaque, and the real mamba2/, attn/ and moe/ reference pieces adapt onto the
// same interfaces with the CUDA engine's tickets.
#include "c3_config.hpp"
#include "plan/c3_memory_plan.hpp"
#include "runtime/c3_forward.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::runtime;
using namespace strata::cascade3::plan;
namespace c3plan = strata::cascade3::plan;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

void check_vec(const float* got, const std::vector<double>& want, double tol, const std::string& what) {
    bool ok = got != nullptr && !want.empty();
    for (size_t i = 0; ok && i < want.size(); ++i)
        ok = std::fabs(static_cast<double>(got[i]) - want[i]) <= tol;
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL\n", what.c_str());
    ++g_failures;
    if (got == nullptr) return;
    size_t worst_i = 0;
    double worst = -1.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    std::printf("      worst [~%zu] got %.9g, want %.9g (|diff| %.3g > %.1g)\n", worst_i,
                static_cast<double>(got[worst_i]), want[worst_i], worst, tol);
}

// Lists of float vectors against lists of double vectors, elementwise; one check line, the worst
// offender printed only on failure.
void check_vec_list(const std::vector<std::vector<float>>& got, const std::vector<std::vector<double>>& want,
                    double tol, const std::string& what) {
    bool ok = got.size() == want.size();
    size_t worst_i = 0, worst_d = 0;
    double worst_diff = -1.0;
    if (ok) {
        for (size_t i = 0; i < want.size(); ++i) {
            if (got[i].size() != want[i].size()) {
                ok = false;
                break;
            }
            for (size_t d = 0; d < want[i].size(); ++d) {
                const double diff = std::fabs(static_cast<double>(got[i][d]) - want[i][d]);
                if (diff > worst_diff) {
                    worst_diff = diff;
                    worst_i = i;
                    worst_d = d;
                }
            }
        }
        ok = ok && worst_diff <= tol;
    }
    if (ok) {
        std::printf("  %-84s ok\n", what.c_str());
        return;
    }
    std::printf("  %-84s FAIL (worst |diff| %.3g > %.1g at vector %zu, element %zu)\n", what.c_str(), worst_diff, tol,
                worst_i, worst_d);
    ++g_failures;
}

bool has(const std::string& line, const char* sub) { return line.find(sub) != std::string::npos; }

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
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
    float uniform01() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
    float symmetric() { return uniform01() * 2.0f - 1.0f; }                                // [-1, 1)
};

// ---- the mixers' behavior spec, shared with the double recompute below ----

constexpr float kDecay = 0.25f;      // the state's leak between steps
constexpr float kStateScale = 0.5f;  // how much of the state rides on each output element

// One deterministic gain / wobble per (kind, pool slot, element); the kinds are the trunk's:
// 0 = M (23 pool slots), 1 = * (6), 2 = E (23).
float spec_gain(int kind, int pool_slot, int d) {
    SplitMix64 rng(0xC3E2A1ull + 1000003ull * static_cast<uint64_t>(kind) + 1009ull * static_cast<uint64_t>(pool_slot) +
                   31ull * static_cast<uint64_t>(d));
    return rng.symmetric() * 0.5f;  // [-0.5, 0.5)
}

float spec_wobble(int kind, int pool_slot, int d) {
    SplitMix64 rng(0xC3E2B2ull + 7607ull * static_cast<uint64_t>(kind) + 103ull * static_cast<uint64_t>(pool_slot) +
                   17ull * static_cast<uint64_t>(d));
    return rng.symmetric();  // [-1, 1)
}

int kind_code(const BlockSpec& b) { return b.kind == BlockKind::MAMBA2 ? 0 : b.kind == BlockKind::ATTENTION ? 1 : 2; }

int pool_index(const BlockSpec& b) {
    return b.kind == BlockKind::MAMBA2 ? b.mamba_idx : b.kind == BlockKind::ATTENTION ? b.attn_idx : b.moe_idx;
}

// One stateful stub mixer behind one injected interface: element d of pool slot `slot` scales its
// input by spec_gain and adds the state term kStateScale * s * spec_wobble, where s is the
// (sequence slot, pool slot) state, s <- kDecay * s + <x_norm, gain> / sqrt(d_model).  The state is
// what makes a call depend on that sequence slot's history, which is what the schedules below
// exercise.  The state array is [n_seq x pool_size]; everything else is pure.
template <typename Base>
struct StateMixer : Base {
    int kind = 0;
    int d_model = 0;
    int pool_size = 0;
    std::vector<float> state;  // [n_seq x pool_size], all zero until a call advances them
    int seq_slot = 0;          // which sequence slot the next calls advance
    std::vector<float> gains;  // one call's per-element gains

    StateMixer(int kind_, int d_model_, int pool_size_, int n_seq)
        : kind(kind_), d_model(d_model_), pool_size(pool_size_), state(static_cast<size_t>(n_seq) * pool_size_, 0.0f),
          gains(static_cast<size_t>(d_model_), 0.0f) {}

    void operator()(int slot, const float* in, float* out) override {
        float& s = state[static_cast<size_t>(seq_slot) * static_cast<size_t>(pool_size) + static_cast<size_t>(slot)];
        double dot = 0.0;
        for (int d = 0; d < d_model; ++d) {
            gains[static_cast<size_t>(d)] = spec_gain(kind, slot, d);
            dot += static_cast<double>(in[d]) * static_cast<double>(gains[static_cast<size_t>(d)]);
        }
        const float s_next = kDecay * s + static_cast<float>(dot / std::sqrt(static_cast<double>(d_model)));
        for (int d = 0; d < d_model; ++d)
            out[d] = gains[static_cast<size_t>(d)] * in[d] + kStateScale * s_next * spec_wobble(kind, slot, d);
        s = s_next;
    }
};

// The three kinds' stubs, wired as the trunk expects them.
struct Mixers {
    StateMixer<MambaFn> mamba;
    StateMixer<AttnFn> attn;
    StateMixer<MoeFn> moe;

    Mixers(int d_model, int n_seq) : mamba(0, d_model, 23, n_seq), attn(1, d_model, 6, n_seq), moe(2, d_model, 23, n_seq) {}
};

// ---- one decode step, recorded ----

struct StepOut {
    std::vector<float> logits;
    std::vector<std::vector<float>> captured;  // the residual stream after each block, in order
    int token = 0;
};

// One c3_forward_step call: the embedding row of token_in goes in, the greedy token comes out.
StepOut step_once(const C3ForwardPlan& fwd_plan, const C3ForwardWeights& w, Mixers& mx, const std::vector<float>& embed,
                  int token_in, int seq_slot) {
    mx.mamba.seq_slot = mx.attn.seq_slot = mx.moe.seq_slot = seq_slot;
    StepOut o;
    o.logits.assign(static_cast<size_t>(fwd_plan.vocab_size), 0.0f);
    const C3CaptureFn capture = [&](int block_idx, const float* h) {
        (void)block_idx;  // the driver calls 0..51 in order; the caller checks the order it needs
        o.captured.emplace_back(h, h + static_cast<size_t>(fwd_plan.d_model));
    };
    const float* x_in = embed.data() + static_cast<size_t>(token_in) * static_cast<size_t>(fwd_plan.d_model);
    c3_forward_step(fwd_plan, w, C3Mixers{&mx.mamba, &mx.attn, &mx.moe}, x_in, o.logits.data(), capture);
    o.token = c3_argmax(o.logits.data(), fwd_plan.vocab_size);
    return o;
}

// Four greedy steps of one sequence slot, all recorded.
struct GenRun {
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<std::vector<float>>> captured;
    std::vector<int> tokens;
};

GenRun greedy4(const C3ForwardPlan& fwd_plan, const C3ForwardWeights& w, Mixers& mx, const std::vector<float>& embed,
               int start_token, int seq_slot) {
    GenRun g;
    int token = start_token;
    for (int step = 0; step < 4; ++step) {
        StepOut o = step_once(fwd_plan, w, mx, embed, token, seq_slot);
        g.captured.push_back(std::move(o.captured));
        g.logits.push_back(std::move(o.logits));
        token = o.token;
        g.tokens.push_back(token);
    }
    return g;
}

// ---- the independent double recompute ----

// The whole four-step greedy run of one sequence slot in double precision, written straight from
// the wiring: per block in order, x += stateful_mixer(rmsnorm(x)); after all 52, the final RMSNorm
// and the lm_head GEMV; the greedy pick feeds back.  Independent of c3_forward.hpp and of the
// mixer objects - the only shared pieces are BlockSpec / C3Config and the spec functions above.
struct Run4 {
    std::vector<std::vector<double>> logits;        // 4 x vocab
    std::vector<std::vector<double>> hidden_step1;  // 52 x d_model
    std::vector<std::vector<double>> hidden_step4;  // 52 x d_model
    std::vector<int> tokens;                        // 4 greedy picks
};

Run4 recompute_run4(const C3ForwardPlan& fwd_plan, const std::vector<float>& block_norms,
                    const std::vector<float>& final_norm, const std::vector<float>& lm_head,
                    const std::vector<float>& embed, int start_token) {
    const int d_model = fwd_plan.d_model;
    const int vocab = fwd_plan.vocab_size;
    const double eps = fwd_plan.norm_eps;
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(d_model));
    double state[3][23] = {};  // [kind][pool slot], one set per sequence slot; this run uses one

    Run4 run;
    int token = start_token;
    for (int step = 0; step < 4; ++step) {
        std::vector<double> x(static_cast<size_t>(d_model));
        for (int d = 0; d < d_model; ++d) x[static_cast<size_t>(d)] = embed[static_cast<size_t>(token) * static_cast<size_t>(d_model) + static_cast<size_t>(d)];
        std::vector<std::vector<double>> hiddens;
        for (const BlockSpec& b : fwd_plan.blocks) {
            const int kind = kind_code(b);
            const int pool = pool_index(b);
            const float* wn = block_norms.data() + static_cast<size_t>(b.block_idx) * static_cast<size_t>(d_model);
            std::vector<double> nx(static_cast<size_t>(d_model));
            double sum_sq = 0.0;
            for (int d = 0; d < d_model; ++d) sum_sq += x[static_cast<size_t>(d)] * x[static_cast<size_t>(d)];
            const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_model) + eps);
            double dot = 0.0;
            for (int d = 0; d < d_model; ++d) {
                nx[static_cast<size_t>(d)] = static_cast<double>(wn[d]) * (x[static_cast<size_t>(d)] * inv);
                dot += nx[static_cast<size_t>(d)] * static_cast<double>(spec_gain(kind, pool, d));
            }
            double& s = state[kind][pool];
            s = static_cast<double>(kDecay) * s + dot * inv_sqrt_n;
            for (int d = 0; d < d_model; ++d)
                x[static_cast<size_t>(d)] += static_cast<double>(spec_gain(kind, pool, d)) * nx[static_cast<size_t>(d)] +
                                             static_cast<double>(kStateScale) * s *
                                                 static_cast<double>(spec_wobble(kind, pool, d));
            if (step == 0 || step == 3) hiddens.push_back(x);
        }
        if (step == 0) run.hidden_step1 = std::move(hiddens);
        if (step == 3) run.hidden_step4 = std::move(hiddens);

        double sum_sq = 0.0;
        for (int d = 0; d < d_model; ++d) sum_sq += x[static_cast<size_t>(d)] * x[static_cast<size_t>(d)];
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_model) + eps);
        // the trunk's final norm (backbone.norm_f), then the untied head's GEMV
        std::vector<double> nx(static_cast<size_t>(d_model));
        for (int d = 0; d < d_model; ++d)
            nx[static_cast<size_t>(d)] = static_cast<double>(final_norm[d]) * (x[static_cast<size_t>(d)] * inv);
        std::vector<double> logits(static_cast<size_t>(vocab));
        for (int v = 0; v < vocab; ++v) {
            const float* row = lm_head.data() + static_cast<size_t>(v) * static_cast<size_t>(d_model);
            double acc = 0.0;
            for (int d = 0; d < d_model; ++d) acc += static_cast<double>(row[d]) * nx[static_cast<size_t>(d)];
            logits[static_cast<size_t>(v)] = acc;
        }
        int best = 0;
        for (int v = 1; v < vocab; ++v)
            if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(best)]) best = v;  // first-max-wins
        run.logits.push_back(std::move(logits));
        run.tokens.push_back(best);
        token = best;
    }
    return run;
}

// ---- section 1-2: the config and the 16 GB plan ----

void test_config_and_plan() {
    std::printf("c3_e2e_test: the config and the 16 GB plan\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return;
    }
    check(cfg.num_blocks() == 52 && cfg.num_mamba == 23 && cfg.num_attention == 6 && cfg.num_moe == 23,
          "the real config: 52 blocks, 23 M / 6 * / 23 E");
    check(cfg.mamba_d_inner() == 4096 && cfg.mamba_in_proj_rows() == 10304, "the Mamba-2 shapes: d_inner 4096, in_proj 10304");
    check(cfg.attn_q_dim() == 4096 && cfg.attn_kv_dim() == 256, "the attention shapes: q 4096, kv 256");

    // The planner restates the arch's constants; if they drift from the config's, the plan no
    // longer describes the model the config parses.
    check(c3plan::NUM_BLOCKS == cfg.num_blocks() && c3plan::NUM_MAMBA == cfg.num_mamba &&
              c3plan::NUM_ATTENTION == cfg.num_attention && c3plan::NUM_MOE == cfg.num_moe,
          "the planner's block counts are the config's");
    check(c3plan::HIDDEN_SIZE == cfg.hidden_size && c3plan::VOCAB_SIZE == cfg.vocab_size &&
              c3plan::CONTEXT_LENGTH == cfg.context_length,
          "the planner's widths are the config's (2688 / 131072 / 1048576)");
    check(c3plan::EXPERTS_PER_MOE == cfg.n_experts && c3plan::TOTAL_EXPERTS == cfg.n_experts * cfg.num_moe,
          "the expert counts agree: 128 per MoE block, 2944 total");
    check(c3plan::MAMBA2_STATE_BYTES_PER_SLOT == cfg.mamba2_state_bytes_per_slot(),
          "the Mamba-2 state rate agrees: 49'930'240 B/slot");
    check(c3plan::KV_BYTES_PER_TOKEN == cfg.kv_bytes_per_token(), "the KV rate agrees: 6'144 B/token/slot");

    // The RTX 5060 Ti scenario, the one the fork serves on: Q4_K_M 4.5/4.5 bpw, a 131072-token
    // working context (the model's ceiling is 1048576; --ctx picks the working one), one slot,
    // 16 GiB minus the 512 MiB reserve, 64 GiB of host to pin into.
    C3PlanInput in;
    in.expert_bpw = in.trunk_bpw = 4.5;
    in.max_ctx = 131072;
    in.n_slots = 1;
    in.vram_bytes = static_cast<uint64_t>(16) << 30;
    in.vram_reserve_bytes = static_cast<uint64_t>(512) << 20;
    in.host_ram_bytes = static_cast<uint64_t>(64) << 30;
    const C3MemoryPlan p = c3plan::plan_c3_memory(in);
    check(p.vram_budget_bytes == 16'642'998'272ULL, "the budget: 16 GiB - 512 MiB = 16'642'998'272 B");
    check(p.trunk_bytes == 1'239'367'032ULL, "the trunk at 4.5 bpw: 1'239'367'032 B (1.15 GiB)");
    check(p.kv_bytes == 805'306'368ULL, "the KV at 131072 ctx: 6'144 x 131'072 = 805'306'368 B (0.75 GiB)");
    check(p.mamba_state_bytes == 49'930'240ULL, "one slot's Mamba-2 state: 49'930'240 B (0.05 GiB)");
    check(p.expert_bytes_per_expert == 5'612'544ULL, "one routed expert at 4.5 bpw: 5'612'544 B");
    check(p.resident_experts == 2592 && p.pinned_ram_experts == 352 && p.total_experts == 2944,
          "2592 of 2944 experts resident, 352 pinned");
    check(p.vram_fits && p.host_fits && p.fits, "the plan fits, on the card and on the host");
    check(p.vram_used_bytes <= p.vram_budget_bytes, "the plan stays inside the budget");

    // A second slot doubles the per-slot state, costs KV, and gives experts way.
    C3PlanInput in2 = in;
    in2.n_slots = 2;
    const C3MemoryPlan p2 = c3plan::plan_c3_memory(in2);
    check(p2.kv_bytes == 2 * p.kv_bytes && p2.mamba_state_bytes == 2 * p.mamba_state_bytes,
          "a second slot doubles the KV and the state");
    check(p2.resident_experts < p.resident_experts, "a second slot costs experts: 2439 < 2592");

    // The startup line, the way the server logs it at [c3] PLAN.
    const std::string line = c3plan::format_plan_line(in, p);
    std::printf("  the server's startup line, as the plan logs it:\n");
    std::printf("  %s\n", line.c_str());
    check(has(line, "[c3] PLAN"), "the line starts with [c3] PLAN");
    check(has(line, "4.50/4.50 bpw expert/trunk"), "the bpws print as 4.50/4.50");
    check(has(line, "ctx 131072 slots 1"), "the shape: ctx 131072 slots 1");
    check(has(line, "budget 15.50 GiB"), "the budget prints 15.50 GiB");
    check(has(line, "trunk 1.15 GiB + kv 0.75 GiB + ssm 0.05 GiB"), "the fixed side prints in GiB");
    check(has(line, "experts 2592/2944 resident (13.55 GiB)"), "the resident count and bytes");
    check(has(line, "pinned 352 (1.84 GiB host), fits"), "the pinned count, and fits");
}

// ---- section 3-5: the 52-block trunk, four greedy steps, slot isolation ----

void test_trunk_generation_isolation() {
    std::printf("c3_e2e_test: the 52-block trunk, four greedy steps, slot isolation\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return;
    }
    C3ForwardPlan fwd_plan = c3_forward_plan_from_config(cfg);
    check(fwd_plan.blocks.size() == 52 && fwd_plan.d_model == 2688 && fwd_plan.norm_eps == 1e-5f,
          "the trunk's plan: the config's 52 blocks, width 2688, eps 1e-5");
    fwd_plan.vocab_size = 256;  // the one synthetic width: the real untied head is 131072 x 2688

    // Weights and the embedding table, seeded.  The pre-norms sit near 1 like the real ones.
    SplitMix64 rng(0xC3E5E2ull);
    std::vector<float> block_norms(static_cast<size_t>(52) * 2688);
    std::vector<float> final_norm(2688);
    std::vector<float> lm_head(static_cast<size_t>(256) * 2688);
    std::vector<float> embed(static_cast<size_t>(256) * 2688);
    for (float& v : block_norms) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : final_norm) v = 1.0f + 0.2f * rng.symmetric();
    for (float& v : lm_head) v = 0.5f * rng.symmetric();
    for (float& v : embed) v = rng.symmetric();
    const C3ForwardWeights w{block_norms.data(), final_norm.data(), lm_head.data()};

    // The eps sits inside the sqrt: a zero vector norms to zero, not to NaN.
    {
        const float zx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float zw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float zo[4] = {9.0f, 9.0f, 9.0f, 9.0f};
        c3_rmsnorm(zx, zw, 4, 1e-5f, zo);
        check(zo[0] == 0.0f && zo[1] == 0.0f && zo[2] == 0.0f && zo[3] == 0.0f,
              "the real RMSNorm: a zero vector norms to zero");
    }

    // The two sequences: the same model, different first tokens - what two parallel slots are.
    const int slot0_start = 7, slot1_start = 200;

    // R1, the solo schedule in one mixer set: slot 0's four steps, then slot 1's four.
    Mixers mx_a(2688, 2);
    const GenRun solo0 = greedy4(fwd_plan, w, mx_a, embed, slot0_start, 0);
    const GenRun solo1 = greedy4(fwd_plan, w, mx_a, embed, slot1_start, 1);

    // (a) the step-1 wiring against the double recompute, at the real width
    const Run4 rec0 = recompute_run4(fwd_plan, block_norms, final_norm, lm_head, embed, slot0_start);
    check_vec(solo0.logits[0].data(), rec0.logits[0], 5e-3, "step 1's logits match the double recompute");
    check_vec_list(solo0.captured[0], rec0.hidden_step1, 5e-3, "step 1's 52 captured hiddens match the recompute");
    bool cap_ok = solo0.captured[0].size() == 52;
    for (int i = 0; cap_ok && i < 52; ++i) cap_ok = solo0.captured[0][static_cast<size_t>(i)].size() == 2688;
    check(cap_ok, "the capture fired once per block, 52 x 2688, in dispatch order");
    check_vec_list(solo0.captured[3], rec0.hidden_step4, 5e-3, "step 4's 52 captured hiddens match the recompute");

    // (b) the four greedy steps: tokens recorded and fed back, logits moving step to step
    std::printf("  slot 0 tokens: %d %d %d %d\n", solo0.tokens[0], solo0.tokens[1], solo0.tokens[2], solo0.tokens[3]);
    bool moved = true;
    for (int k = 1; k < 4; ++k) moved = moved && !bits_equal(solo0.logits[static_cast<size_t>(k)], solo0.logits[static_cast<size_t>(k - 1)]);
    check(moved, "each step's logits differ from the last (the state and the token both move)");
    check_vec_list(solo0.logits, rec0.logits, 5e-3, "all four steps' logits match the double recompute");
    check(solo0.tokens == rec0.tokens, "the greedy picks match the recompute's chain, token for token");

    // (c) determinism: a fresh mixer set, the same run, bitwise
    Mixers mx_b(2688, 2);
    const GenRun solo0_again = greedy4(fwd_plan, w, mx_b, embed, slot0_start, 0);
    bool det = true;
    for (int k = 0; k < 4; ++k) det = det && bits_equal(solo0_again.logits[static_cast<size_t>(k)], solo0.logits[static_cast<size_t>(k)]);
    check(det && solo0_again.tokens == solo0.tokens, "a fresh identical run is bitwise identical, all four steps");

    // (d) the state is real: a fresh slot and a warm slot mix the same input differently
    {
        Mixers mx_c(2688, 2);
        const StepOut fresh = step_once(fwd_plan, w, mx_c, embed, slot0_start, 0);
        check(bits_equal(fresh.logits, solo0.logits[0]), "a fresh mixer's first step is the recorded step 1, bitwise");
        // three steps of warm-up in slot 0, then the same input again
        int token = solo0.tokens[0];
        for (int k = 1; k < 4; ++k) {
            StepOut o = step_once(fwd_plan, w, mx_c, embed, token, 0);
            token = o.token;
        }
        const StepOut warm = step_once(fwd_plan, w, mx_c, embed, slot0_start, 0);
        check(!bits_equal(warm.logits, fresh.logits), "the warm slot mixes the same input differently (the state has history)");
    }

    // (e) slot-indexed state isolation: the interleaved schedule.  Fresh mixers; the two slots
    // alternate one step at a time.  Every step must be bitwise the schedule-independent answer,
    // because the only state lives per (sequence slot, pool slot).
    Mixers mx_i(2688, 2);
    GenRun int0, int1;
    int token0 = slot0_start, token1 = slot1_start;
    for (int step = 0; step < 4; ++step) {
        StepOut a = step_once(fwd_plan, w, mx_i, embed, token0, 0);
        int0.logits.push_back(std::move(a.logits));
        int0.tokens.push_back(a.token);
        token0 = a.token;
        StepOut b = step_once(fwd_plan, w, mx_i, embed, token1, 1);
        int1.logits.push_back(std::move(b.logits));
        int1.tokens.push_back(b.token);
        token1 = b.token;
    }
    bool iso0 = true, iso1 = true;
    for (int k = 0; k < 4; ++k) {
        iso0 = iso0 && bits_equal(int0.logits[static_cast<size_t>(k)], solo0.logits[static_cast<size_t>(k)]);
        iso1 = iso1 && bits_equal(int1.logits[static_cast<size_t>(k)], solo1.logits[static_cast<size_t>(k)]);
    }
    check(iso0, "slot 0, interleaved: every step bitwise matches the solo run");
    check(iso1, "slot 1, interleaved: every step bitwise matches the solo run");
    check(int0.tokens == solo0.tokens && int1.tokens == solo1.tokens,
          "both slots' greedy chains are schedule-independent");
    bool differs = false;
    for (int k = 0; k < 4; ++k) differs = differs || solo0.tokens[static_cast<size_t>(k)] != solo1.tokens[static_cast<size_t>(k)];
    check(differs, "the two slots' token chains differ (different sequences, one model)");
    std::printf("  slot 1 tokens: %d %d %d %d\n", solo1.tokens[0], solo1.tokens[1], solo1.tokens[2], solo1.tokens[3]);
}

}  // namespace

int main() {
    std::printf("c3_e2e_test\n");
    test_config_and_plan();
    test_trunk_generation_isolation();
    std::printf("c3_e2e_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
