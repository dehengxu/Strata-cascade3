// engine/src/cascade3/plan/c3_memory_plan_test.cpp - the Cascade-3 memory plan's arithmetic, on the CPU.
//
// No model, no GPU, no toolkit, no network: the RTX 5060 Ti 16 GB scenarios (Q4_K_M 4.50, IQ4_XS 4.25, IQ3_S
// 3.50 and BF16 16.00 bpw at 131,072 ctx with 1 and 2 slots), the exact byte breakdowns, the monotonicity of the
// resident expert counts, the two ways a plan fails, and the bucket sums cross-checked against the weight table.
// Build: see CMakeLists.txt beside this file.
#include "c3_memory_plan.hpp"

#include "../weights/c3_weights_spec.hpp"  // read-only cross-check of the bucket sums; no build coupling

#include <cstdint>
#include <cstdio>
#include <string>

using namespace strata::cascade3::plan;
namespace weights = strata::cascade3::weights;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-86s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

static bool test_buckets() {
    std::printf("c3_memory_plan_test: the parameter buckets and the state rates\n");
    const C3WeightBuckets b = default_weight_buckets();
    check(b.routed_experts == 29'374'808'064LL,
          "routed experts: 23 x 128 x 2 x 1856 x 2688 = 29'374'808'064 (~29.37B)");
    check(b.routed_experts / TOTAL_EXPERTS == 9'977'856LL, "one routed expert: 2 x 1856 x 2688 = 9'977'856 params");
    check(b.router == 7'916'416LL, "the routers: 23 x (128 x 2688 + 128) = 7'916'416");
    check(b.shared_experts == 458'981'376LL, "shared experts: 23 x 2 x 3712 x 2688 = 458'981'376 (~0.46B)");
    check(b.mamba == 891'257'728LL, "the Mamba mixers: 23 x 38'750'336 = 891'257'728 (~0.89B)");
    check(b.attention == 140'378'112LL, "attention: 6 x 23'396'352 = 140'378'112 (~0.14B)");
    check(b.embed_lm_head == 704'643'072LL, "embed + lm_head: 2 x 131072 x 2688 = 704'643'072 (~0.70B)");
    check(b.norms == 142'464LL, "the norms: 52 x 2688 + 2688 = 142'464");
    check(b.trunk() == 2'203'319'168LL, "the trunk (all but the routed experts): 2'203'319'168 params");
    check(b.total() == 31'578'127'232LL, "the total: 31'578'127'232 (~31.58B)");

    // The weight table computes the same sums from its own copy of the constants; if the two drift apart, the
    // planner's budget arithmetic no longer describes the model the loader reads.
    weights::C3WeightsConfig cfg;
    std::string err;
    if (!weights::make_default_config(cfg, err)) {
        check(false, "the weight table's default config builds: " + err);
        return false;
    }
    const weights::C3ParamBreakdown p = weights::param_breakdown(cfg);
    check(p.routed_experts == b.routed_experts && p.router == b.router && p.shared_experts == b.shared_experts &&
              p.mamba == b.mamba && p.attention == b.attention && p.embed_lm_head == b.embed_lm_head &&
              p.norms == b.norms,
          "the planner's buckets are the weight table's, bucket by bucket");

    check(MAMBA2_STATE_BYTES_PER_SLOT == 49'930'240ULL,
          "the Mamba-2 FP32 state: 23 x (73'728 conv + 2'097'152 ssm) = 49'930'240 B/slot");
    check(KV_BYTES_PER_TOKEN == 6'144ULL, "the BF16 KV: 6 x 2 KV heads x 128 x K+V x 2 B = 6'144 B/token/slot");
    check(KV_BYTES_PER_TOKEN * 131072ULL == 805'306'368ULL,
          "the KV at full context: 6'144 x 131'072 = 805'306'368 B/slot");
    return true;
}

struct Scenario {
    const char* name;
    double bpw;
    long long ctx;
    int slots;
    uint64_t trunk, fixed, expert_bytes;
    int resident, pinned;
    uint64_t resident_bytes, pinned_bytes, used, free;
};

// The RTX 5060 Ti 16 GB: 17'179'869,184 B minus the 512 MiB reserve = 16'642'998,272 B of budget, a 64 GiB host
// budget.  Every number is exact: at these bpws every bucket lands on whole bytes.
static const Scenario kScenarios[] = {
    {"Q4_K_M 4.50 bpw, 131072 ctx, 1 slot", 4.5, 131072, 1,
     1'239'367'032ULL, 2'094'603'640ULL, 5'612'544ULL, 2592, 352,
     14'547'714'048ULL, 1'975'615'488ULL, 16'642'317'688ULL, 680'584ULL},
    {"IQ4_XS 4.25 bpw, 131072 ctx, 1 slot", 4.25, 131072, 1,
     1'170'513'308ULL, 2'025'749'916ULL, 5'300'736ULL, 2757, 187,
     14'614'129'152ULL, 991'237'632ULL, 16'639'879'068ULL, 3'119'204ULL},
    {"IQ3_S 3.50 bpw, 131072 ctx, 1 slot (saturates)", 3.5, 131072, 1,
     963'952'136ULL, 1'819'188'744ULL, 4'365'312ULL, 2944, 0,
     12'851'478'528ULL, 0ULL, 14'670'667'272ULL, 1'972'331'000ULL},
    {"BF16 16.00 bpw, 131072 ctx, 1 slot", 16.0, 131072, 1,
     4'406'638'336ULL, 5'261'874'944ULL, 19'955'712ULL, 570, 2374,
     11'374'755'840ULL, 47'374'860'288ULL, 16'636'630'784ULL, 6'367'488ULL},
    {"Q4_K_M 4.50 bpw, 131072 ctx, 2 slots", 4.5, 131072, 2,
     1'239'367'032ULL, 2'949'840'248ULL, 5'612'544ULL, 2439, 505,
     13'688'994'816ULL, 2'834'334'720ULL, 16'638'835'064ULL, 4'163'208ULL},
    {"BF16 16.00 bpw, 131072 ctx, 2 slots", 16.0, 131072, 2,
     4'406'638'336ULL, 6'117'111'552ULL, 19'955'712ULL, 527, 2417,
     10'516'660'224ULL, 48'232'955'904ULL, 16'633'771'776ULL, 9'226'496ULL},
};

static void run_scenario(const Scenario& s) {
    std::printf("c3_memory_plan_test: %s\n", s.name);
    C3PlanInput in;
    in.expert_bpw = in.trunk_bpw = s.bpw;
    in.max_ctx = s.ctx;
    in.n_slots = s.slots;
    in.vram_bytes = (uint64_t)16 << 30;
    in.vram_reserve_bytes = (uint64_t)512 << 20;
    in.host_ram_bytes = (uint64_t)64 << 30;
    const C3MemoryPlan p = plan_c3_memory(in);
    const uint64_t budget = p.vram_budget_bytes;

    check(budget == 16'642'998'272ULL, "the budget: 16 GiB - 512 MiB = 16'642'998'272");
    check(p.total_experts == 2944, "2944 routed experts (23 x 128)");
    check(p.trunk_params == 2'203'319'168LL, "the trunk carries 2'203'319'168 params");
    check(p.trunk_bytes == s.trunk, "the trunk at this bpw: " + std::to_string(s.trunk) + " B");
    check(p.kv_bytes == KV_BYTES_PER_TOKEN * (uint64_t)s.ctx * (uint64_t)s.slots,
          "the KV: full ctx x slots");
    check(p.mamba_state_bytes == MAMBA2_STATE_BYTES_PER_SLOT * (uint64_t)s.slots,
          "the Mamba-2 states: slots x 49'930'240");
    check(p.fixed_bytes == s.fixed, "fixed (trunk + kv + ssm): " + std::to_string(s.fixed) + " B");
    check(p.expert_bytes_per_expert == s.expert_bytes,
          "one expert at this bpw: " + std::to_string(s.expert_bytes) + " B");
    check(p.resident_experts == s.resident, std::to_string(s.resident) + " experts resident");
    check(p.pinned_ram_experts == s.pinned, std::to_string(s.pinned) + " experts pinned in host RAM");
    check(p.resident_experts + p.pinned_ram_experts == p.total_experts, "resident + pinned = total");
    check(p.resident_expert_bytes == s.resident_bytes &&
              p.resident_expert_bytes == p.expert_bytes_per_expert * (uint64_t)p.resident_experts,
          "resident expert bytes: " + std::to_string(s.resident_bytes));
    check(p.pinned_ram_bytes == s.pinned_bytes &&
              p.pinned_ram_bytes == p.expert_bytes_per_expert * (uint64_t)p.pinned_ram_experts,
          "pinned bytes: " + std::to_string(s.pinned_bytes));
    check(p.vram_used_bytes == s.used && p.vram_used_bytes == p.fixed_bytes + p.resident_expert_bytes,
          "vram used: " + std::to_string(s.used));
    check(p.vram_free_bytes == s.free && p.vram_free_bytes == budget - p.vram_used_bytes,
          "vram free: " + std::to_string(s.free));
    check(p.vram_used_bytes <= budget, "the plan stays inside the budget");
    check(p.vram_fits && p.host_fits && p.fits, "fits, on the card and on the host");
    check(p.resident_experts == p.total_experts || p.vram_free_bytes < p.expert_bytes_per_expert,
          "the slack is smaller than one expert (none of the budget goes to waste)");
}

static bool test_scenarios() {
    for (const Scenario& s : kScenarios) run_scenario(s);
    return true;
}

static int resident_at(double bpw, int slots) {
    C3PlanInput in;
    in.expert_bpw = in.trunk_bpw = bpw;
    in.n_slots = slots;
    in.host_ram_bytes = (uint64_t)64 << 30;
    return plan_c3_memory(in).resident_experts;
}

static bool test_monotonic() {
    std::printf("c3_memory_plan_test: the resident count rises as the bpw falls and falls as slots multiply\n");
    const int bf16 = resident_at(16.0, 1), q4 = resident_at(4.5, 1), iq4xs = resident_at(4.25, 1),
              iq3s = resident_at(3.5, 1);
    check(bf16 < q4 && q4 < iq4xs && iq4xs < iq3s,
          "fewer bits per weight, more experts resident: 570 < 2592 < 2757 < 2944");
    check(iq3s == 2944, "at 3.50 bpw the whole model is resident: the pinned set is empty");
    check(resident_at(4.5, 2) < q4, "a second slot costs KV + state, so experts give way: 2439 < 2592");
    check(resident_at(16.0, 2) < bf16, "same at BF16: 527 < 570");
    return true;
}

static bool test_failures() {
    // (a) The card is too small for the fixed side: nothing is resident, every expert would have to be pinned,
    // and the plan fails on VRAM even though the host could pin them all.
    std::printf("c3_memory_plan_test: a 4 GiB card cannot hold the BF16 fixed side\n");
    C3PlanInput small;
    small.expert_bpw = small.trunk_bpw = 16.0;
    small.vram_bytes = (uint64_t)4 << 30;
    small.host_ram_bytes = (uint64_t)64 << 30;
    const C3MemoryPlan p = plan_c3_memory(small);
    check(p.vram_budget_bytes == 3'758'096'384ULL, "the budget: 4 GiB - 512 MiB = 3'758'096'384");
    check(!p.vram_fits && !p.fits, "fixed 5'261'874'944 > budget 3'758'096'384: no fit");
    check(p.vram_overflow_bytes == 1'503'778'560ULL, "the card misses by 1'503'778'560 B (~1.40 GiB)");
    check(p.resident_experts == 0, "no expert is resident");
    check(p.pinned_ram_experts == 2944 && p.pinned_ram_bytes == 58'749'616'128ULL,
          "all 2944 experts would need 58'749'616'128 B of host RAM");
    check(p.host_fits, "the host could pin them - the card is the problem, and fits is false anyway");

    // (b) The VRAM side is fine, but the host cannot pin the overflow.
    std::printf("c3_memory_plan_test: a 1 GiB host budget cannot pin Q4_K_M's overflow\n");
    C3PlanInput shy;
    shy.host_ram_bytes = (uint64_t)1 << 30;
    const C3MemoryPlan h = plan_c3_memory(shy);
    check(h.vram_fits && h.resident_experts == 2592, "the VRAM side still plans 2592 resident experts");
    check(h.vram_overflow_bytes == 0, "no VRAM overflow - the failure is on the host side");
    check(!h.host_fits && !h.fits, "pinned 1'975'615'488 > host 1'073'741'824: no fit");

    // (c) A reserve at the size of the card leaves nothing at all.
    std::printf("c3_memory_plan_test: a reserve that eats the card\n");
    C3PlanInput eaten;
    eaten.vram_bytes = eaten.vram_reserve_bytes = (uint64_t)512 << 20;
    eaten.host_ram_bytes = (uint64_t)64 << 30;
    const C3MemoryPlan e = plan_c3_memory(eaten);
    check(e.vram_budget_bytes == 0 && !e.vram_fits && !e.fits, "budget 0: nothing fits");
    check(e.resident_experts == 0, "no expert is resident");

    // (d) A negative ctx or slot count is a caller bug; the plan treats it as 0 instead of wrapping.
    std::printf("c3_memory_plan_test: a degenerate shape degrades, it does not wrap\n");
    C3PlanInput bad;
    bad.max_ctx = -1;
    bad.n_slots = -3;
    bad.host_ram_bytes = (uint64_t)64 << 30;
    const C3MemoryPlan d = plan_c3_memory(bad);
    check(d.kv_bytes == 0 && d.mamba_state_bytes == 0, "negative ctx / slots count as 0: no KV, no state");
    check(d.vram_fits && d.fits, "with no KV and no state the plan is the weights, and they fit");
    return true;
}

static bool test_plan_line() {
    std::printf("c3_memory_plan_test: the [c3] PLAN line\n");
    C3PlanInput in;  // the defaults: Q4_K_M, 131072 ctx, 1 slot, 16 GiB card, 512 MiB reserve
    in.host_ram_bytes = (uint64_t)64 << 30;
    const C3MemoryPlan p = plan_c3_memory(in);
    const std::string line = format_plan_line(in, p);
    check(has(line, "[c3] PLAN"), "the line starts with [c3] PLAN");
    check(has(line, "4.50/4.50 bpw expert/trunk"), "the bpws print as 4.50/4.50");
    check(has(line, "ctx 131072 slots 1"), "the shape: ctx 131072 slots 1");
    check(has(line, "budget 15.50 GiB"), "the budget prints 15.50 GiB");
    check(has(line, "trunk 1.15 GiB + kv 0.75 GiB + ssm 0.05 GiB"), "the fixed side prints in GiB");
    check(has(line, "experts 2592/2944 resident (13.55 GiB)"), "the resident count and bytes");
    check(has(line, "pinned 352 (1.84 GiB host), fits"), "the pinned count, and fits");

    C3PlanInput big;
    big.vram_bytes = (uint64_t)64 << 30;
    big.host_ram_bytes = (uint64_t)64 << 30;
    const std::string big_line = format_plan_line(big, plan_c3_memory(big));
    check(has(big_line, "experts 2944/2944 resident") && has(big_line, "all experts on the card, fits"),
          "a card with room for everything: all experts resident, no pinning");

    C3PlanInput small;
    small.expert_bpw = small.trunk_bpw = 16.0;
    small.vram_bytes = (uint64_t)4 << 30;
    small.host_ram_bytes = (uint64_t)64 << 30;
    const std::string small_line = format_plan_line(small, plan_c3_memory(small));
    check(has(small_line, "no-fit: fixed 4.90 GiB > budget by 1.40 GiB"),
          "the VRAM no-fit names the overflow");

    C3PlanInput shy;
    shy.host_ram_bytes = (uint64_t)1 << 30;
    const std::string shy_line = format_plan_line(shy, plan_c3_memory(shy));
    check(has(shy_line, "no-fit: pinned 352 experts needs 1.84 GiB, host allows 1.00 GiB"),
          "the host no-fit names both sides");
    return true;
}

int main() {
    std::printf("c3_memory_plan_test\n");
    test_buckets();
    test_scenarios();
    test_monotonic();
    test_failures();
    test_plan_line();
    std::printf("c3_memory_plan_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
