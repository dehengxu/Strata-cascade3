// engine/src/cascade3/c3_config_test.cpp - the Cascade-3 skeleton's numbers, on the CPU (no model, no GPU).
//
// The pattern parser's counts, the single residual stream, the per-slot Mamba-2 FP32 state and the BF16 KV sizing:
// everything the context-fit math of the engine tickets builds on.  The byte counts are exact; the brief's
// approximations (~2.1 MiB/layer, ~49 MiB/slot, ~6 KiB/token, ~0.75 GiB at 131072) are checked as bands around them.
#include "c3_config.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::cascade3;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

static bool test_pattern() {
    std::printf("c3_config_test: the 52-letter pattern\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return false;
    }
    check(true, "the default config builds");
    check(cfg.num_blocks() == 52, "52 blocks, one per letter");
    check(cfg.num_mamba == 23 && cfg.num_moe == 23 && cfg.num_attention == 6, "23 M, 23 E, 6 *");
    check(cfg.num_residuals == 1, "single residual stream (no NemoChonk three-wide)");
    check(cfg.norm_eps == 1e-5f, "every block's pre-norm RMSNorm eps is 1e-5");
    check(cfg.hybrid_override_pattern.size() == 52, "the pattern string is 52 letters");

    bool idx_ok = true, pool_ok = true;
    int seen_m = 0, seen_a = 0, seen_e = 0;
    for (int i = 0; i < cfg.num_blocks(); ++i) {
        const BlockSpec& b = cfg.blocks[(size_t)i];
        idx_ok = idx_ok && b.block_idx == i;
        const int one = (b.kind == BlockKind::MAMBA2) + (b.kind == BlockKind::ATTENTION) + (b.kind == BlockKind::MOE);
        if (one != 1) pool_ok = false;  // exactly one pool index per block
        switch (b.kind) {
        case BlockKind::MAMBA2:    pool_ok = pool_ok && b.mamba_idx == seen_m++ && b.attn_idx < 0 && b.moe_idx < 0; break;
        case BlockKind::ATTENTION: pool_ok = pool_ok && b.attn_idx == seen_a++ && b.mamba_idx < 0 && b.moe_idx < 0; break;
        case BlockKind::MOE:       pool_ok = pool_ok && b.moe_idx == seen_e++ && b.mamba_idx < 0 && b.attn_idx < 0; break;
        }
    }
    check(idx_ok, "block_idx is the letter's own position");
    check(pool_ok && seen_m == 23 && seen_a == 6 && seen_e == 23,
          "slot-indexed pools: mamba 0..22, attn 0..5, moe 0..22, one index per block");

    int m = 0, a = 0, e = 0;
    std::vector<BlockSpec> blocks;
    check(!parse_c3_pattern("", blocks, m, a, e, err) && err.find("empty") != std::string::npos,
          "an empty pattern is refused");
    check(!parse_c3_pattern("MEMEX", blocks, m, a, e, err) && err.find("pos 4") != std::string::npos,
          "an unknown letter is refused, naming its position");
    check(parse_c3_pattern("M*E", blocks, m, a, e, err) && m == 1 && a == 1 && e == 1,
          "a short pattern parses (the parser does not fix the counts, the config does)");
    return true;
}

static bool test_dims() {
    std::printf("c3_config_test: the dimensions of config.json\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return false;
    }
    check(cfg.hidden_size == 2688 && cfg.vocab_size == 131072 && cfg.context_length == 1048576,
          "hidden 2688, vocab 131072, context 1048576 (the trained ceiling)");
    check(!cfg.tied_embeddings, "untied lm_head");
    check(cfg.n_heads == 32 && cfg.n_kv_heads == 2 && cfg.head_dim == 128, "attention: 32 Q heads, 2 KV heads (GQA), head dim 128");
    check(!cfg.use_rope, "NoPE: causal attention, no rotary");
    check(cfg.attn_q_dim() == 4096 && cfg.attn_kv_dim() == 256, "Q 4096 (out proj maps it to 2688), KV 256");
    check(cfg.mamba_n_heads == 64 && cfg.mamba_d_head == 64 && cfg.mamba_d_state == 128 && cfg.mamba_n_groups == 8 &&
              cfg.mamba_d_conv == 4,
          "Mamba-2: 64 heads x 64 (d_inner 4096), d_state 128, 8 groups, conv 4");
    check(cfg.mamba_norm_group_size() == 512, "the gated RMSNorm group is d_inner / n_groups = 512");
    check(cfg.mamba_conv_dim() == 6144, "the conv runs over x, B and C: 4096 + 2 x 8 x 128 = 6144 channels");
    check(cfg.mamba_in_proj_rows() == 10304, "in_proj: 2 x 4096 + 2 x 8 x 128 + 64 = 10304 rows");
    check(cfg.n_experts == 128 && cfg.n_expert_used == 6, "MoE: 128 routed experts, top-6");
    check(cfg.moe_router_rows() == 128, "the router is 128 logits");
    check(cfg.moe_up_rows() == 1856 && cfg.shared_up_rows() == 3712,
          "routed 2688 -> 1856 -> 2688, shared 2688 -> 3712 -> 2688 (non-gated: one up matrix)");
    check(cfg.moe_sigmoid_routing && cfg.routed_scale == 2.5f, "sigmoid FP32 routing, unbiased weights x 2.5");
    check(cfg.bos_token_id == 1 && cfg.pad_token_id == 0 && cfg.eos_token_ids.size() == 2 &&
              cfg.eos_token_ids[0] == 2 && cfg.eos_token_ids[1] == 11,
          "BOS 1, EOS [2, 11], pad 0");
    return true;
}

static bool test_mamba2_state() {
    std::printf("c3_config_test: the per-slot Mamba-2 FP32 state\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return false;
    }
    check(cfg.mamba2_conv_state_bytes() == 6144ull * 3 * 4, "conv state: 6144 x 3 past inputs x 4 B = 73'728 B");
    check(cfg.mamba2_ssm_state_bytes() == 64ull * 64 * 128 * 4, "SSM state: 64 x 64 x 128 x 4 B = 2'097'152 B (2 MiB)");
    check(cfg.mamba2_state_bytes_per_layer() == 2170880, "one M block: 2'170'880 B");
    const double layer_mib = (double)cfg.mamba2_state_bytes_per_layer() / 1048576.0;
    check(layer_mib > 2.0 && layer_mib < 2.2, "~2.1 MiB per layer (2.07 MiB)");
    check(cfg.mamba2_state_bytes_per_slot() == 23ull * 2170880, "one slot over the 23 M blocks: 49'930'240 B");
    const double slot_mib = (double)cfg.mamba2_state_bytes_per_slot() / 1048576.0;
    const double slot_mb = (double)cfg.mamba2_state_bytes_per_slot() / 1e6;
    check(slot_mib > 47.0 && slot_mib < 51.0, "~49 MiB/slot (47.6 MiB = 49.9 MB)");
    std::printf("    slot state: %zu B = %.2f MiB = %.2f MB over %d layers\n", cfg.mamba2_state_bytes_per_slot(),
                slot_mib, slot_mb, cfg.num_mamba);
    check(cfg.mamba2_state_bytes(1) == cfg.mamba2_state_bytes_per_slot(), "one slot is the per-slot count");
    check(cfg.mamba2_state_bytes(4) == 4ull * cfg.mamba2_state_bytes_per_slot(), "slots are indexed: 4 slots hold 4x");
    return true;
}

static bool test_kv() {
    std::printf("c3_config_test: the BF16 KV of the 6 attention blocks\n");
    C3Config cfg;
    std::string err;
    if (!make_default_c3_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return false;
    }
    check(cfg.kv_bytes_per_token_per_layer() == 1024, "one layer: 2 (K, V) x 2 heads x 128 x 2 B = 1'024 B/token");
    check(cfg.kv_bytes_per_token() == 6144, "6 attention blocks: 6 KiB/token");
    check(cfg.kv_bytes(131072) == 805306368ull, "the full context: 805'306'368 B");
    const double gib = (double)cfg.kv_bytes(131072) / 1073741824.0;
    check(std::fabs(gib - 0.75) < 1e-9, "~0.75 GiB at 131072 (0.75 GiB)");
    check(cfg.kv_bytes(4096) == 25165824ull, "one 4'096-token slot: 24 MiB");
    return true;
}

int main() {
    std::printf("c3_config_test\n");
    test_pattern();
    test_dims();
    test_mamba2_state();
    test_kv();
    std::printf("c3_config_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
