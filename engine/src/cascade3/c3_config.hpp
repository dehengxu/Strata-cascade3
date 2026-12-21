// engine/src/cascade3/c3_config.hpp - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe): config and the 52-letter pattern.
//
// Cascade-3 keeps ONE residual stream and gives every letter of hybrid_override_pattern its own pre-norm block
// (RMSNorm eps 1e-5): 23 M (Mamba-2), 23 E (MoE with a shared expert) and 6 * (NoPE GQA attention).  NemoChonk
// merges its ME pairs into one block and runs three residual streams, so nothing of nc_config.hpp maps onto this
// model: it is a sibling, not a mode of the NemoChonk engine.
//
// The dimensions and token ids are the constants of NVIDIA's nvidia/Nemotron-Labs-Cascade-3-30B-A3B config.json.
// The GGUF metadata keys are the arch-prefixed names the vendored converter (third_party/strata-gguf-py) knows for
// nemotron_h_moe.  In a converted file the block kinds are read from the tensors per block (there is no pattern key
// in GGUF metadata); the pattern string here is the config-side view the parser and the sizing use.
//
// No dependencies: the engine tickets and the tests include this alone, and it builds on a CPU-only node.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::cascade3 {

// ---- the architecture strings (general.architecture) of the family ----
inline constexpr const char* ARCH = "nemotron_h_moe";    // Cascade-3-30B-A3B: the MoE trunk this config is
inline constexpr const char* ARCH_DENSE = "nemotron_h";  // dense Nemotron-H: the same per-letter pattern, dense FFN

// ---- GGUF metadata keys (llama.cpp's arch-prefixed names; the key table here is Cascade-3's) ----
namespace keys {
inline constexpr const char* GENERAL_ARCHITECTURE = "general.architecture";
inline constexpr const char* BLOCK_COUNT = "nemotron_h_moe.block_count";
inline constexpr const char* CONTEXT_LENGTH = "nemotron_h_moe.context_length";
inline constexpr const char* EMBEDDING_LENGTH = "nemotron_h_moe.embedding_length";
inline constexpr const char* VOCAB_SIZE = "nemotron_h_moe.vocab_size";
inline constexpr const char* ATTENTION_HEAD_COUNT = "nemotron_h_moe.attention.head_count";
inline constexpr const char* ATTENTION_HEAD_COUNT_KV = "nemotron_h_moe.attention.head_count_kv";
inline constexpr const char* ATTENTION_KEY_LENGTH = "nemotron_h_moe.attention.key_length";
inline constexpr const char* ATTENTION_LN_EPS = "nemotron_h_moe.attention.layer_norm_epsilon";
inline constexpr const char* EXPERT_COUNT = "nemotron_h_moe.expert_count";
inline constexpr const char* EXPERT_USED_COUNT = "nemotron_h_moe.expert_used_count";
inline constexpr const char* SSM_CONV_KERNEL = "nemotron_h_moe.ssm.conv_kernel";
inline constexpr const char* SSM_INNER_SIZE = "nemotron_h_moe.ssm.inner_size";
inline constexpr const char* SSM_STATE_SIZE = "nemotron_h_moe.ssm.state_size";
inline constexpr const char* SSM_TIME_STEP_RANK = "nemotron_h_moe.ssm.time_step_rank";
inline constexpr const char* SSM_GROUP_COUNT = "nemotron_h_moe.ssm.group_count";
}  // namespace keys

// NVIDIA's config.json hybrid_override_pattern: one letter per pre-norm block, no merged pairs.
inline constexpr const char* DEFAULT_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

enum class BlockKind : uint8_t {
    MAMBA2 = 0,     // 'M': Mamba-2 (short causal conv + selective scan)
    ATTENTION = 1,  // '*': GQA attention, NoPE (causal, no rotary)
    MOE = 2,        // 'E': 128 routed experts + 1 shared expert, non-gated squared-ReLU
};

struct BlockSpec {
    int block_idx = 0;    // 0..51: the letter's own position in the pattern (every letter is its own block)
    BlockKind kind = BlockKind::MAMBA2;
    int mamba_idx = -1;   // 0..22: index into the per-slot Mamba-2 state pool
    int attn_idx = -1;    // 0..5:  index into the per-slot KV pool
    int moe_idx = -1;     // 0..22
};

struct C3Config {
    // Core dimensions (config.json)
    int hidden_size = 2688;
    int vocab_size = 131072;
    // The model's TRAINED context ceiling (config.json's max_position_embeddings = 1048576), not a
    // default to run at.  The engine's own `--ctx` picks the working context at start-up and is
    // clamped to this; 131072 was the old constant here, which silently capped every serve at
    // 128k no matter what `--ctx` asked for (see GpuEngine's kv_cap_).
    int context_length = 1048576;
    float norm_eps = 1e-5f;         // every block's pre-norm RMSNorm
    bool tied_embeddings = false;   // untied lm_head
    int num_residuals = 1;          // a single residual stream (NemoChonk's three-wide stream is NemoChonk's)

    // Attention ('*'): NoPE GQA.  32 heads x 128 is wider than the hidden size, so the output projection maps
    // 4096 -> 2688 (the KV heads give 2 x 128 = 256).
    int n_heads = 32;
    int n_kv_heads = 2;
    int head_dim = 128;
    bool use_rope = false;

    // Mamba-2 ('M')
    int mamba_n_heads = 64;   // SSM heads
    int mamba_d_head = 64;    // d_inner = 64 x 64 = 4096
    int mamba_d_state = 128;
    int mamba_n_groups = 8;   // the B/C groups, and the gated RMSNorm's groups (group size d_inner / n_groups = 512)
    int mamba_d_conv = 4;

    // MoE ('E'): non-gated squared-ReLU experts, sigmoid routing in FP32 with e_score_correction_bias for the
    // selection only; the unbiased normalized routing weights go in scaled by 2.5.
    int n_experts = 128;
    int n_expert_used = 6;
    int moe_intermediate = 1856;            // routed experts: hidden -> 1856 -> hidden
    int shared_expert_intermediate = 3712;  // shared expert: hidden -> 3712 -> hidden
    bool moe_sigmoid_routing = true;
    float routed_scale = 2.5f;

    // Token ids
    int bos_token_id = 1;
    int pad_token_id = 0;
    std::vector<int> eos_token_ids{2, 11};  // two end-of-turn tokens

    // Pattern and the 52 blocks it names
    std::string hybrid_override_pattern;
    std::vector<BlockSpec> blocks;
    int num_mamba = 0;
    int num_attention = 0;
    int num_moe = 0;

    int num_blocks() const { return (int)blocks.size(); }

    // Derived Mamba-2 shapes
    int mamba_d_inner() const { return mamba_n_heads * mamba_d_head; }
    int mamba_norm_group_size() const { return mamba_d_inner() / mamba_n_groups; }
    int mamba_conv_dim() const { return mamba_d_inner() + 2 * mamba_n_groups * mamba_d_state; }  // x, B and C go through the conv
    int mamba_in_proj_rows() const { return 2 * mamba_d_inner() + 2 * mamba_n_groups * mamba_d_state + mamba_n_heads; }  // z, x, B, C, dt

    // Derived attention shapes
    int attn_q_dim() const { return n_heads * head_dim; }
    int attn_kv_dim() const { return n_kv_heads * head_dim; }

    // Derived MoE shapes (non-gated: one up matrix per expert, no 2x gate_up)
    int moe_router_rows() const { return n_experts; }
    int moe_up_rows() const { return moe_intermediate; }
    int shared_up_rows() const { return shared_expert_intermediate; }

    // ---- per-slot state sizing: one pool entry per M / * block, every parallel slot holds its own copy ----

    // Mamba-2, FP32.  Conv state: the d_conv-1 past inputs over the conv channels (x, B and C).
    size_t mamba2_conv_state_bytes() const {
        return (size_t)mamba_conv_dim() * (size_t)(mamba_d_conv - 1) * sizeof(float);
    }
    // SSM state: [n_heads, d_head, d_state].
    size_t mamba2_ssm_state_bytes() const {
        return (size_t)mamba_n_heads * (size_t)mamba_d_head * (size_t)mamba_d_state * sizeof(float);
    }
    size_t mamba2_state_bytes_per_layer() const { return mamba2_conv_state_bytes() + mamba2_ssm_state_bytes(); }
    size_t mamba2_state_bytes_per_slot() const { return mamba2_state_bytes_per_layer() * (size_t)num_mamba; }
    size_t mamba2_state_bytes(int n_slots) const { return mamba2_state_bytes_per_slot() * (size_t)n_slots; }

    // KV, BF16: one K and one V per KV head, per attention layer.
    size_t kv_bytes_per_token_per_layer() const { return 2 * (size_t)n_kv_heads * (size_t)head_dim * 2; }
    size_t kv_bytes_per_token() const { return kv_bytes_per_token_per_layer() * (size_t)num_attention; }
    size_t kv_bytes(size_t n_tokens) const { return kv_bytes_per_token() * n_tokens; }
};

// One letter, one block.  Cascade-3 has no merged ME pairs and no dense '-': every E is a MoE block.
inline bool parse_c3_pattern(const std::string& pattern, std::vector<BlockSpec>& blocks, int& num_mamba,
                             int& num_attention, int& num_moe, std::string& err) {
    blocks.clear();
    num_mamba = num_attention = num_moe = 0;
    if (pattern.empty()) {
        err = "empty hybrid_override_pattern";
        return false;
    }
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        BlockSpec b;
        b.block_idx = (int)blocks.size();
        switch (ch) {
        case 'M': b.kind = BlockKind::MAMBA2;    b.mamba_idx = num_mamba++;     break;
        case '*': b.kind = BlockKind::ATTENTION; b.attn_idx = num_attention++;  break;
        case 'E': b.kind = BlockKind::MOE;       b.moe_idx = num_moe++;         break;
        default:
            err = std::string("unknown symbol in hybrid_override_pattern at pos ") + std::to_string(i) + ": '" + ch +
                  "' (only M, E and *; each letter is its own block)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

// The Cascade-3 config from its constants, with the pattern parsed.  Returns false (err set) when the constants and
// the pattern disagree - that would mean the defaults drifted apart.
inline bool make_default_c3_config(C3Config& cfg, std::string& err) {
    cfg = C3Config{};
    cfg.hybrid_override_pattern = DEFAULT_PATTERN;
    if (!parse_c3_pattern(cfg.hybrid_override_pattern, cfg.blocks, cfg.num_mamba, cfg.num_attention, cfg.num_moe, err))
        return false;
    if (cfg.mamba_d_inner() != 4096) {
        err = "Cascade-3 constants: d_inner is " + std::to_string(cfg.mamba_d_inner()) + ", expected 4096";
        return false;
    }
    if (cfg.mamba_in_proj_rows() != 10304) {
        err = "Cascade-3 constants: in_proj is " + std::to_string(cfg.mamba_in_proj_rows()) + ", expected 10304";
        return false;
    }
    if (cfg.num_blocks() != 52 || cfg.num_mamba != 23 || cfg.num_moe != 23 || cfg.num_attention != 6) {
        err = "Cascade-3 constants: the pattern gives " + std::to_string(cfg.num_blocks()) + " blocks (" +
              std::to_string(cfg.num_mamba) + " M, " + std::to_string(cfg.num_moe) + " E, " +
              std::to_string(cfg.num_attention) + " *), expected 52 (23 M, 23 E, 6 *)";
        return false;
    }
    return true;
}

}  // namespace strata::cascade3
