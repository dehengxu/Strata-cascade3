// engine/src/cascade3/weights/c3_weights_spec.hpp - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe): the weight
// tensor table, the safetensors / GGUF name-and-shape validator and the parameter-count arithmetic.
//
// Everything here is header-only, std-only and CPU-only: no GPU, no toolkit, no network, no engine dependency.
// The tree builds standalone (see CMakeLists.txt beside this file):
//
//   cmake -S engine/src/cascade3/weights -B build-cascade3-weights
//   cmake --build build-cascade3-weights -j
//   ctest --test-dir build-cascade3-weights --output-on-failure
//
// Three tables, all built from one C3WeightsConfig:
//   - HF (safetensors) names: backbone.layers.N.mixer.* (Mamba: in_proj, out_proj, conv1d, A_log, D, dt_bias,
//     norm; attention: q_proj, k_proj, v_proj, o_proj; MoE: gate + 128 experts + shared_experts), one
//     backbone.layers.N.norm pre-norm per block, and backbone.embeddings, backbone.norm_f, lm_head.
//   - GGUF names: the arch-prefixed tensor names the vendored converter (third_party/strata-gguf-py) emits for
//     nemotron_h_moe: blk.N.attn_norm, blk.N.ssm_in / ssm_conv1d / ssm_dt / ssm_a / ssm_d / ssm_norm / ssm_out,
//     blk.N.attn_q / attn_k / attn_v / attn_output, blk.N.ffn_gate_inp / exp_probs_b / ffn_up_exps /
//     ffn_down_exps / ffn_up_shexp / ffn_down_shexp, token_embd, output_norm, output.
//   - GGUF metadata keys: general.architecture = nemotron_h_moe plus the arch-prefixed block / attention /
//     expert / ssm keys.
//
// The GGUF side is the vendored converter's exact output, name by name and shape by shape
// (converter/conversion/nemotron.py, gguf/tensor_mapping.py, gguf/constants.py):
//   - the 128 experts of a MoE block stack into one blk.N.ffn_up_exps / ffn_down_exps tensor (3-D, expert-major);
//   - mixer.dt_bias is renamed to mixer.dt.bias and lands as blk.N.ssm_dt.bias;
//   - mixer.A_log becomes -exp(A_log), squeezed and reshaped to one column: blk.N.ssm_a, shape {1, 8192};
//   - mixer.D lands as blk.N.ssm_d, shape {1, 64};
//   - mixer.conv1d.weight is squeezed from [6144, 1, 4] to [6144, 4]: blk.N.ssm_conv1d, shape {4, 6144};
//   - mixer.norm.weight is reshaped to [n_groups, group] = [8, 512]: blk.N.ssm_norm, shape {512, 8}.
// GGUF dims are in the file's ne order (minor dimension first), so a 2-D HF tensor [rows, cols] is {cols, rows}.
// The attention side is the converter's unfused layout (fuse_qkv defaults off and the nemotron model does not
// opt in): blk.N.attn_q / attn_k / attn_v stay three tensors.
//
// The validator compares an actual tensor list (name + dims) against the expected table and reports missing /
// extra / shape-mismatched / duplicated names.  Bias tensors whose presence depends on the checkpoint's builder
// flags (mixer.conv1d.bias, mixer.q/k/v/o_proj.bias) are optional: absent is fine, present is fine, wrong shape
// is a hit.  Quantized exports carry extra sidecar tensors (lm_head.weight_scale and friends); those come out as
// "extra" by design - this table is the base (BF16/FP32) layout.
//
// The parameter arithmetic checks the model's size against the published buckets: 23 x 128 routed experts
// ~29.4B, one shared expert per MoE block ~0.46B, the 23 Mamba-2 mixers ~0.9B, the 6 attention blocks ~0.14B,
// embeddings + untied lm_head ~0.70B, total ~31.6B.
//
// Self-contained on purpose: the architecture constants (2688 / 131072 / 128 experts / ...) repeat here instead
// of an include of the sibling ticket's c3_config.hpp, so this tree merges and builds before, after or without
// that PR.  The test pins every number; a config.json change must move both files in one commit.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>  // strtod
#include <map>
#include <string>
#include <vector>

namespace strata::cascade3::weights {

// ---- the architecture and the 52-letter pattern ----
inline constexpr const char* ARCH = "nemotron_h_moe";

// NVIDIA's config.json hybrid_override_pattern: one letter per block, 52 blocks: 23 M (Mamba-2), 23 E (MoE with a
// shared expert), 6 * (NoPE GQA attention).  The first block is M, the last is E.
inline constexpr const char* DEFAULT_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

enum class WeightKind : uint8_t {
    MAMBA2 = 0,     // 'M'
    ATTENTION = 1,  // '*'
    MOE = 2,        // 'E'
};

// The dimensions of nvidia/Nemotron-Labs-Cascade-3-30B-A3B's config.json (the constants c3_config.hpp carries in
// the sibling ticket; see that file for the config layer with token ids and state sizing).
struct C3WeightsConfig {
    int hidden_size = 2688;
    int vocab_size = 131072;
    // The model's trained context ceiling (config.json's max_position_embeddings = 1048576, and
    // the GGUF's nemotron_h_moe.context_length is 1048576 too).  The old 131072 here did not
    // match either.
    int context_length = 1048576;
    int n_heads = 32;
    int n_kv_heads = 2;
    int head_dim = 128;
    int mamba_n_heads = 64;   // SSM heads
    int mamba_d_head = 64;    // d_inner = 64 x 64 = 4096
    int mamba_d_state = 128;
    int mamba_n_groups = 8;
    int mamba_d_conv = 4;
    int n_experts = 128;
    int n_expert_used = 6;                  // routing top-k (no tensor of its own)
    int moe_intermediate = 1856;            // routed experts: hidden -> 1856 -> hidden
    int shared_expert_intermediate = 3712;  // shared expert: hidden -> 3712 -> hidden
    std::string hybrid_override_pattern = DEFAULT_PATTERN;
    std::vector<WeightKind> block_kinds;  // one entry per block: 52 at the defaults
    int num_mamba = 0;
    int num_attention = 0;
    int num_moe = 0;

    int num_blocks() const { return (int)block_kinds.size(); }
    int count_kind(WeightKind k) const {
        int n = 0;
        for (WeightKind b : block_kinds)
            if (b == k) ++n;
        return n;
    }
    // Derived Mamba-2 shapes
    int mamba_d_inner() const { return mamba_n_heads * mamba_d_head; }
    int mamba_xbc_dim() const { return mamba_d_inner() + 2 * mamba_n_groups * mamba_d_state; }  // conv width
    int mamba_in_proj_rows() const { return mamba_d_inner() + mamba_xbc_dim() + mamba_n_heads; }  // z | xBC | dt
    int mamba_group_size() const { return mamba_d_inner() / mamba_n_groups; }
    // Derived attention shapes
    int attn_q_dim() const { return n_heads * head_dim; }
    int attn_kv_dim() const { return n_kv_heads * head_dim; }
};

// One letter, one block.  Refuses an empty pattern and any letter that is not M, E or *.
inline bool parse_pattern(const std::string& pattern, std::vector<WeightKind>& kinds, int& num_mamba,
                          int& num_attention, int& num_moe, std::string& err) {
    kinds.clear();
    num_mamba = num_attention = num_moe = 0;
    if (pattern.empty()) {
        err = "empty hybrid_override_pattern";
        return false;
    }
    for (size_t i = 0; i < pattern.size(); ++i) {
        switch (pattern[i]) {
        case 'M': kinds.push_back(WeightKind::MAMBA2);    ++num_mamba;     break;
        case '*': kinds.push_back(WeightKind::ATTENTION); ++num_attention; break;
        case 'E': kinds.push_back(WeightKind::MOE);       ++num_moe;       break;
        default:
            err = std::string("unknown symbol in hybrid_override_pattern at pos ") + std::to_string(i) + ": '" +
                  pattern[i] + "' (only M, E and *)";
            return false;
        }
    }
    return true;
}

// The Cascade-3 config from its constants, with the pattern parsed.  Returns false (err set) when the constants
// and the pattern disagree - that would mean the defaults drifted apart.
inline bool make_default_config(C3WeightsConfig& cfg, std::string& err) {
    cfg = C3WeightsConfig{};
    if (!parse_pattern(cfg.hybrid_override_pattern, cfg.block_kinds, cfg.num_mamba, cfg.num_attention, cfg.num_moe,
                       err))
        return false;
    if (cfg.mamba_d_inner() != 4096 || cfg.mamba_xbc_dim() != 6144 || cfg.mamba_in_proj_rows() != 10304) {
        err = "Cascade-3 constants: in_proj should be 10304 (z 4096 | xBC 6144 | dt 64), got " +
              std::to_string(cfg.mamba_in_proj_rows());
        return false;
    }
    if (cfg.attn_q_dim() != 4096 || cfg.attn_kv_dim() != 256) {
        err = "Cascade-3 constants: attention should be Q 4096 / KV 256, got " + std::to_string(cfg.attn_q_dim()) +
              " / " + std::to_string(cfg.attn_kv_dim());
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

// ---- one tensor: its name and its dims ----
// HF side: torch order, a 2-D Linear weight is [out, in].
// GGUF side: the file's ne order, the same 2-D tensor is {in, out}.
struct TensorSpec {
    std::string name;
    std::vector<int64_t> dims;
    bool optional = false;  // a bias a checkpoint may omit; wrong shape is still a hit
};

// ---- HF safetensors names (backbone.layers.N.mixer.*, backbone.embeddings / norm_f / lm_head) ----

// One block's tensors in table order (the block's pre-norm first).  A MoE block carries the 128 experts.
inline std::vector<TensorSpec> hf_block_tensors(int bid, WeightKind kind, const C3WeightsConfig& cfg) {
    std::vector<TensorSpec> out;
    const std::string base = "backbone.layers." + std::to_string(bid);
    const std::string mixer = base + ".mixer";
    const auto add = [&out](std::string name, std::vector<int64_t> dims, bool optional = false) {
        out.push_back(TensorSpec{std::move(name), std::move(dims), optional});
    };
    add(base + ".norm.weight", {cfg.hidden_size});  // every block's pre-norm (GGUF: blk.N.attn_norm)
    switch (kind) {
    case WeightKind::MAMBA2:
        add(mixer + ".in_proj.weight", {cfg.mamba_in_proj_rows(), cfg.hidden_size});  // z | xBC | dt
        add(mixer + ".out_proj.weight", {cfg.hidden_size, cfg.mamba_d_inner()});
        add(mixer + ".conv1d.weight", {cfg.mamba_xbc_dim(), 1, cfg.mamba_d_conv});
        add(mixer + ".conv1d.bias", {cfg.mamba_xbc_dim()}, /*optional=*/true);
        add(mixer + ".A_log", {cfg.mamba_n_heads, cfg.mamba_d_state});
        add(mixer + ".D", {cfg.mamba_n_heads});
        add(mixer + ".dt_bias", {cfg.mamba_n_heads});
        add(mixer + ".norm.weight", {cfg.mamba_d_inner()});  // gated RMSNorm weight, 8 groups of 512
        break;
    case WeightKind::ATTENTION:
        add(mixer + ".q_proj.weight", {cfg.attn_q_dim(), cfg.hidden_size});
        add(mixer + ".k_proj.weight", {cfg.attn_kv_dim(), cfg.hidden_size});
        add(mixer + ".v_proj.weight", {cfg.attn_kv_dim(), cfg.hidden_size});
        add(mixer + ".o_proj.weight", {cfg.hidden_size, cfg.attn_q_dim()});
        add(mixer + ".q_proj.bias", {cfg.attn_q_dim()}, true);
        add(mixer + ".k_proj.bias", {cfg.attn_kv_dim()}, true);
        add(mixer + ".v_proj.bias", {cfg.attn_kv_dim()}, true);
        add(mixer + ".o_proj.bias", {cfg.hidden_size}, true);
        break;
    case WeightKind::MOE:
        add(mixer + ".gate.weight", {cfg.n_experts, cfg.hidden_size});  // the router
        add(mixer + ".gate.e_score_correction.bias", {cfg.n_experts});
        for (int e = 0; e < cfg.n_experts; ++e) {
            const std::string ex = mixer + ".experts." + std::to_string(e);
            add(ex + ".up_proj.weight", {cfg.moe_intermediate, cfg.hidden_size});
            add(ex + ".down_proj.weight", {cfg.hidden_size, cfg.moe_intermediate});
        }
        add(mixer + ".shared_experts.up_proj.weight", {cfg.shared_expert_intermediate, cfg.hidden_size});
        add(mixer + ".shared_experts.down_proj.weight", {cfg.hidden_size, cfg.shared_expert_intermediate});
        break;
    }
    return out;
}

// backbone.embeddings, backbone.norm_f, lm_head (untied).
inline std::vector<TensorSpec> hf_global_tensors(const C3WeightsConfig& cfg) {
    return {
        {"backbone.embeddings.weight", {cfg.vocab_size, cfg.hidden_size}, false},
        {"backbone.norm_f.weight", {cfg.hidden_size}, false},
        {"lm_head.weight", {cfg.vocab_size, cfg.hidden_size}, false},
    };
}

// The full safetensors set: globals + one table per block.  6220 required names at the defaults
// (3 + 23 x 8 + 23 x 261 + 6 x 5), 6267 with every optional bias present.
inline std::vector<TensorSpec> expected_hf_tensors(const C3WeightsConfig& cfg) {
    std::vector<TensorSpec> out = hf_global_tensors(cfg);
    for (int b = 0; b < cfg.num_blocks(); ++b) {
        std::vector<TensorSpec> t = hf_block_tensors(b, cfg.block_kinds[(size_t)b], cfg);
        out.insert(out.end(), t.begin(), t.end());
    }
    return out;
}

// ---- GGUF names (the vendored converter's output for nemotron_h_moe) ----

inline std::vector<TensorSpec> gguf_block_tensors(int bid, WeightKind kind, const C3WeightsConfig& cfg) {
    std::vector<TensorSpec> out;
    const std::string blk = "blk." + std::to_string(bid);
    const auto add = [&out](std::string name, std::vector<int64_t> dims, bool optional = false) {
        out.push_back(TensorSpec{std::move(name), std::move(dims), optional});
    };
    add(blk + ".attn_norm.weight", {cfg.hidden_size});
    switch (kind) {
    case WeightKind::MAMBA2:
        add(blk + ".ssm_in.weight", {cfg.hidden_size, cfg.mamba_in_proj_rows()});
        add(blk + ".ssm_conv1d.weight", {cfg.mamba_d_conv, cfg.mamba_xbc_dim()});  // squeezed from [xbc, 1, conv]
        add(blk + ".ssm_conv1d.bias", {cfg.mamba_xbc_dim()}, true);
        add(blk + ".ssm_dt.bias", {cfg.mamba_n_heads});  // mixer.dt_bias renamed to mixer.dt.bias
        add(blk + ".ssm_a", {1, cfg.mamba_n_heads * cfg.mamba_d_state});  // -exp(A_log), one column
        add(blk + ".ssm_d", {1, cfg.mamba_n_heads});                      // D, one column
        add(blk + ".ssm_norm.weight", {cfg.mamba_group_size(), cfg.mamba_n_groups});  // [8, 512]
        add(blk + ".ssm_out.weight", {cfg.mamba_d_inner(), cfg.hidden_size});
        break;
    case WeightKind::ATTENTION:
        add(blk + ".attn_q.weight", {cfg.hidden_size, cfg.attn_q_dim()});
        add(blk + ".attn_k.weight", {cfg.hidden_size, cfg.attn_kv_dim()});
        add(blk + ".attn_v.weight", {cfg.hidden_size, cfg.attn_kv_dim()});
        add(blk + ".attn_output.weight", {cfg.attn_q_dim(), cfg.hidden_size});
        add(blk + ".attn_q.bias", {cfg.attn_q_dim()}, true);
        add(blk + ".attn_k.bias", {cfg.attn_kv_dim()}, true);
        add(blk + ".attn_v.bias", {cfg.attn_kv_dim()}, true);
        add(blk + ".attn_output.bias", {cfg.hidden_size}, true);
        break;
    case WeightKind::MOE:
        add(blk + ".ffn_gate_inp.weight", {cfg.hidden_size, cfg.n_experts});
        add(blk + ".exp_probs_b.bias", {cfg.n_experts});  // gate.e_score_correction.bias
        add(blk + ".ffn_up_exps.weight", {cfg.hidden_size, cfg.moe_intermediate, cfg.n_experts});
        add(blk + ".ffn_down_exps.weight", {cfg.moe_intermediate, cfg.hidden_size, cfg.n_experts});
        add(blk + ".ffn_up_shexp.weight", {cfg.hidden_size, cfg.shared_expert_intermediate});
        add(blk + ".ffn_down_shexp.weight", {cfg.shared_expert_intermediate, cfg.hidden_size});
        break;
    }
    return out;
}

// token_embd, output_norm, output (untied).
inline std::vector<TensorSpec> gguf_global_tensors(const C3WeightsConfig& cfg) {
    return {
        {"token_embd.weight", {cfg.hidden_size, cfg.vocab_size}, false},
        {"output_norm.weight", {cfg.hidden_size}, false},
        {"output.weight", {cfg.hidden_size, cfg.vocab_size}, false},
    };
}

// The full GGUF set: globals + one table per block.  378 required names at the defaults
// (3 + 23 x 8 + 23 x 7 + 6 x 5), 425 with every optional bias present.
inline std::vector<TensorSpec> expected_gguf_tensors(const C3WeightsConfig& cfg) {
    std::vector<TensorSpec> out = gguf_global_tensors(cfg);
    for (int b = 0; b < cfg.num_blocks(); ++b) {
        std::vector<TensorSpec> t = gguf_block_tensors(b, cfg.block_kinds[(size_t)b], cfg);
        out.insert(out.end(), t.begin(), t.end());
    }
    return out;
}

// Required-name counts, computed arithmetically from the pattern (the tables above must agree with these).
inline size_t expected_hf_tensor_count(const C3WeightsConfig& cfg) {
    return (size_t)3 + (size_t)cfg.num_mamba * 8 + (size_t)cfg.num_moe * (5 + 2 * (size_t)cfg.n_experts) +
           (size_t)cfg.num_attention * 5;
}
inline size_t expected_gguf_tensor_count(const C3WeightsConfig& cfg) {
    return (size_t)3 + (size_t)cfg.num_mamba * 8 + (size_t)cfg.num_moe * 7 + (size_t)cfg.num_attention * 5;
}

// ---- the tensor validator ----

struct TensorReport {
    std::vector<std::string> missing;         // required and absent
    std::vector<std::string> extra;           // present but not in the table
    std::vector<std::string> shape_mismatch;  // right name, wrong dims ("name: want a x b, got c x d")
    std::vector<std::string> duplicated;      // the same name twice
    size_t matched = 0;                       // names found with the expected shape

    bool ok() const { return missing.empty() && extra.empty() && shape_mismatch.empty() && duplicated.empty(); }
    std::string summary() const {
        return std::to_string(matched) + " matched, " + std::to_string(missing.size()) + " missing, " +
               std::to_string(extra.size()) + " extra, " + std::to_string(shape_mismatch.size()) +
               " wrong shape, " + std::to_string(duplicated.size()) + " duplicated";
    }
};

// Compares the actual tensor list against the expected table.  Order does not matter (safetensors and GGUF carry
// no tensor order this cares about); names are unique.  An optional spec that is absent is fine; present, its
// shape is checked like any other.
inline TensorReport validate_tensor_set(const std::vector<TensorSpec>& expected,
                                        const std::vector<TensorSpec>& actual) {
    TensorReport rep;
    std::map<std::string, size_t> actual_idx;  // name -> position in actual
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!actual_idx.emplace(actual[i].name, i).second) rep.duplicated.push_back(actual[i].name);
    }
    for (const TensorSpec& want : expected) {
        const auto it = actual_idx.find(want.name);
        if (it == actual_idx.end()) {
            if (!want.optional) rep.missing.push_back(want.name);
            continue;
        }
        const TensorSpec& got = actual[it->second];
        if (got.dims != want.dims) {
            std::string w, g;
            for (size_t d = 0; d < want.dims.size(); ++d) w += (d ? " x " : "") + std::to_string(want.dims[d]);
            for (size_t d = 0; d < got.dims.size(); ++d) g += (d ? " x " : "") + std::to_string(got.dims[d]);
            rep.shape_mismatch.push_back(want.name + ": want " + w + ", got " + g);
            actual_idx.erase(it);  // reported once, not again as extra
            continue;
        }
        ++rep.matched;
        actual_idx.erase(it);
    }
    for (const auto& kv : actual_idx) rep.extra.push_back(kv.first);  // never expected, optional or not
    return rep;
}

// ---- GGUF metadata keys (the arch-prefixed names of the file format) ----

struct MetaExpectation {
    std::string key;
    std::string value;  // the value as a string; a number key is compared parsed
    bool is_number = false;
};

inline std::vector<MetaExpectation> expected_gguf_metadata(const C3WeightsConfig& cfg) {
    const std::string a = ARCH;
    return {
        {"general.architecture", a, false},
        {a + ".block_count", std::to_string(cfg.num_blocks()), true},
        {a + ".context_length", std::to_string(cfg.context_length), true},
        {a + ".embedding_length", std::to_string(cfg.hidden_size), true},
        {a + ".vocab_size", std::to_string(cfg.vocab_size), true},
        {a + ".attention.head_count", std::to_string(cfg.n_heads), true},
        {a + ".attention.head_count_kv", std::to_string(cfg.n_kv_heads), true},
        {a + ".attention.key_length", std::to_string(cfg.head_dim), true},
        {a + ".attention.layer_norm_epsilon", "1e-05", true},  // compared parsed: any spelling of 1e-5 matches
        {a + ".expert_count", std::to_string(cfg.n_experts), true},
        {a + ".expert_used_count", std::to_string(cfg.n_expert_used), true},
        {a + ".ssm.conv_kernel", std::to_string(cfg.mamba_d_conv), true},
        {a + ".ssm.inner_size", std::to_string(cfg.mamba_d_inner()), true},
        {a + ".ssm.state_size", std::to_string(cfg.mamba_d_state), true},
        {a + ".ssm.time_step_rank", std::to_string(cfg.mamba_n_heads), true},
        {a + ".ssm.group_count", std::to_string(cfg.mamba_n_groups), true},
    };
}

struct MetadataReport {
    std::vector<std::string> missing;  // expected key, not in the file
    std::vector<std::string> wrong;    // "key: want v, got w"
    bool ok() const { return missing.empty() && wrong.empty(); }
    std::string summary() const {
        return std::to_string(missing.size()) + " missing, " + std::to_string(wrong.size()) + " wrong";
    }
};

// actual: the metadata entries the reader hands over, values as strings.  Extra keys in the file are fine (the
// general.* and tokenizer.* space is wide); only the expected keys are checked.
inline MetadataReport validate_gguf_metadata(const C3WeightsConfig& cfg,
                                             const std::map<std::string, std::string>& actual) {
    MetadataReport rep;
    for (const MetaExpectation& want : expected_gguf_metadata(cfg)) {
        const auto it = actual.find(want.key);
        if (it == actual.end()) {
            rep.missing.push_back(want.key);
            continue;
        }
        if (want.is_number) {
            const double w = std::strtod(want.value.c_str(), nullptr);
            const double g = std::strtod(it->second.c_str(), nullptr);
            if (std::fabs(w - g) > 1e-9 * (std::fabs(w) + 1.0))
                rep.wrong.push_back(want.key + ": want " + want.value + ", got " + it->second);
        } else if (it->second != want.value) {
            rep.wrong.push_back(want.key + ": want " + want.value + ", got " + it->second);
        }
    }
    return rep;
}

// ---- the parameter-count arithmetic ----

// Where the ~31.6B parameters sit.  Every field is computed from the config; no measurement.
struct C3ParamBreakdown {
    long long routed_experts = 0;  // 23 x 128 routed experts, up + down (non-gated: one up matrix)
    long long router = 0;          // per MoE block: gate (128 x 2688) + e_score_correction (128)
    long long shared_experts = 0;  // per MoE block: the shared expert, up + down
    long long mamba = 0;           // in_proj, out_proj, conv1d weight + bias, A_log, D, dt_bias, norm
    long long attention = 0;       // q, k, v, o (biases off; +7'296/block if a checkpoint carries them)
    long long embed_lm_head = 0;   // untied: the table and the head
    long long norms = 0;           // 52 block pre-norms + backbone.norm_f

    long long total() const {
        return routed_experts + router + shared_experts + mamba + attention + embed_lm_head + norms;
    }
    double billions() const { return (double)total() / 1e9; }
};

inline C3ParamBreakdown param_breakdown(const C3WeightsConfig& cfg) {
    C3ParamBreakdown p;
    const long long h = cfg.hidden_size, v = cfg.vocab_size;
    p.routed_experts = ((long long)cfg.moe_intermediate * h + h * cfg.moe_intermediate) * cfg.n_experts * cfg.num_moe;
    p.router = ((long long)cfg.n_experts * h + cfg.n_experts) * cfg.num_moe;
    p.shared_experts =
        ((long long)cfg.shared_expert_intermediate * h + h * cfg.shared_expert_intermediate) * cfg.num_moe;
    const long long di = cfg.mamba_d_inner(), xbc = cfg.mamba_xbc_dim();
    p.mamba = ((long long)cfg.mamba_in_proj_rows() * h + h * di + xbc * cfg.mamba_d_conv + xbc +
               (long long)cfg.mamba_n_heads * cfg.mamba_d_state + cfg.mamba_n_heads + cfg.mamba_n_heads + di) *
              cfg.num_mamba;
    p.attention = ((long long)cfg.attn_q_dim() * h + (long long)cfg.attn_kv_dim() * h +
                   (long long)cfg.attn_kv_dim() * h + (long long)h * cfg.attn_q_dim()) *
                  cfg.num_attention;
    p.embed_lm_head = v * h + h * v;
    p.norms = (long long)cfg.num_blocks() * h + h;
    return p;
}

// The brief's buckets, checked as bands around the published numbers (a band this wide only fails on a wrong
// layer count, expert count or table layout - the exact sums are pinned in the test).
struct ParamBucketCheck {
    const char* name;
    long long actual;
    long long target;
    long long tol;
    bool ok;
};

inline std::vector<ParamBucketCheck> param_bucket_checks(const C3WeightsConfig& cfg) {
    const C3ParamBreakdown p = param_breakdown(cfg);
    const auto b = [](long long actual, const char* name, long long target, long long tol) {
        return ParamBucketCheck{name, actual, target, tol, actual - target <= tol && target - actual <= tol};
    };
    return {
        b(p.routed_experts, "routed experts", 29'400'000'000LL, 100'000'000LL),
        b(p.shared_experts, "shared experts", 460'000'000LL, 10'000'000LL),
        b(p.mamba, "mamba mixers", 900'000'000LL, 20'000'000LL),
        b(p.attention, "attention", 140'000'000LL, 5'000'000LL),
        b(p.embed_lm_head, "embed + lm_head", 700'000'000LL, 10'000'000LL),
        b(p.total(), "total", 31'600'000'000LL, 150'000'000LL),
    };
}

inline bool param_buckets_ok(const C3WeightsConfig& cfg) {
    for (const ParamBucketCheck& c : param_bucket_checks(cfg))
        if (!c.ok) return false;
    return true;
}

}  // namespace strata::cascade3::weights
