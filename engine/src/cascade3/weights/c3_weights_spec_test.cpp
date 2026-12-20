// engine/src/cascade3/weights/c3_weights_spec_test.cpp - the Cascade-3 weight table's numbers, on the CPU.
//
// No model, no GPU, no toolkit, no network: the tensor names, the shapes, the counts and the parameter sums the
// header builds from the config, checked against the pins.  Build: see CMakeLists.txt beside this file.
#include "c3_weights_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::cascade3::weights;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-86s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

static TensorSpec* find_spec(std::vector<TensorSpec>& table, const std::string& name) {
    for (TensorSpec& t : table)
        if (t.name == name) return &t;
    return nullptr;
}

static const TensorSpec* find_spec(const std::vector<TensorSpec>& table, const std::string& name) {
    for (const TensorSpec& t : table)
        if (t.name == name) return &t;
    return nullptr;
}

static bool test_pattern() {
    std::printf("c3_weights_spec_test: the 52-block pattern and the block kinds\n");
    C3WeightsConfig cfg;
    std::string err;
    if (!make_default_config(cfg, err)) {
        check(false, "the default config builds: " + err);
        return false;
    }
    check(true, "the default config builds");
    check(cfg.num_blocks() == 52, "52 blocks, one per letter");
    check(cfg.num_mamba == 23 && cfg.num_moe == 23 && cfg.num_attention == 6, "23 M, 23 E, 6 *");
    check(cfg.num_mamba == cfg.count_kind(WeightKind::MAMBA2) &&
              cfg.num_moe == cfg.count_kind(WeightKind::MOE) &&
              cfg.num_attention == cfg.count_kind(WeightKind::ATTENTION),
          "count_kind agrees with the parser's counts");
    check(cfg.block_kinds.front() == WeightKind::MAMBA2, "block 0 is M");
    check(cfg.block_kinds.back() == WeightKind::MOE, "block 51 is E");

    std::vector<int> stars;
    for (int i = 0; i < cfg.num_blocks(); ++i)
        if (cfg.block_kinds[(size_t)i] == WeightKind::ATTENTION) stars.push_back(i);
    const std::string stars_s = [&] {
        std::string s;
        for (size_t i = 0; i < stars.size(); ++i) s += (i ? ", " : "") + std::to_string(stars[i]);
        return s;
    }();
    check(stars == std::vector<int>({5, 12, 19, 26, 33, 42}),
          "the 6 attention blocks sit at 5, 12, 19, 26, 33, 42 (got " + stars_s + ")");

    check(cfg.mamba_d_inner() == 4096, "d_inner 4096 (64 heads x 64)");
    check(cfg.mamba_xbc_dim() == 6144, "xBC 6144 (4096 + 2 x 8 x 128)");
    check(cfg.mamba_in_proj_rows() == 10304, "in_proj 10304 (z 4096 | xBC 6144 | dt 64)");
    check(cfg.attn_q_dim() == 4096 && cfg.attn_kv_dim() == 256, "Q 4096, KV 256");

    std::vector<WeightKind> kinds;
    int m = 0, a = 0, e = 0;
    check(parse_pattern("", kinds, m, a, e, err) == false && err.find("empty") != std::string::npos,
          "an empty pattern is refused");
    check(parse_pattern("MEMEX", kinds, m, a, e, err) == false && err.find("pos 4") != std::string::npos,
          "an unknown letter is refused, naming its position");
    check(parse_pattern("m", kinds, m, a, e, err) == false && err.find("pos 0") != std::string::npos,
          "a lowercase letter is refused");
    check(parse_pattern("M*E", kinds, m, a, e, err) && m == 1 && a == 1 && e == 1,
          "a short pattern parses (the parser does not fix the counts, the config does)");
    return true;
}

static bool test_hf_names() {
    std::printf("c3_weights_spec_test: the HF safetensors names\n");
    C3WeightsConfig cfg;
    std::string err;
    if (!make_default_config(cfg, err)) return false;

    const std::vector<TensorSpec> m0 = hf_block_tensors(0, WeightKind::MAMBA2, cfg);
    check(m0.size() == 9, "an M block: 8 required + the optional conv bias");
    check(find_spec(m0, "backbone.layers.0.norm.weight") != nullptr, "the block pre-norm is backbone.layers.0.norm.weight");
    check(find_spec(m0, "backbone.layers.0.mixer.in_proj.weight") != nullptr, "the mixer in_proj is present");
    const TensorSpec* in_proj = find_spec(m0, "backbone.layers.0.mixer.in_proj.weight");
    check(in_proj && in_proj->dims == std::vector<int64_t>({10304, 2688}), "in_proj is [10304, 2688]");
    const TensorSpec* a_log = find_spec(m0, "backbone.layers.0.mixer.A_log");
    check(a_log && a_log->dims == std::vector<int64_t>({64, 128}), "A_log is [64, 128]");
    check(find_spec(m0, "backbone.layers.0.mixer.dt_bias") != nullptr, "dt_bias is present (no suffix)");

    const std::vector<TensorSpec> a5 = hf_block_tensors(5, WeightKind::ATTENTION, cfg);
    check(a5.size() == 9, "a * block: 5 required + the 4 optional biases");
    const TensorSpec* q = find_spec(a5, "backbone.layers.5.mixer.q_proj.weight");
    check(q && q->dims == std::vector<int64_t>({4096, 2688}), "q_proj is [4096, 2688] (32 x 128)");
    const TensorSpec* o = find_spec(a5, "backbone.layers.5.mixer.o_proj.weight");
    check(o && o->dims == std::vector<int64_t>({2688, 4096}), "o_proj maps 4096 back to 2688");
    check(find_spec(a5, "backbone.layers.5.mixer.k_proj.weight")->dims == std::vector<int64_t>({256, 2688}),
          "k_proj is [256, 2688] (2 KV heads)");

    const std::vector<TensorSpec> e6 = hf_block_tensors(6, WeightKind::MOE, cfg);
    check(e6.size() == 261, "an E block: the pre-norm, the router, 128 x 2 experts, the shared expert");
    check(find_spec(e6, "backbone.layers.6.mixer.gate.weight") &&
              find_spec(e6, "backbone.layers.6.mixer.gate.weight")->dims == std::vector<int64_t>({128, 2688}),
          "the router gate is [128, 2688]");
    check(find_spec(e6, "backbone.layers.6.mixer.gate.e_score_correction.bias") != nullptr,
          "the e_score_correction bias is present");
    check(find_spec(e6, "backbone.layers.6.mixer.experts.0.up_proj.weight") &&
              find_spec(e6, "backbone.layers.6.mixer.experts.0.down_proj.weight") &&
              find_spec(e6, "backbone.layers.6.mixer.experts.127.up_proj.weight") &&
              find_spec(e6, "backbone.layers.6.mixer.experts.127.down_proj.weight") != nullptr,
          "experts 0..127 each carry up_proj and down_proj");
    const TensorSpec* up = find_spec(e6, "backbone.layers.6.mixer.experts.0.up_proj.weight");
    check(up && up->dims == std::vector<int64_t>({1856, 2688}), "an expert up_proj is [1856, 2688]");
    const TensorSpec* sh = find_spec(e6, "backbone.layers.6.mixer.shared_experts.up_proj.weight");
    check(sh && sh->dims == std::vector<int64_t>({3712, 2688}), "the shared expert up_proj is [3712, 2688]");

    const std::vector<TensorSpec> glob = hf_global_tensors(cfg);
    check(glob.size() == 3, "3 global tensors");
    check(find_spec(glob, "backbone.embeddings.weight")->dims == std::vector<int64_t>({131072, 2688}),
          "backbone.embeddings.weight is [131072, 2688]");
    check(find_spec(glob, "backbone.norm_f.weight")->dims == std::vector<int64_t>({2688}), "backbone.norm_f.weight is [2688]");
    check(find_spec(glob, "lm_head.weight")->dims == std::vector<int64_t>({131072, 2688}),
          "lm_head.weight is [131072, 2688] (untied)");

    const std::vector<TensorSpec> table = expected_hf_tensors(cfg);
    const size_t required =
        (size_t)std::count_if(table.begin(), table.end(), [](const TensorSpec& t) { return !t.optional; });
    check(table.size() == 6267, "the table lists 6267 tensors with every optional bias (got " +
                                     std::to_string(table.size()) + ")");
    check(required == 6220, "6220 of them required (got " + std::to_string(required) + ")");
    check(expected_hf_tensor_count(cfg) == required, "the arithmetic count agrees with the table");

    std::vector<std::string> names;
    names.reserve(table.size());
    for (const TensorSpec& t : table) names.push_back(t.name);
    std::sort(names.begin(), names.end());
    check(std::adjacent_find(names.begin(), names.end()) == names.end(), "every name is unique");

    TensorReport rep = validate_tensor_set(table, table);
    check(rep.ok() && rep.matched == table.size(), "the table validates against itself (" + rep.summary() + ")");

    std::vector<TensorSpec> broken = table;
    broken.erase(broken.begin() + 100);  // some required tensor goes away
    rep = validate_tensor_set(table, broken);
    check(!rep.ok() && rep.missing.size() == 1 && rep.extra.empty(),
          "a dropped tensor is reported missing, nothing else");
    check(rep.missing[0] == table[(size_t)100].name, "the report names the dropped tensor");

    broken = table;
    find_spec(broken, "backbone.layers.0.mixer.in_proj.weight")->dims = {4096, 2688};  // a transposed or wrong in_proj
    rep = validate_tensor_set(table, broken);
    check(!rep.ok() && rep.shape_mismatch.size() == 1 && rep.extra.empty(),
          "a wrong shape is reported once (not again as extra)");
    check(rep.shape_mismatch[0].find("want 10304 x 2688, got 4096 x 2688") != std::string::npos,
          "the report carries both shapes: " + rep.shape_mismatch[0]);

    broken = table;
    TensorSpec bogus{"backbone.layers.0.mixer.horizon.weight", {2, 2}, false};
    broken.push_back(bogus);
    rep = validate_tensor_set(table, broken);
    check(!rep.ok() && rep.extra.size() == 1 && rep.extra[0] == bogus.name,
          "a foreign tensor is reported extra");

    // A bias a checkpoint may omit: gone is fine, wrong shape is not.
    std::vector<TensorSpec> no_bias;
    for (const TensorSpec& t : table)
        if (!t.optional) no_bias.push_back(t);
    rep = validate_tensor_set(table, no_bias);
    check(rep.ok(), "with every optional bias absent the table still validates (" + rep.summary() + ")");
    std::vector<TensorSpec> bad_bias = table;
    find_spec(bad_bias, "backbone.layers.0.mixer.conv1d.bias")->dims = {6143};
    rep = validate_tensor_set(table, bad_bias);
    check(!rep.ok() && rep.shape_mismatch.size() == 1, "an optional bias with a wrong shape is a hit");
    return true;
}

static bool test_gguf_names() {
    std::printf("c3_weights_spec_test: the GGUF names\n");
    C3WeightsConfig cfg;
    std::string err;
    if (!make_default_config(cfg, err)) return false;

    const std::vector<TensorSpec> m0 = gguf_block_tensors(0, WeightKind::MAMBA2, cfg);
    check(m0.size() == 9, "an M block: 8 required + the optional conv bias");
    check(find_spec(m0, "blk.0.attn_norm.weight") != nullptr, "the block pre-norm lands as blk.0.attn_norm.weight");
    check(find_spec(m0, "blk.0.ssm_in.weight")->dims == std::vector<int64_t>({2688, 10304}),
          "ssm_in is {2688, 10304} (ne order)");
    check(find_spec(m0, "blk.0.ssm_conv1d.weight")->dims == std::vector<int64_t>({4, 6144}),
          "ssm_conv1d is {4, 6144} (squeezed)");
    check(find_spec(m0, "blk.0.ssm_dt.bias") != nullptr, "mixer.dt_bias lands as blk.0.ssm_dt.bias");
    check(find_spec(m0, "blk.0.ssm_a")->dims == std::vector<int64_t>({1, 8192}),
          "ssm_a is {1, 8192} (-exp(A_log), one column)");
    check(find_spec(m0, "blk.0.ssm_d")->dims == std::vector<int64_t>({1, 64}), "ssm_d is {1, 64}");
    check(find_spec(m0, "blk.0.ssm_norm.weight")->dims == std::vector<int64_t>({512, 8}),
          "ssm_norm is {512, 8} (8 groups of 512)");
    check(find_spec(m0, "blk.0.ssm_out.weight")->dims == std::vector<int64_t>({4096, 2688}),
          "ssm_out is {4096, 2688}");

    const std::vector<TensorSpec> e6 = gguf_block_tensors(6, WeightKind::MOE, cfg);
    check(e6.size() == 7, "an E block: 7 tensors, the experts stacked");
    check(find_spec(e6, "blk.6.ffn_gate_inp.weight")->dims == std::vector<int64_t>({2688, 128}),
          "the router lands as ffn_gate_inp {2688, 128}");
    check(find_spec(e6, "blk.6.exp_probs_b.bias") != nullptr, "the e_score bias lands as exp_probs_b.bias");
    check(find_spec(e6, "blk.6.ffn_up_exps.weight")->dims == std::vector<int64_t>({2688, 1856, 128}),
          "the 128 up matrices stack into ffn_up_exps {2688, 1856, 128}");
    check(find_spec(e6, "blk.6.ffn_down_exps.weight")->dims == std::vector<int64_t>({1856, 2688, 128}),
          "the 128 down matrices stack into ffn_down_exps {1856, 2688, 128}");
    check(find_spec(e6, "blk.6.ffn_up_shexp.weight")->dims == std::vector<int64_t>({2688, 3712}),
          "the shared expert lands as ffn_up_shexp {2688, 3712}");

    const std::vector<TensorSpec> a5 = gguf_block_tensors(5, WeightKind::ATTENTION, cfg);
    check(find_spec(a5, "blk.5.attn_q.weight")->dims == std::vector<int64_t>({2688, 4096}) &&
              find_spec(a5, "blk.5.attn_k.weight")->dims == std::vector<int64_t>({2688, 256}) &&
              find_spec(a5, "blk.5.attn_output.weight")->dims == std::vector<int64_t>({4096, 2688}),
          "attention lands as attn_q / attn_k / attn_v / attn_output, unfused");

    const std::vector<TensorSpec> glob = gguf_global_tensors(cfg);
    check(find_spec(glob, "token_embd.weight")->dims == std::vector<int64_t>({2688, 131072}) &&
              find_spec(glob, "output_norm.weight")->dims == std::vector<int64_t>({2688}) &&
              find_spec(glob, "output.weight")->dims == std::vector<int64_t>({2688, 131072}),
          "token_embd / output_norm / output, the untied head included");

    const std::vector<TensorSpec> table = expected_gguf_tensors(cfg);
    const size_t required =
        (size_t)std::count_if(table.begin(), table.end(), [](const TensorSpec& t) { return !t.optional; });
    check(table.size() == 425, "the table lists 425 tensors with every optional bias (got " +
                                    std::to_string(table.size()) + ")");
    check(required == 378, "378 of them required (got " + std::to_string(required) + ")");
    check(expected_gguf_tensor_count(cfg) == required, "the arithmetic count agrees with the table");

    std::vector<std::string> names;
    names.reserve(table.size());
    for (const TensorSpec& t : table) names.push_back(t.name);
    std::sort(names.begin(), names.end());
    check(std::adjacent_find(names.begin(), names.end()) == names.end(), "every name is unique");

    TensorReport rep = validate_tensor_set(table, table);
    check(rep.ok() && rep.matched == table.size(), "the table validates against itself (" + rep.summary() + ")");

    std::vector<TensorSpec> dup = table;
    dup.push_back(dup.front());  // the same tensor twice
    rep = validate_tensor_set(table, dup);
    check(!rep.ok() && rep.duplicated.size() == 1, "a duplicated tensor is reported");

    // A fused-QKV export: blk.5's three attention weights collapsed into one attn_qkv tensor come out as one
    // missing and one extra.
    std::vector<TensorSpec> fused = table;
    fused.erase(std::remove_if(fused.begin(), fused.end(),
                               [](const TensorSpec& t) { return t.name == "blk.5.attn_q.weight"; }),
                fused.end());
    fused.push_back(TensorSpec{"blk.5.attn_qkv.weight", {2688, 4608}, false});
    rep = validate_tensor_set(table, fused);
    check(!rep.ok() && rep.missing.size() == 1 && rep.extra.size() == 1 &&
              rep.missing[0] == "blk.5.attn_q.weight" && rep.extra[0] == "blk.5.attn_qkv.weight",
          "a fused-QKV export shows up as missing attn_q + extra attn_qkv");
    return true;
}

static bool test_params() {
    std::printf("c3_weights_spec_test: the parameter sums\n");
    C3WeightsConfig cfg;
    std::string err;
    if (!make_default_config(cfg, err)) return false;

    const C3ParamBreakdown p = param_breakdown(cfg);
    check(p.routed_experts == 29'374'808'064LL,
          "routed experts: 23 x 128 x 2 x 1856 x 2688 = 29'374'808'064 (~29.4B)");
    check(p.router == 7'916'416LL, "the routers: 23 x (128 x 2688 + 128) = 7'916'416");
    check(p.shared_experts == 458'981'376LL, "shared experts: 23 x 2 x 3712 x 2688 = 458'981'376 (~0.46B)");
    check(p.mamba == 891'257'728LL, "the Mamba mixers: 23 x 38'750'336 = 891'257'728 (~0.9B)");
    check(p.attention == 140'378'112LL, "attention: 6 x 23'396'352 = 140'378'112 (~0.14B)");
    check(p.embed_lm_head == 704'643'072LL, "embeddings + lm_head: 2 x 131072 x 2688 = 704'643'072 (~0.70B)");
    check(p.norms == 142'464LL, "the norms: 52 x 2688 + 2688 = 142'464");
    check(p.total() == 31'578'127'232LL, "the total: 31'578'127'232 (~31.6B)");
    check(p.total() == p.routed_experts + p.router + p.shared_experts + p.mamba + p.attention + p.embed_lm_head +
                           p.norms,
          "the buckets sum to the total");

    const std::vector<ParamBucketCheck> buckets = param_bucket_checks(cfg);
    for (const ParamBucketCheck& c : buckets) {
        char line[160];
        std::snprintf(line, sizeof line, "%s: %lld in [%lld, %lld]", c.name, c.actual, c.target - c.tol,
                      c.target + c.tol);
        check(c.ok, line);
    }
    check(param_buckets_ok(cfg), "every bucket sits in its band");
    return true;
}

static bool test_metadata() {
    std::printf("c3_weights_spec_test: the GGUF metadata keys\n");
    C3WeightsConfig cfg;
    std::string err;
    if (!make_default_config(cfg, err)) return false;

    const std::vector<MetaExpectation> keys = expected_gguf_metadata(cfg);
    check(keys.size() == 16, "16 expected keys");
    check(std::any_of(keys.begin(), keys.end(),
                      [](const MetaExpectation& k) { return k.key == "general.architecture" && k.value == ARCH; }),
          "general.architecture is nemotron_h_moe");
    check(std::any_of(keys.begin(), keys.end(),
                      [](const MetaExpectation& k) { return k.key == "nemotron_h_moe.block_count" && k.value == "52"; }),
          "nemotron_h_moe.block_count is 52");
    check(std::any_of(keys.begin(), keys.end(),
                      [](const MetaExpectation& k) { return k.key == "nemotron_h_moe.expert_count" && k.value == "128"; }),
          "nemotron_h_moe.expert_count is 128");
    check(std::any_of(keys.begin(), keys.end(), [](const MetaExpectation& k) {
              return k.key == "nemotron_h_moe.ssm.state_size" && k.value == "128";
          }),
          "nemotron_h_moe.ssm.state_size is 128");

    std::map<std::string, std::string> good;
    for (const MetaExpectation& k : keys) good[k.key] = k.value;
    MetadataReport rep = validate_gguf_metadata(cfg, good);
    check(rep.ok(), "the expected metadata validates (" + rep.summary() + ")");

    good.erase("nemotron_h_moe.expert_used_count");
    rep = validate_gguf_metadata(cfg, good);
    check(!rep.ok() && rep.missing.size() == 1 && rep.missing[0] == "nemotron_h_moe.expert_used_count",
          "a dropped key is reported missing");

    good["nemotron_h_moe.vocab_size"] = "4096";
    good["nemotron_h_moe.expert_used_count"] = "6";
    rep = validate_gguf_metadata(cfg, good);
    check(!rep.ok() && rep.wrong.size() == 1 && rep.wrong[0].find("vocab_size") != std::string::npos,
          "a wrong value is reported");

    std::map<std::string, std::string> eps;
    for (const MetaExpectation& k : keys) eps[k.key] = k.value;
    eps["nemotron_h_moe.attention.layer_norm_epsilon"] = "1e-5";  // the other spelling
    rep = validate_gguf_metadata(cfg, eps);
    check(rep.ok(), "the epsilon compared parsed: 1e-5 and 1e-05 are the same");

    eps["general.size_label"] = "31B";  // an extra key in the file
    rep = validate_gguf_metadata(cfg, eps);
    check(rep.ok(), "extra keys in the file are fine");
    return true;
}

int main() {
    std::printf("c3_weights_spec_test\n");
    test_pattern();
    test_hf_names();
    test_gguf_names();
    test_params();
    test_metadata();
    std::printf("c3_weights_spec_test: %s (%d failure(s))\n", g_failures ? "FAIL" : "all checks passed", g_failures);
    return g_failures ? 1 : 0;
}
