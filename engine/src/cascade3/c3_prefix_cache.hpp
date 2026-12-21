// engine/src/cascade3/c3_prefix_cache.hpp - the per-slot prompt-prefix checkpoint: the pure
// decision logic both serve engines share (c3_main.cpp's CpuEngine and GpuEngine), plus the
// Mamba-2 layer save/restore helpers the CPU engine and the equivalence test use.
//
// Why the exact-prefix rule: a Mamba-2 slot's conv/SSM state is the recurrence's result after
// every token fed so far, so a snapshot is only ever valid at exactly the boundary it was taken
// at.  Rewinding kv_pos to an interior common prefix would pair a correct attention prefix with
// a wrong Mamba-2 state - the cache therefore reuses state only when the new prompt strictly
// extends the checkpointed tokens, and prefills everything after that boundary.
#pragma once

#include <cstddef>
#include <cstring>
#include <vector>

#include "mamba2/c3_mamba2_ref.hpp"  // C3Mamba2States and the per-slot state sizes

namespace strata::cascade3 {

// One slot's checkpoint, saved right after the slot's prefill completes: the prompt's token ids
// and the KV position the prefill reached.  The Mamba-2 floats the position belongs to live in
// the engine's own checkpoint buffers (host vectors on the CPU path, device bytes behind the
// bridge's save/restore calls on the CUDA path); this struct is the bookkeeping that says when
// those bytes may be restored.
struct C3PrefixCheckpoint {
    bool valid = false;
    std::vector<int> tokens;  // the checkpointed prompt, the token ids as they were fed
    int kv_pos = 0;           // the KV position after those tokens (tokens.size() when saved)
};

// Longest common prefix length of two token id sequences.
inline size_t c3_prefix_lcp(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    size_t i = 0;
    for (; i < n && a[i] == b[i]; ++i) {}
    return i;
}

// The hit test.  Reuse is only sound when the new prompt is a strict extension of the
// checkpointed tokens: the snapshot's states and kv_pos belong to exactly that boundary, and at
// least one token must remain to feed so the request's next_id is computed fresh.  On hit,
// *reuse_len is the number of tokens the engine may skip (the checkpoint's kv_pos); every other
// shape - a shorter prompt, a divergence anywhere in the prefix, an equal-length repeat, a stale
// checkpoint - is a miss and the caller prefills from 0.
inline bool c3_prefix_cache_hit(const C3PrefixCheckpoint& ck, const std::vector<int>& prompt,
                                size_t& reuse_len) {
    if (!ck.valid || prompt.size() <= ck.tokens.size()) return false;
    if (std::memcmp(prompt.data(), ck.tokens.data(), ck.tokens.size() * sizeof(int)) != 0)
        return false;
    reuse_len = ck.tokens.size();
    return true;
}

// ---- one Mamba-2 layer's snapshot of one slot ------------------------------------
//
// Plain float copies: kConvStatePerSlot + kSsmStatePerSlot floats per (layer, slot).  The
// per-slot checkpoint buffers are caller-owned and layer-major - layer li's conv window at
// [li * kConvStatePerSlot] and SSM state at [li * kSsmStatePerSlot] - so a whole slot's
// checkpoint (23 layers, the plan's MAMBA2_STATE_BYTES_PER_SLOT) is one buffer pair, and these
// two calls are its per-layer inner loop.

inline void c3_mamba2_layer_save(const C3Mamba2States& states, int slot, float* conv_dst,
                                 float* ssm_dst) {
    std::memcpy(conv_dst, states.conv(slot), C3Mamba2Dims::kConvStatePerSlot * sizeof(float));
    std::memcpy(ssm_dst, states.ssm(slot), C3Mamba2Dims::kSsmStatePerSlot * sizeof(float));
}

inline void c3_mamba2_layer_restore(C3Mamba2States& states, int slot, const float* conv_src,
                                    const float* ssm_src) {
    std::memcpy(states.conv(slot), conv_src, C3Mamba2Dims::kConvStatePerSlot * sizeof(float));
    std::memcpy(states.ssm(slot), ssm_src, C3Mamba2Dims::kSsmStatePerSlot * sizeof(float));
}

}  // namespace strata::cascade3
