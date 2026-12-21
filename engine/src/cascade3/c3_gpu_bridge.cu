// engine/src/cascade3/c3_gpu_bridge.cu - the bridge's forwarders (see c3_gpu_bridge.hpp for
// the interface and why it exists).
//
// nvcc compiles this file: only under __CUDACC__ does gpu/c3_gpu_engine.hpp declare
// C3GpuEngine, so these forwarders are the one place the C++-compiled engine binary touches
// the CUDA-side class.  The file defines no kernels and links nothing by itself: the binary
// links libc3_gpu_engine.a (the engine and, through its single-TU inclusion, the three
// sibling kernel families) beside this object, so no kernel definition is duplicated and
// the sibling c3_<name>_cuda libraries are never linked alongside it.
#include "c3_gpu_bridge.hpp"

#include <cuda_runtime.h>

namespace strata::cascade3::gpu::bridge {

// The handle's body: one engine, whole.  The engine frees everything it owns in destroy()
// (the destructor calls it); the caller's attachments are borrowed and stay the caller's.
struct C3GpuBridgeImpl {
    C3GpuEngine engine;
};

namespace {

C3GpuEngine& impl(C3GpuBridge b) { return static_cast<C3GpuBridgeImpl*>(b)->engine; }

// The weight mirrors are pointer-for-pointer identical to the CUDA-side structs (same
// field order, all-pointer members, same width), so the caller's arrays reinterpret
// instead of copying - the engine's borrowed pointers keep pointing at the caller's arrays.
static_assert(sizeof(BridgeMambaBlock) == sizeof(C3GpuMambaDeviceBlock) &&
                  alignof(BridgeMambaBlock) == alignof(C3GpuMambaDeviceBlock),
              "BridgeMambaBlock must mirror C3GpuMambaDeviceBlock exactly");
static_assert(sizeof(BridgeAttnBlock) == sizeof(C3GpuAttnDeviceBlock) &&
                  alignof(BridgeAttnBlock) == alignof(C3GpuAttnDeviceBlock),
              "BridgeAttnBlock must mirror C3GpuAttnDeviceBlock exactly");
static_assert(sizeof(BridgeMoeBlock) == sizeof(C3GpuMoeDeviceBlock) &&
                  alignof(BridgeMoeBlock) == alignof(C3GpuMoeDeviceBlock),
              "BridgeMoeBlock must mirror C3GpuMoeDeviceBlock exactly");
static_assert(sizeof(BridgeTrunkWeights) == sizeof(C3GpuTrunkDeviceWeights) &&
                  alignof(BridgeTrunkWeights) == alignof(C3GpuTrunkDeviceWeights),
              "BridgeTrunkWeights must mirror C3GpuTrunkDeviceWeights exactly");

}  // namespace

C3GpuBridge c3_gpu_bridge_init(const C3GpuConfig& cfg, int resident_expert_slots,
                               void* setup_stream, std::string& err) {
    auto* bridge = new C3GpuBridgeImpl();
    const cudaError_t rc = bridge->engine.init(cfg, resident_expert_slots,
                                               static_cast<cudaStream_t>(setup_stream), err);
    if (rc != cudaSuccess) {
        delete bridge;  // the engine destroyed itself on the failed init
        return nullptr;
    }
    return bridge;
}

void c3_gpu_bridge_destroy(C3GpuBridge engine) { delete static_cast<C3GpuBridgeImpl*>(engine); }

void c3_gpu_bridge_attach_weights(C3GpuBridge engine, const BridgeTrunkWeights& w) {
    if (engine == nullptr) return;
    C3GpuTrunkDeviceWeights tw;
    tw.embed = static_cast<const __nv_bfloat16*>(w.embed);
    tw.block_norms = static_cast<const float*>(w.block_norms);
    tw.final_norm = static_cast<const float*>(w.final_norm);
    tw.lm_head = static_cast<const __nv_bfloat16*>(w.lm_head);
    tw.mamba = reinterpret_cast<const C3GpuMambaDeviceBlock*>(w.mamba);
    tw.attn = reinterpret_cast<const C3GpuAttnDeviceBlock*>(w.attn);
    tw.moe = reinterpret_cast<const C3GpuMoeDeviceBlock*>(w.moe);
    impl(engine).attach_weights(tw);
}

uint8_t* c3_gpu_bridge_pinned_expert_bytes(C3GpuBridge engine, int gid) {
    return engine == nullptr ? nullptr : impl(engine).pinned_expert_bytes(gid);
}

size_t c3_gpu_bridge_expert_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_bytes();
}

int c3_gpu_bridge_total_experts(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_cache().total_experts();
}

int c3_gpu_bridge_resident_experts(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).expert_cache().resident_count();
}

int c3_gpu_bridge_pool_slots(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).pool_slots();
}

C3GpuPerfStats c3_gpu_bridge_perf_stats(C3GpuBridge engine) {
    return engine == nullptr ? C3GpuPerfStats{} : impl(engine).perf_stats();
}

void c3_gpu_bridge_reset_perf_stats(C3GpuBridge engine) {
    if (engine != nullptr) impl(engine).reset_perf_stats();
}

size_t c3_gpu_bridge_vram_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).vram_bytes_allocated();
}

size_t c3_gpu_bridge_pinned_bytes(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).pinned_bytes_allocated();
}

int c3_gpu_bridge_kv_pos(C3GpuBridge engine, int slot) {
    return engine == nullptr ? -1 : impl(engine).kv_pos(slot);
}

int c3_gpu_bridge_preload_expert_vram(C3GpuBridge engine, int gid, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(
        impl(engine).preload_expert_vram(gid, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_reset_slot(C3GpuBridge engine, int slot, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).reset_slot(slot, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_save_slot_states(C3GpuBridge engine, int slot, void* dst_conv, void* dst_ssm,
                                   void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).save_slot_states(
        slot, static_cast<float*>(dst_conv), static_cast<float*>(dst_ssm),
        static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_restore_slot_states(C3GpuBridge engine, int slot, const void* src_conv,
                                      const void* src_ssm, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).restore_slot_states(
        slot, static_cast<const float*>(src_conv), static_cast<const float*>(src_ssm),
        static_cast<cudaStream_t>(stream)));
}

void c3_gpu_bridge_set_kv_pos(C3GpuBridge engine, int slot, int pos) {
    if (engine == nullptr) return;
    impl(engine).set_kv_pos(slot, pos);
}

int c3_gpu_bridge_decode_step(C3GpuBridge engine, int slot, int token, int* out_token,
                              void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(
        impl(engine).decode_step(slot, token, out_token, static_cast<cudaStream_t>(stream), true));
}

int c3_gpu_bridge_decode_step_ex(C3GpuBridge engine, int slot, int token, int* out_token,
                                 void* stream, bool need_logits) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).decode_step(
        slot, token, out_token, static_cast<cudaStream_t>(stream), need_logits));
}

int c3_gpu_bridge_prefill_chunk(C3GpuBridge engine, int slot, const int* tokens, int n_tokens,
                                int* out_last_token, void* stream, bool need_logits) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).prefill_chunk(
        slot, tokens, n_tokens, out_last_token, need_logits, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_prefill_chunk_max(C3GpuBridge engine) {
    return engine == nullptr ? 0 : impl(engine).prefill_chunk_max();
}

int c3_gpu_bridge_debug_read_hidden(C3GpuBridge engine, int slot, float* host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(
        impl(engine).debug_read_hidden(slot, host, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_debug_read_states(C3GpuBridge engine, int slot, float* conv_host,
                                    float* ssm_host, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    return static_cast<int>(impl(engine).debug_read_states(
        slot, conv_host, ssm_host, static_cast<cudaStream_t>(stream)));
}

int c3_gpu_bridge_decode_step_sample(C3GpuBridge engine, int slot, int token, void* stream) {
    if (engine == nullptr) return cudaErrorInvalidValue;
    int unused = 0;  // the sampled path carries no pick out; the caller samples on the host
    return static_cast<int>(impl(engine).decode_step(
        slot, token, &unused, static_cast<cudaStream_t>(stream), true, true));
}

const float* c3_gpu_bridge_host_logits(C3GpuBridge engine) {
    return engine == nullptr ? nullptr : impl(engine).host_logits();
}

}  // namespace strata::cascade3::gpu::bridge
