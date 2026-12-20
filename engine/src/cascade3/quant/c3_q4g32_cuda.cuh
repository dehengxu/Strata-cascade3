// engine/src/cascade3/quant/c3_q4g32_cuda.cuh - the Cascade-3 Q4G32 GEMV on the GPU: one
// warp per output row, reading the packed Q4G32 bytes straight out of VRAM. Plain CUDA, no
// library GEMM, no engine code, no third-party code.
//
// The kernel transcribes the math of c3_q4g32.hpp step for step (the CPU file owns the
// format and the spec; geometry is cols, which must satisfy c3_q4g32_cols_ok). The FP32
// addition orders differ from the CPU's - a lane sums its own columns first and a warp
// reduction folds the 32 lane sums - so the kernel is not bitwise-equal to the CPU reference;
// the CPU file is the spec, this file is the GPU shape of the same math, and the engine
// tickets check the two against each other on the GPU.
//
// The mapping (G = 32 = the warp size): a warp walks its row group by group. In group g,
// lane l owns column 32*g + l - its nibble sits (lo = even column, hi = odd column) in byte
// g*18 + 2 + l/2 - and contributes fmaf(q * scale, x, acc) with x[32*g + l]. Every lane
// reads one packed byte per group (neighbours share the byte, one coalesced fetch), the
// scale is decoded once by lane 0 and broadcast with __shfl_sync, and the 32 lane sums fold
// to lane 0 with __shfl_down_sync in the fixed 16/8/4/2/1 order - the same order every
// launch, so GPU results stay comparable across runs. No temporary dequant buffer: the
// packed bytes are the only weight traffic.
//
// Stream rules (the point of this file): the kernel launch is bound to the cudaStream_t
// argument. No default stream, no cudaDeviceSynchronize, no stream created or destroyed
// here: the caller owns the stream and the ordering, and the launcher returns cudaError_t
// instead of throwing or exiting.
//
// Inclusion rules: this is a CUDA-only header (never include it from CPU code). The kernel
// and host-function definitions sit under C3_Q4G32_CUDA_IMPLEMENTATION so the header can be
// included by any .cu without duplicate symbols; exactly one translation unit defines the
// macro before the include - that is c3_q4g32_cuda.cu in this directory.
//
// Buffers (all device-resident, caller-owned; the launcher never allocates and never syncs):
//   packed  [n_rows * row_bytes(cols)] the pack's Q4G32 tensor bytes, rows back to back
//           (as written by c3_quantize; the caller maps the entry's data_offset + data_bytes)
//   x       [cols]  the input vector
//   out     [n_rows] one dot product per row
#pragma once

#include "c3_q4g32.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::cascade3 {
namespace quant {

// --- device helpers (inline, safe to use from any .cu) ---

// The two's-complement INT4 q of a 4-bit nibble: (nib ^ 8) - 8 sign-extends it
// (0x9 -> -7, 0xF -> -1, 0x0 -> -8, 0x7 -> +7).
__device__ __forceinline__ int c3_q4g32_nibble_q(unsigned nib) {
    return static_cast<int>(nib ^ 8u) - 8;
}

// The exact float of a little-endian FP16 scale held in two bytes - the device twin of
// c3_fp16_unpack (same case structure, exact widening of every bit pattern).
__device__ __forceinline__ float c3_q4g32_f16_le_to_f32(const uint8_t* p) {
    const unsigned h = static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8);
    const unsigned sign = (h & 0x8000u) << 16;
    const unsigned e = (h >> 10) & 0x1Fu;
    const unsigned m = h & 0x03FFu;
    if (e == 0u) {  // +-0 / subnormal: value = m * 2^-24 = (1 + frac) * 2^(k - 1 - 24)
        if (m == 0u) return __uint_as_float(sign);
        const unsigned k = 32u - static_cast<unsigned>(__clz(m));  // m's bit count, 1..10
        return __uint_as_float(sign | ((k + 102u) << 23) | ((m - (1u << (k - 1))) << (24 - k)));
    }
    if (e == 31u) return __uint_as_float(sign | 0x7F800000u | (m << 13));  // +-inf / NaN
    return __uint_as_float(sign | ((e + 112u) << 23) | (m << 13));         // e - 15 + 127
}

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_Q4G32_CUDA_CHECK
#define C3_Q4G32_CUDA_CHECK(call)                                          \
    do {                                                                   \
        const cudaError_t c3_q4g32_check_rc_ = (call);                     \
        if (c3_q4g32_check_rc_ != cudaSuccess) return c3_q4g32_check_rc_;  \
    } while (0)
#endif

// --- kernel (declaration; the definition sits under C3_Q4G32_CUDA_IMPLEMENTATION below) ---

// out[row] = dot(packed_row, x): one warp per row, the packed bytes straight from VRAM.
// blockDim.x must be a multiple of 32 (the launcher uses 256 = 8 rows per block); cols must
// satisfy c3_q4g32_cols_ok (the launcher checks).
__global__ void c3_q4g32_gemv_kernel(const uint8_t* packed, const float* x, float* out, int cols,
                                     int n_rows);

// --- host launcher (the definition sits under C3_Q4G32_CUDA_IMPLEMENTATION below) ---

// One Q4G32 GEMV out[n_rows] = Packed[n_rows x cols] @ x[cols], on stream. cudaErrorInvalidValue
// for a null pointer among the required ones, a non-positive n_rows, or a cols the group
// format does not apply to. No sync: the caller reads the results through its own stream
// ordering.
cudaError_t c3_q4g32_cuda_gemv(const uint8_t* d_packed, const float* d_x, float* d_out, int cols,
                               int n_rows, cudaStream_t stream);

#ifdef C3_Q4G32_CUDA_IMPLEMENTATION

__global__ void c3_q4g32_gemv_kernel(const uint8_t* packed, const float* x, float* out, int cols,
                                     int n_rows) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int row = static_cast<int>(blockIdx.x) * warps_per_block +
                    static_cast<int>(threadIdx.x >> 5);
    if (row >= n_rows) return;

    const int gmax = cols / kC3Q4GroupSize;  // the launcher checked cols % 32 == 0
    const uint8_t* prow = packed + static_cast<size_t>(row) *
                                       (static_cast<size_t>(gmax) * kC3Q4GroupBytes);
    float acc = 0.0f;
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = prow + static_cast<size_t>(g) * kC3Q4GroupBytes;
        float s = 0.0f;
        if (lane == 0) s = c3_q4g32_f16_le_to_f32(grp);  // the group's FP16 scale, 2 bytes LE
        s = __shfl_sync(0xFFFFFFFFu, s, 0);              // one decode, every lane uses it
        const unsigned byte = grp[2 + (lane >> 1)];      // byte k holds columns 2k and 2k+1
        const unsigned nib = (byte >> ((lane & 1u) << 2)) & 0xFu;  // lo = even, hi = odd
        const int q = c3_q4g32_nibble_q(nib);
        const float xc = x[static_cast<size_t>(g) * kC3Q4GroupSize + lane];
        acc = fmaf(static_cast<float>(q) * s, xc, acc);
    }
    // fold the 32 lane sums into lane 0, always in this order (deterministic across launches)
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) out[row] = acc;
}

cudaError_t c3_q4g32_cuda_gemv(const uint8_t* d_packed, const float* d_x, float* d_out, int cols,
                               int n_rows, cudaStream_t stream) {
    if (d_packed == nullptr || d_x == nullptr || d_out == nullptr) return cudaErrorInvalidValue;
    if (n_rows <= 0 || !c3_q4g32_cols_ok(cols)) return cudaErrorInvalidValue;
    const int block = 256;  // 8 warps = 8 rows per block
    const unsigned grid = static_cast<unsigned>((n_rows + (block / 32) - 1) / (block / 32));
    c3_q4g32_gemv_kernel<<<dim3(grid), dim3(static_cast<unsigned>(block)), 0, stream>>>(
        d_packed, d_x, d_out, cols, n_rows);
    return cudaGetLastError();
}

#endif  // C3_Q4G32_CUDA_IMPLEMENTATION

}  // namespace quant
}  // namespace strata::cascade3
