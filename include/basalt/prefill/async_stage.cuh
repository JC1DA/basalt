// include/basalt/prefill/async_stage.cuh - what a warp-specialized int8 tensor-core pipeline needs on a card with no
// tensor copies (prefill/i8_gemm.cu, prefill/q8_gemm.cu): the stage's tile arrives through async copies issued by the
// pipeline's staging threads instead of one bulk tensor copy, so the stage's barrier counts those threads' arrivals
// where the tensor copy's counted bytes, and its wait carries no suspend hint. The shared layout, the fragments and the
// epilogue are the tensor copy's, so the products' bits are too. No kernel here.
#pragma once

#include <cstdint>

#include "basalt/core/cuda_cc.hpp"

namespace basalt::prefill::async_stage {

/// Whether this build stages a pipeline's stages with async copies: the card has cp.async but no tensor copies, so a
/// warp-specialized int8 GEMM runs on copies rather than on the bulk tensor copy and its transaction-counted barriers.
inline constexpr bool kStaging = BASALT_CUDA_CC >= 80 && BASALT_CUDA_CC < 90;

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

/// The barrier's phase, waited on by whoever needs the stage. The wait's suspend hint is a newer instruction, so this
/// build spins on the test form: the ring's phases are the same either way.
__device__ __forceinline__ void wait(unsigned long long* bar, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.test_wait.parity.shared::cta.b64 d, [%0], %1;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(bar)), "r"(phase)
                 : "memory");
}

/// Arrive once every async copy this thread issued has landed (the copies, not the thread, set the barrier going).
__device__ __forceinline__ void copies_arrive(unsigned long long* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(bar)) : "memory");
}

/// 16 bytes of a plane into shared memory, no L1 allocation (a stage's bytes are read once and streamed past).
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}

/// The rows [row0, row0 + ROWS) x [k0, k0 + runs * 16) of a plane of `rows` rows `ld` bytes apart into the swizzled
/// tile a consumer's fragments read: one 16-byte run a thread's turn, `GROUP` threads a group, so every run of the tile
/// is issued once and the runs of one row fall in distinct 16-byte banks. The tile's rows past the plane's are skipped
/// (the tensor copy fills them with zeros; a consumer's fragments of them are scaled by zero), and the runs of a last,
/// short K tile past the plane's columns likewise. Both clamp to addresses that exist. `tid` is this thread's place in
/// the group; the plane's row distance is a multiple of BK and `runs` <= BK / 16, which every caller's shape check
/// enforces.
template <int BK, int ROWS, int GROUP>
__device__ __forceinline__ void tile(void* dst, const void* plane, int64_t ld, int64_t rows, int row0, int k0, int runs,
                                     int tid) {
    static_assert(BK % 16 == 0 && GROUP % (BK / 16) == 0, "a group holds whole rows of runs");
    static_assert(ROWS % (GROUP / (BK / 16)) == 0, "whole turns of the group a tile");
    constexpr int RUNS = BK / 16;      // the runs a whole tile row holds
    constexpr int RSTEP = GROUP / RUNS;   // the tile rows one turn of the group covers
    const int8_t* src = static_cast<const int8_t*>(plane);
    unsigned char* d = static_cast<unsigned char*>(dst);
    const int r0 = tid / RUNS, c = tid % RUNS;
    const int64_t k = k0 + (int64_t)c * 16;
    const bool in_c = c < runs;
#pragma unroll 4
    for (int s = 0; s < ROWS / RSTEP; ++s) {
        const int r = r0 + s * RSTEP;
        const int64_t gr = (int64_t)row0 + r;
        if (gr >= rows || !in_c) continue;
        cp16(d + r * BK + ((c ^ (r & 7)) << 4), src + gr * ld + k);
    }
}

}  // namespace basalt::prefill::async_stage
