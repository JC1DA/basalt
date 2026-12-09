#pragma once
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets.  Where they do (a Blackwell build, which is what names BASALT_CUDA_ARCH_A's 'a' suffix) the
// intrinsic below compiles to them; below it, an older build - sm_80 among them - takes CUDA's own exact emulation of
// the same conversions, so every caller's codes widen to the same FP16 values on every card.  The emulation is integer
// arithmetic only: it stays one __CUDA_ARCH__ test inside <cuda_fp8.h>, so no translation unit here hands the assembler
// an instruction its target does not have.

#include <cstdint>

#include <cuda_fp4.h>   // __nv_cvt_fp4x2_to_halfraw2: the instruction on a family-specific target, its emulation else

#include "basalt/core/cuda_cc.hpp"   // BASALT_CUDA_CC: which compute capability this build is for

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if BASALT_CUDA_CC >= 120
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    // one __nv_cvt_fp4x2_to_halfraw2 per byte, the byte's low nibble as the pair's low half and its high nibble as the
    // high one: the registers the instruction's d[j] would hold, byte for byte, zero and negative zero included
    const uint32_t b[4] = {w & 0xFFu, (w >> 8) & 0xFFu, (w >> 16) & 0xFFu, w >> 24};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2_raw p = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) b[j], __NV_E2M1);
        d[j] = (uint32_t) p.x | ((uint32_t) p.y << 16);
    }
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
}

}  // namespace basalt::kernels
