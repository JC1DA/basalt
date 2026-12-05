// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
//
// Below sm_89 (an Ampere main card) `cvt.rn.f16x2.*` does not exist either.  There every code decodes to f32 by integer
// arithmetic and rounds once to bf16.  That rounding is exact: an E4M3 value carries four significant bits, an E2M1 code
// two, and an E2M1 code times its UE4M3 scale five, all of which bf16 holds.  A code's one rounding is therefore the
// value itself, so the bits are the `cvt` routes' - a NaN excepted, which decodes to a quiet NaN of the same sign (the
// one input whose payload the routes can disagree on, and no weight ever holds one).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

// Two different thresholds.  Below sm_89 there is no `cvt` of a narrow code to f16 either, so the bf16x2 routes decode
// through f32 themselves; below sm_120 there are no block-scaled FP4 or FP8 tensor cores, and the BF16 replacement of
// those instructions (prefill/fp4_bf16_mma.cuh) scales its operands with the very same decoders.
// The guard also holds when no device architecture is defined at all (the host pass of a translation unit), because
// pre-Blackwell device code that calls these is parsed there too.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
#define BASALT_NARROW_HAVE_F32_DECODE 1
#else
#define BASALT_NARROW_HAVE_F32_DECODE 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#define BASALT_NARROW_DECODE_F32 1
#else
#define BASALT_NARROW_DECODE_F32 0
#endif

namespace basalt::kernels {

#if BASALT_NARROW_HAVE_F32_DECODE
/// two f32 as bf16x2 (the low half from `lo`)
__device__ __forceinline__ unsigned bf16x2_of(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

/// one E4M3 byte as f32 (exact); `signed_codes` clears the sign for a UE4M3 scale, which has none
__device__ __forceinline__ float e4m3_f32(unsigned b, bool signed_codes) {
    const unsigned s = signed_codes ? (b & 0x80u) : 0u, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return __uint_as_float((s << 24) | 0x7FC00000u);   // NaN: E4M3 has no infinity
    if (e != 0u) return __uint_as_float((s << 24) | ((120u + e) << 23) | (m << 20));
    if (!m) return __uint_as_float(s << 24);
    const unsigned k = m >= 4u ? 2u : (m >= 2u ? 1u : 0u);   // a subnormal m * 2^-9, m in 1..7: k = floor(log2 m)
    return __uint_as_float((s << 24) | ((118u + k) << 23) | ((m - (1u << k)) << (23u - k)));
}

/// one E2M1 nibble as f32 (exact): 0, +-0.5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float e2m1_f32(unsigned n) {
    const unsigned s = (n >> 3) & 1u, e = (n >> 1) & 3u, m = n & 1u;
    if (!e) return __uint_as_float((s << 31) | (m ? (126u << 23) : 0u));   // zero, or +-0.5
    return __uint_as_float((s << 31) | ((126u + e) << 23) | (m << 22));
}
#endif

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
#if BASALT_NARROW_DECODE_F32
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xFFu;
        h[i] = bf16x2_of(e2m1_f32(b & 0xFu), e2m1_f32(b >> 4));
    }
    return;
#else
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
#endif
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_NARROW_DECODE_F32
    return bf16x2_of(e4m3_f32(x & 0xFFu, true), e4m3_f32((x >> 8) & 0xFFu, true));
#elif BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_NARROW_DECODE_F32
    // the same halves: mul.rn.bf16x2 takes sc's low half for each pair's low code and its high half for the high one
    const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&sc);
    const float sl = __bfloat162float(__low2bfloat16(s2)), sh = __bfloat162float(__high2bfloat16(s2));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xFFu;
        h[i] = bf16x2_of(__fmul_rn(e2m1_f32(b & 0xFu), sl), __fmul_rn(e2m1_f32(b >> 4), sh));
    }
#elif BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#endif
}

}  // namespace basalt::kernels
