// src/prefill/fp4_bf16_mma.cuh - the NVFP4 block-scaled product on the BF16 tensor cores of a build with no FP4
// tensor cores (compute capability below 12.0).  Device code only (no kernel): include from a .cu.
//
// Blackwell multiplies a 64-value k step of E2M1 codes carrying a UE4M3 scale per 16 values with
// `mma...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`.  Here that instruction becomes four scale-aligned
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, one per 16-value block, in ascending block order: the D
// fragment layout is the same for m16n8k16 and m16n8k64, so the caller's accumulators and its epilogue do not change,
// and every operand is the code times its own scale before the multiply.  That product is exact in BF16 - a code has
// two significant bits and a UE4M3 scale four, so their product has six against BF16's eight - which is why no operand
// is rounded twice and why one row's result does not depend on the tokens or the column tiles beside it.
//
// Both operands come out of the planes the caller already stages, so no fragment has to be re-shuffled: a thread takes
// the (row, column) elements its BF16 fragment owns straight out of shared memory.  In a plane's 16-value block the
// value v sits in the low nibble of byte v & 7 and the value v + 8 in the high nibble of that same byte (the quantizer's
// layout, the same for activations and weights), so the four values one thread owns of one block - 2c, 2c+1, 2c+8 and
// 2c+9 - live in the two adjacent bytes 2c and 2c+1, and one 16-bit load covers them.  Every swizzle the callers apply
// permutes whole 16-byte chunks and leaves the offset inside one, so the pair stays together.
//
// The scale byte follows the Blackwell path's rule: bit 7 is ignored and 0x7F (E4M3's NaN, which the hardware's block
// scale treats as no scale) is taken as zero.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "basalt/kernels/narrow_bf16.cuh"

namespace basalt::prefill {

// The codes reach BF16 through the f32 decode of narrow_bf16.cuh, so this product exists exactly where that decode does.
#if BASALT_NARROW_HAVE_F32_DECODE

/// An E2M1 nibble as a magnitude: the low three bits are exponent and mantissa, bit 3 is the sign.
__device__ __forceinline__ float f4_mag(unsigned nib) {
    const unsigned m = nib & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}

/// one E2M1 nibble times a scale already decoded to f32
__device__ __forceinline__ float f4_val(unsigned nib, float scale) {
    const float v = f4_mag(nib) * scale;
    return (nib & 8u) ? -v : v;
}

/// a plane's UE4M3 scale byte as f32, on the Blackwell path's rule above
__device__ __forceinline__ float f4_scale_f32(unsigned scale_byte) {
    const unsigned b = scale_byte & 0x7Fu;
    return b == 0x7Fu ? 0.0f : kernels::e4m3_f32(b, false);
}

/// The two BF16 pairs of one thread's 16-bit slice of a plane row: `pair`'s low byte holds this thread's values 2c and
/// 2c+8, its high byte 2c+1 and 2c+9, so `cols_low` is (2c, 2c+1) and `cols_high` (2c+8, 2c+9) - the first and the third
/// register pair of an m16n8k16 A fragment, and the two of a B fragment.  Each code is scaled here, exactly.
__device__ __forceinline__ void f4_pair_scaled(unsigned pair, unsigned scale_byte, unsigned& cols_low, unsigned& cols_high) {
    const float s = f4_scale_f32(scale_byte);
    const unsigned b0 = pair & 0xFFu, b1 = pair >> 8;
    cols_low = kernels::bf16x2_of(f4_val(b0 & 0xFu, s), f4_val(b1 & 0xFu, s));
    cols_high = kernels::bf16x2_of(f4_val(b0 >> 4, s), f4_val(b1 >> 4, s));
}

/// One f32 as an E2M1 code with `cvt.rn.satfinite.e2m1x2.f32`'s rule, which a build with no FP4 hardware has no
/// instruction for: round to nearest, ties to the even mantissa (so 0.25 to 0, 0.75 and 1.25 to 1, 1.75 and 2.5 to 2,
/// 3.5 and 5 to 4), and a magnitude past 6 to 6.  E2M1 has no NaN encoding, so NaN takes the saturating rule's largest.
__device__ __forceinline__ unsigned f4_encode(float x) {
    if (!(x == x)) return 7u;
    const unsigned s = (__float_as_uint(x) >> 31) << 3;
    const float a = fabsf(x);
    unsigned c;
    if (a <= 0.25f) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return s | c;
}

/// The byte of two codes: the low nibble from `lo`, the high nibble from `hi` - the sub-block packing's order, value v
/// in the low nibble of its byte and v + 8 in the high one.
__device__ __forceinline__ unsigned short f4x2_bytes(float lo, float hi) {
    return (unsigned short) (f4_encode(lo) | (f4_encode(hi) << 4));
}

/// c += A (16 tokens x 16 values, BF16) * B (16 x 8 weight rows, BF16): the same accumulator registers as the FP4
/// instruction's, so a caller that built a 64-value step out of four of these leaves its epilogue untouched.
__device__ __forceinline__ void mma_bf16_k16(float* c, const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/// A's four registers of one 16-value block: `row_lo` and `row_hi` are the fragment's two rows (the group's row and that
/// row + 8), `pair_lo`/`pair_hi` the caller's 16-bit slices of them and `scale_lo`/`scale_hi` those rows' scale byte of
/// this block.
__device__ __forceinline__ void f4_a_frag(unsigned pair_lo, unsigned pair_hi, unsigned scale_lo, unsigned scale_hi,
                                          unsigned (&a)[4]) {
    unsigned lo, hi;
    f4_pair_scaled(pair_lo, scale_lo, lo, hi);
    a[0] = lo;
    a[2] = hi;
    f4_pair_scaled(pair_hi, scale_hi, lo, hi);
    a[1] = lo;
    a[3] = hi;
}

#endif  // BASALT_NARROW_HAVE_F32_DECODE
}  // namespace basalt::prefill
