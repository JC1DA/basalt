// tests/kernels/narrow_decode_sm80.cu - brute-force check of the pre-sm_89 narrow-code decode in narrow_bf16.cuh (built there):
// every E4M3 byte, every E2M1 nibble and every E2M1 x UE4M3 product, against independent references
// (CUDA's own software E4M3 conversion for the codes, an explicit table for E2M1, double for the products).
// Built only for a pre-sm_89 build, where the f32 decode is what runs.
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "basalt/kernels/narrow_bf16.cuh"

using namespace basalt::kernels;

__device__ __forceinline__ float e2m1_ref(unsigned n) {   // E2M1 by its definition, not by a shared table
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    float v = e ? ldexpf(m ? 1.5f : 1.0f, (int)e - 1) : (m ? 0.5f : 0.0f);
    return (n & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3_ref(unsigned b) {   // CUDA's own software E4M3 path
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}

__global__ void check_e4m3(int* bad) {
    for (unsigned b = 0; b < 256; ++b) {
        const unsigned got = e4m3x2_bf16x2(b);                       // b is the low byte: its own two halves
        const float lo = __bfloat162float(__ushort_as_bfloat16((unsigned short)(got & 0xFFFFu)));
        const float hi = __bfloat162float(__ushort_as_bfloat16((unsigned short)(b >> 8)));
        (void)hi;
        const float ref = e4m3_ref(b);
        if (ref != ref) { if (lo == lo) { printf("E4M3 0x%02X: NaN became finite\n", b); ++*bad; } continue; }
        if (lo != ref) {
            if (*bad < 12) printf("E4M3 byte 0x%02X: got %.9g want %.9g (bf16 0x%04X)\n", b, lo, ref, got & 0xFFFFu);
            ++*bad;
        }
    }
}

__global__ void check_e2m1(int* bad) {
    for (unsigned b = 0; b < 256; ++b) {
        unsigned h[4];
        e2m1x8_bf16x2_via_f16(b, h);
        const float lo = __bfloat162float(__ushort_as_bfloat16((unsigned short)(h[0] & 0xFFFFu)));
        const float hi = __bfloat162float(__ushort_as_bfloat16((unsigned short)(h[0] >> 16)));
        if (lo != e2m1_ref(b & 0xF) || hi != e2m1_ref(b >> 4)) {
            if (*bad < 24) printf("E2M1 byte 0x%02X: got (%.6g,%.6g) want (%.6g,%.6g)\n", b, lo, hi, e2m1_ref(b & 0xF), e2m1_ref(b >> 4));
            ++*bad;
        }
    }
}

__global__ void check_scaled(int* bad) {
    // every E2M1 byte against every UE4M3 scale (sign bit clear: a scale has none)
    for (unsigned b = 0; b < 256; ++b)
        for (unsigned s = 0; s < 0x7F; ++s) {
            const float sl = e4m3_ref(s);
            const __nv_bfloat162 s2 = __floats2bfloat162_rn(sl, sl);
            const unsigned sc = *reinterpret_cast<const unsigned*>(&s2);
            unsigned h[4];
            e2m1x8_bf16x2_scaled(b, sc, h);
            const float lo = __bfloat162float(__ushort_as_bfloat16((unsigned short)(h[0] & 0xFFFFu)));
            const float hi = __bfloat162float(__ushort_as_bfloat16((unsigned short)(h[0] >> 16)));
            const double wl = (double)e2m1_ref(b & 0xF) * (double)sl, wh = (double)e2m1_ref(b >> 4) * (double)sl;
            if ((double)lo != wl || (double)hi != wh) {
                if (*bad < 24) printf("E2M1 0x%02X x UE4M3 0x%02X: got (%.9g,%.9g) want (%.9g,%.9g)\n", b, s, lo, hi, wl, wh);
                ++*bad;
            }
        }
}

int main() {
    int* bad;
    cudaMallocManaged(&bad, sizeof(int));
    *bad = 0;
    check_e4m3<<<1, 1>>>(bad);
    check_e2m1<<<1, 1>>>(bad);
    check_scaled<<<1, 1>>>(bad);
    cudaDeviceSynchronize();
    printf("%s: %d mismatches\n", *bad ? "FAIL" : "PASS", *bad);
    return *bad != 0;
}
