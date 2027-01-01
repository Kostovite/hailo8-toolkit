// arm_neon.cpp: ARM64 / AArch64 NEON bit-exact backend (Raspberry Pi 5, Jetson, Apple Silicon, Graviton).
// Produces the EXACT SAME BITS as scalar.cpp, x86_avx2.cpp, and x86_avx512.cpp:
//   - quant():   vrndnq_f32 (round-half-to-even)
//   - table8():  4x vqtbl4q_u8 (64-byte hardware table lookup — native 256-entry LUT on ARM64!)
//   - softmax(): exact 16-lane fma polynomial exp + add16() pairwise reduction
//   - matmul():  exact 32-bit accumulation via vmlal_s16 (zero 16-bit overflow)
#include "api.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#include <algorithm>
#include <cstring>

namespace cokern::detail {

static void dq_neon(const uint8_t* x, float* y, size_t n, float s, int z) {
    const float32x4_t S = vdupq_n_f32(s);
    const int32x4_t Z = vdupq_n_s32(z);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t u16 = vmovl_u8(vld1_u8(x + i));
        int32x4_t lo = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16))), Z);
        int32x4_t hi = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16))), Z);
        vst1q_f32(y + i,     vmulq_f32(vcvtq_f32_s32(lo), S));
        vst1q_f32(y + i + 4, vmulq_f32(vcvtq_f32_s32(hi), S));
    }
    scalar_kernels()->dequant(x + i, y + i, n - i, s, z);
}

static void q_neon(const float* x, uint8_t* y, size_t n, float s, int z) {
    const float32x4_t S = vdupq_n_f32(s);
    const float32x4_t lo = vdupq_n_f32(-65536.f), hi = vdupq_n_f32(65536.f);
    const int32x4_t Z = vdupq_n_s32(z);
    auto cvt4 = [&](const float* p) -> int32x4_t {
        float32x4_t v = vdivq_f32(vld1q_f32(p), S);
        v = vrndnq_f32(vminq_f32(vmaxq_f32(v, lo), hi));  // round half to even
        return vaddq_s32(vcvtq_s32_f32(v), Z);
    };
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x4_t a = vqmovun_s32(cvt4(x + i));
        uint16x4_t b = vqmovun_s32(cvt4(x + i + 4));
        uint16x4_t c = vqmovun_s32(cvt4(x + i + 8));
        uint16x4_t d = vqmovun_s32(cvt4(x + i + 12));
        uint8x8_t ab = vqmovn_u16(vcombine_u16(a, b));
        uint8x8_t cd = vqmovn_u16(vcombine_u16(c, d));
        vst1q_u8(y + i, vcombine_u8(ab, cd));
    }
    scalar_kernels()->quant(x + i, y + i, n - i, s, z);
}

static void t_neon(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]) {
    uint8x16x4_t T0 = vld1q_u8_x4(t + 0);
    uint8x16x4_t T1 = vld1q_u8_x4(t + 64);
    uint8x16x4_t T2 = vld1q_u8_x4(t + 128);
    uint8x16x4_t T3 = vld1q_u8_x4(t + 192);
    const uint8x16_t c64 = vdupq_n_u8(64), c128 = vdupq_n_u8(128), c192 = vdupq_n_u8(192);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(x + i);
        uint8x16_t r = vqtbl4q_u8(T0, v);
        r = vorrq_u8(r, vqtbl4q_u8(T1, vsubq_u8(v, c64)));
        r = vorrq_u8(r, vqtbl4q_u8(T2, vsubq_u8(v, c128)));
        r = vorrq_u8(r, vqtbl4q_u8(T3, vsubq_u8(v, c192)));
        vst1q_u8(y + i, r);
    }
    scalar_kernels()->table8(x + i, y + i, n - i, t);
}

static inline float32x4_t exp4_neon(float32x4_t v) {
    v = vmaxq_f32(v, vdupq_n_f32(EXP_LOW));
    float32x4_t k = vrndnq_f32(vmulq_f32(v, vdupq_n_f32(EXP_L2)));
    float32x4_t r = vfmsq_f32(vfmsq_f32(v, k, vdupq_n_f32(EXP_H1)), k, vdupq_n_f32(EXP_H2));
    float32x4_t p = vdupq_n_f32(EXP_C[0]);
    for (int i = 1; i < 7; i++) p = vfmaq_f32(vdupq_n_f32(EXP_C[i]), p, r);
    int32x4_t q = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(q));
}

static void s_neon(const float* x, float* y, size_t n) {
    float m = x[0];
    size_t i = 0;
    if (n >= 4) {
        float32x4_t M = vld1q_f32(x);
        for (i = 4; i + 4 <= n; i += 4) M = vmaxq_f32(M, vld1q_f32(x + i));
        m = vmaxvq_f32(M);
    }
    for (; i < n; i++) m = std::max(m, x[i]);

    const float32x4_t Mv = vdupq_n_f32(m);
    float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (i = 0; i + 16 <= n; i += 16) {
        for (int g = 0; g < 4; g++) {
            float32x4_t e = exp4_neon(vsubq_f32(vld1q_f32(x + i + 4 * g), Mv));
            vst1q_f32(y + i + 4 * g, e);
            acc[g] = vaddq_f32(acc[g], e);
        }
    }
    float s[16];
    for (int g = 0; g < 4; g++) vst1q_f32(s + 4 * g, acc[g]);
    for (; i < n; i++) { y[i] = exp1_scalar(x[i] - m); s[i & 15] += y[i]; }

    const float r = 1.f / add16(s);
    const float32x4_t Rv = vdupq_n_f32(r);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), Rv));
    for (; i < n; i++) y[i] *= r;
}

static void tr_neon(const uint8_t* x, uint8_t* y, size_t hw, size_t c) {
    // 16x16 byte tile transpose using NEON zip stages
    const size_t I = hw & ~size_t(15), J = c & ~size_t(15);
    for (size_t j = 0; j < J; j += 16) {
        for (size_t i = 0; i < I; i += 16) {
            uint8x16_t a[16], b[16];
            for (int q = 0; q < 16; q++) a[q] = vld1q_u8(x + (i + q) * c + j);
            for (int s = 0; s < 4; s++) {
                for (int q = 0; q < 8; q++) {
                    b[2 * q]     = vzip1q_u8(a[q], a[q + 8]);
                    b[2 * q + 1] = vzip2q_u8(a[q], a[q + 8]);
                }
                std::memcpy(a, b, sizeof a);
            }
            for (int q = 0; q < 16; q++) vst1q_u8(y + (j + q) * hw + i, a[q]);
        }
    }
    nhwc_nchw_tile_scalar(x, y, hw, c, I, hw, 0, J);
    nhwc_nchw_tile_scalar(x, y, hw, c, 0, hw, J, c);
}

static void mm_neon(const uint8_t* a, int z, const Packed& b, int32_t* c, size_t n) {
    const size_t K = (b.k + 1) / 2;
    int32_t out[16];
    for (size_t r = 0; r < n; r++) {
        const uint8_t* ar = a + r * b.k;
        for (size_t j = 0; j < b.m; j += 16) {
            int32x4_t Z = vdupq_n_s32(-z);
            int32x4_t s0 = vmulq_s32(Z, vld1q_s32(&b.sum[j + 0]));
            int32x4_t s1 = vmulq_s32(Z, vld1q_s32(&b.sum[j + 4]));
            int32x4_t s2 = vmulq_s32(Z, vld1q_s32(&b.sum[j + 8]));
            int32x4_t s3 = vmulq_s32(Z, vld1q_s32(&b.sum[j + 12]));
            const int16_t* d = &b.d[j / 16 * K * 32];
            for (size_t i = 0; i < K; i++) {
                const int16_t a0 = int16_t(ar[2 * i]);
                const int16_t a1 = (2 * i + 1 < b.k) ? int16_t(ar[2 * i + 1]) : 0;
                const int16x4_t va0 = vdup_n_s16(a0), va1 = vdup_n_s16(a1);
                const int16_t* di = d + 32 * i;
                auto acc4 = [&](int32x4_t acc, int off) -> int32x4_t {
                    int16x4x2_t w = vld2_s16(di + 2 * off);  // deinterleaves [i%2==0] and [i%2==1]
                    acc = vmlal_s16(acc, va0, w.val[0]);
                    return vmlal_s16(acc, va1, w.val[1]);
                };
                s0 = acc4(s0, 0); s1 = acc4(s1, 4); s2 = acc4(s2, 8); s3 = acc4(s3, 12);
            }
            vst1q_s32(out + 0, s0); vst1q_s32(out + 4, s1); vst1q_s32(out + 8, s2); vst1q_s32(out + 12, s3);
            std::memcpy(c + r * b.m + j, out, 4 * std::min<size_t>(16, b.m - j));
        }
    }
}

const KernelTable* neon_kernels() {
    static const KernelTable K = {"NEON", NEON, dq_neon, q_neon, t_neon, s_neon, tr_neon, mm_neon};
    return &K;
}

}  // namespace cokern::detail
#else
namespace cokern::detail {
const KernelTable* neon_kernels() { return nullptr; }
}
#endif
