// x86_avx2.cpp: x86-64 AVX2 + FMA bit-exact backend.
#include "api.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <algorithm>
#include <cstring>

#define T2 __attribute__((target("avx2,fma")))

namespace cokern::detail {

T2 static void dq2(const uint8_t* x, float* y, size_t n, float s, int z) {
    __m256 S = _mm256_set1_ps(s);
    __m256i Z = _mm256_set1_epi32(z);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(x + i))), Z);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_cvtepi32_ps(v), S));
    }
    scalar_kernels()->dequant(x + i, y + i, n - i, s, z);
}

T2 static void q2(const float* x, uint8_t* y, size_t n, float s, int z) {
    __m256 S = _mm256_set1_ps(s), a = _mm256_set1_ps(-65536.f), b = _mm256_set1_ps(65536.f);
    __m256i Z = _mm256_set1_epi32(z), P = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    size_t i = 0;
    auto f = [&](const float* p) T2 {
        return _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(p), S), a), b)), Z);
    };
    for (; i + 32 <= n; i += 32) {
        __m256i packed = _mm256_packus_epi16(_mm256_packs_epi32(f(x + i), f(x + i + 8)),
                                             _mm256_packs_epi32(f(x + i + 16), f(x + i + 24)));
        _mm256_storeu_si256((__m256i*)(y + i), _mm256_permutevar8x32_epi32(packed, P));
    }
    scalar_kernels()->quant(x + i, y + i, n - i, s, z);
}

T2 static void t2(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]) {
    __m256i R[16];
    for (int i = 0; i < 16; i++) {
        __m256i a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(t + 16 * i)));
        R[i] = i ? _mm256_xor_si256(a, _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(t + 16 * i - 16)))) : a;
    }
    const __m256i step = _mm256_set1_epi8(16);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(x + i));
        __m256i lo = _mm256_and_si256(v, _mm256_set1_epi8(15));
        __m256i hi = _mm256_and_si256(v, _mm256_set1_epi8((char)0xf0));
        __m256i o = _mm256_setzero_si256(), w = _mm256_setzero_si256();
        for (int j = 0; j < 16; j++) {
            __m256i ge = _mm256_cmpeq_epi8(_mm256_max_epu8(hi, w), hi);
            o = _mm256_xor_si256(o, _mm256_and_si256(ge, _mm256_shuffle_epi8(R[j], lo)));
            w = _mm256_add_epi8(w, step);
        }
        _mm256_storeu_si256((__m256i*)(y + i), o);
    }
    scalar_kernels()->table8(x + i, y + i, n - i, t);
}

T2 static inline __m256 e2(__m256 v) {
    v = _mm256_max_ps(v, _mm256_set1_ps(EXP_LOW));
    __m256 k = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(EXP_L2)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_H2), _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_H1), v));
    __m256 p = _mm256_set1_ps(EXP_C[0]);
    for (int i = 1; i < 7; i++) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C[i]));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}

T2 static void s2(const float* x, float* y, size_t n) {
    float m = x[0];
    size_t i = 0;
    if (n >= 8) {
        __m256 M = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= n; i += 8) M = _mm256_max_ps(M, _mm256_loadu_ps(x + i));
        float t[8];
        _mm256_storeu_ps(t, M);
        m = *std::max_element(t, t + 8);
    }
    for (; i < n; i++) m = std::max(m, x[i]);
    __m256 m_ = _mm256_set1_ps(m), a = _mm256_setzero_ps(), b = a;
    for (i = 0; i + 16 <= n; i += 16) {
        __m256 u = e2(_mm256_sub_ps(_mm256_loadu_ps(x + i), m_));
        __m256 v = e2(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), m_));
        _mm256_storeu_ps(y + i, u);
        _mm256_storeu_ps(y + i + 8, v);
        a = _mm256_add_ps(a, u);
        b = _mm256_add_ps(b, v);
    }
    float s[16];
    _mm256_storeu_ps(s, a);
    _mm256_storeu_ps(s + 8, b);
    for (; i < n; i++) { y[i] = exp1_scalar(x[i] - m); s[i & 15] += y[i]; }
    float r = 1.f / add16(s);
    __m256 R = _mm256_set1_ps(r);
    for (i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), R));
    for (; i < n; i++) y[i] *= r;
}

T2 static void tr2(const uint8_t* x, uint8_t* y, size_t hw, size_t c) {
    size_t I = hw & ~size_t(15), J = c & ~size_t(15);
    for (size_t j = 0; j < J; j += 16) {
        for (size_t i = 0; i < I; i += 16) {
            __m128i a[16], b[16];
            for (int q = 0; q < 16; q++) a[q] = _mm_loadu_si128((const __m128i*)(x + (i + q) * c + j));
            for (int s = 0; s < 4; s++) {
                for (int q = 0; q < 8; q++) {
                    b[2 * q]     = _mm_unpacklo_epi8(a[q], a[q + 8]);
                    b[2 * q + 1] = _mm_unpackhi_epi8(a[q], a[q + 8]);
                }
                std::memcpy(a, b, sizeof a);
            }
            for (int q = 0; q < 16; q++) _mm_storeu_si128((__m128i*)(y + (j + q) * hw + i), a[q]);
        }
    }
    nhwc_nchw_tile_scalar(x, y, hw, c, I, hw, 0, J);
    nhwc_nchw_tile_scalar(x, y, hw, c, 0, hw, J, c);
}

static inline int32_t two_u8(const uint8_t* a, size_t k, size_t i) {
    return a[2 * i] | (2 * i + 1 < k ? (a[2 * i + 1] << 16) : 0);
}

template <int R>
T2 static void mk2(const uint8_t* a, const Packed& b, size_t K, const int16_t* d, __m256i Z0, __m256i Z1, int32_t* o) {
    __m256i s[R][2];
    for (int r = 0; r < R; r++) { s[r][0] = Z0; s[r][1] = Z1; }
    for (size_t i = 0; i < K; i++) {
        __m256i u = _mm256_loadu_si256((const __m256i*)(d + 32 * i));
        __m256i v = _mm256_loadu_si256((const __m256i*)(d + 32 * i + 16));
        for (int r = 0; r < R; r++) {
            __m256i q = _mm256_set1_epi32(two_u8(a + r * b.k, b.k, i));
            s[r][0] = _mm256_add_epi32(s[r][0], _mm256_madd_epi16(q, u));
            s[r][1] = _mm256_add_epi32(s[r][1], _mm256_madd_epi16(q, v));
        }
    }
    for (int r = 0; r < R; r++) {
        _mm256_storeu_si256((__m256i*)(o + 16 * r), s[r][0]);
        _mm256_storeu_si256((__m256i*)(o + 16 * r + 8), s[r][1]);
    }
}

T2 static void mm2(const uint8_t* a, int z, const Packed& b, int32_t* c, size_t n) {
    const size_t K = (b.k + 1) / 2;
    int32_t o[64];
    for (size_t r = 0; r < n;) {
        const size_t R = (n - r >= 4) ? 4 : 1;
        for (size_t j = 0; j < b.m; j += 16) {
            __m256i Z = _mm256_set1_epi32(-z);
            __m256i Z0 = _mm256_mullo_epi32(Z, _mm256_loadu_si256((const __m256i*)&b.sum[j]));
            __m256i Z1 = _mm256_mullo_epi32(Z, _mm256_loadu_si256((const __m256i*)&b.sum[j + 8]));
            const int16_t* d = &b.d[j / 16 * K * 32];
            if (R == 4) mk2<4>(a + r * b.k, b, K, d, Z0, Z1, o);
            else        mk2<1>(a + r * b.k, b, K, d, Z0, Z1, o);
            for (size_t q = 0; q < R; q++)
                std::memcpy(c + (r + q) * b.m + j, o + 16 * q, 4 * std::min<size_t>(16, b.m - j));
        }
        r += R;
    }
}

const KernelTable* avx2_kernels() {
    static const KernelTable K = {"AVX2", AVX2, dq2, q2, t2, s2, tr2, mm2};
    return &K;
}

}  // namespace cokern::detail
#else
namespace cokern::detail {
const KernelTable* avx2_kernels() { return nullptr; }
}
#endif
