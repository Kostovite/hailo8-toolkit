// x86_avx512.cpp: x86-64 AVX-512 (F, BW, VL, DQ; no VNNI required) bit-exact backend.
#include "api.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <algorithm>
#include <cstring>

#define T5 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")))

namespace cokern::detail {

T5 static void dq5(const uint8_t* x, float* y, size_t n, float s, int z) {
    __m512 S = _mm512_set1_ps(s);
    __m512i Z = _mm512_set1_epi32(z);
    for (size_t i = 0; i < n; i += 16) {
        __mmask16 k = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
        __m512i v = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(k, x + i)), Z);
        _mm512_mask_storeu_ps(y + i, k, _mm512_mul_ps(_mm512_cvtepi32_ps(v), S));
    }
}

T5 static void q5(const float* x, uint8_t* y, size_t n, float s, int z) {
    __m512 S = _mm512_set1_ps(s), a = _mm512_set1_ps(-65536.f), b = _mm512_set1_ps(65536.f);
    __m512i Z = _mm512_set1_epi32(z), O = _mm512_setzero_si512();
    for (size_t i = 0; i < n; i += 16) {
        __mmask16 k = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
        __m512i v = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_div_ps(_mm512_maskz_loadu_ps(k, x + i), S), a), b)), Z);
        _mm_mask_storeu_epi8(y + i, k, _mm512_cvtusepi32_epi8(_mm512_max_epi32(v, O)));
    }
}

T5 static void t5(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]) {
    __m512i A = _mm512_loadu_si512(t), B = _mm512_loadu_si512(t + 64);
    __m512i C = _mm512_loadu_si512(t + 128), D = _mm512_loadu_si512(t + 192);
    const __m512i one = _mm512_set1_epi16(0xff);
    size_t i = 0;
    auto look = [&](__m512i idx) T5 {
        __m512i w = _mm512_srli_epi16(idx, 1);
        __m512i r = _mm512_mask_blend_epi16(_mm512_test_epi16_mask(idx, _mm512_set1_epi16(128)),
                                            _mm512_permutex2var_epi16(A, w, B),
                                            _mm512_permutex2var_epi16(C, w, D));
        return _mm512_and_si512(_mm512_srlv_epi16(r, _mm512_slli_epi16(_mm512_and_si512(idx, _mm512_set1_epi16(1)), 3)), one);
    };
    for (; i + 64 <= n; i += 64) {
        __m512i v = _mm512_loadu_si512(x + i);
        _mm512_storeu_si512(y + i, _mm512_or_si512(look(_mm512_and_si512(v, one)), _mm512_slli_epi16(look(_mm512_srli_epi16(v, 8)), 8)));
    }
    scalar_kernels()->table8(x + i, y + i, n - i, t);
}

T5 static inline __m512 e5(__m512 v) {
    v = _mm512_max_ps(v, _mm512_set1_ps(EXP_LOW));
    __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(EXP_L2)), 0);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(EXP_H2), _mm512_fnmadd_ps(k, _mm512_set1_ps(EXP_H1), v));
    __m512 p = _mm512_set1_ps(EXP_C[0]);
    for (int i = 1; i < 7; i++) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(EXP_C[i]));
    return _mm512_mul_ps(p, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127)), 23)));
}

T5 static void s5(const float* x, float* y, size_t n) {
    __m512 M = _mm512_set1_ps(x[0]), a = _mm512_setzero_ps();
    auto K = [&](size_t i) -> __mmask16 { return n - i >= 16 ? 0xffff : (1u << (n - i)) - 1; };
    for (size_t i = 0; i < n; i += 16) M = _mm512_mask_max_ps(M, K(i), M, _mm512_maskz_loadu_ps(K(i), x + i));
    M = _mm512_set1_ps(_mm512_reduce_max_ps(M));
    for (size_t i = 0; i < n; i += 16) {
        __mmask16 k = K(i);
        __m512 v = _mm512_maskz_mov_ps(k, e5(_mm512_sub_ps(_mm512_maskz_loadu_ps(k, x + i), M)));
        _mm512_mask_storeu_ps(y + i, k, v);
        a = _mm512_add_ps(a, v);
    }
    float s[16];
    _mm512_storeu_ps(s, a);
    __m512 R = _mm512_set1_ps(1.f / add16(s));
    for (size_t i = 0; i < n; i += 16) {
        __mmask16 k = K(i);
        _mm512_mask_storeu_ps(y + i, k, _mm512_mul_ps(_mm512_maskz_loadu_ps(k, y + i), R));
    }
}

T5 static void tr5(const uint8_t* x, uint8_t* y, size_t hw, size_t c) {
    size_t I = hw & ~size_t(63), J = c & ~size_t(15);
    for (size_t j = 0; j < J; j += 16) {
        for (size_t i = 0; i < I; i += 64) {
            __m512i a[16], b[16];
            for (int q = 0; q < 16; q++) {
                auto l = [&](int z) T5 { return _mm_loadu_si128((const __m128i*)(x + (i + q + 16 * z) * c + j)); };
                a[q] = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(l(0)), l(1), 1), l(2), 2), l(3), 3);
            }
            for (int s = 0; s < 4; s++) {
                for (int q = 0; q < 8; q++) {
                    b[2 * q]     = _mm512_unpacklo_epi8(a[q], a[q + 8]);
                    b[2 * q + 1] = _mm512_unpackhi_epi8(a[q], a[q + 8]);
                }
                for (int q = 0; q < 16; q++) a[q] = b[q];
            }
            for (int q = 0; q < 16; q++) _mm512_storeu_si512(y + (j + q) * hw + i, a[q]);
        }
    }
    nhwc_nchw_tile_scalar(x, y, hw, c, I, hw, 0, J);
    nhwc_nchw_tile_scalar(x, y, hw, c, 0, hw, J, c);
}

static inline int32_t two_u8(const uint8_t* a, size_t k, size_t i) {
    return a[2 * i] | (2 * i + 1 < k ? (a[2 * i + 1] << 16) : 0);
}

template <int R, int P>
T5 static void mk5(const uint8_t* a, const Packed& b, size_t K, const int16_t* d, const __m512i* Z, int32_t* o) {
    __m512i s[R][P];
    for (int r = 0; r < R; r++) for (int p = 0; p < P; p++) s[r][p] = Z[p];
    for (size_t i = 0; i < K; i++) {
        __m512i u[P];
        for (int p = 0; p < P; p++) u[p] = _mm512_loadu_si512(d + 32 * (i + p * K));
        for (int r = 0; r < R; r++) {
            __m512i q = _mm512_set1_epi32(two_u8(a + r * b.k, b.k, i));
            for (int p = 0; p < P; p++) s[r][p] = _mm512_add_epi32(s[r][p], _mm512_madd_epi16(q, u[p]));
        }
    }
    for (int r = 0; r < R; r++) for (int p = 0; p < P; p++) _mm512_storeu_si512(o + 16 * (r * P + p), s[r][p]);
}

T5 static void mm5(const uint8_t* a, int z, const Packed& b, int32_t* c, size_t n) {
    const size_t K = (b.k + 1) / 2, M = b.sum.size() / 16;
    int32_t o[16 * 24];
    for (size_t r = 0; r < n;) {
        const size_t R = (n - r >= 8) ? 8 : 1;
        for (size_t p = 0; p < M;) {
            const size_t P = (M - p >= 3) ? 3 : 1;
            __m512i Z[3];
            for (size_t q = 0; q < P; q++) Z[q] = _mm512_mullo_epi32(_mm512_set1_epi32(-z), _mm512_loadu_si512(&b.sum[16 * (p + q)]));
            const int16_t* d = &b.d[p * K * 32];
            const uint8_t* x = a + r * b.k;
            if (R == 8) { if (P == 3) mk5<8, 3>(x, b, K, d, Z, o); else mk5<8, 1>(x, b, K, d, Z, o); }
            else        { if (P == 3) mk5<1, 3>(x, b, K, d, Z, o); else mk5<1, 1>(x, b, K, d, Z, o); }
            for (size_t q = 0; q < R; q++)
                std::memcpy(c + (r + q) * b.m + 16 * p, o + 16 * P * q, 4 * std::min<size_t>(16 * P, b.m - 16 * p));
            p += P;
        }
        r += R;
    }
}

const KernelTable* avx512_kernels() {
    static const KernelTable K = {"AVX-512", AVX512, dq5, q5, t5, s5, tr5, mm5};
    return &K;
}

}  // namespace cokern::detail
#else
namespace cokern::detail {
const KernelTable* avx512_kernels() { return nullptr; }
}
#endif
