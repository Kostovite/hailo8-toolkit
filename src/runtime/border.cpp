#include "kernels/api.hpp"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#define T2 __attribute__((target("avx2,fma"), always_inline)) static inline
#define F2 __attribute__((target("avx2,fma")))
#define T5 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma"), always_inline)) static inline
#define F5 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")))
namespace cokern {
template <class T> static void u0(const T* x, float* y, size_t hw, size_t c, float s, float z, size_t i0, size_t i1, size_t j0, size_t j1) { for (size_t j = j0; j < j1; j++) for (size_t i = i0; i < i1; i++) y[j * hw + i] = (float(x[i * c + j]) - z) * s; }
template <class T> static T one(float v, float s, float z) { v = std::nearbyintf(v / s + z); return T(std::min(std::max(v, 0.f), float(T(-1)))); }
template <class T> static void p0(const float* x, T* y, size_t hw, size_t c, float s, float z, size_t i0, size_t i1, size_t j0, size_t j1) { for (size_t i = i0; i < i1; i++) for (size_t j = j0; j < j1; j++) y[i * c + j] = one<T>(x[j * hw + i], s, z); }
#if defined(__x86_64__) || defined(_M_X64)
T2 __m256 ld(const uint8_t* p) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p))); }
T2 __m256 ld(const uint16_t* p) { return _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p))); }
T2 void st(uint8_t* p, __m256i v) { __m128i a = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(a, a)); }
T2 void st(uint16_t* p, __m256i v) { _mm_storeu_si128((__m128i*)p, _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))); }
T2 void tr8(__m256* r) { __m256 a[8], b[8]; for (int i = 0; i < 8; i += 2) a[i] = _mm256_unpacklo_ps(r[i], r[i + 1]), a[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
    for (int i = 0; i < 8; i += 4) { b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44); b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xee); b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44); b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee); }
    for (int i = 0; i < 4; i++) r[i] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x20), r[i + 4] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x31); }
template <class T> F2 static void u2(const T* x, float* y, size_t hw, size_t c, float s, float z) { size_t I = hw & ~size_t(7), J = c & ~size_t(7); __m256 S = _mm256_set1_ps(s), Z = _mm256_set1_ps(z);
    for (size_t j = 0; j < J; j += 8) for (size_t i = 0; i < I; i += 8) { __m256 r[8]; for (int q = 0; q < 8; q++) r[q] = _mm256_mul_ps(_mm256_sub_ps(ld(x + (i + q) * c + j), Z), S); tr8(r); for (int q = 0; q < 8; q++) _mm256_storeu_ps(y + (j + q) * hw + i, r[q]); }
    u0(x, y, hw, c, s, z, I, hw, 0, J); u0(x, y, hw, c, s, z, 0, hw, J, c); }
template <class T> F2 static void p2(const float* x, T* y, size_t hw, size_t c, float s, float z) { size_t I = hw & ~size_t(7), J = c & ~size_t(7); __m256 S = _mm256_set1_ps(s), Z = _mm256_set1_ps(z), L = _mm256_setzero_ps(), H = _mm256_set1_ps(float(T(-1)));
    for (size_t i = 0; i < I; i += 8) for (size_t j = 0; j < J; j += 8) { __m256 r[8]; for (int q = 0; q < 8; q++) r[q] = _mm256_loadu_ps(x + (j + q) * hw + i); tr8(r); for (int q = 0; q < 8; q++) st(y + (i + q) * c + j, _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_round_ps(_mm256_add_ps(_mm256_div_ps(r[q], S), Z), 8), L), H))); }
    p0(x, y, hw, c, s, z, I, hw, 0, J); p0(x, y, hw, c, s, z, 0, hw, J, c); }
T5 __m512 ld5(const uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p))); }
T5 __m512 ld5(const uint16_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p))); }
T5 void st5(uint8_t* p, __m512i v) { _mm_storeu_si128((__m128i*)p, _mm512_cvtepi32_epi8(v)); }
T5 void st5(uint16_t* p, __m512i v) { _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(v)); }
T5 void tr16(__m512* r) { __m512 a[16], b[16]; for (int i = 0; i < 16; i += 2) a[i] = _mm512_unpacklo_ps(r[i], r[i + 1]), a[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    for (int i = 0; i < 16; i += 4) { b[i] = _mm512_shuffle_ps(a[i], a[i + 2], 0x44); b[i + 1] = _mm512_shuffle_ps(a[i], a[i + 2], 0xee); b[i + 2] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0x44); b[i + 3] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0xee); }
    for (int i = 0; i < 4; i++) { a[i] = _mm512_shuffle_f32x4(b[i], b[i + 4], 0x88); a[i + 4] = _mm512_shuffle_f32x4(b[i], b[i + 4], 0xdd); a[i + 8] = _mm512_shuffle_f32x4(b[i + 8], b[i + 12], 0x88); a[i + 12] = _mm512_shuffle_f32x4(b[i + 8], b[i + 12], 0xdd); }
    for (int i = 0; i < 8; i++) r[i] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0x88), r[i + 8] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0xdd); }
template <class T> F5 static void u5(const T* x, float* y, size_t hw, size_t c, float s, float z) { size_t I = hw & ~size_t(15), J = c & ~size_t(15); __m512 S = _mm512_set1_ps(s), Z = _mm512_set1_ps(z);
    for (size_t j = 0; j < J; j += 16) for (size_t i = 0; i < I; i += 16) { __m512 r[16]; for (int q = 0; q < 16; q++) r[q] = _mm512_mul_ps(_mm512_sub_ps(ld5(x + (i + q) * c + j), Z), S); tr16(r); for (int q = 0; q < 16; q++) _mm512_storeu_ps(y + (j + q) * hw + i, r[q]); }
    u0(x, y, hw, c, s, z, I, hw, 0, J); u0(x, y, hw, c, s, z, 0, hw, J, c); }
template <class T> F5 static void p5(const float* x, T* y, size_t hw, size_t c, float s, float z) { size_t I = hw & ~size_t(15), J = c & ~size_t(15); __m512 S = _mm512_set1_ps(s), Z = _mm512_set1_ps(z), L = _mm512_setzero_ps(), H = _mm512_set1_ps(float(T(-1)));
    for (size_t i = 0; i < I; i += 16) for (size_t j = 0; j < J; j += 16) { __m512 r[16]; for (int q = 0; q < 16; q++) r[q] = _mm512_loadu_ps(x + (j + q) * hw + i); tr16(r); for (int q = 0; q < 16; q++) st5(y + (i + q) * c + j, _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_add_ps(_mm512_div_ps(r[q], S), Z), 8), L), H))); }
    p0(x, y, hw, c, s, z, I, hw, 0, J); p0(x, y, hw, c, s, z, 0, hw, J, c); }
template <class T> void unpack(const T* x, float* y, size_t hw, size_t c, float s, float z) { if (now() == AVX512 && c % 16 < 8 && c >= 16) u5(x, y, hw, c, s, z); else if (now() == AVX2 || now() == AVX512) u2(x, y, hw, c, s, z); else u0(x, y, hw, c, s, z, 0, hw, 0, c); }
template <class T> void pack(const float* x, T* y, size_t hw, size_t c, float s, float z) { if (now() == AVX512 && c % 16 < 8 && c >= 16) p5(x, y, hw, c, s, z); else if (now() == AVX2 || now() == AVX512) p2(x, y, hw, c, s, z); else p0(x, y, hw, c, s, z, 0, hw, 0, c); }
#else
template <class T> void unpack(const T* x, float* y, size_t hw, size_t c, float s, float z) { u0(x, y, hw, c, s, z, 0, hw, 0, c); }
template <class T> void pack(const float* x, T* y, size_t hw, size_t c, float s, float z) { p0(x, y, hw, c, s, z, 0, hw, 0, c); }
#endif
template void unpack(const uint8_t*, float*, size_t, size_t, float, float); template void unpack(const uint16_t*, float*, size_t, size_t, float, float); template void pack(const float*, uint8_t*, size_t, size_t, float, float); template void pack(const float*, uint16_t*, size_t, size_t, float, float);
}
