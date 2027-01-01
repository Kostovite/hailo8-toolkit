// dispatch.cpp: Runtime CPUID / compile-time ISA dispatch for pluggable SIMD backends.
#include "api.hpp"
#include <algorithm>

namespace cokern {

bool supported(Isa isa) {
    if (isa == PLAIN) return true;
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == AVX512)
        return detail::avx512_kernels() != nullptr &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq");
    if (isa == AVX2)
        return detail::avx2_kernels() != nullptr &&
               __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma");
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (isa == NEON) return detail::neon_kernels() != nullptr;
#endif
    return false;
}

Isa best() {
    static Isa b = []() {
        if (supported(AVX512)) return AVX512;
        if (supported(AVX2))   return AVX2;
        if (supported(NEON))   return NEON;
        return PLAIN;
    }();
    return b;
}

const char* isa_name(Isa isa) {
    switch (isa) {
        case PLAIN:  return "plain";
        case AVX2:   return "AVX2";
        case AVX512: return "AVX-512";
        case NEON:   return "NEON";
    }
    return "unknown";
}

static const KernelTable* table_for(Isa isa) {
    if (isa == AVX512 && supported(AVX512)) return detail::avx512_kernels();
    if (isa == AVX2   && supported(AVX2))   return detail::avx2_kernels();
    if (isa == NEON   && supported(NEON))   return detail::neon_kernels();
    return detail::scalar_kernels();
}

static Isa cur = best();
static bool forced = false;

void use(Isa i) { cur = supported(i) ? i : PLAIN; forced = true; }
void automatic() { cur = best(); forced = false; }
Isa now() { return cur; }

Packed pack(const int8_t* b, size_t k, size_t m) {
    Packed p;
    p.k = k;
    p.m = m;
    const size_t K = (k + 1) / 2, M = (m + 15) / 16;
    p.d.assign(K * M * 32, 0);
    p.sum.assign(M * 16, 0);
    for (size_t j = 0; j < m; j++) {
        for (size_t i = 0; i < k; i++) {
            p.d[(j / 16 * K + i / 2) * 32 + (j % 16) * 2 + (i % 2)] = b[i * m + j];
            p.sum[j] += b[i * m + j];
        }
    }
    return p;
}

// Note: on Skylake AVX-512, AVX2 quant/dequant is slightly faster due to 512-bit frequency throttling,
// so automatic() uses AVX2 for quant/dequant unless AVX-512 is explicitly forced by a test.
void dequant(const uint8_t* x, float* y, size_t n, float s, int z) {
    Isa k = (cur == AVX512 && !forced && supported(AVX2)) ? AVX2 : cur;
    table_for(k)->dequant(x, y, n, s, z);
}
void quant(const float* x, uint8_t* y, size_t n, float s, int z) {
    Isa k = (cur == AVX512 && !forced && supported(AVX2)) ? AVX2 : cur;
    table_for(k)->quant(x, y, n, s, z);
}
void table8(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]) {
    table_for(cur)->table8(x, y, n, t);
}
void softmax(const float* x, float* y, size_t rows, size_t n) {
    auto fn = table_for(cur)->softmax_row;
    for (size_t r = 0; r < rows; r++) fn(x + r * n, y + r * n, n);
}
void nhwc_nchw(const uint8_t* x, uint8_t* y, size_t hw, size_t c) {
    table_for(cur)->nhwc_nchw(x, y, hw, c);
}
void matmul(const uint8_t* a, int za, const Packed& b, int32_t* c, size_t n) {
    table_for(cur)->matmul(a, za, b, c, n);
}

}  // namespace cokern
