// scalar.cpp: Portable C++17 bit-exact reference backend (compiles on every CPU architecture).
#include "api.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace cokern::detail {

float exp1_scalar(float v) {
    v = std::max(v, EXP_LOW);
    float k = std::nearbyintf(v * EXP_L2);
    float r = std::fma(-k, EXP_H2, std::fma(-k, EXP_H1, v));
    float p = EXP_C[0];
    for (int i = 1; i < 7; i++) p = std::fma(p, r, EXP_C[i]);
    int32_t q = (int32_t(k) + 127) << 23;
    float s;
    std::memcpy(&s, &q, 4);
    return p * s;
}

void nhwc_nchw_tile_scalar(const uint8_t* x, uint8_t* y, size_t hw, size_t c,
                           size_t i0, size_t i1, size_t j0, size_t j1) {
    for (size_t i = i0; i < i1; i++)
        for (size_t j = j0; j < j1; j++)
            y[j * hw + i] = x[i * c + j];
}

static void dq0(const uint8_t* x, float* y, size_t n, float s, int z) {
    for (size_t i = 0; i < n; i++) y[i] = float(int(x[i]) - z) * s;
}

static void q0(const float* x, uint8_t* y, size_t n, float s, int z) {
    for (size_t i = 0; i < n; i++) {
        float v = std::nearbyintf(std::min(std::max(x[i] / s, -65536.f), 65536.f)) + z;
        y[i] = uint8_t(std::min(std::max(v, 0.f), 255.f));
    }
}

static void t0(const uint8_t* x, uint8_t* y, size_t n, const uint8_t t[256]) {
    for (size_t i = 0; i < n; i++) y[i] = t[x[i]];
}

static void s0(const float* x, float* y, size_t n) {
    float m = x[0];
    for (size_t i = 1; i < n; i++) m = std::max(m, x[i]);
    float s[16] = {};
    for (size_t i = 0; i < n; i++) {
        y[i] = exp1_scalar(x[i] - m);
        s[i & 15] += y[i];
    }
    float r = 1.f / add16(s);
    for (size_t i = 0; i < n; i++) y[i] *= r;
}

static void tr0(const uint8_t* x, uint8_t* y, size_t hw, size_t c) {
    nhwc_nchw_tile_scalar(x, y, hw, c, 0, hw, 0, c);
}

static void mm0(const uint8_t* a, int z, const Packed& b, int32_t* c, size_t n) {
    const size_t K = (b.k + 1) / 2;
    for (size_t r = 0; r < n; r++) {
        for (size_t j = 0; j < b.m; j++) {
            int32_t s = 0;
            for (size_t i = 0; i < b.k; i++)
                s += (int(a[r * b.k + i]) - z) * b.d[(j / 16 * K + i / 2) * 32 + (j % 16) * 2 + (i % 2)];
            c[r * b.m + j] = s;
        }
    }
}

const KernelTable* scalar_kernels() {
    static const KernelTable K = {"plain", PLAIN, dq0, q0, t0, s0, tr0, mm0};
    return &K;
}

}  // namespace cokern::detail
