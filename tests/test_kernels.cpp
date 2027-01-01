// test: every form against plain C++, bit for bit, on random sizes (also odd ones); then speed on one core
#include "kernels/api.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace cokern; using V8 = std::vector<uint8_t>; using VF = std::vector<float>;
int main() {
    std::mt19937 g(1); auto U = [&](int a, int b) { return int(g() % (b - a + 1)) + a; }; auto r8 = [&](size_t n) { V8 v(n); for (auto& x : v) x = g(); return v; }; auto rf = [&](size_t n, float s) { std::normal_distribution<float> d(0, s); VF v(n); for (auto& x : v) x = d(g); return v; };
    int bad = 0, cases = 0; double worst = 0; auto same = [&](const char* w, Isa i, const void* a, const void* b, size_t n) { cases++; if (memcmp(a, b, n)) bad++, printf("DIFFERENT %s form %d\n", w, i); };
    for (int t = 0; t < 400; t++) {
        size_t n = U(1, 700), hw = U(1, 300), c = U(1, 90), k = U(1, 200), m = U(1, 120), R = U(1, 20); float s = std::exp(U(-50, 10) / 10.f); int z = U(0, 255); auto x = r8(n), T = r8(256), h = r8(hw * c), A = r8(R * k), B_ = r8(k * m); auto f = rf(n, 100 * s), l = rf(n, U(1, 40)); if (t % 5 == 0) { std::fill(A.begin(), A.end(), 255); std::fill(B_.begin(), B_.end(), 0x80); z = 0; } for (size_t i = 0; i < n; i += 7) f[i] = (U(-300, 300) + .5f) * s; auto B = pack((const int8_t*)B_.data(), k, m);
        struct O { VF d, s; V8 q, t, n; std::vector<int32_t> m; } o[3]; for (int i = 0; i <= best(); i++) { use(Isa(i)); auto& p = o[i]; p.d.resize(n); p.s.resize(n); p.q.resize(n); p.t.resize(n); p.n.resize(hw * c); p.m.resize(R * m); dequant(x.data(), p.d.data(), n, s, z); quant(f.data(), p.q.data(), n, s, z); table8(x.data(), p.t.data(), n, T.data()); softmax(l.data(), p.s.data(), 1, n); nhwc_nchw(h.data(), p.n.data(), hw, c); matmul(A.data(), z, B, p.m.data(), R);
            if (i) { same("dequant", Isa(i), p.d.data(), o[0].d.data(), 4 * n); same("quant", Isa(i), p.q.data(), o[0].q.data(), n); same("table8", Isa(i), p.t.data(), o[0].t.data(), n); same("softmax", Isa(i), p.s.data(), o[0].s.data(), 4 * n); same("nhwc_nchw", Isa(i), p.n.data(), o[0].n.data(), hw * c); same("matmul", Isa(i), p.m.data(), o[0].m.data(), 4 * R * m); } }
        double mx = -1e30, S = 0; for (float v : l) mx = std::max(mx, (double)v); for (float v : l) S += std::exp(v - mx); for (size_t i = 0; i < n; i++) worst = std::max(worst, std::fabs(o[0].s[i] - std::exp(l[i] - mx) / S)); }
    printf("%d comparisons, %d different; softmax against double: largest error %.2g\n", cases, bad, worst);
    size_t n = 1 << 18, hw = 4096, c = 64, k = 512, m = 192, R = 256, w = 196; auto x = r8(n), T = r8(256), A = r8(R * k), B_ = r8(k * m); auto f = rf(n, 3); V8 y(n); VF d(n); std::vector<int32_t> o(R * m); auto B = pack((const int8_t*)B_.data(), k, m); size_t rows = n / w; const char* N[] = {"plain", "AVX2", "AVX-512"};
    auto tm = [&](auto F) { double best_ = 1e9; for (int i = 0; i < 9; i++) { auto a = std::chrono::steady_clock::now(); int q = 0; double e; do { F(); q++; e = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); } while (e < .03); best_ = std::min(best_, e / q); } return best_; };
    printf("%-9s%12s%12s%12s%12s%12s%14s   (one core; values in G/s, matmul in G products/s)\n", "", "dequant", "quant", "table8", "softmax", "reorder", "matmul 8 bit");
    for (int i = 0; i <= best(); i++) { use(Isa(i)); printf("%-9s%12.2f%12.2f%12.2f%12.2f%12.2f%14.1f\n", N[i], n / tm([&] { dequant(x.data(), d.data(), n, .1f, 7); }) / 1e9, n / tm([&] { quant(f.data(), y.data(), n, .1f, 7); }) / 1e9, n / tm([&] { table8(x.data(), y.data(), n, T.data()); }) / 1e9, rows * w / tm([&] { softmax(f.data(), d.data(), rows, w); }) / 1e9, hw * c / tm([&] { nhwc_nchw(x.data(), y.data(), hw, c); }) / 1e9, R * k * m / tm([&] { matmul(A.data(), 7, B, o.data(), R); }) / 1e9); }
    return bad != 0; }
