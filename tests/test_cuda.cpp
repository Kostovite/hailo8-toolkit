#include "kernels/api.hpp"
#include "kernels/cuda_sm52.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace cokern;
int main(int c, char** v) {
    int dv = c > 1 ? atoi(v[1]) : 0; std::mt19937 g(2); int bad = 0, cases = 0;
    auto one = [&](size_t n, size_t k, size_t m, int z, bool hard, bool show) { uint8_t* a = (uint8_t*)locked(n * k); int32_t *o = (int32_t*)locked(n * m * 4); std::vector<int8_t> b(k * m); std::vector<int32_t> r(n * m); for (size_t i = 0; i < n * k; i++) a[i] = hard ? 255 : g(); for (auto& x : b) x = hard ? -128 : int8_t(g()); GpuMatmul G(dv, b.data(), k, m, n); auto P = pack(b.data(), k, m); G.run(a, z, o, n); matmul(a, z, P, r.data(), n); cases++; if (memcmp(o, r.data(), n * m * 4)) bad++, printf("DIFFERENT %zu %zu %zu\n", n, k, m);
        if (show) { auto t = std::chrono::steady_clock::now(); for (int i = 0; i < 10; i++) G.run(a, z, o, n); double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 10, q = G.calc_ms(n, 10), M = double(n) * k * m; printf("matmul %5zu x %4zu x %4zu: card alone %7.3f ms = %6.0f G products/s, with both copies %7.3f ms = %6.0f\n", n, k, m, q, M / q / 1e6, w, M / w / 1e6); } unlock(a); unlock(o); };
    for (int i = 0; i < 40; i++) one(1 + g() % 300, 1 + g() % 1500, 1 + g() % 200, i % 4 ? g() % 256 : 0, i % 4 == 0, false);
    for (auto s : {std::array<size_t, 3>{196, 512, 196}, {4096, 256, 256}, {4096, 1024, 1024}, {16384, 512, 512}}) one(s[0], s[1], s[2], 7, false, true);
    std::normal_distribution<float> d(0, 6); for (auto s : {std::array<size_t, 2>{3, 5}, {17, 196}, {784, 196}, {8192, 1000}}) { size_t R = s[0], n = s[1]; float *x = (float*)locked(R * n * 4), *y = (float*)locked(R * n * 4); std::vector<float> r(R * n); for (size_t i = 0; i < R * n; i++) x[i] = d(g); GpuSoftmax G(dv, R, n); G.run(x, y, R); softmax(x, r.data(), R, n); cases++; if (memcmp(y, r.data(), R * n * 4)) bad++, printf("DIFFERENT softmax %zu %zu\n", R, n);
        auto t = std::chrono::steady_clock::now(); for (int i = 0; i < 10; i++) G.run(x, y, R); double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 10, q = G.calc_ms(R, 10); printf("softmax %5zu x %4zu: card alone %7.3f ms = %5.1f G values/s, with both copies %7.3f ms = %5.1f\n", R, n, q, R * n / q / 1e6, w, R * n / w / 1e6); unlock(x); unlock(y); }
    printf("%d cases against the CPU form, %d different\n", cases, bad); return bad != 0; }
