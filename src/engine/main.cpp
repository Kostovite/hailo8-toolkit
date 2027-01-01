// hvengine PLAN.hve IN.bin OUT.bin [REPEAT]: IN = int32 samples (all inputs of sample 0, then sample 1, ...), OUT the same for the outputs; prints the time per sample.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "engine.hpp"

int main(int n, char** a) {
    if (n < 4) { std::fprintf(stderr, "use: hvengine PLAN.hve IN.bin OUT.bin [REPEAT]\n"); return 2; }
    try {
        const auto P = hve::Plan::load(a[1]);
        std::ifstream f(a[2], std::ios::binary);
        if (!f) throw std::runtime_error(std::string("cannot open ") + a[2]);
        std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
        int64_t one = 0;
        for (auto& q : P.inputs) one += P.size[size_t(q.id)];
        const auto* x = reinterpret_cast<const int32_t*>(raw.data());
        const int64_t N = one ? int64_t(raw.size() / 4) / one : 0;
        if (!N || int64_t(raw.size()) != N * one * 4) throw std::runtime_error("the input file does not hold whole samples");
        const int rep = n > 4 ? std::atoi(a[4]) : 1;
        double best = 1e30;
        std::vector<std::vector<std::vector<int32_t>>> R;
        for (int r = 0; r < rep; r++) {
            R.clear();
            const auto t = std::chrono::steady_clock::now();
            for (int64_t s = 0; s < N; s++) {
                std::vector<const int32_t*> in;
                const int32_t* z = x + s * one;
                for (auto& q : P.inputs) { in.push_back(z); z += P.size[size_t(q.id)]; }
                R.push_back(P.run(in));
            }
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / double(N));
        }
        std::ofstream o(a[3], std::ios::binary);
        for (auto& s : R) for (auto& v : s) o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
        if (!o) throw std::runtime_error(std::string("cannot write ") + a[3]);
        std::printf("%lld samples, %.3f ms per sample\n", static_cast<long long>(N), best * 1e3);
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
