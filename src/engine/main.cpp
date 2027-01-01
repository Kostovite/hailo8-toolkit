// hvengine PLAN.hve IN.bin OUT.bin [REPEAT]: IN = int32 samples (all inputs of sample 0, then sample 1, ...), OUT the same for the outputs; prints the time per sample.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "engine.hpp"

static void print_help(const char* prog) {
    std::printf(
        "hvengine — Bit-exact C++17 Hailo-8 integer arithmetic simulator (OpenMP, zero SDK).\n\n"
        "USAGE:\n"
        "  %s PLAN.hve IN.bin OUT.bin [REPEAT]\n"
        "  %s --help\n\n"
        "POSITIONAL ARGUMENTS:\n"
        "  PLAN.hve   Binary integer execution plan exported by src/engine/export_plan.py or ownquant --plan\n"
        "  IN.bin     Little-endian int32 input samples concatenated sequentially (C x H x W per input)\n"
        "  OUT.bin    Output file receiving bit-exact int32 results in the same layout\n"
        "  REPEAT     Optional repeat count for timing (default: 1; prints best ms/sample)\n\n"
        "ENVIRONMENT:\n"
        "  HVE_TIME=1       Print per-operation execution time breakdown\n"
        "  OMP_NUM_THREADS  Control OpenMP thread count\n\n"
        "EXIT CODES:\n"
        "  0  Success\n"
        "  1  Runtime / I/O error\n"
        "  2  Invalid arguments\n",
        prog, prog);
}

int main(int n, char** a) {
    if (n >= 2 && (std::string(a[1]) == "-h" || std::string(a[1]) == "--help")) { print_help(a[0]); return 0; }
    if (n < 4) { print_help(a[0]); return 2; }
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
