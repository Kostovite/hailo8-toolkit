// cohost PLAN PCI_ADDRESS BATCH FRAMES [--in RAW] [--out RAW] [--slots N] [--one]      frames per second of the whole model, time per frame, and how busy each part is
//   --in: first input, frame after frame, repeated when it is short; --out: all outputs in frame order; --one: next frame only when the last one is finished
#include "cohost.hpp"
#include <algorithm>
int main(int c, char** v) try {
    if (c < 5) { fprintf(stderr, "cohost PLAN PCI_ADDRESS BATCH FRAMES [--in RAW] [--out RAW] [--slots N] [--one]\n"); return 1; }
    std::string in, out; int slots = 0; bool one = false; for (int i = 5; i < c; i++) { std::string a = v[i]; if (a == "--one") one = true; else if (i + 1 < c) { if (a == "--in") in = v[++i]; else if (a == "--out") out = v[++i]; else if (a == "--slots") slots = atoi(v[++i]); } }
    auto plan = cohost::load(v[1]); const int64_t N = atoi(v[4]); size_t bo = 0; for (auto& o : plan.out) bo += plan.t.at(o).bytes; const size_t bi = plan.t.at(plan.in.at(0)).bytes;
    std::vector<char> X; if (!in.empty()) { std::ifstream f(in, std::ios::binary); X.assign(std::istreambuf_iterator<char>(f), {}); if (X.size() < bi) throw std::runtime_error("input file is shorter than one frame"); }
    std::vector<char> Y(out.empty() ? 0 : bo * size_t(N)); std::mutex m; std::condition_variable cv; int64_t ready = 0; std::vector<double> lat; cohost::Pipeline* P = nullptr;
    cohost::Pipeline p(plan, v[2], atoi(v[3]), one ? 1 : slots, [&](cohost::Slot& z) {
        if (!Y.empty()) { size_t at = bo * size_t(z.frame); for (auto& o : plan.out) { const size_t b = plan.t.at(o).bytes; memcpy(&Y[at], z.at[o], b); at += b; } }
        { std::lock_guard<std::mutex> l(m); lat.push_back(std::chrono::duration<double, std::milli>(cohost::Clock::now() - z.born).count()); ready++; } P->give(z); cv.notify_all(); }); P = &p;
    auto t = cohost::Clock::now();
    for (int64_t i = 0; i < N; i++) { auto& z = p.take(); z.frame = i; if (!X.empty()) memcpy(z.at[plan.in[0]], &X[bi * (size_t(i) % (X.size() / bi))], bi); p.submit(z); }
    { std::unique_lock<std::mutex> l(m); while (!cv.wait_for(l, std::chrono::seconds(1), [&] { return ready == N; })) p.check(); }
    const double s = std::chrono::duration<double>(cohost::Clock::now() - t).count(); std::sort(lat.begin(), lat.end());
    printf("%s batch %s: %.1f frames per second, time per frame %.2f ms (middle), %.2f ms (99 of 100), %zu slots", one ? "one by one" : "overlapped", v[3], double(N) / s, lat[lat.size() / 2], lat[lat.size() * 99 / 100], p.slots());
    for (auto& x : p.plan.part) if (!x.chip) printf(", %s part %.3f ms, %d workers %.0f %% busy", x.kind == cohost::Kind::PC ? "PC" : "GPU", x.busy / double(N) * 1e3, x.workers, x.busy / s / x.workers * 100); printf("\n");
    if (!out.empty()) std::ofstream(out, std::ios::binary).write(Y.data(), std::streamsize(Y.size()));
    fflush(stdout); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); fflush(stderr); _Exit(2); }
