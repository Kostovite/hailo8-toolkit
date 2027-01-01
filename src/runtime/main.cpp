// cohost PLAN PCI_ADDRESS BATCH FRAMES [--in RAW] [--out RAW] [--slots N] [--one]      frames per second of the whole model, time per frame, and how busy each part is
//   --in: first input, frame after frame, repeated when it is short; --out: all outputs in frame order; --one: next frame only when the last one is finished
#include "cohost.hpp"
#include <algorithm>
static void print_help(const char* prog) {
    printf(
        "cohost — Zero-copy heterogeneous pipeline runner (Hailo-8 PCIe + CPU SIMD + CUDA sm_52+).\n\n"
        "USAGE:\n"
        "  %s PLAN.txt PCI_ADDRESS BATCH FRAMES [OPTIONS]\n"
        "  %s --help\n\n"
        "POSITIONAL ARGUMENTS:\n"
        "  PLAN.txt       Pipeline graph file describing tensors and stages (see PLAN FORMAT below)\n"
        "  PCI_ADDRESS    Hailo-8 PCIe BDF address (e.g. 0000:02:00.0; see `hailortcli scan`)\n"
        "  BATCH          Hailo-8 hardware batch size (e.g. 1, 4, 8, 32)\n"
        "  FRAMES         Total frames to execute\n\n"
        "OPTIONS:\n"
        "  --in RAW       Raw binary input frames for first plan input (cycled if shorter than FRAMES)\n"
        "  --out RAW      Write all final plan outputs in frame order to RAW\n"
        "  --slots N      Override ring-buffer slot count (default: auto 2*batch per chip stage)\n"
        "  --one          Disable pipelining (1 slot, sequential frame-by-frame latency baseline)\n"
        "  -h, --help     Show this help message and exit\n\n"
        "PLAN FORMAT (one directive per line):\n"
        "  tensor NAME u8|u16|i32|i64|f32|bool D0xD1x...   Declare page-aligned zero-copy tensor\n"
        "  chip   MODEL.hef                                 Hailo-8 stage (vd->dma_map zero-copy)\n"
        "  pc     PART.onnx WORKERS                         ONNX Runtime + SIMD border stage\n"
        "  gpu_mm WEIGHTS.i8 K M N [DEV] [ZA]               CUDA sm_52+ exact int8->int32 matmul\n"
        "  gpu_soft ROWS N [DEV]                            CUDA sm_52+ bit-exact 16-lane softmax\n"
        "  in  TENSOR STREAM    /    out TENSOR STREAM      Bind stage inputs & outputs\n"
        "  input TENSOR         /    output TENSOR          Declare pipeline external I/O\n\n"
        "EXAMPLE:\n"
        "  %s plan.txt 0000:02:00.0 8 64 --in input.raw --out output.raw\n",
        prog, prog, prog);
}
int main(int c, char** v) try {
    if (c >= 2 && (std::string(v[1]) == "-h" || std::string(v[1]) == "--help")) { print_help(v[0]); return 0; }
    if (c < 5) { print_help(v[0]); return 1; }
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
