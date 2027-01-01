// h8roofline: closed-form Hailo-8 26 TOPS analyzer & heterogeneous co-processing cut solver.
// Usage: h8roofline PROFILE.json [--cores 16] [--no-gpu] [--batch 4] [--ctx 1]
#include "json.hpp"
#include "silicon_model.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

using namespace owncc;

static int64_t jint(const Json& o, const char* k, int64_t d) {
    auto* p = o.get(k);
    return p ? p->num() : d;
}
static std::string jstr(const Json& o, const char* k, const char* d) {
    auto* p = o.get(k);
    return p ? p->s : std::string(d);
}

static void print_help(const char* prog) {
    std::printf(
        "h8roofline — Closed-form Hailo-8 (26.2 TOPS) spatial-dataflow analyzer & co-processing cut solver.\n\n"
        "USAGE:\n"
        "  %s PROFILE.json [OPTIONS]\n"
        "  %s --help\n\n"
        "OPTIONS:\n"
        "  --cores N    Host CPU cores for AVX2/AVX-512/NEON estimate (default: 16)\n"
        "  --batch B    Inference batch size for multi-context switch amortization (default: 1)\n"
        "  --ctx C      Minimum Hailo-8 contexts for full-model baseline (default: 1)\n"
        "  --no-gpu     Disable CUDA GPU (sm_52+) offload candidate; evaluate CPU-only co-processing\n"
        "  -h, --help   Show this help message and exit\n\n"
        "INPUT JSON SCHEMA:\n"
        "  {\"layers\": [{\"name\": \"conv1\", \"op\": \"Conv|DepthwiseConv|MatMul|Add|...\",\n"
        "               \"h\": 320, \"w\": 320, \"c\": 3, \"ho\": 160, \"wo\": 160, \"o\": 32,\n"
        "               \"kh\": 3, \"kw\": 3, \"sh\": 2, \"sw\": 2, \"groups\": 1,\n"
        "               \"bits_in\": 8, \"bits_w\": 8, \"bits_out\": 8, \"host_only\": false}, ...]}\n\n"
        "OUTPUT:\n"
        "  Per-layer GMACs, Hailo-8 SC compute ms, CPU SIMD ms, CUDA GPU ms, peak utilization %%,\n"
        "  bottleneck tag (compute|wire|dw_sparse|bit16_quad|non_mac|fused_apu|host_only), and the\n"
        "  optimal zero-bubble pipelined split index maximizing end-to-end FPS & effective TOPS.\n\n"
        "EXAMPLE:\n"
        "  %s tests/sample_profile.json --cores 16 --batch 4\n",
        prog, prog, prog);
}

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        print_help(argv[0]);
        return argc < 2 ? 1 : 0;
    }
    HostAccelSpec host;
    int batch = 1, n_ctx = 1;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--cores" && i + 1 < argc) host.avx512_cores = std::atoi(argv[++i]);
        else if (a == "--no-gpu") host.has_sm52 = false;
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }
    std::ifstream f(argv[1]);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    std::ostringstream ss; ss << f.rdbuf();
    Json root = Json::parse(ss.str());
    const auto& arr = root.get("layers") ? root.at("layers").a : root.a;

    std::vector<LayerProfile> layers;
    layers.reserve(arr.size());
    for (const auto& j : arr) {
        LayerProfile L;
        L.name = jstr(j, "name", "layer");
        L.op = jstr(j, "op", "Conv");
        L.h = jint(j, "h", 1); L.w = jint(j, "w", 1); L.c = jint(j, "c", 1);
        L.ho = jint(j, "ho", L.h); L.wo = jint(j, "wo", L.w); L.o = jint(j, "o", L.c);
        L.kh = jint(j, "kh", 1); L.kw = jint(j, "kw", 1);
        L.sh = jint(j, "sh", 1); L.sw = jint(j, "sw", 1);
        L.groups = jint(j, "groups", 1);
        L.bits_in = int(jint(j, "bits_in", 8));
        L.bits_w = int(jint(j, "bits_w", 8));
        L.bits_out = int(jint(j, "bits_out", 8));
        L.n_sc = int(jint(j, "n_sc", 0));
        L.host_only = j.get("host_only") ? (j.at("host_only").i != 0) : false;
        layers.push_back(L);
    }

    double sum_comp = 0, max_wire = 0, sum_macs = 0, dw_ms = 0, nonmac_ms = 0, b16_ms = 0, comp_ms = 0;
    int64_t sum_wbytes = 0;
    auto is_act = [](const std::string& op) {
        return op == "Relu" || op == "Clip" || op == "Sigmoid" || op == "Silu" || op == "Swish" ||
               op == "HardSwish" || op == "LeakyRelu" || op == "BatchNormalization" || op == "Tanh" || op == "Gelu";
    };
    std::printf("%-26s %-13s %9s %8s %8s %7s %7s %-10s %-7s\n",
                "Layer", "Op", "GMACs", "H8_c_ms", "CPU_ms", "GPU_ms", "Util%", "Limit", "Best");
    for (size_t i = 0; i < layers.size(); i++) {
        const auto& L = layers[i];
        auto m = analyze_layer(L, host);
        const bool fused = (i > 0 && is_act(L.op) && !layers[i - 1].host_only);
        sum_macs += double(m.macs);
        sum_wbytes += m.bytes_w;
        if (!L.host_only && !fused) {
            sum_comp += m.hailo_compute_ms;
            max_wire = std::max(max_wire, m.hailo_wire_ms / 4.0);
            if (m.bottleneck == "dw_sparse") dw_ms += m.hailo_compute_ms;
            else if (m.bottleneck == "non_mac") nonmac_ms += m.hailo_compute_ms;
            else if (m.bottleneck == "bit16_quad") b16_ms += m.hailo_compute_ms;
            else comp_ms += m.hailo_compute_ms;
        }
        if (layers.size() <= 40 || i < 5 || i + 5 >= layers.size()) {
            std::printf("%-26.26s %-13.13s %9.4f %8.3f %8.3f %7.3f %6.1f%% %-10s %-7s\n",
                        L.name.c_str(), L.op.c_str(), m.macs / 1e9,
                        fused ? 0.0 : (L.host_only ? -1.0 : m.hailo_compute_ms),
                        fused ? 0.0 : m.avx512_ms, fused ? 0.0 : m.sm52_ms,
                        fused ? 100.0 : m.hailo_util_pct,
                        fused ? "fused_apu" : m.bottleneck.c_str(),
                        fused ? "hailo8" : m.best_device.c_str());
        }
    }
    const double h8_dataflow_ms = std::max(sum_comp, max_wire);
    const double full_tops = h8_dataflow_ms > 0 ? (2.0 * sum_macs) / (h8_dataflow_ms * 1e9) : 0.0;
    std::printf("\n--- Spatial Dataflow Summary (Hailo-8 peak = %.4f TOPS, weights = %.2f MiB) ---\n",
                SiliconSpec::PEAK_TOPS, sum_wbytes / 1048576.0);
    std::printf("Total MACs: %.3f GMAC (%.3f GOP) | All-H8 dataflow: %.3f ms (comp=%.3f, wire_wall=%.3f) -> %.2f TOPS (%.1f%% peak)\n",
                sum_macs / 1e9, 2.0 * sum_macs / 1e9, h8_dataflow_ms, sum_comp, max_wire,
                full_tops, 100.0 * full_tops / SiliconSpec::PEAK_TOPS);
    std::printf("SC-compute breakdown: dense_conv=%.3fms  dw_sparse=%.3fms  bit16=%.3fms  non_mac=%.3fms\n",
                comp_ms, dw_ms, b16_ms, nonmac_ms);

    auto cut = find_optimal_cut(layers, host, batch, n_ctx);
    std::printf("Optimal co-proc cut: [0..%d) on Hailo-8 (%.3f ms, %.2f eff TOPS), [%d..%zu) on AVX-512/sm_52 (%.3f ms), PCIe=%.3f ms\n",
                cut.split_index, cut.hailo_ms, cut.hailo_eff_tops,
                cut.split_index, layers.size(), cut.host_ms, cut.pcie_ms);
    std::printf("Pipelined throughput: %.1f FPS (%.3f ms/frame, %.2f system eff TOPS)\n",
                cut.fps, cut.pipe_ms, cut.total_eff_tops);
    return 0;
}
