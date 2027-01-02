// h8c.cpp: Pure C++17 unified CLI for hailo8-toolkit v2.0 (zero Python required for quant/sim/profile/cohost).
// Parses ONNX protobufs natively via src/quant/onnx.cpp and runs the closed-form 26.2 TOPS roofline solver in ms.
#include "onnx.hpp"
#include "silicon_model.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;

static void print_main_help() {
    std::printf(
        "h8c — Unified native C++17 CLI for hailo8-toolkit v2.0 (zero Hailo SDK).\n\n"
        "USAGE:\n"
        "  h8c <command> [args...]\n"
        "  h8c <command> --help\n\n"
        "COMMANDS:\n"
        "  quant    NET.onnx OUT.har [options]\n"
        "           C++17 ONNX rewriter + 8-bit/16-bit/2-table quantizer (`ownquant`).\n"
        "           Supports --calib IMAGES.npy, --bits 8|16, --mode speed|balanced|accuracy|auto,\n"
        "           --forms direct|lower|fine|atoms|free|auto, --parts N|auto.\n\n"
        "  compile  IN.har OUT.hef [options]\n"
        "           Zero-search closed-form Hailo-8 compiler (Rules 1-301).\n"
        "           Enables all 8/8 L4 engines (OWN_L4P=1), op[0] overlapped DMA pre-fetch (OWN_PREFETCH=1),\n"
        "           resident weights (OWN_STAY=1), and multi-lane 16-bit DW/1x1 writers by default.\n\n"
        "  sim      PLAN.hve IN.bin OUT.bin [REPEAT]\n"
        "           Bit-exact Hailo-8 C++17 integer simulator (`hvengine`, OpenMP).\n"
        "           Set HVE_TIME=1 to print per-layer execution time.\n\n"
        "  profile  MODEL.onnx|PROFILE.json [--cores N] [--batch B] [--ctx C] [--no-gpu]\n"
        "           Native C++17 ONNX protobuf reader + closed-form 26.2 TOPS spatial-dataflow analyzer\n"
        "           and co-processing cut solver (zero Python, millisecond runtime).\n\n"
        "  cohost   PLAN.txt PCI_ADDR BATCH FRAMES [--in RAW] [--out RAW] [--slots N] [--one]\n"
        "           Zero-copy heterogeneous pipeline runner (`cohost`): overlaps Hailo-8 PCIe DMA,\n"
        "           CPU SIMD (AVX2 / AVX-512 / ARM NEON), and CUDA (sm_52+) compute stages on shared memory.\n\n"
        "EXAMPLES:\n"
        "  hailo-h8c quant   model.onnx model.har --calib calib.npy --mode auto\n"
        "  hailo-h8c compile model.har  model.hef\n"
        "  hailo-h8c profile model.onnx --cores 16 --batch 4\n"
        "  hailo-h8c cohost  plan.txt   0000:02:00.0 8 64 --in in.raw --out out.raw\n");
}

static void print_compile_help() {
    std::printf(
        "Usage: hailo-h8c compile IN.har OUT.hef [owncc args...]\n\n"
        "Compiles a quantized .har model into a Hailo-8 .hef binary using the\n"
        "closed-form Rules 1-301 compiler.\n\n"
        "Default environment flags (override in shell if needed):\n"
        "  OWN_PLAN=1      Plan the form and units of every layer for speed (minutes);\n"
        "                  OWN_PLAN=0 = plain form, seconds, several times slower file\n"
        "  OWN_L4P=1       Unlock all 8/8 L4 SRAM portal engines across contexts\n"
        "  OWN_PREFETCH=1  Overlap next-context DMA config pre-fetch in op[0]\n"
        "  OWN_STAY=1      Keep unchanged weight blocks resident across contexts\n"
        "  OWN_LANE16=1    Multi-lane (L=4/L=2) 16-bit depthwise & 1x1 writers\n"
        "  OWN_C1=1        Closed-form 1x1 conv generator\n"
        "  OWN_CR1=1       Closed-form general kxk conv generator\n");
}

static fs::path self_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::canonical(buf).parent_path();
    }
    return fs::current_path();
}

static int exec_bin(const fs::path& bin, const std::vector<std::string>& args) {
    if (!fs::exists(bin)) {
        std::fprintf(stderr, "h8c: missing %s — run `make` first\n", bin.c_str());
        return 1;
    }
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(bin.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    execv(bin.c_str(), argv.data());
    std::perror("execv");
    return 127;
}

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Native C++17 ONNX shape propagation + closed-form 26.2 TOPS roofline profiling (zero Python!)
static int profile_onnx_native(const std::string& onnx_path, const std::vector<std::string>& extra) {
    owncc::HostAccelSpec host;
    int batch = 1, n_ctx = 1;
    for (size_t i = 0; i < extra.size(); i++) {
        const auto& a = extra[i];
        if (a == "--cores" && i + 1 < extra.size()) host.avx512_cores = std::atoi(extra[++i].c_str());
        else if (a == "--no-gpu") host.has_sm52 = false;
        else if (a == "--batch" && i + 1 < extra.size()) batch = std::atoi(extra[++i].c_str());
        else if (a == "--ctx" && i + 1 < extra.size()) n_ctx = std::atoi(extra[++i].c_str());
    }

    oq::Model m = oq::read_onnx(onnx_path);
    std::unordered_map<std::string, oq::Ints> shapes;
    for (const auto& v : m.inputs) {
        oq::Ints d = v.dims;
        for (auto& x : d) if (x <= 0) x = 1;
        shapes[v.name] = d;
    }
    for (const auto& [k, nd] : m.init) shapes[k] = nd.d;

    static const std::unordered_set<std::string> HOST_OPS = {
        "NonMaxSuppression", "NonZero", "Unique", "Loop", "If", "Scan", "RoiAlign", "TopK"
    };

    auto hwco = [](const oq::Ints& sh, int64_t& h, int64_t& w, int64_t& c) {
        if (sh.size() == 4) { h = std::max<int64_t>(1, sh[2]); w = std::max<int64_t>(1, sh[3]); c = std::max<int64_t>(1, sh[1]); }
        else if (sh.size() == 3) { h = 1; w = std::max<int64_t>(1, sh[1]); c = std::max<int64_t>(1, sh[2]); }
        else if (sh.size() == 2) { h = 1; w = 1; c = std::max<int64_t>(1, sh[1]); }
        else { h = 1; w = 1; c = sh.empty() ? 1 : std::max<int64_t>(1, sh.back()); }
    };

    std::vector<owncc::LayerProfile> layers;
    layers.reserve(m.nodes.size());

    for (size_t idx = 0; idx < m.nodes.size(); idx++) {
        const auto& n = m.nodes[idx];
        if (n.op == "Constant" || n.op == "Identity" || n.op == "Shape") {
            if (!n.inp.empty() && !n.out.empty() && shapes.count(n.inp[0])) shapes[n.out[0]] = shapes[n.inp[0]];
            continue;
        }
        oq::Ints sin = (!n.inp.empty() && shapes.count(n.inp[0])) ? shapes[n.inp[0]] : oq::Ints{1, 1, 1, 1};
        oq::Ints sout = sin;

        owncc::LayerProfile L;
        L.name = n.name.empty() ? (n.op + "_" + std::to_string(idx)) : n.name;
        L.op = n.op;
        hwco(sin, L.h, L.w, L.c);
        L.ho = L.h; L.wo = L.w; L.o = L.c;
        L.kh = 1; L.kw = 1; L.sh = 1; L.sw = 1; L.groups = 1;
        L.host_only = HOST_OPS.count(n.op) > 0;

        if (n.op == "Conv" || n.op == "ConvTranspose") {
            auto ks = n.ints("kernel_shape");
            if (ks.size() >= 2) { L.kh = ks[0]; L.kw = ks[1]; }
            else if (n.inp.size() > 1 && shapes.count(n.inp[1]) && shapes[n.inp[1]].size() == 4) {
                L.kh = shapes[n.inp[1]][2]; L.kw = shapes[n.inp[1]][3];
            }
            auto st = n.ints("strides", {1, 1});
            L.sh = st.size() >= 1 ? st[0] : 1;
            L.sw = st.size() >= 2 ? st[1] : L.sh;
            auto pads = n.ints("pads", {0, 0, 0, 0});
            int64_t pt = pads.size() >= 4 ? pads[0] + pads[2] : 0;
            int64_t pl = pads.size() >= 4 ? pads[1] + pads[3] : 0;
            auto dil = n.ints("dilations", {1, 1});
            int64_t dh = dil.size() >= 1 ? dil[0] : 1, dw = dil.size() >= 2 ? dil[1] : dh;
            L.groups = std::max<int64_t>(1, n.num("group", 1));
            if (n.inp.size() > 1 && shapes.count(n.inp[1]) && shapes[n.inp[1]].size() == 4) {
                L.o = (n.op == "Conv") ? shapes[n.inp[1]][0] : shapes[n.inp[1]][1] * L.groups;
            }
            if (n.op == "Conv") {
                L.ho = std::max<int64_t>(1, (L.h + pt - dh * (L.kh - 1) - 1) / L.sh + 1);
                L.wo = std::max<int64_t>(1, (L.w + pl - dw * (L.kw - 1) - 1) / L.sw + 1);
                if (L.groups == L.c && L.groups > 1) L.op = "DepthwiseConv";
            } else {
                L.ho = std::max<int64_t>(1, (L.h - 1) * L.sh + dh * (L.kh - 1) + 1 - pt);
                L.wo = std::max<int64_t>(1, (L.w - 1) * L.sw + dw * (L.kw - 1) + 1 - pl);
            }
            sout = {1, L.o, L.ho, L.wo};
        } else if (n.op == "MaxPool" || n.op == "AveragePool") {
            auto ks = n.ints("kernel_shape", {2, 2});
            auto st = n.ints("strides", ks);
            auto pads = n.ints("pads", {0, 0, 0, 0});
            int64_t pt = pads.size() >= 4 ? pads[0] + pads[2] : 0;
            int64_t pl = pads.size() >= 4 ? pads[1] + pads[3] : 0;
            L.kh = ks[0]; L.kw = ks.size() > 1 ? ks[1] : ks[0];
            L.sh = st[0]; L.sw = st.size() > 1 ? st[1] : st[0];
            L.ho = std::max<int64_t>(1, (L.h + pt - L.kh) / L.sh + 1);
            L.wo = std::max<int64_t>(1, (L.w + pl - L.kw) / L.sw + 1);
            sout = {1, L.o, L.ho, L.wo};
        } else if (n.op == "GlobalAveragePool" || n.op == "GlobalMaxPool") {
            L.ho = 1; L.wo = 1; sout = {1, L.o, 1, 1};
        } else if (n.op == "Concat") {
            int64_t ax = n.num("axis", 1);
            if (ax < 0) ax += int64_t(sin.size());
            int64_t sum_ax = 0;
            for (const auto& iname : n.inp) {
                if (shapes.count(iname) && ax < int64_t(shapes[iname].size())) sum_ax += shapes[iname][size_t(ax)];
            }
            if (sum_ax > 0 && ax < int64_t(sout.size())) sout[size_t(ax)] = sum_ax;
            hwco(sout, L.ho, L.wo, L.o);
        } else if (n.op == "Resize" || n.op == "Upsample") {
            if (n.inp.size() >= 3 && m.init.count(n.inp[2]) && m.init[n.inp[2]].v.size() >= 4) {
                const auto& sc = m.init[n.inp[2]].v;
                L.ho = std::max<int64_t>(1, int64_t(L.h * sc[2]));
                L.wo = std::max<int64_t>(1, int64_t(L.w * sc[3]));
                sout = {1, L.o, L.ho, L.wo};
            } else if (n.inp.size() >= 4 && m.init.count(n.inp[3]) && m.init[n.inp[3]].v.size() >= 4) {
                const auto& sz = m.init[n.inp[3]].v;
                L.ho = std::max<int64_t>(1, int64_t(sz[2]));
                L.wo = std::max<int64_t>(1, int64_t(sz[3]));
                sout = {1, L.o, L.ho, L.wo};
            }
        } else if (n.op == "MatMul" || n.op == "Gemm") {
            if (n.inp.size() > 1 && shapes.count(n.inp[1]) && shapes[n.inp[1]].size() >= 2) {
                const auto& sb = shapes[n.inp[1]];
                bool transB = (n.op == "Gemm" && n.num("transB", 0) != 0);
                int64_t N = transB ? sb[sb.size() - 2] : sb.back();
                int64_t K = transB ? sb.back() : sb[sb.size() - 2];
                int64_t M = sin.size() >= 2 ? sin[sin.size() - 2] : 1;
                L.h = 1; L.w = M; L.c = K; L.ho = 1; L.wo = M; L.o = N;
                sout = sin; sout.back() = N;
            }
        } else if (n.op == "Split") {
            int64_t ax = n.num("axis", 1);
            if (ax < 0) ax += int64_t(sin.size());
            int64_t parts = std::max<int64_t>(1, int64_t(n.out.size()));
            if (ax < int64_t(sout.size())) sout[size_t(ax)] = std::max<int64_t>(1, sout[size_t(ax)] / parts);
            hwco(sout, L.ho, L.wo, L.o);
        }

        for (const auto& oname : n.out) if (!oname.empty()) shapes[oname] = sout;
        layers.push_back(L);
    }

    auto is_act = [](const std::string& op) {
        return op == "Relu" || op == "Clip" || op == "Sigmoid" || op == "Silu" || op == "Swish" ||
               op == "HardSwish" || op == "LeakyRelu" || op == "BatchNormalization" || op == "Tanh" || op == "Gelu";
    };
    double sum_comp = 0, max_wire = 0, sum_macs = 0, dw_ms = 0, nonmac_ms = 0, b16_ms = 0, comp_ms = 0;
    int64_t sum_wbytes = 0;
    std::printf("%-26s %-13s %9s %8s %8s %7s %7s %-10s %-7s\n",
                "Layer", "Op", "GMACs", "H8_c_ms", "CPU_ms", "GPU_ms", "Util%", "Limit", "Best");
    for (size_t i = 0; i < layers.size(); i++) {
        const auto& L = layers[i];
        auto met = owncc::analyze_layer(L, host);
        const bool fused = (i > 0 && is_act(L.op) && !layers[i - 1].host_only);
        sum_macs += double(met.macs);
        sum_wbytes += met.bytes_w;
        if (!L.host_only && !fused) {
            sum_comp += met.hailo_compute_ms;
            max_wire = std::max(max_wire, met.hailo_wire_ms / 4.0);
            if (met.bottleneck == "dw_sparse") dw_ms += met.hailo_compute_ms;
            else if (met.bottleneck == "non_mac") nonmac_ms += met.hailo_compute_ms;
            else if (met.bottleneck == "bit16_quad") b16_ms += met.hailo_compute_ms;
            else comp_ms += met.hailo_compute_ms;
        }
        if (layers.size() <= 40 || i < 5 || i + 5 >= layers.size()) {
            std::printf("%-26.26s %-13.13s %9.4f %8.3f %8.3f %7.3f %6.1f%% %-10s %-7s\n",
                        L.name.c_str(), L.op.c_str(), met.macs / 1e9,
                        fused ? 0.0 : (L.host_only ? -1.0 : met.hailo_compute_ms),
                        fused ? 0.0 : met.avx512_ms, fused ? 0.0 : met.sm52_ms,
                        fused ? 100.0 : met.hailo_util_pct,
                        fused ? "fused_apu" : met.bottleneck.c_str(),
                        fused ? "hailo8" : met.best_device.c_str());
        }
    }
    const double h8_df = std::max(sum_comp, max_wire);
    const double full_tops = h8_df > 0 ? (2.0 * sum_macs) / (h8_df * 1e9) : 0.0;
    std::printf("\n--- Spatial Dataflow Summary (Hailo-8 peak = %.4f TOPS, weights = %.2f MiB) ---\n",
                owncc::SiliconSpec::PEAK_TOPS, sum_wbytes / 1048576.0);
    std::printf("Total MACs: %.3f GMAC (%.3f GOP) | All-H8 dataflow: %.3f ms (comp=%.3f, wire_wall=%.3f) -> %.2f TOPS (%.1f%% peak)\n",
                sum_macs / 1e9, 2.0 * sum_macs / 1e9, h8_df, sum_comp, max_wire,
                full_tops, 100.0 * full_tops / owncc::SiliconSpec::PEAK_TOPS);
    std::printf("SC-compute breakdown: dense_conv=%.3fms  dw_sparse=%.3fms  bit16=%.3fms  non_mac=%.3fms\n",
                comp_ms, dw_ms, b16_ms, nonmac_ms);
    auto cut = owncc::find_optimal_cut(layers, host, batch, n_ctx);
    std::printf("Optimal co-proc cut: [0..%d) on Hailo-8 (%.3f ms, %.2f eff TOPS), [%d..%zu) on AVX-512/sm_52 (%.3f ms), PCIe=%.3f ms\n",
                cut.split_index, cut.hailo_ms, cut.hailo_eff_tops,
                cut.split_index, layers.size(), cut.host_ms, cut.pcie_ms);
    std::printf("Pipelined throughput: %.1f FPS (%.3f ms/frame, %.2f system eff TOPS)\n",
                cut.fps, cut.pipe_ms, cut.total_eff_tops);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        print_main_help();
        return 0;
    }
    const std::string cmd = argv[1];
    std::vector<std::string> rest(argv + 2, argv + argc);
    const fs::path bdir = self_dir();
    const fs::path root = (bdir.filename() == "build") ? bdir.parent_path() : bdir;

    if (cmd == "quant")   return exec_bin(bdir / "ownquant", rest);
    if (cmd == "sim")     return exec_bin(bdir / "hvengine", rest);
    if (cmd == "cohost")  return exec_bin(bdir / "cohost", rest);
    if (cmd == "profile") {
        if (rest.empty() || rest[0] == "-h" || rest[0] == "--help")
            return exec_bin(bdir / "h8roofline", {"--help"});
        if (ends_with(rest[0], ".onnx")) {
            try {
                return profile_onnx_native(rest[0], std::vector<std::string>(rest.begin() + 1, rest.end()));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "h8c profile error: %s\n", e.what());
                return 1;
            }
        }
        return exec_bin(bdir / "h8roofline", rest);
    }
    if (cmd == "compile") {
        if (rest.empty() || rest[0] == "-h" || rest[0] == "--help") { print_compile_help(); return 0; }
        const char* defs[][2] = {
            {"OWN_LANE16", "1"}, {"OWN_C1", "1"}, {"OWN_CR1", "1"}, {"OWN_IA2_COL", "1"},
            {"OWN_WCOL_S2", "1"}, {"OWN_L4P", "1"}, {"OWN_PREFETCH", "1"}, {"OWN_STAY", "1"}, {"OWN_PLAN", "1"}
        };
        for (auto& kv : defs) setenv(kv[0], kv[1], 0);
        const fs::path cc = root / "src" / "compiler" / "cc_n46" / "owncc.py";
        std::vector<std::string> py_args = {"python3", cc.string(), "compile"};
        py_args.insert(py_args.end(), rest.begin(), rest.end());
        std::vector<char*> cargs;
        for (auto& s : py_args) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        execvp("python3", cargs.data());
        std::perror("execvp python3");
        return 127;
    }
    std::fprintf(stderr, "h8c: unknown subcommand '%s' (use quant|compile|sim|profile|cohost; see `hailo-h8c --help`)\n", cmd.c_str());
    return 1;
}
