#include "silicon_model.hpp"
#include <limits>

namespace owncc {

static inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

LayerMetrics analyze_layer(const LayerProfile& L, const HostAccelSpec& host) {
    LayerMetrics m;
    const bool is_dw = (L.op == "DepthwiseConv") || (L.op == "Conv" && L.groups == L.c && L.groups > 1);
    const bool is_mac = (L.op == "Conv" || L.op == "DepthwiseConv" || L.op == "MatMul" || L.op == "Gemm" || L.op == "ConvTranspose");
    const bool is_16w = (L.bits_w == 16);
    const bool is_16a = (L.bits_in == 16 || L.bits_out == 16);

    const int64_t cin_per_grp = std::max<int64_t>(1, L.c / std::max<int64_t>(1, L.groups));
    if (is_mac) {
        m.macs = L.ho * L.wo * L.o * cin_per_grp * L.kh * L.kw;
        m.bytes_w = L.o * cin_per_grp * L.kh * L.kw * (L.bits_w / 8);
    }
    m.bytes_in = L.h * L.w * L.c * (L.bits_in / 8);
    m.bytes_out = L.ho * L.wo * L.o * (L.bits_out / 8);

    // Effective MAC utilization on Hailo-8 silicon:
    // - 8x8 MAC array per SC: 64 MACs/cyc at a8_w8, 16 MACs/cyc at a16_w16 (4x cost: 2x2 partial products)
    // - Depthwise conv uses 1 input channel per output channel -> 1/8 of 8x8 channel-dot array = 12.5% MAC util!
    // - Narrow spatial width (W < 8) or narrow channels (C < 8 or O < 8) waste columns/channels via ceiling padding.
    const int wb = (L.bits_in == 16 && L.bits_w == 16) ? 4 : 8;
    const int cb = wb;
    const int64_t w_pad = ceil_div(L.wo, wb) * wb;
    const int64_t c_pad = is_dw ? ceil_div(L.c, cb) * cb : ceil_div(cin_per_grp, cb) * cb;
    const int64_t o_pad = ceil_div(L.o, cb) * cb;

    const double bit_mult = (L.bits_in == 16 && L.bits_w == 16) ? 4.0 : ((L.bits_in == 16 || L.bits_w == 16) ? 2.0 : 1.0);
    const int sc_used = L.n_sc > 0 ? L.n_sc : SiliconSpec::TOTAL_SCS;

    if (L.host_only) {
        m.hailo_ms = 1e9;
        m.bottleneck = "host_only";
    } else {
        // Compute cycles across assigned SCs (exact padded array work)
        double raw_sc_cyc = 0.0;
        if (is_dw) {
            // Depthwise: each SC processes wb cols x cb ch -> only 1/cb of MAC array is active per cycle
            raw_sc_cyc = double(L.ho) * double(w_pad / wb) * double(o_pad / cb) * double(L.kh * L.kw) * double(cb) * bit_mult;
        } else if (is_mac) {
            raw_sc_cyc = double(L.ho) * double(w_pad / wb) * double(o_pad / cb) * double(c_pad) * double(L.kh * L.kw) * bit_mult;
        } else {
            // Elementwise / Pool / Softmax / LUT: 1 vector (wb x cb) per cycle per SC
            raw_sc_cyc = double(L.ho) * double(w_pad / wb) * double(o_pad / cb) * (is_16a ? 2.0 : 1.0);
        }
        const double compute_cyc = raw_sc_cyc / std::max(1, sc_used);
        // Wire cycles: hub port delivers 8 bytes / 2 cycles = 4 B/cyc (1.6 GB/s per port)
        const double wire_cyc = double(std::max(m.bytes_in, m.bytes_out)) / 4.0;

        m.hailo_compute_ms = (compute_cyc / SiliconSpec::CLK_HZ) * 1e3;
        m.hailo_wire_ms = (wire_cyc / SiliconSpec::CLK_HZ) * 1e3;
        m.hailo_ms = std::max(m.hailo_compute_ms, m.hailo_wire_ms);

        if (m.hailo_ms > 0.0 && m.macs > 0) {
            m.hailo_eff_tops = (2.0 * double(m.macs)) / (m.hailo_ms * 1e9);
            m.hailo_util_pct = 100.0 * m.hailo_eff_tops / SiliconSpec::PEAK_TOPS;
        }

        if (!is_mac) m.bottleneck = "non_mac";
        else if (is_dw) m.bottleneck = "dw_sparse";
        else if (m.hailo_wire_ms > m.hailo_compute_ms * 1.1) m.bottleneck = "wire";
        else if (is_16w || is_16a) m.bottleneck = "bit16_quad";
        else m.bottleneck = "compute";
    }

    // Host Xeon AVX-512 estimate (calibrated to ./test: 73.7 Gmac/s/core, 10.5 Gvals/s/core)
    const double cpu_gmac = host.avx512_gmac_per_core * std::max(1, host.avx512_cores) * 0.65;  // 65% multi-core scaling
    const double cpu_elem = host.avx512_elem_gvals * std::max(1, std::min(host.avx512_cores, 8));
    if (is_mac) {
        const double mac_ms = (double(m.macs) / (cpu_gmac * 1e9)) * 1e3;
        const double mem_ms = (double(m.bytes_in + m.bytes_out + m.bytes_w) / 60.0e9) * 1e3;
        m.avx512_ms = std::max(mac_ms, mem_ms) * (is_16w ? 1.5 : 1.0);
    } else {
        m.avx512_ms = (double(L.ho * L.wo * L.o) / (cpu_elem * 1e9)) * 1e3 + 0.005;
    }

    // Tesla M40 sm_52 estimate (calibrated to ./test_gpu: 1845 Gmac/s compute + 10.5 GB/s PCIe)
    if (host.has_sm52) {
        const double comp_ms = is_mac
            ? (double(m.macs) / (host.sm52_gmac_s * 1e9)) * 1e3
            : (double(L.ho * L.wo * L.o) / (10.0e9)) * 1e3;
        const double xfer_ms = (double(m.bytes_in + m.bytes_out) / (host.sm52_pcie_gb_s * 1e9)) * 1e3;
        m.sm52_ms = host.sm52_launch_ms + comp_ms + xfer_ms;
    } else {
        m.sm52_ms = 1e9;
    }

    if (L.host_only) {
        m.best_device = (m.sm52_ms < m.avx512_ms) ? "sm52" : "avx512";
    } else if (m.hailo_ms <= m.avx512_ms && m.hailo_ms <= m.sm52_ms) {
        m.best_device = "hailo8";
    } else {
        m.best_device = (m.sm52_ms < m.avx512_ms) ? "sm52" : "avx512";
    }
    return m;
}

static bool is_fusible_act(const std::string& op) {
    return op == "Relu" || op == "Clip" || op == "Sigmoid" || op == "Silu" || op == "Swish" ||
           op == "HardSwish" || op == "LeakyRelu" || op == "BatchNormalization" || op == "Tanh" ||
           op == "Elu" || op == "Gelu" || op == "Mish";
}

CoprocCut find_optimal_cut(const std::vector<LayerProfile>& layers,
                           const HostAccelSpec& host,
                           int batch,
                           int n_ctx_full) {
    const int N = int(layers.size());
    std::vector<LayerMetrics> M(N);
    std::vector<bool> fused(N, false);
    double total_macs = 0.0;
    for (int i = 0; i < N; i++) {
        M[i] = analyze_layer(layers[i], host);
        total_macs += double(M[i].macs);
        // On Hailo-8 silicon, unary activations & BN fuse into the preceding Conv/Add APU at 0 ms cost
        if (i > 0 && is_fusible_act(layers[i].op) && !layers[i - 1].host_only) {
            fused[i] = true;
            M[i].hailo_compute_ms = 0.0;
            M[i].hailo_wire_ms = 0.0;
            M[i].hailo_ms = 0.0;
            M[i].bottleneck = "fused_apu";
        }
    }

    // Spatial dataflow timing for a Hailo-8 subgraph [0..k):
    // - All layers inside a context run in parallel sharing the 512 SCs:
    //     T_compute = sum(hailo_compute_ms)   (since analyze_layer already divided raw_sc_cyc by 512!)
    // - Wire wall of the slowest unfused layer (up to 4 hub ports for wide tensors -> 4 x 1.6 = 6.4 GB/s):
    //     T_wire = max_i(hailo_wire_ms / 4.0)
    // - Multi-context switch overhead shrinks as weight bytes on chip shrink; <= 8 MiB weights fits in 1 resident context (0 switch!)
    CoprocCut best;
    best.pipe_ms = std::numeric_limits<double>::infinity();
    const double ctx_base_ms = SiliconSpec::CTX_SWITCH_BASE_MS / std::max(1, batch);

    for (int k = 0; k <= N; k++) {
        bool valid = true;
        double h_comp_ms = 0.0, h_wire_max = 0.0, h_macs = 0.0;
        int64_t h_wbytes = 0;
        double c_ms = 0.0, g_ms = 0.0;
        for (int i = 0; i < k; i++) {
            if (layers[i].host_only) { valid = false; break; }
            h_comp_ms += M[i].hailo_compute_ms;
            if (!fused[i]) h_wire_max = std::max(h_wire_max, M[i].hailo_wire_ms / 4.0);
            h_macs += double(M[i].macs);
            h_wbytes += M[i].bytes_w;
        }
        if (!valid) continue;
        for (int i = k; i < N; i++) {
            if (fused[i]) continue;  // fused on CPU/GPU too
            if (M[i].sm52_ms < M[i].avx512_ms) g_ms += M[i].sm52_ms;
            else c_ms += M[i].avx512_ms;
        }
        const int64_t in_b = (k > 0) ? M[0].bytes_in : 0;
        const int64_t cut_b = (k > 0) ? M[k - 1].bytes_out : 0;
        const double pcie_ms = (double(in_b + cut_b) / SiliconSpec::PCIE_GEN3X4_BPS) * 1e3;

        // Estimate contexts needed on chip from weight footprint (8 MiB resident budget per context)
        const int est_ctx = (k == 0) ? 0 : std::max(1, int((h_wbytes + 8388607) / 8388608));
        const int eff_ctx = std::max(est_ctx, (k == N) ? n_ctx_full : 1);
        const double sw_ms = (eff_ctx > 1) ? double(eff_ctx - 1) * ctx_base_ms : 0.0;

        const double h_total = (k == 0) ? 0.0 : (std::max(h_comp_ms, h_wire_max) + sw_ms);
        const double host_total = std::max(c_ms, g_ms);
        const double pipe = std::max({h_total, host_total, pcie_ms, 1e-6});

        if (pipe < best.pipe_ms) {
            best.split_index = k;
            best.head_on_hailo = true;
            best.hailo_ms = h_total;
            best.host_ms = host_total;
            best.pcie_ms = pcie_ms;
            best.pipe_ms = pipe;
            best.fps = 1000.0 / pipe;
            best.hailo_eff_tops = (h_total > 0.0) ? (2.0 * h_macs) / (h_total * 1e9) : 0.0;
            best.total_eff_tops = (2.0 * total_macs) / (pipe * 1e9);
        }
    }
    return best;
}

}  // namespace owncc
